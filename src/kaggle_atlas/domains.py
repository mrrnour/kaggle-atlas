"""The domain of each Meta Kaggle competition the gold study did not cover (ticket 50).

First the title rules of the gold study's own domains (marked before_tags in
catalog/tags.yml); then the competition's Kaggle subject tags, the most specific mapped one
winning; then the other title rules, the first whose words occur in its title or subtitle;
otherwise none. Each domain is stored with its source and the evidence (the tag
path or the word), so the report can say how it was found.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from kaggle_atlas import tag_rules

DOMAIN_RULES = tag_rules.TAGS  # catalog/tags.yml, competition.domain (ADR-0014)
TAG = "Kaggle tag"
TITLE = "title rule"


@dataclass(frozen=True)
class Rules:
    subjects: dict[str, str]  # subject path -> domain, in file order
    titles: list[tuple[str, list[tuple[str, re.Pattern[str]]]]]  # domain, (word, pattern)
    first: frozenset[str]  # domains whose title rules run before the tags


def load_rules(path: Path = DOMAIN_RULES) -> Rules:
    raw = tag_rules.domains(path)
    titles = [(rule["domain"], [(word, re.compile(rf"(?<![\w-]){re.escape(word)}(?![\w-])",
                                                  re.IGNORECASE)) for word in rule["words"]])
              for rule in raw["titles"]]  # fmt: skip
    first = frozenset(rule["domain"] for rule in raw["titles"] if rule.get("before_tags"))
    return Rules(subjects=dict(raw["subjects"]), titles=titles, first=first)


def _subject(paths: list[str], rules: Rules) -> tuple[str, str] | None:
    """The domain of the most specific mapped subject path, and that tag's path."""
    best: tuple[int, int, str, str] | None = None  # (-depth, order, domain, tag)
    order = {prefix: i for i, prefix in enumerate(rules.subjects)}
    for path in paths:
        for prefix, domain in rules.subjects.items():
            if path == prefix or path.startswith(prefix + " > "):
                key = (-prefix.count(">"), order[prefix], domain, path)
                best = key if best is None or key < best else best
    return (best[2], best[3]) if best else None


def domain_for(paths: list[str], text: str, rules: Rules) -> tuple[str, str, str] | None:
    """(domain, source, evidence) for a competition's tag paths and title text, or None."""
    early = _title(text, rules, only=rules.first)
    if early:
        return early
    found = _subject(paths, rules)
    if found:
        return found[0], TAG, found[1]
    return _title(text, rules)


def _title(text: str, rules: Rules,
           only: frozenset[str] | None = None) -> tuple[str, str, str] | None:  # fmt: skip
    """The first title rule (of the ``only`` domains, when given) with a word in ``text``."""
    for domain, words in rules.titles:
        if only is not None and domain not in only:
            continue
        for word, pattern in words:
            if pattern.search(text):
                return domain, TITLE, word
    return None


def _subject_paths(folder: Path) -> dict[int, list[str]]:
    """Competition id -> its Kaggle tag paths, when the tag files are in ``folder``."""
    tags, links = folder / "Tags.csv", folder / "CompetitionTags.csv"
    if not (tags.exists() and links.exists()):
        return {}
    with tags.open(newline="", encoding="utf-8") as handle:
        path_of = {row["Id"]: row["FullPath"] for row in csv.DictReader(handle)}
    paths: dict[int, list[str]] = {}
    with links.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["TagId"] in path_of:
                paths.setdefault(int(row["CompetitionId"]), []).append(path_of[row["TagId"]])
    return paths


def import_domains(con: sqlite3.Connection, folder: Path, rules: Rules | None = None) -> int:
    """Fill competition_domain for every Meta Kaggle competition, the study's too (ADR-0014:
    its hand-set domain is not a tag); returns how many got one."""
    rules = rules or load_rules()
    paths = _subject_paths(folder)
    rows = []
    for cid, slug, title, subtitle in con.execute(
            "SELECT id, slug, title, subtitle FROM kaggle_competition ORDER BY slug"):  # fmt: skip
        found = domain_for(paths.get(cid, []), f"{title or ''} | {subtitle or ''}", rules)
        if found:
            rows.append((slug, *found))
    con.executemany("INSERT INTO competition_domain (slug, domain, source, evidence) "
                    "VALUES (?, ?, ?, ?)", rows)  # fmt: skip
    return len(rows)

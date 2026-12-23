"""The domain and problem type of the competitions with no solution here that no rule could
class, and (ticket 111, below) whether an accuracy-scored classification is binary or how many
classes it has (user 2026-12-09: "fill missing domain and problem type"; about a third of the
275 were "not stated").

Read-only on the database. Two steps, the first that answers wins:
- rule  no Meta Kaggle metric: a judged competition (hackathon, analytics write-up), so its
        problem type is ``JUDGED``
- llm   a local model (Ollama) reads its title, subtitle, category, metric and saved overview,
        picks from the build's own domains and problem types, and quotes the words it went by;
        an answer off the list, or whose words are not in that text, is dropped

The answers go to ``catalog/competition_classes.csv`` (slug, domain, problem_type, source,
evidence), a file to read and correct by hand: a row whose source says "review:" is kept when
the step runs again; ``insights.unsolved`` uses it only where the competition's own tags say
nothing.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from kaggle_atlas.records import has_table

CLASSES_FILE = Path(__file__).resolve().parents[2] / "catalog" / "competition_classes.csv"
JUDGED = "judged (no metric)"
NONE = "none of these"
FIELDS = ["slug", "domain", "problem_type", "source", "evidence"]
MAX_PAGE = 1_500  # characters of the saved overview the model reads

PROMPT = """You class one Kaggle competition. Pick its domain and its problem type, each from the
list (or "{none}" when none fits), and quote the words of the text below you went by.

Domains: {domains}
Problem types: {problems}

Competition:
{text}
"""


def schema(domains: list[str], problems: list[str]) -> dict[str, object]:
    return {"type": "object", "additionalProperties": False,
            "required": ["domain", "problem_type", "words"],
            "properties": {"domain": {"type": "string", "enum": [*domains, NONE]},
                           "problem_type": {"type": "string", "enum": [*problems, NONE]},
                           "words": {"type": "string"}}}  # fmt: skip


def vocabulary(con: sqlite3.Connection) -> tuple[list[str], list[str]]:
    """The build's own domains and problem types (the tag table)."""
    def names(group: str) -> list[str]:
        return [n for (n,) in con.execute(
            "SELECT DISTINCT name FROM tag WHERE tag_group = ? ORDER BY name", (group,))]
    return names("domain"), names("problem_type")


def missing(con: sqlite3.Connection, solved: set[str]) -> list[dict[str, str]]:
    """The competitions outside Community with no solution here and no domain or no problem
    type tag: slug, title, subtitle, category, metric, page, and which of the two they lack."""
    from kaggle_atlas.insights import _category_of

    found = _category_of(con)
    have: dict[str, set[str]] = {}
    for slug, group in con.execute(
        "SELECT c.competition_slug, t.tag_group FROM competition_tag c JOIN tag t "
        "ON t.id = c.tag_id WHERE t.tag_group IN ('domain', 'problem_type')"
    ):  # fmt: skip
        have.setdefault(slug, set()).add(group)
    pages: dict[str, str] = {}
    if has_table(con, "saved_text_chunk"):
        for slug, text in con.execute(
            "SELECT competition_slug, text FROM saved_text_chunk WHERE kind = 'overview' "
            "ORDER BY competition_slug, position"
        ):  # fmt: skip
            pages[slug] = (pages.get(slug, "") + " " + text)[:MAX_PAGE]
    out = []
    for slug, title, subtitle, metric in con.execute(
        "SELECT slug, coalesce(title, ''), coalesce(subtitle, ''), coalesce(metric, '') "
        "FROM kaggle_competition ORDER BY slug"
    ):  # fmt: skip
        category = found.get(slug, ("unknown", False))[0]
        lack = {"domain", "problem_type"} - have.get(slug, set())
        if slug in solved or category == "Community" or not lack:
            continue
        out.append({"slug": slug, "title": title, "subtitle": subtitle, "category": category,
                    "metric": metric, "page": pages.get(slug, "").strip(),
                    "lack": ",".join(sorted(lack))})  # fmt: skip
    return out


def text_of(comp: dict[str, str]) -> str:
    return "\n".join(f"{k}: {comp[k]}" for k in ("title", "subtitle", "category", "metric", "page")
                     if comp[k])  # fmt: skip


def classify(comp: dict[str, str], complete: Callable[[str], str], domains: list[str],
             problems: list[str], model: str) -> dict[str, str]:  # fmt: skip
    """One row of the file: the rule's problem type, the model's answers that pass the checks."""
    row = {"slug": comp["slug"], "domain": "", "problem_type": "", "source": "", "evidence": ""}
    sources, evidence = [], []
    if not comp["metric"]:
        row["problem_type"] = JUDGED
        sources.append("rule: no metric")
    text = text_of(comp)
    try:
        answer = json.loads(complete(PROMPT.format(none=NONE, domains="; ".join(domains),
                                                   problems="; ".join(problems), text=text)))
    except (ValueError, OSError) as problem:  # a bad answer or a dropped server: rules only
        answer = {}
        evidence.append(f"model failed: {problem}")
    words = str(answer.get("words", "")).strip()
    if words and words.lower() in text.lower():  # the words it quotes must be in the text
        took = []
        if answer.get("domain") in domains:
            row["domain"] = answer["domain"]
            took.append("domain")
        if not row["problem_type"] and answer.get("problem_type") in problems:
            row["problem_type"] = answer["problem_type"]
            took.append("problem type")
        if took:
            sources.append(f"llm: {model} ({', '.join(took)})")
            evidence.append(words)
    elif words:
        evidence.append(f"dropped: quoted words not in its text ({words[:80]})")
    row["source"], row["evidence"] = "; ".join(sources), " | ".join(evidence)
    return row


def fill(con: sqlite3.Connection, solved: set[str], complete: Callable[[str], str], model: str,
         path: Path = CLASSES_FILE, log: Callable[[str], None] = print) -> int:  # fmt: skip
    """Class every competition missing() lists and write the file; returns rows written."""
    domains, problems = vocabulary(con)
    comps = missing(con, solved)
    reviewed = {s: r for s, r in load(path).items() if "review:" in r["source"]}  # kept as is
    rows = []
    for i, comp in enumerate(comps, 1):
        row = reviewed.get(comp["slug"]) or classify(comp, complete, domains, problems, model)
        rows.append(row)
        log(f"{i}/{len(comps)} {comp['slug']}: {rows[-1]['domain'] or '-'} · "
            f"{rows[-1]['problem_type'] or '-'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(rows)
    return len(rows)


def load(path: Path = CLASSES_FILE) -> dict[str, dict[str, str]]:
    """slug -> its row; empty when the file is not there."""
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["slug"]: row for row in csv.DictReader(f)}


# ---- ticket 111 (user 2026-12-16): binary, or how many classes? ----
# A competition scored by plain accuracy, F1 or log loss says nothing of its number of classes, and
# Meta Kaggle has no such field. For the competitions outside Community whose Task the rules left
# "Classification, binary or multi-class not yet known", an LLM reads its title, metric and saved
# pages and answers with the words of the text that say it; no quote, or a quote not in the text,
# leaves it not yet known. The answers go to catalog/competition_tasks.csv, source
# "llm: <model>: <quote>"; a "review:" row there is never replaced.

NOT_YET = "Classification, binary or multi-class not yet known"
KIND_TASK = {"binary": "Binary classification", "multi-class": "Multi-class classification",
             "multi-label": "Multi-label classification"}  # fmt: skip
MAX_CLASS_TEXT = 6_000  # characters of saved pages the model reads
MIN_QUOTE = 8  # a shorter quote ("two") proves nothing

CLASS_PROMPT = """Read this Kaggle competition. Is what it predicts binary (one of two outcomes),
multi-class (exactly one of three or more classes per row), or multi-label (several labels per row)?
Answer "not stated" unless the text itself says it. Give the number of classes when the text
says it. Quote, word for word, the words of the text that say it (the two outcomes, or the
number or the list of classes).

{text}
"""


def class_schema() -> dict[str, object]:
    return {"type": "object", "additionalProperties": False,
            "required": ["kind", "classes", "quote"],
            "properties": {"kind": {"type": "string", "enum": [*KIND_TASK, "not stated"]},
                           "classes": {"type": "integer"},
                           "quote": {"type": "string"}}}  # fmt: skip


def _plain(text: str) -> str:
    return " ".join(str(text).lower().split())


def not_yet_known(con: sqlite3.Connection, categories: dict[str, tuple[str, bool]],
                  meta_kaggle: Path | None = None) -> list[dict[str, str]]:  # fmt: skip
    """The competitions outside Community whose Task tag is still NOT_YET: slug, title,
    subtitle, metric and the text the model reads (title, subtitle, metric, saved pages). A
    competition with no saved page (no write-up, so the texts step saved none) is read from
    Meta Kaggle's Competitions.csv, its overview and data description (user 2026-12-16)."""
    slugs = {s for (s,) in con.execute(
        "SELECT c.competition_slug FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
        "WHERE t.tag_group = 'task_class' AND t.name = ?", (NOT_YET,))}  # fmt: skip
    pages: dict[str, str] = {}
    if has_table(con, "saved_text_chunk"):
        for slug, text in con.execute(
            "SELECT competition_slug, text FROM saved_text_chunk WHERE kind IN "
            "('overview', 'data', 'metric') ORDER BY competition_slug, kind DESC, position"
        ):  # fmt: skip
            if slug in slugs:
                pages[slug] = (pages.get(slug, "") + "\n" + text)[:MAX_CLASS_TEXT]
    if meta_kaggle is not None and (meta_kaggle / "Competitions.csv").exists():
        import sys

        csv.field_size_limit(sys.maxsize)
        with (meta_kaggle / "Competitions.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("Slug") in slugs and not pages.get(r["Slug"]):
                    both = (r.get("Overview"), r.get("DatasetDescription"))
                    page = "\n".join(x for x in both if x)
                    pages[r["Slug"]] = page[:MAX_CLASS_TEXT]
    out = []
    for slug, title, subtitle, metric in con.execute(
        "SELECT slug, coalesce(title, ''), coalesce(subtitle, ''), coalesce(metric, '') "
        "FROM kaggle_competition ORDER BY slug"
    ):  # fmt: skip
        if slug not in slugs or categories.get(slug, ("unknown", False))[0] == "Community":
            continue
        parts = (f"title: {title}", f"subtitle: {subtitle}" if subtitle else "",
                 f"metric: {metric}", pages.get(slug, "").strip())
        text = "\n".join(x for x in parts if x)
        out.append({"slug": slug, "title": title, "subtitle": subtitle, "metric": metric,
                    "text": text})  # fmt: skip
    return out


def ask_kind(comp: dict[str, str], complete: Callable[[str], str],
             model: str) -> dict[str, str] | None:  # fmt: skip
    """The reviewed-file row for one competition, or None when it stays not yet known."""
    try:
        answer = json.loads(complete(CLASS_PROMPT.format(text=comp["text"])))
    except (ValueError, OSError):
        return None
    quote = str(answer.get("quote") or "").strip()
    kind = answer.get("kind")
    classes = answer.get("classes") or 0
    if kind not in KIND_TASK or len(quote) < MIN_QUOTE:
        return None
    if _plain(quote) not in _plain(comp["text"]):
        return None
    task = KIND_TASK["binary"] if kind != "multi-label" and classes == 2 else KIND_TASK[kind]
    if task == KIND_TASK["multi-class"] and 0 < classes < 3:
        return None
    return {"slug": comp["slug"], "task": task, "source": f"llm: {model}: {quote}",
            "evidence": f"kind {kind}, classes {classes or 'not said'}; title, metric, saved pages"}


def fill_tasks(comps: list[dict[str, str]], complete: Callable[[str], str], model: str,
               path: Path | None = None,
               log: Callable[[str], None] = print) -> tuple[int, int]:  # fmt: skip
    """Ask each competition and add the answers to the reviewed Task file (a "review:" row is
    kept as it is); returns (resolved, left not yet known)."""
    from kaggle_atlas import task as task_rules

    path = path or task_rules.REVIEWED_FILE
    rows = task_rules.load_reviewed(path)
    resolved = 0
    for i, comp in enumerate(comps, 1):
        if rows.get(comp["slug"], {}).get("source", "").startswith("review:"):
            continue
        row = ask_kind(comp, complete, model)
        log(f"{i}/{len(comps)} {comp['slug']}: {row['task'] if row else NOT_YET}")
        if row:
            rows[comp["slug"]] = row
            resolved += 1
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, task_rules.REVIEWED_FIELDS)
        out.writeheader()
        out.writerows(rows.values())
    return resolved, len(comps) - resolved

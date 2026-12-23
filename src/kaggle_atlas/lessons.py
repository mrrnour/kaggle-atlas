"""Lessons learned for every write-up, read by rules (catalog/lessons.yml) from the winners' own
text: sentences under a heading such as "What didn't work", or with a cue such as "did not help".
Each lesson is the authors' sentence as written; nothing is paraphrased (user 2026-12-06: a lessons
box for every solution in Pipelines)."""

from __future__ import annotations

import html
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

RULES = Path(__file__).resolve().parents[2] / "catalog" / "lessons.yml"
KINDS = ("did_not_work", "worked", "insight")
_HEADING = re.compile(r"^\s*(#{1,6}\s*|\*\*|__)?(?P<t>[^\n]{3,80}?)(\*\*|__)?\s*:?\s*$")
_RUN_IN = re.compile(r"\s+(?:#{1,6}\s|\*\*[^*]{2,50}\*\*\s*(?:\d+[.)]?)?\s*$|\d+\.\s*$)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+\s*(?:[-*•]|\d+[.)])\s+|\n{2,}")


def _rules(path: Path = RULES) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    comp = {part: {k: [re.compile(p, re.I) for p in raw[part].get(k, [])] for k in KINDS}
            for part in ("headings", "cues")}  # fmt: skip
    exclude = [re.compile(p, re.I) for p in raw.get("exclude", [])]
    features = raw.get("features", {})
    return {**comp, "exclude": exclude, "min": raw["min_chars"], "max": raw["max_chars"],
            "per": raw["per_solution"],
            "features": {"cues": [re.compile(p, re.I) for p in features.get("cues", [])],
                         "min": features.get("min_chars", 30),
                         "max": features.get("max_chars", 300),
                         "per": features.get("per_solution", 3)}}  # fmt: skip


def _clean(text: str) -> str:
    text = html.unescape(text).replace("\xa0", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images, links
    return re.sub(r"[ \t]+", " ", text)


def _heading_kind(line: str, rules: dict[str, Any]) -> str | None:
    m = _HEADING.match(line)
    if not m or not (line.lstrip().startswith(("#", "**", "__")) or line.rstrip().endswith(":")):
        return None
    title = m.group("t").strip(" #*_:")
    for kind in KINDS:  # did-not-work first: "what did not work" also says "work"
        if any(p.search(title) for p in rules["headings"][kind]):
            return kind
    return "" if line.lstrip().startswith("#") else None  # another heading ends a section


def lessons_of(text: str, rules: dict[str, Any]) -> list[dict[str, str]]:
    """The lessons in one write-up, in its order: (kind, the authors' sentence)."""
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    section: str | None = None
    for line in _clean(text).splitlines():
        kind = _heading_kind(line, rules)
        if kind is not None:
            section = kind or None
            continue
        for sentence in _SENTENCE.split(line):
            # a heading run into the sentence ("... did not help **Model strategy** 1.") ends it
            s = _RUN_IN.split(sentence)[0].replace("**", "").replace("__", "").strip(" -*•\t")
            # a line ending in ':' introduces a list: a heading, not a lesson
            noise = s.endswith(":") or any(p.search(s) for p in rules["exclude"])
            if noise or not rules["min"] <= len(s) <= rules["max"]:
                continue
            cue = next((k for k in KINDS if any(p.search(s) for p in rules["cues"][k])), None)
            kind_of = section or cue
            key = s.lower()[:80]
            if kind_of and key not in seen:
                seen.add(key)
                found.append({"kind": kind_of, "text": s})
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(found, key=lambda x: order[x["kind"]])[: rules["per"]]


def _sentences(text: str) -> list[str]:
    """A write-up's sentences, in its order, without the markdown around them."""
    found = []
    for line in _clean(text).splitlines():
        for sentence in _SENTENCE.split(line):
            s = _RUN_IN.split(sentence)[0].replace("**", "").replace("__", "").strip(" -*•#\t")
            if s:
                found.append(s)
    return found


def feature_sentence_cues(text: str, rules: dict[str, Any]) -> list[tuple[str, str]]:
    """What a write-up says about its features (catalog/lessons.yml, features): at most three of
    its sentences with a feature word, verbatim, in its order, each with the words that made it
    about features. For a solution whose write-up names no specific feature step; these are read,
    not checked, and never become pipeline steps."""
    f = rules["features"]
    found: list[tuple[str, str]] = []
    for s in _sentences(text):
        if s.endswith(":") or any(p.search(s) for p in rules["exclude"]):
            continue
        cue = next((m.group(0) for p in f["cues"] if (m := p.search(s))), None)
        if not f["min"] <= len(s) <= f["max"] or cue is None:
            continue
        if any(s in x for x, _ in found):  # saved chunks overlap: a piece already kept
            continue
        found = [(x, c) for x, c in found if x not in s] + [(s, cue)]
        if len(found) == f["per"]:
            break
    return found


def feature_sentences(text: str, rules: dict[str, Any]) -> list[str]:
    """The sentences of ``feature_sentence_cues`` alone."""
    return [s for s, _ in feature_sentence_cues(text, rules)]


def writeup_lessons(con: sqlite3.Connection) -> dict[int, list[dict[str, str]]]:
    """Every Meta Kaggle write-up team's lessons, from its saved write-up text."""
    rules = _rules()
    texts: dict[int, list[str]] = defaultdict(list)
    for team, chunk in con.execute(
        "SELECT kaggle_team_id, text FROM saved_text_chunk "
        "WHERE kind = 'writeup' AND kaggle_team_id IS NOT NULL ORDER BY kaggle_team_id, position"
    ):  # fmt: skip
        texts[team].append(chunk)
    return {team: found for team, parts in texts.items()
            if (found := lessons_of("\n".join(parts), rules))}  # fmt: skip

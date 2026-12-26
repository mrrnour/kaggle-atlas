"""Helpers on the atlas's records that the page build and the study share (ticket 138: split
out of ``secondary``, which keeps TaeyanG4's import): a Meta Kaggle team's solution id, whether a
table exists, and the technique rules of ``catalog/tags.yml``."""

from __future__ import annotations

import importlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from urllib.parse import quote as url_quote

from kaggle_atlas import tag_rules
from kaggle_atlas.public_modules import LOCAL_EXTRAS

RULES = tag_rules.TAGS  # solution.techniques
TEAM = "meta-kaggle-team-"  # a Meta Kaggle team's id in the catalog (ticket 08)
MADE_UP = "made up by Claude"  # the study's origin for a step with no source behind it
GONE = "gone.json"  # data_download's mark on a competition whose data left Kaggle
SECONDARY_BY = "kaggle_atlas.secondary"  # writeup_step.extracted_by of a TaeyanG4 step
WRITEUP_PAGE_READER = "write-up page"  # writeup_files' name in read_log


def team_solution(team_id: int) -> str:
    return f"{TEAM}{team_id}"


def team_of(solution: str) -> int | None:
    """The Meta Kaggle team id of a catalog solution id, or None for a gold solution."""
    rest = solution.removeprefix(TEAM)
    return int(rest) if solution.startswith(TEAM) and rest.isdigit() else None


def has_table(con: sqlite3.Connection, name: str) -> bool:
    found = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,))
    return found.fetchone() is not None


@dataclass(frozen=True)
class TechniqueRule:
    technique: str
    ids: frozenset[str]
    patterns: tuple[str, ...]


def load_rules(path: Path = RULES) -> dict[str, TechniqueRule]:
    """Source technique id -> the rule of the technique of ours it is tied to."""
    tied: dict[str, TechniqueRule] = {}
    for technique, spec in tag_rules.techniques(path).items():
        rule = TechniqueRule(technique, frozenset(spec.get("ids") or []),
                             tuple(spec.get("text") or []))  # fmt: skip
        for source_id in rule.ids:
            if source_id in tied:
                raise ValueError(f"{path}: {source_id!r} is tied to two techniques")
            tied[source_id] = rule
    return tied


# the sample submission's file: sample_submission.csv, or an old competition's own name
# (UniMelb 2011: unimelb_example.csv; Criteo and Higgs Boson 2014: random_submission.csv;
# others: *_benchmark.csv, submission_format.csv)
# user 2026-12-24: Give Me Some Credit's sampleEntry.csv, Predict Who Is More Influential's
# sample_predictions.csv
SAMPLE = re.compile(r"sample.*sub|random_?sub|(?:^|[_-])(?:example|benchmark)(?:[_-]|$)"
                    r"|submission_format|sample_?entry|sample_?predictions?", re.I)


@dataclass(frozen=True)
class Row:
    """One line of a drill-down table: what it links to, its cells, and whether it ranks."""

    link: str
    cells: tuple[object, ...]
    rankable: bool
    why: str = ""  # why it is not rankable
    links: tuple[str, ...] = ()  # a link per cell, by position ("" for none)


FEATURE_STAGE = "Feature engineering"  # the gold stage of feature steps


def technique_url(name: str) -> str:
    """The Feature engineering page of a technique or write-up label (ticket 31)."""
    return f"/features/technique/{url_quote(name)}"


def gold_step_why(origin: str, reviewed: bool) -> str:
    """Why a gold step is not rankable, or "" when it is."""
    if origin == MADE_UP:
        return "made up in the study: no source backs it"
    return "" if reviewed else "its notebook is not reviewed"


def local_extras() -> ModuleType | None:
    """Ticket 138: the local build's private parts (TaeyanG4, kaggle-solutions, your state, the
    write-up page scan, the sample rows), when this copy of the atlas has them; the public copy
    does not, and no public module imports them by name."""
    try:
        return importlib.import_module(LOCAL_EXTRAS)
    except ModuleNotFoundError as missing:
        if missing.name != LOCAL_EXTRAS:
            raise
        return None

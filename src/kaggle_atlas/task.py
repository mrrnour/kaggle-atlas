"""A competition's Task (ADR 0021, user 2026-12-16): what it asks to predict, one value from a
closed list of 13 classes and 3 marked placeholders. It replaced Problem type and Problem area.

The vocabulary and every rule are in ``catalog/normalize.yml`` (``task``). First match wins:

1. a reviewed row of ``catalog/competition_tasks.csv`` (checked against the competition's page);
2. a title rule (duplicates, cross-device matching: Ranking, retrieval and matching);
3. the competition's task tag (catalog/tags.yml);
4. the metric rules (Kaggle's EvaluationAlgorithmName); an umbrella "classification" (accuracy, F1,
   log loss, "Categorization Accuracy") is resolved from the saved texts when exactly one kind is
   named, else it is the placeholder "Classification, binary or multi-class not yet known";
5. the unsolved competitions' fill (``catalog/competition_classes.csv``);
6. no metric: "Judged, no metric"; else "Other (custom score)".

A Regression is Forecasting when its metric is a forecasting one, or when it is time-ordered and
every kind of its data is tabular.

Time order is a property of the data, apart from its kind and its Task (ADR 0022): a competition
is time-ordered by its time tag, and ``time_order`` says when the build marks it so too (a
forecast, or the hand-checked study's kinds naming Time series). A time-ordered binary
classification stays a binary classification.

The main kind of data (``main_kind``) is a competition's Kinds of data reduced to one value, for the
views that compare like problems.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from kaggle_atlas import normalize
from kaggle_atlas.tag_classes import kinds_of_data

REVIEWED_FILE = Path(__file__).resolve().parents[2] / "catalog" / "competition_tasks.csv"
REVIEWED_FIELDS = ["slug", "task", "source", "evidence"]
UMBRELLA = "classification"
REGRESSION, FORECASTING = "Regression", "Forecasting"
JUDGED, CUSTOM = "Judged, no metric", "Other (custom score)"
NONE_STATED = "none stated"
# Kinds of data -> the main kind, in the order the first found wins
MAIN_KINDS = (("Images and video", ("Images", "Video")), ("Text", ("Text",)),
              ("Audio and signals", ("Audio", "Arrays and binary files", "Signal")),
              ("Tabular", ("Tabular", "Relational tables")))  # fmt: skip


def _vocabulary() -> dict[str, object]:
    found: dict[str, object] = normalize.dictionary()["task"]
    return found


TASKS: tuple[str, ...] = tuple(normalize.values("task"))
PLACEHOLDERS: tuple[str, ...] = tuple(_vocabulary()["placeholders"])  # type: ignore[arg-type]
_FAMILY_OF = {t: fam for fam, members in _vocabulary()["families"].items()  # type: ignore[attr-defined]
              for t in members}  # fmt: skip
FAMILIES: tuple[str, ...] = tuple(dict.fromkeys(_FAMILY_OF[t] for t in TASKS))


def family(task: str) -> str:
    """The coarse family of a Task (7, and the placeholders' own)."""
    return str(_FAMILY_OF.get(task, _FAMILY_OF[CUSTOM]))


@dataclass(frozen=True)
class Facts:
    """What a competition's Task is read from."""

    slug: str
    title: str = ""  # its title and subtitle
    metric: str = ""  # Kaggle's EvaluationAlgorithmName
    task_tag: str | None = None  # its task tag (or the hand-checked study's task)
    texts: str = ""  # its saved overview, data and evaluation pages
    kinds: tuple[str, ...] = ()  # its kinds of data (the hand-checked study's may name Time series)
    time_ordered: bool = False  # its time tag
    filled: str = ""  # catalog/competition_classes.csv, for a competition with no solution


Rules = tuple[tuple[str, re.Pattern[str]], ...]


def _whole(words: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(rf"(?<![\w-]){re.escape(w)}(?![\w-])" for w in words), re.I)


@cache
def _rules() -> tuple[Rules, Rules, re.Pattern[str], frozenset[str]]:
    v = normalize.dictionary()["task"]
    titles = tuple((name, _whole(words)) for name, words in v["from_title"])
    metrics = tuple((name, re.compile(p, re.IGNORECASE)) for name, p in v["from_metric"])
    forecast = re.compile(v["forecasting"]["metric"], re.IGNORECASE)
    return titles, metrics, forecast, frozenset(v["forecasting"]["tabular_kinds"])


def resolve_classification(texts: str) -> tuple[str, str]:
    """The kind of a classification from its saved texts, and why: exactly one kind named, else
    the placeholder. Never guessed."""
    rule = normalize.dictionary()["task"]["resolve"]["classification"]
    for boilerplate in rule.get("ignore", []):
        texts = re.sub(boilerplate, " ", texts or "", flags=re.IGNORECASE)
    named = {}
    for kind, p in rule["text"].items():
        m = re.search(p, texts or "", re.IGNORECASE)
        if m:
            named[kind] = m.group(0)
    if len(named) == 1:
        kind, words = next(iter(named.items()))
        return kind, f'the saved text says "{words}"'
    if named:
        return rule["unresolved"], "the saved texts name " + " and ".join(sorted(named))
    return rule["unresolved"], "no saved text names binary, multi-class or multi-label"


def _forecast(found: str, why: str, f: Facts) -> tuple[str, str]:
    """A Regression read again by the forecasting rule."""
    if found != REGRESSION:
        return found, why
    _, _, metric, tabular = _rules()
    if f.metric and metric.search(f.metric):
        return FORECASTING, f"a regression scored by the forecasting metric {f.metric}"
    formats = kinds_of_data(f.kinds)
    if (f.time_ordered or "Time series" in f.kinds) and formats and set(formats) <= tabular:
        return FORECASTING, "a time-ordered regression on tabular data"
    return found, why


def time_order(f: Facts, found: str) -> str:
    """Why the build marks a competition time-ordered that its time tag does not, or "" (ADR
    0022): its Task is Forecasting (forecasting is about time), or the hand-checked study's kinds
    of data name Time series (no longer a kind of data)."""
    if f.time_ordered:
        return ""
    if found == FORECASTING:
        _, _, metric, _ = _rules()
        return "its Task is Forecasting" + (
            f" (a forecasting metric: {f.metric})" if f.metric and metric.search(f.metric) else "")
    if "Time series" in f.kinds:
        return "the hand-checked study's data types name Time series"
    return ""


def classify(f: Facts, reviewed: dict[str, dict[str, str]] | None = None) -> tuple[str, str]:
    """A competition's Task and the rule that gave it (module docstring)."""
    if reviewed and f.slug in reviewed:
        row = reviewed[f.slug]
        return row["task"], row["source"]
    titles, metrics, _, _ = _rules()
    for name, pattern in titles:
        m = pattern.search(f.title or "")
        if m:
            return name, f"title rule: {m.group(0).lower()}"
    tagged = normalize.label("task", f.task_tag)
    if tagged and tagged not in PLACEHOLDERS:
        return _forecast(tagged, "task tag", f)
    for name, pattern in metrics:
        if f.metric and pattern.search(f.metric):
            if name == UMBRELLA:
                found, why = resolve_classification(f.texts)
                return found, f"the metric {f.metric}; {why}"
            return _forecast(name, f"the metric {f.metric}", f)
    filled = normalize.label("task", f.filled)
    if filled and filled != CUSTOM:
        return _forecast(filled, "catalog/competition_classes.csv", f)
    if not f.metric:
        return JUDGED, "no metric: judged"
    return CUSTOM, f"the metric {f.metric} names no task"


def load_reviewed(path: Path = REVIEWED_FILE) -> dict[str, dict[str, str]]:
    """slug -> its reviewed row; empty when the file is not there. A Task off the list is
    refused."""
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        rows = {row["slug"]: row for row in csv.DictReader(fh)}
    wrong = sorted({r["task"] for r in rows.values()} - set(TASKS))
    if wrong:
        raise ValueError(f"{path}: not a Task: {', '.join(wrong)}")
    return rows


def main_kind(kinds: tuple[str, ...] | list[str], signal: bool = False) -> str:
    """The main kind of data: Images and video > Text > Audio and signals > Tabular; a signal
    competition (EEG, sensors) is Audio and signals whatever file its data comes in."""
    found = set(kinds)
    for main, members in MAIN_KINDS:
        if main == "Audio and signals" and signal and found:
            return main
        if found & set(members):
            return main
    return NONE_STATED

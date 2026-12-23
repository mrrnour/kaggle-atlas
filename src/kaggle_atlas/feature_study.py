"""Feature families and input categories (ticket 29): the two axes of the Feature
engineering page.

- A **feature family** says how a feature is made or chosen (aggregation, window and time,
  encoding, selection, ...). ``catalog/feature_families.yml`` lists a family for every gold
  feature technique and every common write-up label; regex rules place the rest. Every
  placement is stored as inferred: study only, never rankable.
- An **input category** says what kind of data a competition gives (payment or transaction,
  credit history, device, ...). The gold study's ``docs/study/input_categories.csv`` holds
  them, each with the column or file names it rests on.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import yaml

from kaggle_atlas.records import (
    FEATURE_STAGE,
    Row,
    gold_step_why,
    has_table,
    technique_url,
)

DEFAULT_FAMILIES = Path(__file__).resolve().parents[2] / "catalog" / "feature_families.yml"
INPUTS_CSV = Path("docs/study/input_categories.csv")  # inside the gold export
SOURCE = "catalog:feature_families"
EXTRACTED_BY = "kaggle_atlas.feature_study"
OTHER = "other"
# Display order of the input categories (the gold study's own order).
INPUT_CATEGORIES = (
    "Customer or account identity", "Application or demographic", "Payment or transaction",
    "Credit history", "Behaviour or event log", "Device", "Network or contact",
    "Location or address", "Time", "Text", "Images", "Video", "Binary content",
    "Anonymized features", "Weather or external context",
)  # fmt: skip


@dataclass(frozen=True)
class Families:
    described: dict[str, str]  # family -> description, in display order
    listed: dict[str, str]  # technique or write-up label -> family
    rules: tuple[tuple[str, re.Pattern[str]], ...]  # (family, pattern), first match wins
    descriptions: dict[str, str] = field(default_factory=dict)  # technique -> what it does

    def family_of(self, technique: str) -> tuple[str, str]:
        """(family, how it was placed: listed, rule: <pattern> or no rule)."""
        if technique in self.listed:
            return self.listed[technique], "listed"
        label = technique.lower().removeprefix("new:")
        for family, pattern in self.rules:
            if pattern.search(label):
                return family, f"rule: {pattern.pattern}"
        return OTHER, "no rule"


def load_families(path: Path = DEFAULT_FAMILIES) -> Families:
    raw = yaml.safe_load(path.read_text())
    described = {str(k): str(v) for k, v in raw["families"].items()}
    listed = {str(k): str(v) for k, v in raw["listed"].items()}
    rules = tuple((str(f), re.compile(p)) for f, p in raw["rules"])
    unknown = {*listed.values(), *(f for f, _ in rules)} - set(described)
    if unknown or OTHER not in described:
        raise ValueError(f"{path}: families not described: {sorted(unknown) or [OTHER]}")
    descriptions = {str(k): str(v) for k, v in (raw.get("descriptions") or {}).items()}
    return Families(described, listed, rules, descriptions)


INPUT_FIELDS = ("competition", "category", "evidence", "source")
GOLD_INPUTS = "gold_input"  # ADR 0023: the input categories inside the gold layer's file


def gold_inputs(con: sqlite3.Connection, export: Path | None) -> list[dict[str, str]]:
    """The gold study's input categories: from the export's CSV, else from the gold layer's file
    (``gold_input``, copied into the build with the layer and dropped here); none with the gold
    layer off."""
    rows: list[dict[str, str]] = []
    if has_table(con, GOLD_INPUTS):
        fields = ", ".join(INPUT_FIELDS)
        rows = [dict(zip(INPUT_FIELDS, r, strict=True))
                for r in con.execute(f"SELECT {fields} FROM {GOLD_INPUTS} ORDER BY rowid")]  # noqa: S608
        con.execute(f"DROP TABLE {GOLD_INPUTS}")
    inputs = export / INPUTS_CSV if export else None
    if inputs is not None and inputs.exists():
        return list(csv.DictReader(inputs.open()))
    return rows


def import_feature_study(con: sqlite3.Connection, export: Path | None,
                         path: Path = DEFAULT_FAMILIES) -> dict[str, int]:  # fmt: skip
    """Store the families, a family for every feature technique and write-up feature label
    in the database, and the gold input categories. Returns the row counts."""
    families = load_families(path)
    con.execute("INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, "
                "official) VALUES (?, 'Feature families', 'catalog', ?, NULL, 'own-work', 0)",
                (SOURCE, path.name))  # fmt: skip
    con.executemany("INSERT INTO feature_family VALUES (?, ?, ?)",
                    [(n, d, i) for i, (n, d) in enumerate(families.described.items())])  # fmt: skip
    names = {n for (n,) in con.execute(
        "SELECT DISTINCT t.name FROM pipeline_step p JOIN technique t ON t.id = p.technique_id "
        "WHERE p.stage = ?", (FEATURE_STAGE,))}  # fmt: skip
    names |= {n for (n,) in con.execute(
        "SELECT DISTINCT technique_name FROM writeup_step WHERE module = 'features'")}  # fmt: skip
    con.executemany(
        "INSERT INTO technique_family VALUES (?, ?, ?, ?, 'inferred', ?)",
        [(n, *families.family_of(n), SOURCE, EXTRACTED_BY) for n in sorted(names)],
    )
    rows = gold_inputs(con, export)
    con.executemany(
        "INSERT INTO competition_input (competition_slug, category, evidence, found_in, "
        "source_id, confidence, extracted_by) VALUES (?, ?, ?, ?, 'gold-study', 'gold', ?)",
        [(r["competition"], r["category"], r["evidence"], r["source"], EXTRACTED_BY)
         for r in rows],
    )  # fmt: skip
    return {
        "technique_family": len(names),
        "competition_input": len(rows),
        **tag_feature_steps(con),
    }


# The Feature engineering page (ticket 31): families → techniques → real steps.

STUDY_ONLY = "a study placement (inferred): never feeds a match"
SHOWN = 200  # steps shown per table on a technique page


@dataclass(frozen=True)
class Table:
    """One table of the page: what it shows, its columns and rows (``browse.Row``)."""

    title: str
    note: str
    headers: tuple[str, ...]
    rows: list[Row]
    show_rankable: bool = False  # step tables show whether each row may feed a ranking


def family_rows(con: sqlite3.Connection) -> list[Row]:
    """Every family: its description, gold techniques and solutions, write-up labels and
    verified write-up steps."""
    gold = {f: (t, s) for f, t, s in con.execute(
        "SELECT tf.family, count(DISTINCT t.name), count(DISTINCT p.solution_id) "
        "FROM pipeline_step p JOIN technique t ON t.id = p.technique_id "
        "JOIN technique_family tf ON tf.technique_name = t.name "
        "WHERE p.stage = ? GROUP BY 1", (FEATURE_STAGE,))}  # fmt: skip
    writeups: dict[str, tuple[int, int]] = {}
    if has_table(con, "writeup_step"):
        writeups = {f: (n, v) for f, n, v in con.execute(
            "SELECT tf.family, count(DISTINCT w.technique_name), sum(w.verified) "
            "FROM writeup_step w JOIN technique_family tf ON tf.technique_name = w.technique_name "
            "WHERE w.module = 'features' GROUP BY 1")}  # fmt: skip
    return [Row(f"/features/family/{quote(name)}",
                (name, description, *gold.get(name, (0, 0)), *writeups.get(name, (0, 0))),
                False, STUDY_ONLY)
            for name, description in con.execute(
                "SELECT name, description FROM feature_family ORDER BY position")]  # fmt: skip


def family_tables(con: sqlite3.Connection, family: str) -> tuple[str, list[Table]] | None:
    """(description, [gold techniques, write-up labels]), or None for an unknown family."""
    found = con.execute("SELECT description FROM feature_family WHERE name = ?",
                        (family,)).fetchone()  # fmt: skip
    if found is None:
        return None
    gold = [Row(technique_url(name), (name, solutions, competitions,
                                      f"{first}–{last}" if first else ""), False, STUDY_ONLY)
            for name, solutions, competitions, first, last in con.execute(
                "SELECT t.name, count(DISTINCT p.solution_id), count(DISTINCT s.competition_slug), "
                "min(c.year), max(c.year) FROM pipeline_step p "
                "JOIN technique t ON t.id = p.technique_id "
                "JOIN technique_family tf ON tf.technique_name = t.name "
                "JOIN solution s ON s.id = p.solution_id "
                "LEFT JOIN competition c ON c.slug = s.competition_slug "
                "WHERE p.stage = ? AND tf.family = ? "
                "GROUP BY 1 ORDER BY 2 DESC, 1", (FEATURE_STAGE, family))]  # fmt: skip
    labels = [] if not has_table(con, "writeup_step") else [
        Row(technique_url(name), (name, verified, steps, teams, placed), False, STUDY_ONLY)
        for name, verified, steps, teams, placed in con.execute(
            "SELECT w.technique_name, sum(w.verified), count(*), count(DISTINCT w.kaggle_team_id), "
            "tf.placed_by FROM writeup_step w "
            "JOIN technique_family tf ON tf.technique_name = w.technique_name "
            "WHERE w.module = 'features' AND tf.family = ? GROUP BY 1 ORDER BY 2 DESC, 3 DESC, 1",
            (family,))]  # fmt: skip
    return found[0], [
        Table("Gold study techniques", "The 106 studied solutions, with each step's how, why "
              "and quote.", ("Technique", "Solutions", "Competitions", "Years"), gold),
        Table("Write-up labels across Kaggle", "Labels of ranked teams' write-up steps "
              "(TaeyanG4); placed in this family by the list or a rule.",
              ("Label", "Verified steps", "All steps", "Teams", "Placed by"), labels),
    ]  # fmt: skip


@dataclass(frozen=True)
class TechniquePage:
    family: str
    family_description: str
    what_it_does: str  # the technique's own description, when the catalog has one
    implemented: bool  # kaggle_pipeline has an implementation of it
    tables: list[Table]


def _shown(title: str, total: int) -> str:
    return f"{title} ({total:,})" if total <= SHOWN else f"{title} ({SHOWN} of {total:,})"


# Ticket 30: tag each gold feature step. Patterns are matched on the step's name, how and
# quote, in lower case with underscores read as spaces.

# How a selection step selects; the first pattern that matches wins (null importance shuffles
# the target, so it comes before permutation; adversarial checks come before correlation).
SELECTION_METHODS = (
    ("null importance", r"null[- ]importance|shuffled target"),
    ("permutation importance", r"permut"),
    ("adversarial validation", r"adversarial|train (?:against|from) (?:the )?(?:private )?test"
                               r"|separate train|between train and test|absent from test"
                               r"|shifting"),
    ("stable over time", r"over time|each week|week num|every day|each fold|every fold"
                         r"|all three validation|fluctuate"),
    ("forward selection", r"forward|one by one|one at a time|added one|greedy|brute"
                          r"|kept if|keep it if|are added"),
    ("recursive elimination", r"recursive|sequentially|backward|elimination"),
    ("model importance", r"importance|\bgain\b|\bsplit|\bl1\b|random forest"),
    ("correlation or statistical filter", r"correlat|spearman|kolmogorov|f statistic|\bks\b"),
    ("manual choice", r"manual|hard-coded|\bdrop|remov|deleted|not used|listed"),
)  # fmt: skip
NOT_STATED = "not stated"

# Words that name each input category in a step, besides the competition's own evidence.
CATEGORY_WORDS = {
    "Customer or account identity": r"customer|client|\buser|account|\bcard|\buid\b|member",
    "Application or demographic": r"application|applicant|\bage\b|income|gender|employ"
                                  r"|famil|education|demograph|occupation",
    "Payment or transaction": r"transaction|amount|\bamt\b|payment|purchase|price|annuity"
                              r"|instal|pos cash|credit card balance",
    "Credit history": r"bureau|credit history|previous (?:loan|application)|past due|debt"
                      r"|delinquen|days credit",
    "Behaviour or event log": r"click|event|session|\bbid|activity|visit|\bapp\b",
    "Device": r"device|\bos\b|browser|screen|census",
    "Network or contact": r"\bip\b|email|domain|phone|channel",
    "Location or address": r"\baddr|address|location|region|country|\bdist\d|\bgeo",
    "Time": r"time|date|hour|\bday|week|month|\bdt\b|recent|latest|period|history",
    "Text": r"text|word|token|gram|description|title",
    "Images": r"image|pixel|tile|patch|colou?r|stain|crop",
    "Video": r"video|frame",
    "Binary content": r"byte|opcode|\basm\b|section|header|binary|dll|import",
    "Anonymized features": r"\bv\d|\bm\d|\bid \d|anonymi|\bd\d+\b|\bc\d+\b",
    "Weather or external context": r"weather|external|holiday",
}  # fmt: skip


def _words(text: str) -> str:
    return text.lower().replace("_", " ")


def _evidence_pattern(evidence: str) -> str:
    """The column and file names in a category's evidence, as a pattern. Only words that look
    like names count (an underscore, a digit or inner capitals: card1, P_emaildomain,
    TransactionDT); plain words such as "base" are left to ``CATEGORY_WORDS``. A numbered
    range keeps its stem: "card1-card6" → card, "id_12-id_38" → nothing (too short)."""
    names = set()
    for token in re.split(r"[\s,;()]+", evidence):
        if not re.search(r"_|\d|[a-z][A-Z]|[A-Z]{2}", token):
            continue
        stem = re.sub(r"[\s\d]+$", "", _words(token.split("-")[0]))
        if len(stem) >= 3:
            names.add(re.escape(stem))
    return "|".join(sorted(names))


def selection_method(text: str) -> tuple[str, str]:
    """(method, the words it rests on) for a selection step's text."""
    words = _words(text)
    for method, pattern in SELECTION_METHODS:
        if found := re.search(pattern, words):
            return method, found.group(0)
    return NOT_STATED, "no method named in the step"


def tag_feature_steps(con: sqlite3.Connection) -> dict[str, int]:
    """Tag every gold feature step with the input categories its words name (only its
    competition's own categories) and every selection step with one selection method."""
    inputs: dict[str, list[tuple[str, re.Pattern[str]]]] = {}
    for slug, category, evidence in con.execute(
        "SELECT competition_slug, category, evidence FROM competition_input"
    ):
        words = "|".join(p for p in (CATEGORY_WORDS.get(category, ""),
                                     _evidence_pattern(evidence)) if p)  # fmt: skip
        inputs.setdefault(slug, []).append((category, re.compile(words)))
    rows = []
    for step, slug, technique, text in con.execute(
        "SELECT p.id, s.competition_slug, t.name, coalesce(p.name, '') || ' ' || "
        "coalesce(p.how, '') || ' ' || coalesce(p.quote, '') FROM pipeline_step p "
        "JOIN solution s ON s.id = p.solution_id JOIN technique t ON t.id = p.technique_id "
        "WHERE p.stage = ? ORDER BY p.id", (FEATURE_STAGE,)
    ):  # fmt: skip
        words = _words(text)
        for category, pattern in inputs.get(slug, []):
            if found := pattern.search(words):
                rows.append((step, "input", category, found.group(0)))
        if technique == "feature selection":
            rows.append((step, "selection", *selection_method(text)))
    con.executemany(
        "INSERT INTO feature_step_tag (step_id, kind, value, evidence, source_id, confidence, "
        "extracted_by) VALUES (?, ?, ?, ?, ?, 'inferred', ?)",
        [(*r, SOURCE, EXTRACTED_BY) for r in rows],
    )  # fmt: skip
    return {"feature_step_tag": len(rows)}


# Ticket 32: input category × family, and how features are selected.

METHODS = (*(m for m, _ in SELECTION_METHODS), NOT_STATED)
TAG_NOTE = (
    'Tags are inferred from the step\'s own words (the column "Tag rests on"); '
    '"Rankable" is about the step itself.'
)
_STEP_HEADERS = ("Solution", "Competition", "Step", "Technique", "How", "Quote", "Tag rests on")


def _tagged_steps(con: sqlite3.Connection, kind: str, value: str,
                  family: str | None = None) -> list[Row]:  # fmt: skip
    """The gold steps tagged ``kind`` = ``value`` (and, if given, of that feature family)."""
    family_filter = (
        (
            "AND p.technique_id IN (SELECT t2.id FROM technique t2 JOIN technique_family "
            "tf ON tf.technique_name = t2.name WHERE tf.family = ?) "
        )
        if family
        else ""
    )
    rows = []
    for sid, rank, team, slug, step, technique, how, quote_, evidence, origin, reviewed in (
        con.execute(
            "SELECT s.id, s.rank, s.team, s.competition_slug, p.name, t.name, p.how, p.quote, "
            "g.evidence, coalesce(p.origin, ''), s.reviewed_entry FROM feature_step_tag g "
            "JOIN pipeline_step p ON p.id = g.step_id JOIN solution s ON s.id = p.solution_id "
            "JOIN technique t ON t.id = p.technique_id WHERE g.kind = ? AND g.value = ? "
            + family_filter + "ORDER BY s.competition_slug, CAST(s.rank AS INTEGER), p.id",
            (kind, value, *([family] if family else [])),
        )
    ):  # fmt: skip
        not_rankable_why = gold_step_why(origin, reviewed is not None)
        cells = (f"{rank} {team}", slug, step or "", technique, how or "", quote_ or "", evidence)
        rows.append(Row(f"/browse/solution/{sid}", cells, not not_rankable_why, not_rankable_why,
                        ("", "", "", technique_url(technique))))  # fmt: skip
    return rows


def input_family_grid(con: sqlite3.Connection) -> Table:
    """Input categories (rows) × feature families (columns): how many gold feature steps
    make that family of feature from that category of data; each non-empty cell links to its
    steps. Every category is a row, empty or not."""
    families = [f for (f,) in con.execute("SELECT name FROM feature_family ORDER BY position")]
    counts = {(c, f): n for c, f, n in con.execute(
        "SELECT g.value, tf.family, count(DISTINCT g.step_id) FROM feature_step_tag g "
        "JOIN pipeline_step p ON p.id = g.step_id JOIN technique t ON t.id = p.technique_id "
        "JOIN technique_family tf ON tf.technique_name = t.name WHERE g.kind = 'input' "
        "GROUP BY 1, 2")}  # fmt: skip
    rows = []
    for category in INPUT_CATEGORIES:
        cells = [counts.get((category, f), 0) for f in families]
        links = [""] + [f"/features/cell/{quote(category)}/{quote(f)}" if n else ""
                        for f, n in zip(families, cells, strict=True)]  # fmt: skip
        rows.append(Row("", (category, *cells, sum(cells)), False, STUDY_ONLY, (*links, "")))
    totals = [sum(counts.get((c, f), 0) for c in INPUT_CATEGORIES) for f in families]
    rows.append(Row("", ("All categories", *totals, sum(totals)), False, STUDY_ONLY))
    return Table(
        "By input category", "Gold feature steps per family of feature and category of data "
        "they use. The input tags are inferred from each step's own words. A step that uses "
        "several categories counts in each row, so the totals count it more than once.",
        ("Input category", *families, "Total"), rows)  # fmt: skip


def cell_table(con: sqlite3.Connection, category: str, family: str) -> Table | None:
    """The gold steps of one grid cell; None for a cell that does not exist."""
    if category not in INPUT_CATEGORIES or con.execute(
        "SELECT 1 FROM feature_family WHERE name = ?", (family,)).fetchone() is None:  # fmt: skip
        return None
    rows = _tagged_steps(con, "input", category, family)
    return Table(f"{len(rows)} steps", TAG_NOTE, _STEP_HEADERS, rows, True)


def selection_table(con: sqlite3.Connection) -> Table:
    """How features are selected: each method with its steps and solutions, the most used
    first and "not stated" last."""
    used = {m: (n, s) for m, n, s in con.execute(
        "SELECT g.value, count(*), count(DISTINCT p.solution_id) FROM feature_step_tag g "
        "JOIN pipeline_step p ON p.id = g.step_id "
        "WHERE g.kind = 'selection' GROUP BY 1")}  # fmt: skip
    order = sorted((m for m in METHODS if m in used),
                   key=lambda m: (m == NOT_STATED, -used[m][0], METHODS.index(m)))  # fmt: skip
    rows = [Row(f"/features/selection/{quote(m)}", (m, *used[m]), False, STUDY_ONLY)
            for m in order]  # fmt: skip
    return Table("How features are selected", "The method of each gold feature-selection "
                 "step, inferred from its own words; open a method for the steps and the "
                 "authors' quotes.", ("Method", "Steps", "Solutions"), rows)  # fmt: skip


def selection_steps(con: sqlite3.Connection, method: str) -> Table | None:
    """The gold selection steps read as ``method``; None for an unknown method."""
    if method not in METHODS:
        return None
    rows = _tagged_steps(con, "selection", method)
    return Table(f"{len(rows)} steps", TAG_NOTE, _STEP_HEADERS, rows, True)

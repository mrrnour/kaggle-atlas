"""Tag gaps and fills (ticket 12).

Deterministic fills come first: competition texts tied to a tag by a taxonomy rule (gold
competitions' gaps), step text (validation scheme of gold solutions) and measurement of
the data files in ``data/`` (rows, columns, minority share, time order, tables). Write-up
fills come last, marked ``inferred`` with the quoted span: they are shown, never ranked.
Then every entity's remaining gaps are listed with what was searched and a proposed
source, and tag coverage is counted per group before and after the fills.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from kaggle_atlas.meta_kaggle import LICENCE, URL
from kaggle_atlas.runtime import TIERS
from kaggle_atlas.shape import Group
from kaggle_atlas.texts import read_manifest, read_saved, saved_texts
from kaggle_atlas.verify import TEXT_KINDS, chosen, evidence, rule_matches, tier_for

EXTRACTED_BY = "kaggle_atlas.fill"
MEASURE = "kaggle_atlas.measure"
FILLERS = (EXTRACTED_BY, MEASURE)
MEASURE_SOURCE = "data-files"
GOLD_SOURCE = "gold-study"
WRITEUPS = "meta-kaggle:ForumMessages"
SOURCES = (
    "profiles",
    "competition texts",
    "step text",
    "data files",
    "runtime estimate",
    "write-ups",
    "Hugging Face datasets",
)
PROFILE_TEXT = ("rows", "features", "imbalance", "time")  # free-text gold profile fields
MAX_CLASSES = 20  # a target with at most this many values is a class label
TIER_TAGS = dict(zip([name for name, _ in TIERS],
                     ["tier-under-10-min", "tier-10-min-to-1-h", "tier-1-to-10-h",
                      "tier-over-10-h"], strict=True))  # fmt: skip


@dataclass
class Measurement:
    """What the data files of one competition say about its shape."""

    rows: int
    columns: int
    minority_share: float | None  # None: the target is not a class label
    time_split: str | None  # "test after train", "overlapping", or None (no time column)
    tables: int
    files: str  # the files read, for the evidence
    cached: bool = False


@dataclass
class FillReport:
    """Fills per source, what did not help and why."""

    fills: dict[str, int] = field(default_factory=dict)  # source -> rows written
    notes: dict[str, str] = field(default_factory=dict)  # source -> why it did (not) help
    gaps: int = 0

    def markdown(self) -> str:
        """The report for build/reports/tag_fills.md."""
        lines = ["# Tag fills", "", "| Source | Fills | Verdict | Why |", "|---|---|---|---|"]
        for source in SOURCES:
            count = self.fills.get(source, 0)
            verdict = "helped" if count else "did not help"
            lines.append(f"| {source} | {count:,} | {verdict} | {self.notes.get(source, '')} |")
        return "\n".join(lines + ["", f"Gaps left: {self.gaps:,} (table tag_gap)", ""])


# --- measurement -------------------------------------------------------------------------


def _key(paths: list[Path]) -> list[list[object]]:
    return [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.exists()]


def measure(spec: dict[str, Any], data_root: Path) -> Measurement:
    """Measure one competition's training (and test) file as ``catalog/data_files.yml`` says."""
    train, target = data_root / str(spec["train"]), str(spec["target"])
    time = str(spec.get("time") or "")
    with train.open(newline="") as handle:
        columns = len(next(csv.reader(handle)))
    frame = pd.read_csv(train, usecols=[target] + ([time] if time else []))
    labels = frame[target].dropna()
    share = None
    if labels.nunique() <= MAX_CLASSES:
        share = round(float(labels.value_counts(normalize=True).min()), 6)
    split = None
    test = data_root / str(spec.get("test") or "")
    if time and spec.get("test") and test.exists():
        later = pd.read_csv(test, usecols=[time])[time]
        split = "test after train" if later.min() >= frame[time].max() else "overlapping"
    tables = [data_root / str(t) for t in spec.get("tables") or [spec["train"]]]
    rows = len(frame)
    if spec.get("rows_table"):  # the rows live in another table (e.g. bids, not bidders)
        with (data_root / str(spec["rows_table"])).open("rb") as handle:
            rows = sum(1 for _ in handle) - 1
    return Measurement(rows, columns, share, split, sum(t.exists() for t in tables),
                       str(spec["train"]))  # fmt: skip


def measure_all(config: Path | None, data_root: Path, cache: Path | None = None
                ) -> dict[str, Measurement]:  # fmt: skip
    """Every competition of ``config`` whose training file is in ``data_root``; cached by
    file size and modification time. A competition whose files were deleted keeps its last
    measurement from the cache."""
    if config is None or not config.exists():
        return {}
    specs = (yaml.safe_load(config.read_text()) or {}).get("competitions") or {}
    stored = json.loads(cache.read_text()) if cache and cache.exists() else {}
    found, fresh = {}, {}
    for slug, spec in sorted(specs.items()):
        paths = [data_root / str(spec[k]) for k in ("train", "test", "rows_table") if spec.get(k)]
        if not paths[0].exists():
            # the files were deleted: the shape is still Kaggle's, so the last measurement stays
            if slug in stored:
                found[slug] = Measurement(**stored[slug]["measurement"], cached=True)
                fresh[slug] = stored[slug]
            continue
        key = [*_key(paths), [json.dumps(spec, sort_keys=True)]]  # files and what to measure
        old = stored.get(slug)
        if old and old["key"] == key:
            found[slug] = Measurement(**old["measurement"], cached=True)
        else:
            found[slug] = measure(spec, data_root)
        fresh[slug] = {"key": key, "measurement": {k: v for k, v in asdict(found[slug]).items()
                                                   if k != "cached"}}  # fmt: skip
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(fresh, indent=1, sort_keys=True) + "\n")
    return found


# --- writing -----------------------------------------------------------------------------


def _tag_competition(con: sqlite3.Connection, slug: str, group: str, tag: str, evidence: str,
                     source: str, confidence: str, extracted_by: str,
                     matched: tuple[str | None, str | None] = (None, None)) -> None:  # fmt: skip
    con.execute(
        "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, source_id, "
        "confidence, extracted_by, matched_source, matched_sha256) "
        "SELECT ?, id, ?, 1, ?, ?, ?, ?, ? FROM tag WHERE name = ? AND tag_group = ?",
        (slug, evidence, source, confidence, extracted_by, *matched, tag, group),
    )


def _groups_of(con: sqlite3.Connection, slug: str) -> set[str]:
    return {g for (g,) in con.execute(
        "SELECT DISTINCT t.tag_group FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
        "WHERE c.competition_slug = ? AND c.rankable = 1", (slug,))}  # fmt: skip


def _add_sources(con: sqlite3.Connection) -> None:
    con.execute(
        "INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, official) "
        "VALUES (?, 'Data files in data/', 'measurement', 'measured at build', NULL, "
        "'own-work', 0)", (MEASURE_SOURCE,))  # fmt: skip
    if con.execute("SELECT 1 FROM licence WHERE id = ?", (LICENCE[0],)).fetchone():
        con.execute(
            "INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, official) "
            "VALUES (?, 'Meta Kaggle ForumMessages.csv', 'meta-kaggle', 'via the saved texts', "
            "?, ?, 1)", (WRITEUPS, URL, LICENCE[0]))  # fmt: skip


def _fill_from_measurement(con: sqlite3.Connection, taxonomy: dict[str, Group],
                           measured: dict[str, Measurement],
                           report: FillReport) -> None:  # fmt: skip
    known = {s for (s,) in con.execute("SELECT slug FROM competition")}
    count = 0
    for slug, m in measured.items():
        if slug not in known:
            continue
        values = {"rows_count": str(m.rows), "columns_count": str(m.columns)}
        if m.minority_share is not None:
            values["minority_share"] = f"{m.minority_share:g}"
        if m.time_split:
            values["time_split"] = m.time_split
        for name, value in values.items():
            con.execute(
                "INSERT INTO dataset_profile (competition_slug, field, value, evidence, source_id, "
                "confidence, extracted_by) VALUES (?, ?, ?, ?, ?, 'inferred', ?)",
                (slug, name, value, f"measured: {m.files}", MEASURE_SOURCE, MEASURE),
            )  # fmt: skip
        tags = {"data_structure": "multiple-tables" if m.tables > 1 else "single-table"}
        rows_tier = tier_for(taxonomy["rows"], m.rows)
        if rows_tier:
            tags["rows"] = rows_tier
        below = taxonomy["imbalance"].imbalanced_below or 0.1
        if m.minority_share is not None:
            tags["imbalance"] = "imbalanced" if m.minority_share < below else "balanced"
        if m.time_split:
            tags["time"] = "time-ordered" if m.time_split == "test after train" else \
                "not-time-ordered"  # fmt: skip
        present = _groups_of(con, slug)
        for group, tag in sorted(tags.items()):
            if group not in present:
                _tag_competition(con, slug, group, tag, f"measured: {m.files}: {values}",
                                 MEASURE_SOURCE, "inferred", MEASURE)  # fmt: skip
                count += 1
    report.fills["data files"] = count
    report.notes["data files"] = (
        f"{len(measured)} competitions have their files in data/; the rest of Kaggle would "
        "need a download each"
        if measured
        else "no competition's files are in data/"
    )


def _saved(manifest: Path | None, texts: Path | None, kinds: tuple[str, ...]
           ) -> dict[str, list[dict[str, str]]]:  # fmt: skip
    found: dict[str, list[dict[str, str]]] = {}
    if manifest is None or texts is None or not manifest.exists():
        return found
    for row in read_manifest(manifest):
        if row["kind"] in kinds:
            found.setdefault(row["competition"] if row["kind"] != "writeup" else row["team_id"],
                             []).append(row)  # fmt: skip
    return found


def _fill_from_writeups(con: sqlite3.Connection, taxonomy: dict[str, Group],
                        texts: Path | None, saved: dict[str, list[dict[str, str]]],
                        report: FillReport) -> None:  # fmt: skip
    count = 0
    teams = {t for (t,) in con.execute("SELECT id FROM kaggle_team")}
    with saved_texts(texts) as read:
        found = {row["path"]: read_saved(row, read=read) for team_id, rows in saved.items()
                 if int(team_id) in teams for row in rows}  # fmt: skip
    for team_id, rows in sorted(saved.items(), key=lambda item: int(item[0])):
        if int(team_id) not in teams:
            continue
        for row in rows:
            matches = rule_matches(found[row["path"]], taxonomy, level="solution")
            for (_, tag), m in sorted(chosen(matches, taxonomy).items()):
                con.execute(
                    "INSERT INTO writeup_tag (kaggle_team_id, tag_id, evidence, rankable, "
                    "source_id, confidence, extracted_by, matched_source, matched_sha256) "
                    "SELECT ?, id, ?, 0, ?, 'inferred', ?, ?, ? FROM tag "
                    "WHERE name = ? AND tag_group = ?",
                    (int(team_id), evidence(m), WRITEUPS,
                     EXTRACTED_BY, row["source"], row["sha256"], tag, m.group),
                )  # fmt: skip
                count += 1
    report.fills["write-ups"] = count
    report.notes["write-ups"] = ("validation scheme of Meta Kaggle teams from their saved "
                                 "write-ups; inferred, shown but not ranked")  # fmt: skip


# --- gaps and coverage -------------------------------------------------------------------


def _population(con: sqlite3.Connection, saved: dict[str, list[dict[str, str]]]) -> list[str]:
    gold = {s for (s,) in con.execute("SELECT slug FROM competition WHERE confidence = 'gold'")}
    known = {s for (s,) in con.execute("SELECT slug FROM competition")}
    return sorted(gold | (set(saved) & known))


def _gaps(con: sqlite3.Connection, taxonomy: dict[str, Group], population: list[str],
          saved: dict[str, list[dict[str, str]]], measured: set[str]) -> int:  # fmt: skip
    rows = []
    for slug in population:
        present = _groups_of(con, slug)
        (metric,) = con.execute("SELECT coalesce(metric, '') FROM competition WHERE slug = ?",
                                (slug,)).fetchone()  # fmt: skip
        texts = "the saved overview and data texts" if saved.get(slug) else "no saved text"
        for group in (g for g in taxonomy.values() if g.level == "competition"):
            if group.name in present:
                continue
            if group.name == "metric":
                evidence = f"official metric name {metric!r} matches no metric_name rule"
                source = "a metric_name rule in the taxonomy, or a reviewer tie"
            elif group.name in ("rows", "imbalance", "time", "data_structure"):
                where = "data files measured, no tag" if slug in measured else "no data files"
                evidence = f"no rule matched {texts}; {where}"
                source = "measure the data files (download into data/ and list them in " \
                    "catalog/data_files.yml)"  # fmt: skip
            else:
                evidence = f"no rule matched {texts}"
                source = "a reviewer tie in catalog/tags.yml, or a new text rule"
            rows.append(("competition", slug, group.name, evidence, source))
    for (sid,) in con.execute(
        "SELECT id FROM solution WHERE id NOT IN (SELECT s.solution_id FROM solution_tag s "
        "JOIN tag t ON t.id = s.tag_id WHERE t.tag_group = 'validation') ORDER BY id"
    ).fetchall():
        rows.append(("solution", sid, "validation", "no validation step in the solution's steps",
                     "the solution's write-up (inferred) or a reviewed step"))  # fmt: skip
    con.executemany(
        "INSERT INTO tag_gap (entity_kind, entity_id, tag_group, evidence, proposed_source) "
        "VALUES (?, ?, ?, ?, ?)", rows)  # fmt: skip
    return len(rows)


def _coverage(con: sqlite3.Connection, taxonomy: dict[str, Group], population: list[str],
              saved: dict[str, list[dict[str, str]]]) -> None:  # fmt: skip
    marks = ", ".join("?" * len(population))
    fillers = ", ".join("?" * len(FILLERS))
    for group in taxonomy.values():
        if group.level == "competition":
            query = ("SELECT count(DISTINCT c.competition_slug) FROM competition_tag c "
                     "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group = ? AND c.rankable = 1 "
                     f"AND c.competition_slug IN ({marks})")  # fmt: skip
            before = con.execute(f"{query} AND c.extracted_by NOT IN ({fillers})",
                                 (group.name, *population, *FILLERS)).fetchone()[0]  # fmt: skip
            after = con.execute(query, (group.name, *population)).fetchone()[0]
            row = (len(population), before, after)
        else:
            solutions = con.execute("SELECT count(*) FROM solution").fetchone()[0]
            teams = len([t for t in saved if t.isdigit()])
            tagged = con.execute(
                "SELECT count(DISTINCT s.solution_id) FROM solution_tag s JOIN tag t "
                "ON t.id = s.tag_id WHERE t.tag_group = ?",
                (group.name,),
            ).fetchone()[0]
            earlier = con.execute(
                "SELECT count(DISTINCT s.solution_id) FROM solution_tag s JOIN tag t "
                f"ON t.id = s.tag_id WHERE t.tag_group = ? AND s.extracted_by NOT IN ({fillers})",
                (group.name, *FILLERS),
            ).fetchone()[0]
            inferred = con.execute(
                "SELECT count(DISTINCT w.kaggle_team_id) FROM writeup_tag w JOIN tag t "
                "ON t.id = w.tag_id WHERE t.tag_group = ?",
                (group.name,),
            ).fetchone()[0]
            row = (solutions + teams, earlier, tagged + inferred)
        con.execute("INSERT INTO tag_coverage VALUES (?, ?, ?, ?, ?)", (group.name, group.level,
                                                                     *row))  # fmt: skip


def fill_tags(con: sqlite3.Connection, taxonomy: dict[str, Group], texts: Path | None,
              manifest: Path | None, data_files: Path | None, data_root: Path,
              cache: Path | None = None) -> FillReport:  # fmt: skip
    """Run every fill, then list the gaps and count coverage; return the report."""
    report = FillReport()
    _add_sources(con)
    competition_texts = _saved(manifest, texts, TEXT_KINDS)
    writeups = _saved(manifest, texts, ("writeup",))
    # ADR-0014: no fill reads the gold study (its profiles, its steps, its run-time estimates);
    # what is left reads the original data: the measured data files and the saved write-ups.
    report.notes["Hugging Face datasets"] = (
        "not fetched: the Meta Kaggle join covers 6,301 of 6,304 write-ups, and habedi is "
        "built from the same messages"
    )
    measured = measure_all(data_files, data_root, cache)
    _fill_from_measurement(con, taxonomy, measured, report)
    _fill_from_writeups(con, taxonomy, texts, writeups, report)
    population = _population(con, competition_texts)
    report.gaps = _gaps(con, taxonomy, population, competition_texts, set(measured))
    _coverage(con, taxonomy, population, writeups)
    return report

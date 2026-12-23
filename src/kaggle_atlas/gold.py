"""Migrate the old study's gold layer into the unified schema without loss.

``study.db`` gives the tables; the files it was built from give what its builder left out
(step quotes and reasons, the rest of each solution card, lessons) and the crosschecks.
The gold files are read from an export of the tag ``gold-study-v1`` (``docs/study`` and
``notebooks/study``; master's last commit before the recommender, frozen so master can move on),
never edited. Every migrated row is ``confidence = gold`` with ``source_id = gold-study``.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import tarfile
import unicodedata
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import yaml

from kaggle_atlas import normalize

SOURCE_ID = "gold-study"
EXTRACTED_BY = "kaggle_atlas.gold"
PROVENANCE = (SOURCE_ID, "gold", EXTRACTED_BY)
PROV = "?, ?, ?"  # source_id, confidence, extracted_by

# Old tables copied row for row, in their stored order. Solutions come before the
# tables that refer to them.
COPIES = (
    f"INSERT INTO competition SELECT *, {PROV} FROM old.competitions ORDER BY rowid",
    f"""INSERT INTO dataset_profile (competition_slug, field, value, evidence,
          source_id, confidence, extracted_by)
        SELECT slug, field, value, source, {PROV} FROM old.data_profile ORDER BY rowid""",
    f"""INSERT INTO solution (id, competition_slug, rank, team, fidelity, modality, metric,
          validation, imbalance, ensemble, reported_score, sources, assumptions,
          source_id, confidence, extracted_by)
        SELECT *, {PROV} FROM old.solutions ORDER BY rowid""",
    f"""INSERT INTO reference (url, competition_slug, rank, kind, solution_id,
          source_id, confidence, extracted_by)
        SELECT *, {PROV} FROM old.references_ ORDER BY rowid""",
    f"""INSERT INTO leaderboard_entry (competition_slug, private_rank, team, private_score,
          public_score, public_rank, benchmark, source_id, confidence, extracted_by)
        SELECT *, {PROV} FROM old.leaderboard ORDER BY rowid""",
    f"""INSERT INTO model_setting (notebook, model, library, parameter, value, evidence,
          source_id, confidence, extracted_by)
        SELECT *, {PROV} FROM old.settings ORDER BY rowid""",
    # A step's strategy becomes its technique; steps keep their order per solution.
    f"""INSERT INTO technique (name, source_id, confidence, extracted_by)
        SELECT DISTINCT strategy, {PROV} FROM old.steps ORDER BY strategy""",
    f"""INSERT INTO pipeline_step (solution_id, position, stage, name, how, technique_id,
          learning, origin, keywords, certain, source_id, confidence, extracted_by)
        SELECT s.solution_id, row_number() OVER (PARTITION BY s.solution_id ORDER BY s.rowid),
               s.stage, s.name, s.how, t.id, s.learning, s.origin, s.keywords, s.certain,
               {PROV}
        FROM old.steps s JOIN technique t ON t.name = s.strategy
        ORDER BY s.rowid""",
    # The study's tags are put aside (ADR-0014): they never enter tag, competition_tag or
    # solution_tag, which hold only what rules extract from the original data. gold_tag keeps them
    # to check the extraction against. A solution's method tags have the group 'method'; its data
    # tags take the group of the same tag on its competition.
    """INSERT INTO gold_tag (subject, subject_kind, tag_group, name, evidence)
        SELECT slug, 'competition', tag_group, tag, source FROM old.study_tags
        ORDER BY rowid""",
    """INSERT INTO gold_tag (subject, subject_kind, tag_group, name, evidence)
        SELECT st.solution_id, 'solution',
               CASE st.kind WHEN 'method' THEN 'method' ELSE coalesce(ct.tag_group, 'data') END,
               st.tag, NULL
        FROM old.solution_tags st
        JOIN old.solutions so ON so.solution_id = st.solution_id
        LEFT JOIN old.study_tags ct ON st.kind = 'data' AND ct.slug = so.slug AND ct.tag = st.tag
        ORDER BY st.rowid""",
)


# Method tags of the study renamed on import (catalog/normalize.yml, method_tag): a tag names
# what was run, not the library.
# scikit-learn's GradientBoostingClassifier/Regressor runs Friedman's gradient boosting machine.
TAG_RENAMES: dict[str, str] = dict(normalize.dictionary()["method_tag"]["aliases"])


# user 2026-12-13: "Fraud and abuse" became Fraud (catalog/tags.yml); the frozen study keeps the
# old name, renamed here so the study and the rules agree
DOMAIN_RENAMES = {"Fraud and abuse": "Fraud"}


def _rename_domains(con: sqlite3.Connection) -> None:
    for old, new in DOMAIN_RENAMES.items():
        con.execute("UPDATE competition SET domain = ? WHERE domain = ?", (new, old))
        con.execute("UPDATE principle SET domains = replace(domains, ?, ?) WHERE domains LIKE ?",
                    (f'"{old}"', f'"{new}"', f'%"{old}"%'))  # fmt: skip


def _rename_tags(con: sqlite3.Connection) -> None:
    """Apply TAG_RENAMES to the method tags and to the steps' keyword lists."""
    for old, new in TAG_RENAMES.items():
        con.execute("UPDATE gold_tag SET name = ? WHERE name = ? AND tag_group = 'method'",
                    (new, old))  # fmt: skip
        con.execute(
            "UPDATE pipeline_step SET keywords = replace(keywords, ?, ?) WHERE keywords LIKE ?",
            (old, new, f"%{old}%"),
        )


GOLD_PATHS = ("docs/study", "notebooks/study")


GOLD_REF = "gold-study-v1"  # the git tag that holds the old study's gold layer


def export_gold(repo: Path, target: Path, ref: str = GOLD_REF) -> str:
    """Extract the gold files of ``ref`` into ``target`` and return its commit id."""
    commit = subprocess.run(
        ["git", "rev-parse", f"{ref}^{{commit}}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "archive", commit, *GOLD_PATHS], cwd=repo, capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    return commit


def schema() -> str:
    """The unified schema as SQL DDL."""
    return files("kaggle_atlas").joinpath("schema.sql").read_text()


def _slug(value: str) -> str:
    """Lower-case ASCII words joined by hyphens, as the old report wrote them."""
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


def solution_id(competition: str, rank: str, team: str) -> str:
    """The old report's solution id: slugs of the three fields plus a short hash."""
    key = f"{competition}/{rank}/{team}"
    digest = hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:6]
    parts = (_slug(competition), _slug(rank), _slug(team)[:40].strip("-"), digest)
    return "-".join(part for part in parts if part)


def _notebook_card(path: Path) -> dict[str, str]:
    """Competition, rank and team from a notebook's ``CARD = SolutionCard(...)`` cell."""
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "CARD"
                and isinstance(node.value, ast.Call)
            ):
                return {
                    str(k.arg): ast.literal_eval(k.value)
                    for k in node.value.keywords
                    if k.arg in {"competition", "rank", "team"}
                }
    raise ValueError(f"{path}: no CARD = SolutionCard(...) cell")


def reviewed_entries(export: Path) -> dict[str, str]:
    """Map each ``reviewed.txt`` entry to the solution id it describes."""
    found = {}
    for line in (export / STUDY / "reviewed.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if line.endswith(".json"):
            card = json.loads((export / "docs/study/pipelines" / line).read_text())
        else:
            card = _notebook_card(export / "notebooks/study" / line)
        found[line] = solution_id(card["competition"], card["rank"], card["team"])
    return found


STUDY = Path("docs/study")
SOLUTION_FILE_COLUMNS = (
    "licence", "problem", "inputs", "outputs", "loss", "post_processing",
    "transductive_or_leak", "production_notes", "keywords",
)  # fmt: skip


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _update_one(con: sqlite3.Connection, sql: str, values: tuple[object, ...], what: str) -> None:
    """Run an UPDATE that must hit exactly one row."""
    if con.execute(sql, values).rowcount != 1:
        raise ValueError(f"gold migration: no single row for {what}")


def _add_reviewed_entries(con: sqlite3.Connection, export: Path) -> dict[str, str]:
    entries = reviewed_entries(export)
    for entry, solution in entries.items():
        _update_one(
            con, "UPDATE solution SET reviewed_entry = ? WHERE id = ?", (entry, solution),
            f"reviewed.txt entry {entry}",
        )  # fmt: skip
    return entries


def _add_solution_file_columns(con: sqlite3.Connection, export: Path) -> None:
    """The solution-card columns that study.db left out."""
    sets = ", ".join(f"{c} = ?" for c in SOLUTION_FILE_COLUMNS)
    for r in _csv(export / STUDY / "solutions.csv"):
        solution = solution_id(r["competition"], r["rank"], r["team"])
        _update_one(
            con, f"UPDATE solution SET {sets} WHERE id = ?",
            (*(r[c] for c in SOLUTION_FILE_COLUMNS), solution), f"solution {solution}",
        )  # fmt: skip


def _add_step_reasons_and_quotes(con: sqlite3.Connection, export: Path) -> None:
    """``why`` and ``quote`` of every step; steps are stored in the file's order."""
    for step_id, r in enumerate(_csv(export / STUDY / "pipeline_steps.csv"), start=1):
        _update_one(
            con, "UPDATE pipeline_step SET why = ?, quote = ? WHERE id = ? AND name = ?",
            (r["why"], r["quote"], step_id, r["name"]), f"step {step_id} ({r['name']})",
        )  # fmt: skip


def _add_lessons(con: sqlite3.Connection, export: Path) -> None:
    lessons = json.loads((export / STUDY / "parameters/lessons.json").read_text())["lessons"]
    con.executemany(
        f"""INSERT INTO lesson (section, competition_slug, topic, rank, author, lesson, quotes,
              source_id, confidence, extracted_by) VALUES (?, ?, ?, ?, ?, ?, ?, {PROV})""",
        [
            (x["section"], x["competition"], x["topic"], x["rank"], x["author"], x["lesson"],
             json.dumps(x["quotes"]), *PROVENANCE)
            for x in lessons
        ],
    )  # fmt: skip


def _add_crosschecks(con: sqlite3.Connection, export: Path, entries: dict[str, str]) -> None:
    """Crosschecks are keyed by notebook path without suffix, as in ``reviewed.txt``."""
    by_notebook = {entry.rsplit(".", 1)[0]: solution for entry, solution in entries.items()}
    checks = json.loads((export / STUDY / "crosscheck/crosscheck.json").read_text())
    for notebook, check in checks.items():
        if notebook not in by_notebook:
            raise ValueError(f"gold migration: crosscheck {notebook} is not a reviewed solution")
        crosscheck_id = con.execute(
            f"""INSERT INTO crosscheck (notebook, solution_id, submission, end_to_end,
                  in_principle, kaggle_score, source_id, confidence, extracted_by)
                VALUES (?, ?, ?, ?, ?, ?, {PROV})""",
            (notebook, by_notebook[notebook], check["submission"], check["end_to_end"],
             check["in_principle"], check["kaggle_score"], *PROVENANCE),
        ).lastrowid  # fmt: skip
        con.executemany(
            f"""INSERT INTO crosscheck_component (crosscheck_id, position, component, grade,
                  note, source_id, confidence, extracted_by) VALUES (?, ?, ?, ?, ?, {PROV})""",
            [
                (crosscheck_id, position, *part, *PROVENANCE)
                for position, part in enumerate(check["components"], start=1)
            ],
        )


def _add_notebook_runtimes(con: sqlite3.Connection, export: Path) -> None:
    """Training time per notebook; ``key`` is competition/rank/team, as in solution ids."""
    known = {sid for (sid,) in con.execute("SELECT id FROM solution")}
    rows = []
    for r in _csv(export / STUDY / "runtime.csv"):
        competition, rank, team = r["key"].split("/", 2)
        solution = solution_id(competition, rank, team)
        rows.append((r["notebook"], competition, rank, team,
                     solution if solution in known else None, r["libraries"] or None,
                     int(r["train_rows"]) if r["train_rows"] else None,
                     int(r["columns"]) if r["columns"] else None,
                     float(r["hours"]) if r["hours"] else None, r["basis"], r["label"],
                     r["outcome"], *PROVENANCE))  # fmt: skip
    con.executemany(
        f"""INSERT INTO notebook_runtime (notebook, competition_slug, rank, team, solution_id,
              libraries, train_rows, columns, hours, basis, band, outcome, source_id,
              confidence, extracted_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, {PROV})""", rows)  # fmt: skip


def _add_principles(con: sqlite3.Connection, export: Path) -> None:
    book = yaml.safe_load((export / STUDY / "playbook.yml").read_text())
    scope = book["scope"]
    con.executemany(
        f"""INSERT INTO principle (position, title, advice, strategies, contrast, domains,
              data_type, source_id, confidence, extracted_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, {PROV})""",
        [(n, p["title"], p["advice"].strip(), json.dumps(p.get("strategies") or {}),
          json.dumps(p.get("contrast") or {}), json.dumps(scope["domains"]), scope["data_type"],
          *PROVENANCE) for n, p in enumerate(book["principles"], start=1)])  # fmt: skip


def _check_nothing_dropped(con: sqlite3.Connection) -> None:
    """Joins in the copies must not lose rows silently."""
    for old, new, where in (("steps", "pipeline_step", ""),
                            ("solution_tags", "gold_tag", " WHERE subject_kind = 'solution'")):
        before = con.execute(f"SELECT count(*) FROM old.{old}").fetchone()[0]
        after = con.execute(f"SELECT count(*) FROM {new}{where}").fetchone()[0]
        if before != after:
            raise ValueError(f"gold migration: {old} had {before} rows, {new} has {after}")


def table_counts(con: sqlite3.Connection) -> dict[str, int]:
    """The row count of every table, by name."""
    names = [n for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {n: con.execute(f"SELECT count(*) FROM {n}").fetchone()[0] for n in sorted(names)}


TAXONOMY_SOURCE = "shape-taxonomy"  # the shape tags' source when the gold layer is off


def make_layer(export: Path, target: Path, version: str) -> dict[str, int]:
    """ADR 0023: the gold layer's own file (build/layers/gold.db): the migrated study, and its
    input categories (``docs/study/input_categories.csv``) in ``gold_input``, which the build's
    feature study moves into ``competition_input``. Written beside ``target`` and then renamed,
    so a reader never sees half of it. Returns the row count of every table."""
    from kaggle_atlas.feature_study import GOLD_INPUTS, INPUT_FIELDS, INPUTS_CSV

    part = target.with_name(target.name + ".part")
    migrate_gold(export, part, version)
    con = sqlite3.connect(part)
    con.execute(f"CREATE TABLE {GOLD_INPUTS} ({', '.join(f'{f} TEXT' for f in INPUT_FIELDS)})")
    inputs = export / INPUTS_CSV
    rows = _csv(inputs) if inputs.exists() else []
    con.executemany(f"INSERT INTO {GOLD_INPUTS} VALUES ({', '.join('?' * len(INPUT_FIELDS))})",
                    [tuple(r[f] for f in INPUT_FIELDS) for r in rows])  # fmt: skip
    con.commit()
    counts = table_counts(con)
    con.close()
    part.replace(target)
    return counts


def layer_version(path: Path) -> str | None:
    """The commit the gold layer's file was made from (its source row), None when there is none."""
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT version FROM source WHERE id = ?", (SOURCE_ID,)).fetchone()
    except sqlite3.Error:
        row = None
    finally:
        con.close()
    return row[0] if row else None


def start_from(target: Path, layer: Path | None) -> str:
    """ADR 0023: a build's first state: a copy of the gold layer's file, or with the layer off
    the schema alone (its shape tags then come from the taxonomy's own source row). Returns the
    source id the shape tags are written with."""
    target.unlink(missing_ok=True)
    if layer is not None:
        shutil.copyfile(layer, target)
        return SOURCE_ID
    con = sqlite3.connect(target)
    con.executescript(schema())
    con.execute("INSERT INTO licence VALUES ('own-work', 'not declared (own work)', NULL, NULL)")
    con.execute("INSERT INTO source (id, name, kind, version, licence_id) "
                "VALUES (?, 'Shape taxonomy (catalog)', 'catalog', 'catalog', 'own-work')",
                (TAXONOMY_SOURCE,))  # fmt: skip
    con.commit()
    con.close()
    return TAXONOMY_SOURCE


def migrate_gold(export: Path, target: Path, version: str) -> dict[str, int]:
    """Build ``target`` from the gold export and return the row count of every table.

    ``version`` names the commit the export was taken from (that of ``GOLD_REF``).
    """
    target.unlink(missing_ok=True)
    con = sqlite3.connect(target)
    con.executescript(schema())
    con.execute("ATTACH DATABASE ? AS old", (f"file:{export / 'docs/study/study.db'}?mode=ro",))
    con.execute("INSERT INTO licence VALUES ('own-work', 'not declared (own work)', NULL, NULL)")
    con.execute(
        "INSERT INTO source (id, name, kind, version, licence_id) "
        "VALUES (?, 'fraud/outlier study (gold layer)', 'gold', ?, 'own-work')",
        (SOURCE_ID, version),
    )
    for statement in COPIES:
        con.execute(statement, PROVENANCE if "?" in statement else ())
    _check_nothing_dropped(con)
    _rename_tags(con)
    entries = _add_reviewed_entries(con, export)
    _add_solution_file_columns(con, export)
    _add_step_reasons_and_quotes(con, export)
    _add_lessons(con, export)
    _add_crosschecks(con, export, entries)
    _add_notebook_runtimes(con, export)
    _add_principles(con, export)
    _rename_domains(con)
    con.commit()
    con.execute("DETACH DATABASE old")
    counts = table_counts(con)
    con.close()
    return counts

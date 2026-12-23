"""One database per source layer (ADR 0023, user 2026-12-22: "make a database for each of them").

Meta Kaggle and the atlas's own work on it (the rules reading, the code search, the cleaning:
data/public.db) are the base and always on. Each add-on layer has its own file in
``build/layers/``, made from its source alone, and a switch in Settings:

- ``gold.db``: the gold study (the git tag ``gold-study-v1``): the migrated study and its input
  categories (``kaggle_atlas.gold.make_layer``);
- ``taeyang4.db``: TaeyanG4's three tables (``strategies``, ``solutions``, ``competitions``),
  CC BY-NC-SA 4.0, as its CSV files give them;
- ``kaggle_solutions.db``: Farid Rashidi's kaggle-solutions list (``competitions``,
  ``solutions``) and the checks of its code links (``code_check``), MIT. The write-ups it links
  to are not its own and are copyrighted: their saved texts go to data/private.db
  (``saved_text``, under ``kaggle-solutions/``).

A layer that is off is not read: the build (``build-db --no-gold``, ``--no-taeyang4``) makes the
database without that file, beside the main one (``variant``), and the page and Generate use that
database. kaggle-solutions is added when the page is made, so its switch needs no database of its
own. Each file holds ``layer_source``: what it was made from (sha256 of each source file, the
commit), so ``make`` remakes it only when its source changed.
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FOLDER = Path("build/layers")
GOLD, TAEYANG4, KAGGLE_SOLUTIONS = "gold", "taeyang4", "kaggle_solutions"
# the layers whose switch picks a database (kaggle-solutions is added to the page's data)
BUILT = (GOLD, TAEYANG4)
LAYERS: dict[str, dict[str, str]] = {
    GOLD: {"file": "gold.db", "label": "Gold study", "licence": "own work",
           "source": "git tag gold-study-v1 (docs/study, notebooks/study)"},
    TAEYANG4: {"file": "taeyang4.db", "label": "TaeyanG4", "licence": "CC BY-NC-SA 4.0",
               "source": "kaggle.com/datasets/taeyangg4/kaggle-top-solutions-and-strategies"},
    KAGGLE_SOLUTIONS: {"file": "kaggle_solutions.db", "label": "kaggle-solutions (Farid)",
                       "licence": "MIT", "source": "github.com/faridrashidi/kaggle-solutions"},
}  # fmt: skip
TAEYANG4_TABLES = ("strategies", "solutions", "competitions")
KS_TABLES = ("competitions", "solutions")
KS_TEXTS = "kaggle-solutions/"  # their saved texts' paths in data/private.db
SOURCE_TABLE = "layer_source"


def path(layer: str, folder: Path = FOLDER) -> Path:
    return folder / LAYERS[layer]["file"]


def variant(db: Path, off: Iterable[str]) -> Path:
    """The database built without the layers ``off`` (among ``BUILT``), beside ``db``:
    build/recommender.no-gold.no-taeyang4.db. ``db`` itself when none is off."""
    gone = [x for x in BUILT if x in set(off)]
    return db.with_name(db.stem + "".join(f".no-{x.replace('_', '-')}" for x in gone) + ".db")


def off_layers(saved: dict[str, Any]) -> list[str]:
    """The built layers a user's settings turn off (a missing setting is on)."""
    return [x for x in BUILT if saved.get(x) is False]


# ---------- reading a layer's file ----------


def rows(db: Path, table: str) -> list[dict[str, Any]]:
    """A layer table's rows as dicts, in the order of its source file."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}" ORDER BY rowid')]  # noqa: S608
    finally:
        con.close()


def has(db: Path, table: str) -> bool:
    if not db.exists():
        return False
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                           (table,)).fetchone() is not None  # fmt: skip
    finally:
        con.close()


def source_of(db: Path) -> dict[str, str]:
    """What a layer's file was made from (``layer_source``); empty when it has none."""
    if not has(db, SOURCE_TABLE):
        return {}
    return {r["key"]: r["value"] for r in rows(db, SOURCE_TABLE)}


# ---------- making a layer's file ----------


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_date(file: Path) -> str:
    """A source file's date as TaeyanG4's source row says it: its modification day (UTC)."""
    return datetime.fromtimestamp(file.stat().st_mtime, UTC).date().isoformat()


def _write_csv_table(con: sqlite3.Connection, table: str, file: Path) -> int:
    csv.field_size_limit(1 << 30)
    with file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        con.execute(f'CREATE TABLE "{table}" ({", ".join(f"{_q(f)} TEXT" for f in fields)})')
        marks = ", ".join("?" * len(fields))
        n = 0
        for row in reader:
            con.execute(f'INSERT INTO "{table}" VALUES ({marks})', [row.get(f) for f in fields])  # noqa: S608
            n += 1
    return n


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _finish(con: sqlite3.Connection, part: Path, target: Path, source: dict[str, str]) -> None:
    con.execute(f"CREATE TABLE {SOURCE_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.executemany(f"INSERT INTO {SOURCE_TABLE} VALUES (?, ?)", sorted(source.items()))  # noqa: S608
    con.commit()
    con.close()
    part.replace(target)


def _start(target: Path) -> tuple[sqlite3.Connection, Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    part.unlink(missing_ok=True)
    return sqlite3.connect(part), part


def csv_source(files: dict[str, Path], extra: dict[str, str] | None = None) -> dict[str, str]:
    """A layer's source description: each file's sha256 and date, and ``extra``."""
    out = dict(extra or {})
    for table, file in files.items():
        if file.exists():
            out[f"{table}.sha256"] = sha256(file)
            out[f"{table}.date"] = file_date(file)
    return out


def current(target: Path, source: dict[str, str]) -> bool:
    """Whether ``target`` was made from exactly ``source`` (so it need not be made again)."""
    return target.exists() and source_of(target) == source


def make_gold(repo: Path, target: Path, ref: str | None = None, force: bool = False
              ) -> dict[str, int] | None:  # fmt: skip
    """build/layers/gold.db from the tag gold-study-v1 of ``repo``; None when the file was made
    from the tag's commit already."""
    from kaggle_atlas.gold import GOLD_REF, export_gold, layer_version, make_layer

    ref = ref or GOLD_REF
    commit = subprocess.run(["git", "rev-parse", f"{ref}^{{commit}}"], cwd=repo,
                            capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    if not force and layer_version(target) == commit:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        export_gold(repo, Path(tmp), ref)
        return make_layer(Path(tmp), target, commit)


def csv_rows(file: Path) -> Iterator[dict[str, Any]]:
    """A source CSV's rows, as ``csv.DictReader`` gives them (for a layer read from its folder)."""
    csv.field_size_limit(1 << 30)
    with file.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)

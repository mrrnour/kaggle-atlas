"""The atlas's own state, in two SQLite files and nowhere else (ticket 128, user 2026-12-16:
"I want segregation", "minimum number of files"):

- ``data/public.db`` may be handed to anyone: names, tags, steps, facts, links, ranks, code
  lists, and quotes that may be shared;
- ``data/private.db`` never leaves the machine: your notes and card choices, the full text of a
  quote that may not be shared, the saved write-up and page texts, and the bookkeeping (what was
  read or checked when, the hash of what was read).

No table is in both and no value is in both. A quote is split when it is saved
(``keep_quote``): its shareable form goes into the public row, and the full text, only when it
differs, into ``quote_full`` keyed by the same row. ``connect`` opens public.db with private.db
attached as ``private``; a table's name alone finds it in either file. docs/DATA.md describes
every table.

The quote rule (from the Kaggle terms check, references/research/terms-check/): a quote from a
competition's data files never goes public; a code line does only from a Kaggle notebook
(Apache 2.0) or a GitHub repo whose licence is MIT, Apache or BSD; words from a write-up are cut
to ``QUOTE_CHARS``.

``split_db`` moves the files this replaces (data/user.db, the CSVs in data/code/,
data/rules_reading/ and data/texts/) into the two databases once."""

from __future__ import annotations

import csv
import os
import re
import sqlite3
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HOME = Path("data")  # the folder of the two files (tests point it at their tmp_path)
PUBLIC = "public.db"
PRIVATE = "private.db"
QUOTE_CHARS = 160
OPEN_LICENCES = ("MIT", "Apache", "BSD")
GITHUB = re.compile(r"github\.com/([^/\s]+)/([^/\s#?]+)")
TEAM = "meta-kaggle-team-"

PUBLIC_SCHEMA = """
-- a tag on a solution: one of yours, or a status an action set (data downloaded, extracted by ...)
CREATE TABLE IF NOT EXISTS solution_tag (
  solution_id TEXT NOT NULL,            -- the solution: meta-kaggle-team-<team id>, or a catalog id
  tag         TEXT NOT NULL,            -- the tag, lower case
  kind        TEXT NOT NULL CHECK (kind IN ('user', 'status')),  -- yours, or set by an action
  created     TEXT NOT NULL,            -- when it was added (UTC)
  PRIMARY KEY (solution_id, tag)
);
-- a tag your decided steps add to or remove from a studied solution (kaggle_atlas.study_tags)
CREATE TABLE IF NOT EXISTS study_tag (
  solution_id TEXT NOT NULL,            -- the solution
  tag_group   TEXT NOT NULL,            -- the tag's group (algorithm, validation, ...)
  name        TEXT NOT NULL,            -- the tag
  action      TEXT NOT NULL CHECK (action IN ('add', 'remove')),  -- added or taken off
  updated     TEXT NOT NULL,            -- when (UTC)
  PRIMARY KEY (solution_id, tag_group, name)
);
-- a step, fact or tag an extraction found in a solution, for you to accept or reject
CREATE TABLE IF NOT EXISTS proposal (
  id          INTEGER PRIMARY KEY,      -- the proposal's number
  solution_id TEXT NOT NULL,            -- the solution
  kind        TEXT NOT NULL CHECK (kind IN ('step', 'fact', 'tag')),  -- what was found
  stage       TEXT NOT NULL,            -- a step's stage, a fact's name, a tag's group
  name        TEXT NOT NULL,            -- a step's technique, a fact's value, a tag's name
  detail      TEXT NOT NULL DEFAULT '', -- more about it, in the extraction's words
  evidence    TEXT NOT NULL,            -- where it was read: a link to the file and line, or page
  quote       TEXT NOT NULL,            -- the words or code it was read from, as may be shared
  source      TEXT NOT NULL,            -- who found it: rules, or llm:<model>
  note        TEXT NOT NULL DEFAULT '', -- the extraction's note (which LLM, which line)
  status      TEXT NOT NULL DEFAULT 'proposed'
              CHECK (status IN ('proposed', 'accepted', 'rejected')),  -- your decision
  created     TEXT NOT NULL,            -- when it was found (UTC)
  stale_since TEXT,                     -- the date its write-up was found edited, else empty
  UNIQUE (solution_id, kind, stage, name, source)
);
-- a link in a solution's write-up that extraction followed, and what came of it
CREATE TABLE IF NOT EXISTS solution_link (
  solution_id TEXT NOT NULL,            -- the solution
  url         TEXT NOT NULL,            -- the link
  kind        TEXT NOT NULL,            -- github, gist, kernel, dataset, paper, page
  status      TEXT NOT NULL,            -- read, not read (and why), recorded
  detail      TEXT NOT NULL DEFAULT '', -- what reading it gave
  PRIMARY KEY (solution_id, url)
);
-- a code link's place in a solution's order (the team's own code first) and its role
CREATE TABLE IF NOT EXISTS link_rank (
  solution_id TEXT NOT NULL,            -- the solution
  url         TEXT NOT NULL,            -- the code link
  rank        INTEGER NOT NULL,         -- its place, 1 first
  role        TEXT NOT NULL,            -- own code, built on, not said, tool or data
  quote       TEXT NOT NULL DEFAULT '', -- the write-up's words that say so, as may be shared
  ranked_by   TEXT NOT NULL,            -- rules, or llm:<model>
  PRIMARY KEY (solution_id, url)
);
-- a pipeline part (data, target, features, ML algorithm, validation, submission) a code link shows
CREATE TABLE IF NOT EXISTS link_coverage (
  solution_id TEXT NOT NULL,            -- the solution
  url         TEXT NOT NULL,            -- the code link ('' is the write-up's own steps)
  item        TEXT NOT NULL,            -- the part of the pipeline
  evidence    TEXT NOT NULL,            -- the file and line that shows it, or "write-up"
  PRIMARY KEY (solution_id, url, item)
);
-- a column a solution's code reads or a feature it makes, with its input categories
CREATE TABLE IF NOT EXISTS feature_type (
  solution_id TEXT NOT NULL,            -- the solution
  feature     TEXT NOT NULL,            -- the column or feature
  categories  TEXT NOT NULL DEFAULT '', -- input categories joined by "; ", '' when unknown
  how         TEXT NOT NULL,            -- how they were found: competition column, built from, ...
  built_from  TEXT NOT NULL DEFAULT '', -- the columns its line of code is built from, "; "-joined
  evidence    TEXT NOT NULL,            -- the file and line
  quote       TEXT NOT NULL,            -- the line of code, as may be shared
  source      TEXT NOT NULL,            -- rules, or llm:<model>
  PRIMARY KEY (solution_id, feature)
);
-- a GitHub repository or gist a write-up links to: what the check found, and the fetched copy
CREATE TABLE IF NOT EXISTS code_repo (
  repo              TEXT PRIMARY KEY,   -- owner/name, or gist/<id>
  kind              TEXT NOT NULL DEFAULT '',  -- github or gist
  url               TEXT NOT NULL DEFAULT '',  -- its address
  check_status      TEXT NOT NULL DEFAULT '',  -- ok, not found, empty, failed (no check: '')
  has_solution_code TEXT NOT NULL DEFAULT '',  -- 1 when it holds solution code
  py                TEXT NOT NULL DEFAULT '',  -- its .py files
  ipynb             TEXT NOT NULL DEFAULT '',  -- its notebooks
  r                 TEXT NOT NULL DEFAULT '',  -- its R files
  has_readme        TEXT NOT NULL DEFAULT '',  -- 1 when it has a README
  size_kb           TEXT NOT NULL DEFAULT '',  -- its size on GitHub
  commit_id         TEXT NOT NULL DEFAULT '',  -- the default branch's last commit, when checked
  branch            TEXT NOT NULL DEFAULT '',  -- the default branch
  last_push         TEXT NOT NULL DEFAULT '',  -- the date of its last push
  truncated         TEXT NOT NULL DEFAULT '',  -- 1 when GitHub listed only part of its files
  reason            TEXT NOT NULL DEFAULT '',  -- why it was not ok
  fetch_status      TEXT NOT NULL DEFAULT '',  -- fetched, or why not (never fetched: '')
  fetched_commit    TEXT NOT NULL DEFAULT '',  -- the commit downloaded
  licence           TEXT NOT NULL DEFAULT '',  -- the licence its LICENSE file names
  files             TEXT NOT NULL DEFAULT '',  -- code and doc files kept from it
  bytes             TEXT NOT NULL DEFAULT ''   -- their size
);
-- a Kaggle notebook a write-up links to, as Kaggle's metadata describes it
CREATE TABLE IF NOT EXISTS kaggle_notebook (
  notebook    TEXT PRIMARY KEY,         -- owner/slug
  status      TEXT NOT NULL DEFAULT '', -- ok (public), not found, failed
  language    TEXT NOT NULL DEFAULT '', -- Python or R
  title       TEXT NOT NULL DEFAULT '', -- its title on Kaggle
  last_run    TEXT NOT NULL DEFAULT '', -- the date it last ran
  reason      TEXT NOT NULL DEFAULT ''  -- why it was not ok
);
-- a write-up with no code link that says where its code is (attached, on request, elsewhere)
CREATE TABLE IF NOT EXISTS code_mention (
  solution_id TEXT PRIMARY KEY,         -- the solution whose write-up says it
  kind        TEXT NOT NULL,            -- attached, on_request, elsewhere, or none (asked, no code)
  files       TEXT NOT NULL DEFAULT '', -- the code files it names, "; "-joined
  quote       TEXT NOT NULL DEFAULT '', -- the sentence that says it, as may be shared
  source      TEXT NOT NULL             -- rules, llm:<model>, or review:<who>
);
-- a file attached to a write-up on Kaggle (Meta Kaggle keeps none), never downloaded by the scan
CREATE TABLE IF NOT EXISTS writeup_file (
  solution_id TEXT NOT NULL,            -- the solution
  name        TEXT NOT NULL,            -- the file's name
  file_type   TEXT NOT NULL DEFAULT '', -- Kaggle's file type, else its extension
  bytes       TEXT NOT NULL DEFAULT '', -- its size
  url         TEXT NOT NULL DEFAULT '', -- where to download it
  code        TEXT NOT NULL,            -- yes, no, or not opened (an archive)
  language    TEXT NOT NULL DEFAULT '', -- the code's language(s), "; "-joined
  runnable    TEXT NOT NULL DEFAULT '0',-- 1 when this machine can run it
  inside      TEXT NOT NULL DEFAULT '', -- an archive's code files, "; "-joined
  PRIMARY KEY (solution_id, name, url)
);
-- a dataset, notebook or model a write-up page links to (Kaggle's writeUpLinks)
CREATE TABLE IF NOT EXISTS writeup_link (
  solution_id TEXT NOT NULL,            -- the solution
  kind        TEXT NOT NULL DEFAULT '', -- what Kaggle says it is
  title       TEXT NOT NULL DEFAULT '', -- its title
  url         TEXT NOT NULL,            -- the link
  PRIMARY KEY (solution_id, url)
);
-- a step the fixed rules found in a write-up no claim covers (rules reading)
CREATE TABLE IF NOT EXISTS rules_step (
  solution_id TEXT NOT NULL,            -- the solution
  position    INTEGER NOT NULL,         -- its order in the write-up's steps
  stage       TEXT NOT NULL,            -- its stage
  module      TEXT NOT NULL,            -- the template's module for it
  technique   TEXT NOT NULL,            -- the technique
  quote       TEXT NOT NULL,            -- the sentence that matched, as may be shared
  rule        TEXT NOT NULL,            -- the rule that matched it
  PRIMARY KEY (solution_id, position)
);
"""

PRIVATE_SCHEMA = """
-- your note on a solution
CREATE TABLE IF NOT EXISTS private.solution_note (
  solution_id TEXT PRIMARY KEY,         -- the solution
  note        TEXT NOT NULL,            -- your words
  updated     TEXT NOT NULL             -- when (UTC)
);
-- what a solution's card picked: the LLM for every step, and Full data (no row: Settings)
CREATE TABLE IF NOT EXISTS private.card_choice (
  solution_id TEXT PRIMARY KEY,         -- the solution
  llm         TEXT NOT NULL DEFAULT '', -- claude:<id> or ollama:<name>; '' as in Settings
  full_data   TEXT NOT NULL DEFAULT '' CHECK (full_data IN ('', 'on', 'off')),  -- '' is Auto
  updated     TEXT NOT NULL,            -- when (UTC)
  attached    TEXT NOT NULL DEFAULT '' CHECK (attached IN ('', 'allow'))  -- '' is Auto
);
-- a competition you marked closed: it takes no new entrants, so its data can't be downloaded
CREATE TABLE IF NOT EXISTS private.closed_competition (
  slug        TEXT PRIMARY KEY,         -- the competition
  marked      TEXT NOT NULL             -- when you pressed Study without data (UTC)
);
-- the full text of a quote whose public row holds less (cut to 160 characters, or left out)
CREATE TABLE IF NOT EXISTS private.quote_full (
  table_name  TEXT NOT NULL,            -- the public table: proposal, link_rank, feature_type, ...
  solution_id TEXT NOT NULL,            -- the public row's solution
  row_key     TEXT NOT NULL,            -- the row within it: proposal id, url, feature, position
  quote       TEXT NOT NULL,            -- the full quote
  PRIMARY KEY (table_name, solution_id, row_key)
);
-- a saved text: our copy of a write-up or competition page (catalog/texts_manifest.csv lists them)
CREATE TABLE IF NOT EXISTS private.saved_text (
  path        TEXT PRIMARY KEY,         -- its path in the texts manifest
  text        TEXT NOT NULL             -- the text
);
-- user 2026-12-22: a competition's summary in our own words (kaggle_atlas.comp_summary), from
-- its saved texts; private: written from the host's text, never shared
CREATE TABLE IF NOT EXISTS private.competition_summary (
  slug        TEXT PRIMARY KEY,         -- the competition
  text        TEXT NOT NULL,            -- the summary
  model       TEXT NOT NULL,            -- the model that wrote it: claude:<id> or ollama:<name>
  source_hash TEXT NOT NULL,            -- sha256 of the texts and facts it was written from
  copied      INTEGER NOT NULL,         -- its longest run found in the host's text (characters)
  created     TEXT NOT NULL             -- when (UTC)
);
-- bookkeeping: when the atlas last read or checked something, and how it went
CREATE TABLE IF NOT EXISTS private.read_log (
  reader      TEXT NOT NULL,            -- extract, rules reading, code mentions, write-up page,
                                        -- repo check, repo fetch, notebook check
  item        TEXT NOT NULL,            -- a solution id, a repo or a notebook
  sha256      TEXT NOT NULL DEFAULT '', -- the hash of the text read ('' when none)
  read_at     TEXT NOT NULL DEFAULT '', -- when (UTC)
  status      TEXT NOT NULL DEFAULT '', -- how it went (a write-up page: ok, no write-up page, ...)
  detail      TEXT NOT NULL DEFAULT '', -- what else it gave (a write-up page: its name on Kaggle)
  PRIMARY KEY (reader, item)
);
-- user 2026-12-22 (ADR 0023): every other file that never leaves the machine, by place: your
-- studies and runs, the teams' code, competition data, old copies (index_private writes it)
CREATE TABLE IF NOT EXISTS private.private_file (
  path        TEXT PRIMARY KEY,         -- the file or folder, from the repository's root
  kind        TEXT NOT NULL,            -- study list, study, project, team code, notebook,
                                        -- competition data, old copy
  why         TEXT NOT NULL,            -- why it stays private
  files       INTEGER NOT NULL,         -- files in it (1 for a file; 0 for a link not followed)
  bytes       INTEGER NOT NULL,         -- their size
  updated     TEXT NOT NULL             -- its newest file's time (UTC)
);
"""

# the public tables with a quote, and the column that keys a row within its solution
QUOTED = {"proposal": "id", "link_rank": "url", "feature_type": "feature",
          "code_mention": "''", "rules_step": "position"}  # fmt: skip
# where a table's quote was read from ('' : a write-up's words)
EVIDENCE = {"proposal": "evidence", "feature_type": "evidence"}


def home(where: Path | None = None) -> Path:
    """The folder of the two files: ``where``, else ``HOME`` (read at call time)."""
    return where if where is not None else HOME


def public_path(where: Path | None = None) -> Path:
    return home(where) / PUBLIC


def private_path(where: Path | None = None) -> Path:
    return home(where) / PRIVATE


def exists(where: Path | None = None) -> bool:
    return public_path(where).exists()


def connect(where: Path | None = None) -> sqlite3.Connection:
    """public.db with private.db attached as ``private``, both created with their tables when
    missing."""
    folder = home(where)
    folder.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(folder / PUBLIC, timeout=30)  # the app's requests and runs share them
    try:
        con.execute("ATTACH DATABASE ? AS private", (str(folder / PRIVATE),))
        con.execute("PRAGMA private.busy_timeout = 30000")
        con.executescript(PUBLIC_SCHEMA + PRIVATE_SCHEMA)
        if "attached" not in {r[1] for r in con.execute("PRAGMA private.table_info(card_choice)")}:
            # user 2026-12-22: the card's Attached data, added to a private.db made before it
            con.execute("ALTER TABLE private.card_choice ADD COLUMN attached TEXT NOT NULL "
                        "DEFAULT '' CHECK (attached IN ('', 'allow'))")
    except BaseException:
        # 2026-12-12: left open, a failed open kept its write lock and every later request read
        # "database is locked" until a restart
        con.rollback()
        con.close()
        raise
    return con


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- the quote rule -------------------------------------------------------------------------


def _cut(text: str) -> str:
    return text if len(text) <= QUOTE_CHARS else text[: QUOTE_CHARS - 1].rstrip() + "…"


def public_quote(evidence: str, quote: str, repos: set[str]) -> str:
    """The quote that may go public, given where it was read from ("" when none may)."""
    if not quote:
        return ""
    where = evidence.strip()
    if where.startswith("data/") or "/raw/" in where:  # a competition's data files
        return ""
    if m := GITHUB.search(where):
        repo = f"{m.group(1)}/{m.group(2).removesuffix('.git')}".lower()
        return quote if repo in repos else ""
    if "kaggle.com/code/" in where or re.search(r"kaggle\.com/(?!competitions/)[^/\s]+/[^/\s]+",
                                                where):
        return quote  # a Kaggle notebook: Apache 2.0
    return _cut(quote)


def open_repos(con: sqlite3.Connection) -> set[str]:
    """owner/repo (lower case) of the GitHub repos whose licence allows sharing."""
    return {r.lower() for (r, licence) in con.execute("SELECT repo, licence FROM code_repo")
            if licence.startswith(OPEN_LICENCES)}  # fmt: skip


def keep_quote(con: sqlite3.Connection, table: str, solution: str, key: object, evidence: str,
               quote: str, repos: set[str] | None = None) -> str:  # fmt: skip
    """Split a quote as it is saved: its full text goes to ``quote_full`` when the public form
    differs; returns the public form, for the public row. Call it inside the write's
    transaction."""
    shared = public_quote(evidence, quote, open_repos(con) if repos is None else repos)
    if shared == quote:
        con.execute("DELETE FROM quote_full WHERE table_name = ? AND solution_id = ? "
                    "AND row_key = ?", (table, solution, str(key)))  # fmt: skip
    else:
        con.execute("INSERT OR REPLACE INTO quote_full VALUES (?, ?, ?, ?)",
                    (table, solution, str(key), quote))  # fmt: skip
    return shared


def full_quote(table: str, alias: str) -> str:
    """The SQL for a row's full quote: its private text when it has one, else its public one."""
    key = QUOTED[table]
    key_sql = "''" if key == "''" else f"CAST({alias}.{key} AS TEXT)"
    return (f"COALESCE((SELECT q.quote FROM quote_full q WHERE q.table_name = '{table}' AND "
            f"q.solution_id = {alias}.solution_id AND q.row_key = {key_sql}), {alias}.quote)")


def drop_orphan_quotes(con: sqlite3.Connection, table: str) -> None:
    """Remove the full quotes whose public row is gone."""
    key = QUOTED[table]
    key_sql = "''" if key == "''" else f"CAST(t.{key} AS TEXT)"
    con.execute(f"DELETE FROM quote_full WHERE table_name = ? AND NOT EXISTS (SELECT 1 FROM "  # noqa: S608
                f"main.{table} t WHERE t.solution_id = quote_full.solution_id AND "
                f"{key_sql} = quote_full.row_key)", (table,))  # fmt: skip


# --- rows as the former CSV files gave them -------------------------------------------------


def columns(con: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def read(table: str, where: Path | None = None, order: str = "rowid",
         full: bool = True) -> list[dict[str, str]]:  # fmt: skip
    """Every row of a table as text ('' for empty), a quoted table's quote in full (``full``)."""
    if not exists(where):
        return []
    con = connect(where)
    try:
        return rows(con, table, order, full)
    finally:
        con.close()


def rows(con: sqlite3.Connection, table: str, order: str = "rowid",
         full: bool = True) -> list[dict[str, str]]:  # fmt: skip
    cols = columns(con, table)
    picked = [full_quote(table, "t") + " AS quote" if c == "quote" and full and table in QUOTED
              else f"t.{c}" for c in cols]  # fmt: skip
    found = con.execute(f"SELECT {', '.join(picked)} FROM {table} t ORDER BY {order}")  # noqa: S608
    return [{c: "" if v is None else str(v) for c, v in zip(cols, r, strict=True)} for r in found]


def write(con: sqlite3.Connection, table: str, items: Iterable[Mapping[str, Any]],
          delete: str | None = "1", args: tuple[Any, ...] = ()) -> int:  # fmt: skip
    """Replace a table's rows (those ``delete`` matches; None keeps every row: an upsert by the
    primary key) with ``items``, each a mapping of (some of) its columns. A quote is split by
    the quote rule. Returns how many rows were written. Call it inside a transaction."""
    cols = columns(con, table)
    repos = open_repos(con) if table in QUOTED else set()
    if delete is not None:
        con.execute(f"DELETE FROM {table} WHERE {delete}", args)  # noqa: S608
    n = 0
    for item in items:
        row = {c: item[c] for c in cols if c in item}
        if table in QUOTED and "quote" in row:
            key = QUOTED[table]
            row["quote"] = keep_quote(con, table, str(row["solution_id"]),
                                      "" if key == "''" else row[key],
                                      str(item.get(EVIDENCE.get(table, ""), "")),
                                      str(row["quote"] or ""), repos)  # fmt: skip
        names = list(row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in names)
        # an upsert updates the row; a replace keeps the first of two items with one key
        # (a write-up page can list one link twice, under two titles)
        conflict = (f" ON CONFLICT DO UPDATE SET {updates}" if delete is None and updates
                    else " ON CONFLICT DO NOTHING")
        con.execute(f"INSERT INTO {table} ({', '.join(names)}) VALUES "  # noqa: S608
                    f"({', '.join('?' * len(names))}){conflict}", [row[c] for c in names])
        n += 1
    if table in QUOTED and delete is not None:
        drop_orphan_quotes(con, table)
    return n


# --- bookkeeping ----------------------------------------------------------------------------

LOG_FIELDS = ("sha256", "read_at", "status", "detail")


def log_of(con: sqlite3.Connection, reader: str) -> dict[str, dict[str, str]]:
    """What ``reader`` read or checked, by item."""
    return {item: dict(zip(LOG_FIELDS, rest, strict=True)) for item, *rest in con.execute(
        "SELECT item, sha256, read_at, status, detail FROM read_log WHERE reader = ?",
        (reader,))}  # fmt: skip


def log(con: sqlite3.Connection, reader: str, item: str, **fields: str) -> None:
    """Record that ``reader`` read or checked ``item`` (fields: sha256, read_at, status,
    detail; read_at defaults to now)."""
    row = {**dict.fromkeys(LOG_FIELDS, ""), "read_at": now(), **fields}
    con.execute("INSERT OR REPLACE INTO read_log VALUES (?, ?, ?, ?, ?, ?)",
                (reader, item, *(str(row[f]) for f in LOG_FIELDS)))  # fmt: skip


def set_log(con: sqlite3.Connection, reader: str, items: Mapping[str, Mapping[str, str]]) -> None:
    """``reader``'s whole log: these items, no other."""
    con.execute("DELETE FROM read_log WHERE reader = ?", (reader,))
    for item, fields in items.items():
        log(con, reader, item, **{f: str(fields.get(f) or "") for f in LOG_FIELDS})


# --- saved texts ----------------------------------------------------------------------------


def load_text(path: str, where: Path | None = None) -> str | None:
    """A saved text by its manifest path; None when it is not saved."""
    if not exists(where):
        return None
    con = connect(where)
    try:
        row = con.execute("SELECT text FROM saved_text WHERE path = ?", (path,)).fetchone()
    finally:
        con.close()
    return row[0] if row else None


def save_texts(texts: Iterable[tuple[str, str]], where: Path | None = None,
               replace_all: bool = False) -> int:  # fmt: skip
    """Save texts by their manifest path (every other one dropped with ``replace_all``)."""
    con = connect(where)
    try:
        with con:
            if replace_all:
                con.execute("DELETE FROM saved_text")
            return con.executemany("INSERT OR REPLACE INTO saved_text VALUES (?, ?)",
                                   list(texts)).rowcount  # fmt: skip
    finally:
        con.close()


def saved_paths(where: Path | None = None) -> set[str]:
    if not exists(where):
        return set()
    con = connect(where)
    try:
        return {p for (p,) in con.execute("SELECT path FROM saved_text")}
    finally:
        con.close()


# --- the one-time move from the old files ---------------------------------------------------

OLD_USER_TABLES = {"user_tag": "solution_tag", "study_tag": "study_tag", "proposal": "proposal",
                   "dig_link": "solution_link", "link_rank": "link_rank",
                   "link_cover": "link_coverage", "feature_type": "feature_type",
                   "user_note": "solution_note"}  # fmt: skip


def _csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _team(team_id: str) -> str:
    return f"{TEAM}{team_id}"


def split_db(old: Path, where: Path | None = None, force: bool = False,
             manifest: Path | None = None) -> dict[str, int]:
    """Move data/user.db, data/code/*.csv, data/rules_reading/*.csv and data/texts/ (under
    ``old``) into public.db and private.db (in ``where``); the old files are left in place.
    Idempotent: when the two databases already hold rows nothing is done ({} returned) unless
    ``force``, which rebuilds them from the old files. ``manifest`` (catalog/texts_manifest.csv)
    names each write-up topic's team. Returns the rows per table."""
    if exists(where) and not force:
        con = connect(where)
        try:
            tables = [n for (n,) in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            tables += [n for (n,) in con.execute(
                "SELECT name FROM private.sqlite_master WHERE type='table'")]
            if any(con.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in tables):  # noqa: S608
                return {}
        finally:
            con.close()
    con = connect(where)
    try:
        with con:
            for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                con.execute(f"DELETE FROM main.{t}")  # noqa: S608
            for (t,) in con.execute(
                    "SELECT name FROM private.sqlite_master WHERE type='table'").fetchall():
                con.execute(f"DELETE FROM private.{t}")  # noqa: S608
            teams = {r["topic_id"]: _team(r["team_id"]) for r in _csv(manifest)
                     if r.get("topic_id") and r.get("team_id")} if manifest else {}
            # first: the licences decide which code lines go public
            _move_code(con, old / "code", teams)
            _move_user(con, old / "user.db")
            _move_rules(con, old / "rules_reading")
            _move_texts(con, old / "texts")
        return counts(con)
    finally:
        con.close()


def public_tables() -> set[str]:
    """The names of public.db's tables (every other table of the state is in private.db)."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(PUBLIC_SCHEMA)
        return {n for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def counts(con: sqlite3.Connection) -> dict[str, int]:
    """The rows of every table of the two databases, public.db's first."""
    out = {}
    for schema in ("main", "private"):
        for (t,) in con.execute(f"SELECT name FROM {schema}.sqlite_master WHERE type='table' "  # noqa: S608
                                "ORDER BY rowid").fetchall():  # fmt: skip
            out[t] = con.execute(f"SELECT COUNT(*) FROM {schema}.{t}").fetchone()[0]  # noqa: S608
    return out


def _move_user(con: sqlite3.Connection, path: Path) -> None:
    if not path.exists():
        return
    src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for old, new in OLD_USER_TABLES.items():
            if old in have:
                write(con, new, (dict(r) for r in src.execute(f"SELECT * FROM {old}")),  # noqa: S608
                      delete=None)  # fmt: skip
        choices: dict[str, dict[str, str]] = {}
        if "llm_override" in have:
            for r in src.execute("SELECT solution_id, model, updated FROM llm_override"):
                got = choices.setdefault(r[0], {"llm": "", "full_data": "", "updated": r[2]})
                got["llm"] = r[1]
        if "full_run_choice" in have:
            for r in src.execute("SELECT solution_id, choice, updated FROM full_run_choice"):
                got = choices.setdefault(r[0], {"llm": "", "full_data": "", "updated": r[2]})
                got["full_data"], got["updated"] = r[1], max(got["updated"], r[2])
        write(con, "card_choice", ({"solution_id": s, **c} for s, c in choices.items()))
        if "extract_read" in have:
            for r in src.execute("SELECT solution_id, sha256, read_at FROM extract_read"):
                log(con, "extract", r[0], sha256=r[1], read_at=r[2])
    finally:
        src.close()


def _move_code(con: sqlite3.Connection, code: Path, teams: dict[str, str]) -> None:
    scan = _csv(code / "scan.csv")
    write(con, "code_repo", ({**r, "check_status": r.get("status", ""),
                              "commit_id": r.get("commit", "")} for r in scan), delete=None)
    for r in scan:
        log(con, "repo check", r["repo"], read_at=r.get("checked_at", ""))
    fetched = _csv(code / "manifest.csv")
    write(con, "code_repo", ({"repo": r["repo"], "url": r.get("url", ""),
                              "fetch_status": r.get("status", ""),
                              "fetched_commit": r.get("commit", ""),
                              "licence": r.get("licence", ""), "files": r.get("files", ""),
                              "bytes": r.get("bytes", "")} for r in fetched), delete=None)
    for r in fetched:
        log(con, "repo fetch", r["repo"], read_at=r.get("fetched_at", ""))
    kernels = _csv(code / "kernels.csv")
    write(con, "kaggle_notebook", ({**r, "notebook": r["repo"]} for r in kernels))
    for r in kernels:
        log(con, "notebook check", r["repo"], read_at=r.get("checked_at", ""))
    mentions = _csv(code / "mentions.csv")
    write(con, "code_mention", mentions)
    topics = {**teams, **{r["topic_id"]: r["solution_id"] for r in mentions}}
    for r in _csv(code / "writeup_files_read.csv"):
        topics.setdefault(r["topic_id"], r["solution_id"])
    for r in _csv(code / "mentions_read.csv"):  # a write-up read with no mention: its topic only
        log(con, "code mentions", topics.get(r["topic_id"], f"topic:{r['topic_id']}"),
            sha256=r["sha256"], read_at="")
    write(con, "writeup_file", _csv(code / "writeup_files.csv"))
    write(con, "writeup_link", _csv(code / "writeup_links.csv"))
    for r in _csv(code / "writeup_files_read.csv"):
        status = r.get("status", "")
        if status == "ok" and "links" not in r:  # read before ticket 124: its links not saved
            status = "ok, links not saved"  # so the scan reads it again
        log(con, "write-up page", r["solution_id"], read_at="", status=status,
            detail=r.get("slug", ""))


def _move_rules(con: sqlite3.Connection, folder: Path) -> None:
    write(con, "rules_step", ({**r, "solution_id": _team(r["team_id"])}
                              for r in _csv(folder / "steps.csv")))  # fmt: skip
    for r in _csv(folder / "read.csv"):
        log(con, "rules reading", _team(r["team_id"]), sha256=r.get("sha256", ""),
            read_at=r.get("read_at", ""))


def _move_texts(con: sqlite3.Connection, folder: Path) -> None:
    if not folder.is_dir():
        return
    con.executemany("INSERT OR REPLACE INTO saved_text VALUES (?, ?)",
                    ((p.relative_to(folder).as_posix(), p.read_bytes().decode("utf-8"))
                     for p in sorted(folder.rglob("*")) if p.is_file()))  # fmt: skip


# --- user 2026-12-22 (ADR 0023): the private files' index and the public file's check -----------

STUDY_WHY = "your study: picks, scores and notes on other teams' solutions"
# (place under the repository, kind, why it stays private); a place ending in /* is one row
# per entry
PRIVATE_PLACES = (
    ("data/study.json", "study list", "your meta-study's picks"),
    ("data/studies/*", "study", STUDY_WHY),
    ("projects/*", "project", "a solution's generated project: the team's code copied in, your "
                              "runs and their outputs"),
    ("data/code/*", "team code", "code fetched from a write-up's link: the team's, under its "
                                 "licence (none means no right to share)"),
    ("data/kernels/*", "notebook", "a Kaggle notebook's code, fetched for a run"),
    ("data/datasets", "competition data", "competition data files: Kaggle's rules forbid "
                                          "sharing them"),
    ("data/texts", "old copy", "the saved texts before the split (ticket 128): now in saved_text"),
    ("data/rules_reading", "old copy", "the rules reading before the split: now in rules_step"),
    ("data/backups", "old copy", "backups of the state before the split"),
    ("data/secondary/kaggle_solutions/texts", "old copy",
     "kaggle-solutions' saved write-ups before ADR 0023: now in saved_text"),
)  # fmt: skip
# data/'s own folders; any other folder there holds a competition's downloaded data
DATA_KNOWN = {"meta-kaggle", "secondary", "studies", "code", "kernels", "texts", "rules_reading",
              "backups", "datasets"}  # fmt: skip


def _measure(path: Path) -> tuple[int, int, float]:
    """(files, bytes, newest modification time) under ``path``; a link is not followed."""
    if path.is_symlink():
        return 0, 0, path.lstat().st_mtime
    if path.is_file():
        info = path.stat()
        return 1, info.st_size, info.st_mtime
    files, size, newest = 0, 0, path.stat().st_mtime
    for root, _, names in os.walk(path):
        for name in names:
            try:
                info = (Path(root) / name).lstat()
            except OSError:
                continue
            files, size, newest = files + 1, size + info.st_size, max(newest, info.st_mtime)
    return files, size, newest


def private_places(root: Path) -> list[tuple[str, str, str]]:
    """Every private file or folder there is now: (path from ``root``, kind, why)."""
    out = []
    for place, kind, why in PRIVATE_PLACES:
        if place.endswith("/*"):
            base = root / place[:-2]
            if base.is_dir():
                out += [((base / n).relative_to(root).as_posix(), kind, why)
                        for n in sorted(os.listdir(base))]  # fmt: skip
        elif (root / place).exists() or (root / place).is_symlink():
            out.append((place, kind, why))
    data = root / "data"
    if data.is_dir():
        out += [(f"data/{n}", "competition data", "a competition's downloaded data files: Kaggle's "
                 "rules forbid sharing them")
                for n in sorted(os.listdir(data))
                if n not in DATA_KNOWN and (data / n).is_dir()]  # fmt: skip
    return out


def index_private(root: Path, where: Path | None = None) -> dict[str, int]:
    """Write ``private_file`` again from what is on disk now; returns the rows per kind."""
    rows = []
    for rel, kind, why in private_places(root):
        files, size, newest = _measure(root / rel)
        rows.append((rel, kind, why, files, size,
                     datetime.fromtimestamp(newest, UTC).isoformat(timespec="seconds")))
    con = connect(where)
    try:
        with con:
            con.execute("DELETE FROM private_file")
            con.executemany("INSERT INTO private_file VALUES (?, ?, ?, ?, ?, ?)", rows)
    finally:
        con.close()
    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row[1]] = kinds.get(row[1], 0) + 1
    return kinds


# a public column that may hold more than QUOTE_CHARS: a link, a name or a list of names, the
# atlas's own words or parameters (never words copied from a write-up)
LONG_OK = {("solution_link", "url"), ("solution_link", "detail"), ("writeup_link", "url"),
           ("writeup_link", "title"), ("writeup_file", "url"), ("writeup_file", "inside"),
           ("proposal", "detail"), ("proposal", "evidence"), ("code_repo", "url"),
           ("code_repo", "reason"), ("code_repo", "files"), ("kaggle_notebook", "title"),
           ("kaggle_notebook", "reason"), ("link_coverage", "url"), ("link_coverage", "evidence"),
           ("link_rank", "url"), ("feature_type", "evidence"), ("feature_type", "how"),
           ("feature_type", "built_from"), ("code_mention", "files")}  # fmt: skip


def public_text_problems(con: sqlite3.Connection, repos: set[str] | None = None) -> list[str]:
    """Every value of data/public.db longer than QUOTE_CHARS that may not be shared: a quote the
    quote rule would cut or keep private, or a long text in a column not in ``LONG_OK``. Empty
    when public.db may be handed to anyone. ``con``: ``connect``'s."""
    repos = open_repos(con) if repos is None else repos
    problems = []
    for table in sorted(public_tables()):
        cols = columns(con, table)
        for col in cols:
            if (table, col) in LONG_OK:
                continue
            evidence = EVIDENCE.get(table) if col == "quote" else None
            pick = f'"{col}"' + (f', "{evidence}"' if evidence else "")
            for value, *where in con.execute(
                    f'SELECT {pick} FROM main."{table}" WHERE typeof("{col}") = \'text\' '  # noqa: S608
                    f'AND length("{col}") > ?', (QUOTE_CHARS,)):  # fmt: skip
                if col == "quote" and public_quote(where[0] if where else "", value,
                                                   repos) == value:  # fmt: skip
                    continue
                problems.append(f"{table}.{col}: {len(value)} characters: {value[:60]!r}…")
    return problems

"""The Copyright tab's numbers (user 2026-12-16: "add a tab to the right about copyright and
anything that makes it right"), counted from the atlas's own two databases at build time.

The tab's words are in the page template and rest on the Kaggle terms check
(references/research/2026-12-16-publish-on-linkedin-kaggle-terms.html and the page texts saved in
references/research/terms-check/pages/). This module gives only what changes with the data: the
GitHub repos by licence (``code_repo``), the Kaggle notebooks found public (``kaggle_notebook``),
the write-ups the write-up files scan has asked Kaggle for (``read_log``), and each database's
tables with the one-line comment ``state`` gives them. Both files are opened read-only; a missing
file counts as empty.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from kaggle_atlas import state
from kaggle_atlas.records import WRITEUP_PAGE_READER as SCAN_READER

Json = dict[str, Any]

# code_repo.licence (code_fetch.licence_of) -> the tab's group; "" means never fetched or not read
GROUPS = (("MIT", "MIT"), ("Apache", "Apache"), ("BSD", "BSD"))
NONE_FOUND, UNKNOWN, OTHER = "none found", "unknown", "other licence"
TABLE = re.compile(r"--\s*(.+)\n\s*CREATE TABLE IF NOT EXISTS (?:private\.)?(\w+)")


def licence_group(licence: str) -> str:
    """The tab's group of a ``code_repo.licence`` value."""
    for name, prefix in GROUPS:
        if licence.startswith(prefix):
            return name
    if licence == NONE_FOUND:
        return NONE_FOUND
    return UNKNOWN if not licence else OTHER


def tables(schema: str) -> list[Json]:
    """Each table of a ``state`` schema, in order, with its one-line comment."""
    return [{"name": name, "about": about.strip()} for about, name in TABLE.findall(schema)]


def _read(path: Path, sql: str, args: tuple = ()) -> list[tuple]:
    """Rows of a read-only query; none when the file or the table is missing."""
    if not path.exists():
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return con.execute(sql, args).fetchall()
    except sqlite3.OperationalError:  # an older file without the table
        return []
    finally:
        con.close()


def facts(where: Path | None = None) -> Json:
    """The tab's counts from data/public.db and data/private.db (``where``: their folder)."""
    public, private = state.public_path(where), state.private_path(where)
    by = dict.fromkeys([n for n, _ in GROUPS] + [NONE_FOUND, OTHER, UNKNOWN], 0)
    fetched_unknown = (
        0  # fetched, yet no licence recorded (a copy fetched before licences were read)
    )
    for licence, fetch in _read(public, "SELECT licence, fetch_status FROM code_repo"):
        by[licence_group(licence or "")] += 1
        fetched_unknown += not licence and fetch == "ok"
    notebooks = _read(public, "SELECT COUNT(*) FROM kaggle_notebook WHERE status = 'ok'")
    scanned = _read(private, "SELECT COUNT(*) FROM read_log WHERE reader = ?", (SCAN_READER,))
    return {
        "licences": [{"name": k, "n": n, "shared": k in dict(GROUPS)} for k, n in by.items()],
        "repos": sum(by.values()),
        "fetched_unknown": fetched_unknown,
        "notebooks": notebooks[0][0] if notebooks else 0,
        "scanned": scanned[0][0] if scanned else 0,
        "quote_chars": state.QUOTE_CHARS,
        "public": tables(state.PUBLIC_SCHEMA),
        "private": tables(state.PRIVATE_SCHEMA),
    }

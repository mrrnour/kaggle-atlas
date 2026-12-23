"""A write-up's attached files and the links on its page, as the database holds them (tickets
121, 122, 124; ticket 138: the read side of ``writeup_files``, whose scan of Kaggle's write-up
pages stays out of the public code): the tables' readers and the wording the card shows."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from kaggle_atlas import state
from kaggle_atlas.code_mentions import writeup_teams
from kaggle_atlas.records import WRITEUP_PAGE_READER as READER

NOT_OPENED = "not opened"  # an archive whose index the scan cannot read without downloading it

LINK_KINDS = {"datasets": "dataset", "code": "notebook", "models": "model",
              "competitions": "competition"}  # fmt: skip


def link_kind(url: str, kind: str) -> str:
    path = url.split("kaggle.com/", 1)[-1].split("/", 1)[0] if "kaggle.com/" in url else ""
    if path in LINK_KINDS:
        return LINK_KINDS[path]
    word = kind.rsplit("_", 1)[-1].lower()
    return {"datasets": "dataset", "kernels": "notebook", "models": "model"}.get(word, word)


def linked(con: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    """Ticket 124: each solution's links on its write-up page, as its card lists them."""
    try:
        found = con.execute("SELECT solution_id, kind, title, url, topic_id FROM writeup_link "
                            "ORDER BY rowid").fetchall()  # fmt: skip
    except sqlite3.OperationalError:  # a database built before ticket 124
        return {}
    links: dict[str, list[dict[str, Any]]] = {}
    for sid, kind, title, url, topic in found:
        links.setdefault(sid, []).append({"kind": link_kind(url, kind), "title": title,
                                          "url": url, "topic_id": topic})  # fmt: skip
    return links


def attached(con: sqlite3.Connection,
             solution: str | None = None) -> dict[str, list[dict[str, Any]]]:  # fmt: skip
    """Ticket 122: each solution's attached files, as the page carries them (its card, its
    Meta-study row), in the scan's order; ticket 125: ``solution``'s alone."""
    try:
        found = con.execute(
            "SELECT solution_id, name, bytes, url, code, language, runnable, inside, topic_id "
            "FROM writeup_file" + (" WHERE solution_id = ?" if solution else "")
            + " ORDER BY rowid", (solution,) if solution else ()).fetchall()  # fmt: skip
    except sqlite3.OperationalError:  # a database built before ticket 121
        return {}
    files: dict[str, list[dict[str, Any]]] = {}
    for sid, name, size, url, code, language, runnable, inside, topic in found:
        files.setdefault(sid, []).append(
            {"name": name, "bytes": size, "url": url, "code": code, "language": language,
             "runnable": bool(runnable), "inside": [n for n in inside.split("; ") if n],
             "topic_id": topic})  # fmt: skip
    return files


def _run(f: dict[str, Any]) -> str:
    said = "runnable" if f["runnable"] else f"not runnable here: {f['language']}"
    return said + (f"; holds {', '.join(f['inside'])}" if f.get("inside") else "")


def hint(files: list[dict[str, Any]], url: str) -> dict[str, Any]:
    """Ticket 122: the code files attached to a write-up, the one wording its card and its
    Meta-study row show (as code_mentions.hint): ``said``, the write-up's ``url``, and each
    file's name, size, Kaggle's address, whether it runs here (else its language) and an
    archive's code files; ``text`` is the whole sentence."""
    shown = [{k: f[k] for k in ("name", "bytes", "url", "language", "runnable", "inside")}
             for f in files]  # fmt: skip
    said = "Its code is attached to the write-up"
    listed = ", ".join(f"{f['name']} ({_run(f)})" for f in shown)
    return {"said": said, "do": "", "url": url, "files": shown, "text": f"{said}: {listed}."}


def import_files(con: sqlite3.Connection, where: Path | None = None) -> int:
    """The build's step: the saved write-ups' attached files of the teams the database knows,
    into ``writeup_file``; returns how many."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS writeup_file (solution_id TEXT NOT NULL, "
        "kaggle_team_id INTEGER NOT NULL, topic_id INTEGER NOT NULL, competition TEXT NOT NULL, "
        "slug TEXT NOT NULL, name TEXT NOT NULL, file_type TEXT NOT NULL, bytes INTEGER, "
        "url TEXT NOT NULL, code TEXT NOT NULL CHECK (code IN ('yes', 'no', 'not opened')), "
        "language TEXT NOT NULL, runnable INTEGER NOT NULL, inside TEXT NOT NULL, "
        "PRIMARY KEY (solution_id, name, url))")  # fmt: skip
    con.execute("DELETE FROM writeup_file")
    teams, slugs = writeup_teams(con), _slugs(where)
    rows = [
        (r["solution_id"], *teams[r["solution_id"]], slugs.get(r["solution_id"], ""),
         r["name"], r["file_type"], int(r["bytes"]) if r["bytes"].isdigit() else None, r["url"],
         r["code"], r["language"], int(r["runnable"] == "1"), r.get("inside") or "")
        for r in state.read("writeup_file", where) if r["solution_id"] in teams
    ]  # fmt: skip
    con.executemany("INSERT OR REPLACE INTO writeup_file VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)  # fmt: skip
    return len(rows)


def _slugs(where: Path | None) -> dict[str, str]:
    """Each write-up's name on Kaggle, by solution, as the scan logged it."""
    if not state.exists(where):
        return {}
    con = state.connect(where)
    try:
        return {sid: r["detail"] for sid, r in state.log_of(con, READER).items()}
    finally:
        con.close()


def import_links(con: sqlite3.Connection, where: Path | None = None) -> int:
    """Ticket 124: the build's step for the links on the write-up pages of the teams the
    database knows, into ``writeup_link``; returns how many."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS writeup_link (solution_id TEXT NOT NULL, "
        "kaggle_team_id INTEGER NOT NULL, topic_id INTEGER NOT NULL, competition TEXT NOT NULL, "
        "slug TEXT NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL, "
        "PRIMARY KEY (solution_id, url))")  # fmt: skip
    con.execute("DELETE FROM writeup_link")
    teams, slugs = writeup_teams(con), _slugs(where)
    rows = [(r["solution_id"], *teams[r["solution_id"]], slugs.get(r["solution_id"], ""),
             r["kind"], r["title"], r["url"])
            for r in state.read("writeup_link", where) if r["solution_id"] in teams]  # fmt: skip
    con.executemany("INSERT OR REPLACE INTO writeup_link VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)

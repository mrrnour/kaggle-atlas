"""Input categories for every competition (ticket 89, ADR 0020): what ADR 0018's rules leave
unsorted on the saved data pages, sorted once by an LLM.

Read-only on the database. For each competition with a saved data page:
- the columns the page names that no rule sorted: the LLM gives each one input category
  (one of the gold study's, else dropped);
- a page that names no column at all: the LLM gives the competition's input categories from the
  page itself, each with the words of the page it went by (words not on the page: dropped).

The answers go to ``catalog/page_categories.csv`` (slug, column, category, source, evidence): a
file to read and correct by hand. A row whose source starts with "review:" is kept when the step
runs again, and a competition already asked is not asked again. The page build reads it
(``feature_types.competition_columns``), so builds stay the same and make no LLM call.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from kaggle_atlas import column_categories as cc
from kaggle_atlas.feature_study import INPUT_CATEGORIES
from kaggle_atlas.records import has_table

FILE = Path(__file__).resolve().parents[2] / "catalog" / "page_categories.csv"
FIELDS = ["slug", "column", "category", "source", "evidence"]
PAGE = ""  # the column of a category the whole page gave
ASKED = "none"  # the category of a competition asked about that got no answer: not asked again
BATCH = 10  # competitions per question
MAX_COLUMNS = 60  # unsorted columns of one competition per question
MAX_PAGE = 1_500  # characters of a page that names no column

SCHEMA = {"type": "object", "properties": {"competitions": {"type": "array", "items": {
    "type": "object", "properties": {
        "competition": {"type": "string"},
        "columns": {"type": "array", "items": {"type": "object", "properties": {
            "column": {"type": "string"}, "category": {"type": "string"}},
            "required": ["column", "category"]}},
        "categories": {"type": "array", "items": {"type": "object", "properties": {
            "category": {"type": "string"}, "words": {"type": "string"}},
            "required": ["category", "words"]}}},
    "required": ["competition"]}}}, "required": ["competitions"]}  # fmt: skip


def competitions(con: sqlite3.Connection) -> list[str]:
    """The competitions with a solution here (the page's): the study's and Meta Kaggle teams'
    with write-up steps."""
    found = {s for (s,) in con.execute("SELECT DISTINCT competition_slug FROM solution")}
    if has_table(con, "writeup_step"):
        found |= {s for (s,) in con.execute(
            "SELECT DISTINCT k.slug FROM kaggle_team t JOIN kaggle_competition k "
            "ON k.id = t.competition_id WHERE t.id IN (SELECT kaggle_team_id FROM writeup_step)")}
    return sorted(found)


def read(path: Path = FILE) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(rows: Iterable[dict[str, str]], path: Path = FILE) -> None:
    ordered = sorted(rows, key=lambda r: (r["slug"], r["column"], r["category"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(ordered)


def answers(slug: str, rows: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    """The file's answers for one competition, as ``column_categories`` entries (LLM, from the
    data page); a whole-page category is keyed by "the data page"."""
    found: dict[str, dict[str, object]] = {}
    for r in rows:
        if r["slug"] != slug or r["category"] not in INPUT_CATEGORIES:
            continue
        key = r["column"] or "the data page"
        entry = found.setdefault(key, {"categories": [], "source": cc.LLM, "from": cc.PAGE})
        entry["categories"].append(r["category"])  # type: ignore[attr-defined]
    return found


def plain(page: str) -> str:
    return re.sub(r"\s+", " ", cc._page_plain(page)).strip()


def todo(slug: str, page: str, columns: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """What to ask about one competition: its unsorted columns, or (none named) its page."""
    if not page:
        return None
    unsorted = [c for c, e in columns.items() if e.get("source") == cc.UNKNOWN]
    if unsorted:
        return {"competition": slug, "columns": unsorted[:MAX_COLUMNS]}
    if not columns:
        return {"competition": slug, "page": plain(page)[:MAX_PAGE]}
    return None


def prompt(asked: list[dict[str, Any]], about: dict[str, str]) -> str:
    parts = []
    for a in asked:
        head = f"## {a['competition']}: {about.get(a['competition'], '')}"
        if "columns" in a:
            parts.append(f"{head}\nColumns: {', '.join(a['columns'])}")
        else:
            parts.append(f"{head}\nIts data page (it names no column):\n{a['page']}")
    return (
        "Sort the input data of Kaggle competitions into input categories, what kind of data "
        f"each is. Use exactly these categories: {'; '.join(INPUT_CATEGORIES)}.\n"
        "- For a competition with Columns: give each column one category, or leave the column "
        "out when its name and the competition do not say.\n"
        "- For a competition with only its data page: give the categories of the data it "
        "provides, each with the words of the page that show it (copied exactly).\n\n"
        + "\n\n".join(parts)
        + '\n\nAnswer as JSON: {"competitions": [{"competition": "<id>", "columns": '
        '[{"column": "<name>", "category": "<category>"}], "categories": '
        '[{"category": "<category>", "words": "<words of the page>"}]}]}')


def checked(answer: Any, asked: list[dict[str, Any]], model: str) -> list[dict[str, str]]:
    """The answer's rows that hold: a known category, a column that was asked about, words that
    are on the page. Each asked competition gets at least one row, so it is not asked again."""
    by_slug = {a["competition"]: a for a in asked}
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    items = answer.get("competitions", []) if isinstance(answer, dict) else []
    for item in items if isinstance(items, list) else []:
        a = by_slug.get(item.get("competition")) if isinstance(item, dict) else None
        if a is None:
            continue
        slug = a["competition"]
        for c in item.get("columns") or []:
            if (isinstance(c, dict) and c.get("column") in a.get("columns", [])
                    and c.get("category") in INPUT_CATEGORIES):
                rows.append({"slug": slug, "column": c["column"], "category": c["category"],
                             "source": f"llm:{model}", "evidence": "the column's name"})
                seen.add(slug)
        page = a.get("page", "").lower()
        for c in item.get("categories") or []:
            words = str(c.get("words", "")).strip() if isinstance(c, dict) else ""
            if (page and c.get("category") in INPUT_CATEGORIES and len(words) >= 3
                    and words.lower() in page):
                rows.append({"slug": slug, "column": PAGE, "category": c["category"],
                             "source": f"llm:{model}", "evidence": words[:200]})
                seen.add(slug)
    rows += [{"slug": s, "column": PAGE, "category": ASKED, "source": f"llm:{model}",
              "evidence": "asked; no category given"} for s in by_slug if s not in seen]
    return rows


def fill(wanted: list[dict[str, Any]], about: dict[str, str], complete: Callable[[str], str],
         model: str, path: Path = FILE,
         progress: Callable[[int, int], None] = lambda done, total: None) -> int:  # fmt: skip
    """Ask ``complete`` (prompt -> JSON text, ``SCHEMA``) about the competitions in ``wanted``
    not asked before, ``BATCH`` at a time; the file is written after each question, so a stop
    loses one batch at most. Returns the rows added."""
    rows = read(path)
    done = {r["slug"] for r in rows}
    left = [w for w in wanted if w["competition"] not in done]
    added = 0
    for start in range(0, len(left), BATCH):
        asked = left[start:start + BATCH]
        try:
            answer = json.loads(complete(prompt(asked, about)))
        except (ValueError, TypeError):
            continue  # a broken answer: asked again on the next run
        new = checked(answer, asked, model)
        rows += new
        added += len(new)
        write(rows, path)
        progress(min(start + BATCH, len(left)), len(left))
    return added

"""A solution's feature types (user 2026-12-13, ADR 0017): each column its code reads and each
feature it makes gets the gold study's input categories (Payment or transaction, Time, ...).

Rule-based extraction reads the code it fetched (pandas: ``df["col"]``, ``df[["a", "b"]]``,
``df.loc[:, "col"]``; a line ``df["new"] = ...`` makes ``new``):
- a competition column takes the competition's category (``column_categories``: its downloaded
  files, else its saved data page);
- a feature the code makes takes the categories of the columns its line is built from
  (``df["uid_mean"] = df.groupby(["card1", "addr1"])["TransactionAmt"]...``);
- else a rule on its name, else unknown.
LLM extraction then categorises what is left unknown, with the line of code it rests on.

Saved in data/public.db beside the extraction's other findings (``user_data.feature_type``): they
belong to one solution's reading, and go when the solution is taken out of Studied solution."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from kaggle_atlas import column_categories as cc
from kaggle_atlas.feature_study import INPUT_CATEGORIES

COLUMN, BUILT, NAME, UNKNOWN = "competition column", "built from", "its name", "unknown"
MAX_FEATURES = 3_000
QUOTE = 200
_N = r"[A-Za-z_]\w{0,59}"
_Q = r"""['"]"""
# a table read by a quoted name: df["x"], df.loc[:, "x"], df[["a", "b"]]
SUB = re.compile(r"\b(\w+)(?:\.loc)?\[\s*(?:[^\[\]'\"]*,\s*)?" + _Q + "(" + _N + ")" + _Q
                 + r"\s*\]")  # fmt: skip
LIST_SUB = re.compile(r"\b(\w+)(?:\.loc)?\[\s*(?:[^\[\]]*,\s*)?\[([^\[\]]{1,3000})\]\s*\]")
STRING = re.compile(_Q + "(" + _N + ")" + _Q)
MADE = re.compile(r"^\s*(\w+)(?:\.loc\[[^\]]*?,\s*|\[)\s*" + _Q + "(" + _N + ")" + _Q
                  + r"\s*\]\s*=(?!=)(.*)$")  # fmt: skip
GROUPBY = re.compile(r"groupby\(\s*(\[[^\]]*\]|[^)]*)")
FRAME = re.compile(r"^(?:df|data|train|test|tr|te|trn|tst|val|valid|full|all|x|feat|feats|"
                   r"features|merged?|frame|tmp|temp|dt|raw)\w*$", re.I)  # fmt: skip
NOT_FRAME = re.compile(r"param|config|cfg|args|kwargs|environ|setting|hparam|opts?$|json|"
                       r"request|response|header|metric|result|score", re.I)  # fmt: skip


# an aggregation's or a frame's own columns, not data: temp["mean"], counts["index"]
NOT_FEATURES = {"min", "max", "mean", "std", "sum", "count", "median", "var", "size", "first",
                "last", "nunique", "index", "level_0", "values", "skew", "prod"}  # fmt: skip


def _evidence(url: str, line: int) -> str:
    return f"{url}#L{line}" if "github.com" in url and "/blob/" in url else f"{url} line {line}"


def _frames(text: str, columns: dict[str, Any]) -> set[str]:
    """The names of the tables in a file: read by a competition column's name, or named like one
    (``train``, ``df_all``), never a dict of settings."""
    frames = {v for v, name in SUB.findall(text) if name in columns}
    frames |= {v for v, inner in LIST_SUB.findall(text)
               if any(n in columns for n in STRING.findall(inner))}  # fmt: skip
    named = {v for v, _ in SUB.findall(text)} | {v for v, _ in LIST_SUB.findall(text)}
    frames |= {v for v in named if FRAME.match(v)}
    return {v for v in frames if not NOT_FRAME.search(v)}


def _read(part: str, frames: set[str]) -> list[str]:
    names = [n for v, n in SUB.findall(part) if v in frames]
    names += [n for v, inner in LIST_SUB.findall(part) if v in frames
              for n in STRING.findall(inner)]  # fmt: skip
    return [n for n in names if n.lower() not in NOT_FEATURES]


def scan(sources: dict[str, tuple[str, str]], columns: dict[str, Any]) -> list[dict[str, Any]]:
    """Each column and feature the code reads or makes, in the order first seen, with its
    categories, how they were found, the columns it is built from, its file and line."""
    seen: dict[str, dict[str, Any]] = {}
    for _, (text, url) in sources.items():
        frames = _frames(text, columns)
        if not frames:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            made = MADE.match(line)
            names = _read(line, frames)
            if made and made[1] in frames and made[2].lower() not in NOT_FEATURES:
                rhs = made[3]
                built = _read(rhs, frames)
                for group in GROUPBY.findall(rhs):
                    built += STRING.findall(group)
                built += [n for n in STRING.findall(rhs) if n in columns or n in seen]
                built = [b for b in dict.fromkeys(built) if b != made[2]]
                entry = _entry(seen, made[2], url, number, line)
                entry["_from"] = list(dict.fromkeys(entry.get("_from", []) + built))
            for name in names:
                _entry(seen, name, url, number, line)
            if len(seen) >= MAX_FEATURES:
                break
    done: dict[str, dict[str, Any]] = {}
    for name in seen:
        _resolve(name, seen, columns, done, set())
    return [done[name] for name in seen]


def _entry(seen: dict[str, dict[str, Any]], name: str, url: str, number: int,
           line: str) -> dict[str, Any]:  # fmt: skip
    if name not in seen:
        seen[name] = {"feature": name, "evidence": _evidence(url, number),
                      "quote": line.strip()[:QUOTE]}  # fmt: skip
    return seen[name]


def _resolve(name: str, seen: dict[str, dict[str, Any]], columns: dict[str, Any],
             done: dict[str, dict[str, Any]], visiting: set[str]) -> list[str]:  # fmt: skip
    if name in done:
        return list(done[name]["categories"])
    found = seen.get(name, {"feature": name, "evidence": "", "quote": ""})
    row = {k: found[k] for k in ("feature", "evidence", "quote")}
    built = [b for b in found.get("_from", []) if b not in visiting]
    if name in columns:
        row |= {"categories": list(columns[name].get("categories", [])), "how": COLUMN,
                "built_from": []}  # fmt: skip
    else:
        categories: list[str] = []
        for b in built:
            categories += _resolve(b, seen, columns, done, visiting | {name})
        if categories:
            row |= {"categories": cc._unique(categories), "how": BUILT, "built_from": built}
        else:
            guess = cc.of_feature(name, columns)
            known = list(guess.get("categories", []))
            row |= {"categories": known, "how": NAME if known else UNKNOWN,
                    "built_from": list(guess.get("from", [])) if known else []}  # fmt: skip
    if row["how"] != COLUMN and not row["categories"]:
        row["how"] = UNKNOWN
    if name in seen:
        done[name] = row
    return list(row["categories"])


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """How many columns and features per category ("unknown" for those with none); a feature
    built from several categories counts in each."""
    n: Counter[str] = Counter()
    for row in rows:
        n.update(row["categories"] or ["unknown"])
    return dict(n)


def competition_columns(data: Path, competition: str, db: Path, page: str) -> dict[str, Any]:
    """The competition's columns and their categories: its downloaded files' (saved beside
    them, LLM answers included), then the names its saved data page gives."""
    columns: dict[str, Any] = cc.from_page(page, competition, db) if page else {}
    # ticket 89: what the rules left unsorted on the page, sorted once by an LLM (a catalog file)
    from kaggle_atlas import page_categories

    for name, entry in page_categories.answers(competition, _page_rows()).items():
        if name not in columns or columns[name].get("source") == cc.UNKNOWN:
            columns[name] = entry
    columns.update(cc.load(data / competition))
    return columns


_PAGE_ROWS: dict[tuple[str, float], list[dict[str, str]]] = {}


def _page_rows() -> list[dict[str, str]]:
    """catalog/page_categories.csv, read once per version of the file."""
    from kaggle_atlas import page_categories

    path = page_categories.FILE
    key = (str(path), path.stat().st_mtime if path.exists() else 0.0)
    if key not in _PAGE_ROWS:
        _PAGE_ROWS.clear()
        _PAGE_ROWS[key] = page_categories.read(path)
    return _PAGE_ROWS[key]


def prompt(names: list[str], lines: dict[str, str], described: str) -> str:
    shown = "\n".join(f"- {n}: {lines.get(n, '')}" for n in names)
    return (f"Competition: {described}\n\nGive each feature below of a solution's code one "
            "input category, what kind of data it is made from. Use exactly one of: "
            f"{'; '.join(INPUT_CATEGORIES)}; or \"unknown\" when the name and the code do "
            f"not say. Each feature with the line of code it is read from:\n{shown}\n\n"
            'Answer as JSON: {"columns": [{"column": "<name>", "category": "<category>"}]}')


def summary(given: int, asked: int) -> str:
    return f"; {given} of {asked} unknown features typed" if asked else ""

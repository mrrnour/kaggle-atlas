"""Each column of a competition's raw files, and each feature made from them, gets the gold
study's input categories (Time, Application or demographic, Device, ...; ticket 80, ADR 0017).

Where a category comes from, most trusted first:
- **hand-checked**: the gold study names the column (``card1-card6``, ``DeviceType``);
- **rule**: a name rule (``TransactionDT`` -> Time, ``V45`` -> Anonymized features);
- **hand-checked file**: the gold study names the column's file (``bureau`` -> Credit history);
- **LLM**: LLM extraction categorises what is left (ticket 81);
- else **unknown**.

Saved per competition beside its data (``data/<competition>/column_categories.json``): the
columns belong to the competition, not to one solution, and the atlas's own
state is the user's to empty."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from kaggle_atlas.feature_study import INPUT_CATEGORIES

FILE = "column_categories.json"
HAND, RULE, HAND_FILE, LLM, DERIVED, UNKNOWN = (
    "hand-checked", "rule", "hand-checked file", "LLM", "derived", "unknown")  # fmt: skip
SAMPLE = re.compile(r"sample", re.I)


def _sample(stem: str) -> bool:
    """A sample file, or the sample submission by any name Kaggle gave it (generate.SAMPLE:
    random_submission, an old competition's example or benchmark)."""
    from kaggle_atlas.records import SAMPLE as SUBMISSION

    return bool(SAMPLE.search(stem) or SUBMISSION.search(stem))

# name rules: a word of the column's name (split on _ - space and camelCase), in this order
WORDS: list[tuple[str, set[str]]] = [
    ("Time", {"date", "time", "dt", "datetime", "timestamp", "day", "days", "month", "year",
              "hour", "week", "weekday", "minute", "second", "dow"}),
    ("Application or demographic", {"age", "sex", "gender", "income", "education", "family",
                                    "marital", "children", "child", "occupation", "birth",
                                    "employed", "employment", "housing", "race"}),
    ("Location or address", {"addr", "address", "city", "region", "country", "zip", "postal",
                             "lat", "latitude", "lon", "lng", "longitude", "geo", "location",
                             "dist", "distance"}),
    ("Device", {"device", "os", "browser", "platform", "screen", "useragent", "machine",
                "hardware", "firmware", "processor", "cpu", "ram", "display"}),
    ("Network or contact", {"ip", "email", "emaildomain", "phone", "domain", "mail", "url",
                            "contact"}),
    ("Credit history", {"bureau", "overdue", "dpd", "debt", "delinquency", "prev",
                        "previous", "credit_history"}),
    ("Payment or transaction", {"amount", "amt", "price", "payment", "transaction", "card",
                                "currency", "annuity", "credit", "balance", "installment",
                                "product", "productcd"}),
    ("Behaviour or event log", {"click", "event", "session", "visit", "action", "channel",
                                "app", "attributed"}),
    ("Customer or account identity", {"customer", "account", "user", "client", "member",
                                      "uid", "patient"}),
    ("Text", {"text", "comment", "description", "title", "essay", "summary", "prompt"}),
    ("Images", {"image", "img", "jpg", "png", "pixel"}),
]  # fmt: skip
NOT_A_FILE = {"file", "files", "table", "tables", "data", "joined", "from", "with", "for", "all",
              "the", "and", "per", "one", "row", "each", "train", "test"}  # fmt: skip
ANONYMISED = re.compile(r"^(v|c|m|f|x|var|feat|feature|col|attr)_?\d+$", re.I)


def words(name: str) -> list[str]:
    """``TransactionAmt`` -> transaction, amt; ``addr1`` -> addr1, addr."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    found = [w for w in re.split(r"[\W_]+", spaced.lower()) if w]
    return found + [w.rstrip("0123456789") for w in found if w[-1:].isdigit()]


def by_rule(name: str) -> str | None:
    if ANONYMISED.match(name):
        return "Anonymized features"
    said = set(words(name))
    return next((category for category, keys in WORDS if said & keys), None)


def _expand(evidence: str) -> list[str]:
    """The names a gold study's evidence gives: ``card1-card6``, ``M1-M9``, ``id_12-id_38``,
    ``addr1, addr2``."""
    names: list[str] = []
    for token in re.split(r"[,;()]+|\s+", evidence):
        token = token.strip(" .")
        span = re.fullmatch(r"([A-Za-z_]+?)(\d+)-(?:\1)?(\d+)", token)
        if span:
            prefix, first, last = span[1], int(span[2]), int(span[3])
            width = len(span[2])
            names += [f"{prefix}{n:0{width}d}" for n in range(first, last + 1)]
        elif token:
            names.append(token)
    return names


def raw_columns(raw: Path) -> dict[str, list[str]]:
    """Each raw table's columns, by file stem (the sample submission left out)."""
    tables: dict[str, list[str]] = {}
    for path in sorted(raw.glob("*.csv")) + sorted(raw.glob("*.parquet")):
        if _sample(path.stem):
            continue
        try:
            if path.suffix == ".csv":
                tables[path.stem] = list(pd.read_csv(path, nrows=0).columns)
            else:
                import pyarrow.parquet as pq  # type: ignore[import-untyped]

                tables[path.stem] = list(pq.read_schema(path).names)
        except (ValueError, OSError):
            continue
    return tables


def hand_checked(db: Path, competition: str) -> list[tuple[str, str]]:
    """The gold study's (category, evidence) rows for the competition."""
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            return list(con.execute(
                "SELECT category, evidence FROM competition_input WHERE competition_slug = ?",
                (competition,)))  # fmt: skip
    except sqlite3.Error:
        return []


def categorise(raw: Path, competition: str, db: Path) -> dict[str, dict[str, object]]:
    """Every raw column: its categories and where they came from."""
    return categorise_tables(raw_columns(raw), competition, db)


def categorise_tables(tables: dict[str, list[str]], competition: str,
                      db: Path) -> dict[str, dict[str, object]]:  # fmt: skip
    """Each table's columns (by file stem): their categories and where they came from."""
    columns = list(dict.fromkeys(c for cols in tables.values() for c in cols))
    lower = {c.lower(): c for c in columns}
    named: dict[str, list[str]] = {}
    by_file: dict[str, list[str]] = {}
    for category, evidence in hand_checked(db, competition):
        for token in _expand(evidence):
            if token.lower() in lower:
                named.setdefault(lower[token.lower()], []).append(category)
            if len(token) < 3 or token.lower() in NOT_A_FILE:
                continue
            for stem, cols in tables.items():
                if token.lower() in (stem.lower(), *stem.lower().split("_")):
                    for c in cols:
                        by_file.setdefault(c, []).append(category)
    found: dict[str, dict[str, object]] = {}
    for column in columns:
        rule = by_rule(column)
        if column in named:
            found[column] = {"categories": _unique(named[column]), "source": HAND}
        elif rule:
            found[column] = {"categories": [rule], "source": RULE}
        elif column in by_file:
            found[column] = {"categories": _unique(by_file[column]), "source": HAND_FILE}
        else:
            found[column] = {"categories": [], "source": UNKNOWN}
    return found


# user 2026-12-13: a competition's columns without downloading its data, from its saved data page
_IDENT = r"[A-Za-z_][A-Za-z0-9_]{0,39}"
_TICK = re.compile(r"`(" + _IDENT + r")`(?:\s*(?:-|–|to)\s*`(" + _IDENT + r")`)?")
_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(?:\*\*|`|__)?(" + _IDENT
                   + r")\s*:?\s*(?:\*\*|`|__)?\s*(?:[-–:(]|$)", re.M)  # fmt: skip
_ROW = re.compile(r"^\s*\|\s*(?:\*\*|`)?(" + _IDENT + r")(?:\*\*|`)?\s*\|", re.M)
PAGE_WORDS = {"is", "of", "the", "a", "an", "and", "or", "update", "note", "train", "test",
              "none", "true", "false", "nan", "csv", "column", "columns", "name", "description",
              "file", "files", "data", "column_name", "field", "fields", "variable", "feature",
              "features", "target", "important"}  # fmt: skip
PAGE = "data page"


def _page_plain(text: str) -> str:
    """A data page saved as HTML read as markdown: list items, table rows, bold and code."""
    import html

    text = re.sub(r"(?i)<li[^>]*>", "\n- ", text)
    text = re.sub(r"(?i)<tr[^>]*>\s*<t[dh][^>]*>", "\n| ", text)
    text = re.sub(r"(?i)</t[dh]>", " |", text)
    text = re.sub(r"(?i)</?(?:strong|b)>", "**", text)
    text = re.sub(r"(?i)</?code>", "`", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text).replace("\xa0", " ")


def page_columns(text: str) -> list[str]:
    """The column names a competition's data page gives: backticked names (``card1`` - ``card6``
    expanded), list items and table rows that start with a name; file names and words left
    out."""
    text = _page_plain(text)
    files = {f.split(".")[0].lower() for f in re.findall(r"\*\*([^*]+\.\w+)\*\*", text)}
    found: list[tuple[int, list[str]]] = []  # in the page's order
    for match in _TICK.finditer(text):
        first, last = match[1], match[2] or ""
        ranged = last and first[-1:].isdigit() and last[-1:].isdigit()
        found.append((match.start(), _expand(f"{first}-{last}") if ranged else [first]))
    found += [(m.start(), [m[1]]) for m in (*_ITEM.finditer(text), *_ROW.finditer(text))]
    names = [n for _, ns in sorted(found, key=lambda x: x[0]) for n in ns]
    return [n for n in dict.fromkeys(names)
            if n.lower() not in PAGE_WORDS and n.lower() not in files]  # fmt: skip


def from_page(text: str, competition: str, db: Path) -> dict[str, dict[str, object]]:
    """The data page's columns, categorised as raw columns are (hand-checked, then a rule);
    a rule's category says it came from the data page."""
    files = [f for f in re.findall(r"\*\*([^*\s]+\.\w+)\*\*", _page_plain(text))
             if not _sample(f.rsplit(".", 1)[0])]  # its files' names: bureau.csv -> Credit history
    found = categorise_tables({PAGE: page_columns(text)}, competition, db)
    for name in dict.fromkeys(files):
        rule = by_rule(name.split(".")[0])
        if rule and name not in found:
            found[name] = {"categories": [rule], "source": RULE}
    for entry in found.values():
        if entry["source"] == RULE:
            entry["from"] = PAGE
    return found


TRUST = {HAND: "hand-checked", HAND_FILE: "hand-checked", RULE: "rule", LLM: "LLM extraction"}


def competition_types(columns: dict[str, dict[str, Any]],
                      hand: list[tuple[str, str]]) -> list[dict[str, Any]]:  # fmt: skip
    """A competition's feature types: per input category its most trusted source (the gold
    study's rows, then hand-checked columns, then a rule, then LLM extraction) and what it
    rests on (the study's evidence, else the columns), in the study's order."""
    order = list(dict.fromkeys(TRUST.values()))
    best: dict[str, dict[str, Any]] = {}
    for category, evidence in hand:
        best.setdefault(category, {"category": category, "source": "hand-checked",
                                   "columns": []})["columns"].append(evidence)  # fmt: skip
    studied = set(best)
    for column, entry in columns.items():
        source = TRUST.get(str(entry.get("source")), "")
        for category in entry.get("categories", []) if source else []:
            have = best.setdefault(category, {"category": category, "source": source,
                                              "columns": []})  # fmt: skip
            if order.index(source) < order.index(have["source"]):
                have["source"] = source
            if category not in studied:
                have["columns"].append(column)
    rank = {c: i for i, c in enumerate(INPUT_CATEGORIES)}
    return sorted(best.values(), key=lambda t: rank.get(t["category"], len(rank)))


def _unique(categories: list[str]) -> list[str]:
    order = {c: i for i, c in enumerate(INPUT_CATEGORIES)}
    return sorted(set(categories), key=lambda c: order.get(c, len(order)))


def save(folder: Path, competition: str, columns: dict[str, dict[str, object]]) -> Path:
    path = folder / FILE
    path.write_text(json.dumps({"competition": competition, "columns": columns}, indent=1))
    return path


def load(folder: Path) -> dict[str, dict[str, object]]:
    path = folder / FILE
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text()).get("columns", {}))


def ensure(folder: Path, competition: str, db: Path) -> dict[str, dict[str, object]]:
    """The saved categories of ``folder``'s competition (its raw files in ``folder/raw``), made
    when missing or when the raw columns changed; an LLM's answers are kept."""
    saved = load(folder)
    fresh = categorise(folder / "raw", competition, db)
    if saved and set(saved) == set(fresh):
        return saved
    for column, entry in saved.items():  # ticket 81's answers survive a re-made file
        if entry.get("source") == LLM and fresh.get(column, {}).get("source") == UNKNOWN:
            fresh[column] = entry
    save(folder, competition, fresh)
    return fresh


def of_feature(name: str, columns: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A feature's categories: a raw column's own; else its sources', guessed from its name
    (``card1_addr1`` -> card1 and addr1; ``D1n`` -> D1); else a rule on its name."""
    if name in columns:
        return columns[name]
    lower = {c.lower(): c for c in columns}
    parts = re.split(r"[\W_]+", name)
    sources = [lower[p.lower()] for p in parts if p.lower() in lower]
    joined = [lower[k] for k in lower if "_" in k and k in name.lower()]  # P_emaildomain_bin
    sources = list(dict.fromkeys(sorted(joined, key=len, reverse=True) + sources))
    if not sources:  # D1n, TransactionAmt_log: the longest raw name it starts with
        start = [c for k, c in lower.items() if name.lower().startswith(k) and len(k) > 1]
        sources = sorted(start, key=len, reverse=True)[:1]
    if sources:
        categories = [c for s in sources for c in columns[s]["categories"]]
        return {"categories": _unique(categories), "source": DERIVED, "from": sources}
    rule = by_rule(name)
    return {"categories": [rule] if rule else [], "source": RULE if rule else UNKNOWN}


# ticket 81: LLM extraction categorises what the rules left unknown, once per competition
SCHEMA = {"type": "object", "properties": {"columns": {"type": "array", "items": {
    "type": "object", "properties": {"column": {"type": "string"},
                                     "category": {"type": "string"}},
    "required": ["column", "category"]}}}, "required": ["columns"]}  # fmt: skip
ASKED = 200  # unknown columns per question


def about(db: Path, competition: str) -> str:
    """The competition's title and subtitle, for the LLM."""
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as con:
            row = con.execute("SELECT title, subtitle FROM kaggle_competition WHERE slug = ?",
                              (competition,)).fetchone()  # fmt: skip
    except sqlite3.Error:
        row = None
    return " - ".join(str(x) for x in row if x) if row else competition


def prompt(columns: list[str], values: dict[str, list[str]], described: str) -> str:
    shown = "\n".join(f"- {c}: {', '.join(values.get(c, [])[:3])}" for c in columns)
    return (f"Competition: {described}\n\nGive each column below one input category, what "
            f"kind of data it is. Use exactly one of: {'; '.join(INPUT_CATEGORIES)}; or "
            "\"unknown\" when the name and values do not say. Each column with three of its "
            f"values:\n{shown}\n\nAnswer as JSON: "
            '{"columns": [{"column": "<name>", "category": "<category>"}]}')


def _values(raw: Path, columns: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sorted(raw.glob("*.csv")):
        if _sample(path.stem):
            continue
        try:
            head = pd.read_csv(path, nrows=50, dtype=str, low_memory=False)
        except (ValueError, OSError):
            continue
        for c in columns:
            if c in head.columns and c not in found:
                found[c] = list(head[c].dropna().unique()[:3])
    return found


def fill(folder: Path, competition: str, db: Path, complete: Any) -> int:
    """Ask ``complete`` (an LLM: prompt -> JSON text) for the columns still unknown; save its
    answers marked LLM (a hand-checked or rule category is never asked about). Returns how
    many columns it categorised."""
    columns = ensure(folder, competition, db)
    unknown = [c for c, e in columns.items() if e["source"] == UNKNOWN]
    if not unknown:
        return 0
    values, described = _values(folder / "raw", unknown), about(db, competition)
    answers = ask(unknown, lambda asked: prompt(asked, values, described), complete)
    for column, category in answers.items():
        columns[column] = {"categories": [category], "source": LLM}
    save(folder, competition, columns)
    return len(answers)


def ask(names: list[str], prompt_of: Any, complete: Any) -> dict[str, str]:
    """Ask ``complete`` about ``names``, ``ASKED`` at a time (``prompt_of(asked)`` -> prompt):
    each name's category, only one of the gold study's and only for a name asked about."""
    found: dict[str, str] = {}
    for start in range(0, len(names), ASKED):
        asked = names[start:start + ASKED]
        try:
            answer = json.loads(complete(prompt_of(asked)))
        except (ValueError, TypeError):
            continue
        for item in answer.get("columns", []) if isinstance(answer, dict) else []:
            name, category = item.get("column"), item.get("category")
            if name in asked and category in INPUT_CATEGORIES:
                found[name] = category
    return found


def unknown_note(columns: dict[str, dict[str, object]]) -> str:
    """"unknown: n columns, categorised by LLM extraction" while any is left, else ""."""
    n = sum(1 for e in columns.values() if e["source"] == UNKNOWN)
    return f"unknown: {n} columns, categorised by LLM extraction" if n else ""

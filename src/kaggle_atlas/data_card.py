"""A competition's data card on the insights page (user 2026-12-07: "where are the details, like
imbalance, target, size of data, data samples: raw input, after feature engineering, and output
sample?").

Facts come from the dataset profile, else the saved data page, else they say what is missing.
Samples come only from data downloaded under ``data/<slug>/raw``. Those files are untrusted: each
is read by pandas in an isolated interpreter (``python -I``), never imported or run, and only
a few rows of a few columns leave it. The samples are cached in ``build/samples.json``; like
the data, they are never committed (Kaggle's rules).
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

Json = dict[str, Any]

TEMPLATE = Path(__file__).resolve().parent / "slim" / "template"
# of the data page's own description: user 2026-12-22, at most the atlas's quote cap
# (state.QUOTE_CHARS), the ellipsis in it; the panel shows our summary in its place when there is one
EXCERPT_CHARS = 160
SAMPLE_ROWS = 5
SAMPLE_COLUMNS = 12
CELL_CHARS = 40
FE_ROWS = 2_000  # the training rows the feature steps run on
FE_SECONDS = 30  # the feature steps must finish in this, else the page says how to run them
READ_SECONDS = 120
SAMPLES_VERSION = 3  # bump to rebuild every cached sample
SMOKE_NOTE = "run `python train.py --smoke` in its generated project to see it"
NOT_WORDS = {"is", "of", "the", "a", "an", "column", "variable", "value", "values", "for", "to",
             "per", "in", "and", "or", "on", "by", "as", "that", "which", "with"}

_SIZE = re.compile(r"\b\d+(?:\.\d+)?\s?[KMGT]B\b")
_FILE = re.compile(r"^\s*[-*]\s+\*\*(.+?)\*\*\s*[-–:]?\s*(.*)$")
_NAME = r"([A-Za-z_][\w.]*)"  # a column name, never a phrase
_PAGE_TARGET = (re.compile(r"\btarget(?: column| variable)?(?: is| called| named)?\s*`"
                           + _NAME + "`", re.I),
                re.compile(r"\bpredict(?:ing)? (?:the |a )?`" + _NAME + "`", re.I),
                re.compile(r"\(with ([A-Z][A-Z_0-9]+)\)"))  # fmt: skip
_PROFILE_TARGET = re.compile(r"\btarget\s+`?([A-Za-z_][\w.]*)`?", re.I)
_PAGE_ID = (re.compile(r"\bjoined\s+(?:by|on)\s+`(\w+)`", re.I),
            re.compile(r"`(\w+)`\s*(?:is|-|:)\s*(?:a |the )?(?:unique )?id\b", re.I))  # fmt: skip
_TIME = re.compile(r"^`?([A-Za-z_]\w*)`?\s+(?:is|column|gives|counts|holds)\b")


def _first(patterns: tuple[re.Pattern[str], ...], text: str) -> str:
    for pattern in patterns:
        for found in pattern.finditer(text):
            if found.group(1).lower() not in NOT_WORDS:
                return found.group(1)
    return ""


def _number(value: str | None) -> int | None:
    try:
        return int(float(value)) if value else None
    except ValueError:
        return None


def page_files(text: str) -> list[Json]:
    """The files a data page lists (a bold name with a dot), each with its note and size."""
    found, seen = [], set()
    for line in text.splitlines():
        match = _FILE.match(line)
        if not match or "." not in match.group(1) or match.group(1) in seen:
            continue
        seen.add(match.group(1))
        size = _SIZE.search(match.group(2))
        found.append({"name": match.group(1), "note": match.group(2).strip(),
                      "size": size.group(0) if size else ""})  # fmt: skip
    return found


def _plain(text: str) -> str:
    """Markdown marks dropped, their words kept: links, code, bold, italics, strike-through."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [words](url), images too
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(\*\*|__|~~)(.+?)\1", r"\2", text)
    return re.sub(r"(?<!\w)([*_])(\S(?:[^*_]*?\S)?)\1(?!\w)", r"\2", text)


def excerpt(text: str, limit: int = EXCERPT_CHARS) -> str:
    """The page's own words, without its headings, cut at a word near ``limit``."""
    words = " ".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    words = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", " ", words)  # some pages are saved as HTML
    words = html.unescape(re.sub(r"<[^>]*>", " ", words))
    words = _plain(words)
    words = re.sub(r"\s+", " ", words).strip()
    if len(words) <= limit:
        return words
    return words[:limit - 1].rsplit(" ", 1)[0] + "…"


def data_facts(page: str, profile: dict[str, str], tags: dict[str, list[str]]) -> Json:
    """What the page can say about a competition's data, each with where it comes from."""
    output = profile.get("output", "")
    column = _first((_PROFILE_TARGET,), output)
    if column:
        target = {"column": column, "what": output, "from": "dataset profile"}
    elif (column := _first(_PAGE_TARGET, page)):
        target = {"column": column, "what": output, "from": "the data page"}
    else:
        target = {"column": "", "what": output, "from": "see the data page"}
    share = profile.get("minority_share")
    stated = profile.get("imbalance", "")
    if share and _number(share) is not None:
        imbalance = {"value": f"minority {float(share) * 100:.1f}%", "from": "dataset profile"}
    elif stated and stated != "not stated":
        imbalance = {"value": stated, "from": "dataset profile"}
    elif tags.get("imbalance"):
        imbalance = {"value": tags["imbalance"][0], "from": "tag"}
    else:
        imbalance = {"value": "not known", "from": ""}
    time = _TIME.match(profile.get("time", ""))
    id_column = _first(_PAGE_ID, page)

    def measured(field: str) -> Json:
        value = _number(profile.get(field))
        return {"value": value, "from": "dataset profile" if value else "not measured"}

    return {"target": target, "rows": measured("rows_count"), "features": measured("columns_count"),
            "imbalance": imbalance,
            "id_column": {"column": id_column, "from": "the data page" if id_column else ""},
            "time_column": {"column": time.group(1) if time else "",
                            "from": "dataset profile" if time else ""},
            "files": page_files(page), "excerpt": excerpt(page)}  # fmt: skip


# --- samples, read from the untrusted data in an isolated interpreter ---

"""Ticket 141 (user 2026-12-23, "do it now, for both the public and the private version"): the
page's data in files under 50 MB each, loaded by the page.

The competitions (what grows with Meta Kaggle) and the switches' undo (the local page's
TaeyanG4 undo is most of its data) go in numbered part files beside the page,
``<page stem>.data/part-NN.js``, each a script that hands its place and keys to the page
(``ATLAS_PARTS.push(["competitions", {...}]);``). The page loads them with plain script elements
before its own code, so it works opened from disk, through the app and on GitHub Pages, and
every read of ``D`` stays as it was. ``read`` gives a written page's data back whole, parts
joined."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

PART_BYTES = 8 * 2**20  # a part's size, far under GitHub's 50 MB warning
# what goes in parts: the competitions, and the switches' undo (the local page's TaeyanG4 undo is
# most of its data); each a dict, split by its keys
PLACES = ("competitions", "t4_switch.undo", "t4_switch.ks_undo", "gold_switch.undo",
          "ks_switch.undo")
PREFIX, SUFFIX = "ATLAS_PARTS.push(", ");\n"
PAGE_DATA = re.compile(r'<script id="data" type="application/json">(.*?)</script>', re.S)


def folder(page: Path) -> Path:
    """The folder of a page's parts: build/insights.html's is build/insights.data."""
    return page.with_name(page.stem + ".data")


def _holder(data: dict[str, Any], place: str) -> tuple[dict[str, Any] | None, str]:
    *path, key = place.split(".")
    at: Any = data
    for name in path:
        at = at.get(name) if isinstance(at, dict) else None
    return (at if isinstance(at, dict) else None), key


def write(page: Path, data: dict[str, Any], limit: int = PART_BYTES,
          places: tuple[str, ...] = PLACES) -> list[str]:  # fmt: skip
    """Each place of ``data`` (a non-empty dict) taken out of it and written in parts of about
    ``limit`` bytes, split by its keys in their order (a key is never cut, so one larger than
    ``limit`` is a part alone), the old parts removed; the parts' paths from the page's folder
    (what the page's data lists as ``parts``)."""
    target = folder(page)
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("part-*.js"):
        old.unlink()
    names: list[str] = []
    for place in places:
        holder, key = _holder(data, place)
        if holder is None or not isinstance(holder.get(key), dict) or not holder[key]:
            continue
        groups: list[list[str]] = [[]]
        size = 0
        for name, value in holder.pop(key).items():
            item = f"{json.dumps(name, ensure_ascii=False)}:{json.dumps(value, ensure_ascii=False)}"
            if groups[-1] and size + len(item.encode()) > limit:
                groups.append([])
                size = 0
            groups[-1].append(item)
            size += len(item.encode()) + 1
        for items in groups:
            name = f"part-{len(names):02d}.js"
            text = f"{PREFIX}[{json.dumps(place)}, {{{','.join(items)}}}]{SUFFIX}"
            (target / name).write_text(text, encoding="utf-8")
            names.append(f"{target.name}/{name}")
    return names


def sources(page: Path, names: list[str]) -> list[str]:
    """The parts' script sources: each with a hash of its content, so a browser never keeps an
    old part with a new page."""
    return [f"{name}?v={hashlib.sha1((page.parent / name).read_bytes()).hexdigest()[:10]}"
            for name in names]  # fmt: skip


def _part(path: Path) -> tuple[str, dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if not (text.startswith(PREFIX) and text.endswith(SUFFIX)):
        raise ValueError(f"{path} is not a part of the page's data")
    place, keys = json.loads(text[len(PREFIX):-len(SUFFIX)])
    return str(place), dict(keys)


def read(page: Path) -> dict[str, Any]:
    """A written page's data, its parts joined back in place (an old page, its data inline: as
    it is); {} for a page without data."""
    found = PAGE_DATA.search(page.read_text(encoding="utf-8"))
    if not found:
        return {}
    data: dict[str, Any] = json.loads(found.group(1))
    for name in data.get("parts") or []:
        place, keys = _part(page.parent / name)
        *path, key = place.split(".")
        at = data
        for step in path:
            at = at.setdefault(step, {})
        at.setdefault(key, {}).update(keys)
    return data

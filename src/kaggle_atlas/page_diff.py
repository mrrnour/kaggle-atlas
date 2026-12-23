"""What the page undoes for a switch in Settings (user 2026-12-21; ticket 138: split out of
``kaggle_solutions``, since the gold switch uses it too): the difference between two builds'
page data, small enough to keep one per switch position."""

from __future__ import annotations

import json
from typing import Any

Json = dict[str, Any]


def _runs(on: list[Any], off: list[Any]) -> list[Any]:
    """``off`` as stretches of ``on`` (``[start, end]``) and new items (``{"v": items}``)."""
    import difflib

    same = difflib.SequenceMatcher(None, [json.dumps(x) for x in on],
                                   [json.dumps(x) for x in off], autojunk=False)  # fmt: skip
    return [[i1, i2] if tag == "equal" else {"v": off[j1:j2]}
            for tag, i1, i2, j1, j2 in same.get_opcodes() if tag == "equal" or j2 > j1]  # fmt: skip


def difference(on: Any, off: Any) -> Json | None:
    """What turns ``on`` into ``off`` (both plain JSON), None when they are equal; the page's
    ``undo`` applies it. ``{"set": value}`` replaces; ``{"del": keys, "put": values, "in": {key:
    difference}}`` changes an object in place, and its ``order`` (``off``'s keys) when they would
    end in another order (the page draws some objects in their order); ``{"keep": {id:
    difference or None}}`` keeps those items of a list of solutions; ``{"seq": runs}`` makes any
    other list from stretches of it and new items (``_runs``), when that is shorter. Small: the
    page holds one per switch position, and a whole object or list each time made it 337 MB."""
    if on == off and (not isinstance(on, dict) or list(on) == list(off)):
        return None if json.dumps(on) == json.dumps(off) else {"set": off}
    if isinstance(on, dict) and isinstance(off, dict):
        after = [k for k in on if k in off] + [k for k in off if k not in on]
        inner = {k: difference(on[k], off[k]) for k in on if k in off}
        made = {"del": [k for k in on if k not in off],
                "put": {k: v for k, v in off.items() if k not in on},
                "in": {k: d for k, d in inner.items() if d}}  # fmt: skip
        return made | ({"order": list(off)} if after != list(off) else {})
    if isinstance(on, list) and isinstance(off, list) and off:
        by_id = {x["id"]: x for x in on if isinstance(x, dict) and "id" in x}
        ids = [x.get("id") if isinstance(x, dict) else None for x in off]
        if len(by_id) == len(on) and [i for i in by_id if i in set(ids)] == ids:
            return {"keep": {str(x["id"]): difference(by_id[x["id"]], x) for x in off}}
        if on:
            runs = {"seq": _runs(on, off)}
            if len(json.dumps(runs)) < len(json.dumps(off)):
                return runs
    return {"set": off}

"""Ticket 141: the page's data in files under 50 MB each, loaded by the page (both pages: the
local build/insights.html and the public build/insights.public.html)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from kaggle_atlas import insights, page_parts


def _competitions(n: int, size: int) -> dict:
    return {f"comp-{i:02d}": {"slug": f"comp-{i:02d}", "solutions": [{"id": f"s{i}",
            "how": "é" * size}]} for i in range(n)}  # fmt: skip


def _written(page: Path, data: dict, limit: int = page_parts.PART_BYTES) -> dict:
    """``data`` written as the build writes it (its parts, then the page); the page's data."""
    data = json.loads(json.dumps(data))
    data["parts"] = page_parts.write(page, data, limit=limit)
    # the public page (the public copy has no study): the parts are the same on both
    page.write_text(insights.render(data, script="", public=True,
                                    parts=page_parts.sources(page, data["parts"])))  # fmt: skip
    return data


def test_the_competitions_go_in_parts_under_the_limit_in_their_order(tmp_path: Path) -> None:
    comps = _competitions(10, 300)
    page = tmp_path / "insights.html"
    inline = _written(page, {"title": "t", "competitions": comps}, limit=1000)
    assert "competitions" not in inline and len(inline["parts"]) > 1
    assert all(n.startswith("insights.data/part-") for n in inline["parts"])
    for path in (tmp_path / "insights.data").iterdir():
        assert path.stat().st_size < 1000 + 700  # one competition can pass the limit, alone
    data = page_parts.read(page)
    assert list(data["competitions"]) == list(comps) and data["competitions"] == comps


def test_the_switches_undo_goes_in_parts_too_and_comes_back_in_place(tmp_path: Path) -> None:
    """The local page's switches (TaeyanG4: most of its data) are split as the competitions."""
    data = {"title": "t", "competitions": _competitions(2, 10),
            "t4_switch": {"on": True, "undo": {"1": {"x": "a" * 500}, "2": {"y": 2}}},
            "gold_switch": {"on": True, "undo": {}}}  # fmt: skip
    page = tmp_path / "insights.html"
    inline = _written(page, data, limit=200)
    assert inline["t4_switch"] == {"on": True} and inline["gold_switch"]["undo"] == {}
    assert page_parts.read(page) == {**data, "parts": inline["parts"]}


def test_a_new_build_leaves_no_part_of_the_old_one(tmp_path: Path) -> None:
    page = tmp_path / "insights.public.html"
    _written(page, {"competitions": _competitions(10, 300)}, limit=1000)
    inline = _written(page, {"competitions": _competitions(1, 10)}, limit=1000)
    assert sorted(p.name for p in (tmp_path / "insights.public.data").iterdir()) == ["part-00.js"]
    assert inline["parts"] == ["insights.public.data/part-00.js"]


def test_the_page_loads_its_parts_before_its_code_and_says_when_one_is_missing() -> None:
    page = insights.render({"title": "t", "parts": ["insights.data/part-00.js"]}, script="",
                           public=True, parts=["insights.data/part-00.js?v=abc"])  # fmt: skip
    tags = page.index('<script src="insights.data/part-00.js?v=abc" charset="utf-8"></script>')
    assert page.index("window.ATLAS_PARTS = [];") < tags < page.index("const D = JSON.parse(")
    assert "at[last] = Object.assign(at[last] || {}, part)" in page and "did not load" in page
    # an old page (no parts) reads as it did
    assert "<script src=" not in insights.render({"title": "t"}, script="", public=True)


def test_an_old_page_with_its_data_inline_reads_as_before(tmp_path: Path) -> None:
    page = tmp_path / "insights.html"
    page.write_text(insights.render({"title": "t", "competitions": {"a": {"slug": "a"}}}, "",
                                    public=True))  # fmt: skip
    assert page_parts.read(page)["competitions"] == {"a": {"slug": "a"}}


def test_a_part_file_is_a_script_that_hands_its_place_and_keys_to_the_page(tmp_path: Path) -> None:
    page = tmp_path / "insights.html"
    page_parts.write(page, {"competitions": {"a": {"slug": "a", "t": "</script>"}}})
    text = (tmp_path / "insights.data" / "part-00.js").read_text(encoding="utf-8")
    assert re.fullmatch(r"ATLAS_PARTS\.push\((.*)\);\n", text, re.S)
    assert json.loads(text[len("ATLAS_PARTS.push("):-3]) == [
        "competitions", {"a": {"slug": "a", "t": "</script>"}}]

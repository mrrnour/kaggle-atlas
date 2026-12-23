"""catalog/tags.yml, the one tag rules file (ADR-0014): each loader asks for its section here.

A file without the ``competition`` key is read whole, in the shape the old per-purpose files had,
so a test can still hand a loader a small file of its own.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

TAGS = Path(__file__).resolve().parents[2] / "catalog" / "tags.yml"
TECHNIQUE_MODULES = TAGS.parent / "technique_modules.yml"  # ticket 138: from generate
# competition groups that are not shape groups: their rules are of another kind
NOT_SHAPE = frozenset({"domain", "task_class", "input_data"})
SOLUTION_NOT_SHAPE = frozenset({"techniques", "model_family", "algorithm"})


_PARSED: dict[Path, tuple[int, Any]] = {}  # path -> (its mtime_ns, the parsed file)


def _read(path: Path) -> Any:
    """The parsed file, parsed once per change (2026-12-12: /api/user parsed tags.yml 82 times,
    9 s); each caller gets its own copy, so a change to it never reaches the next."""
    stamp = path.stat().st_mtime_ns
    cached = _PARSED.get(path)
    if cached is None or cached[0] != stamp:
        cached = (stamp, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        _PARSED[path] = cached
    return copy.deepcopy(cached[1])


def _whole(data: Any) -> bool:
    return not (isinstance(data, dict) and "competition" in data)


def taxonomy(path: Path = TAGS) -> dict[str, Any]:
    """The shape groups, as ``{"groups": {name: spec}}``; a solution group has level solution."""
    data = _read(path)
    if _whole(data):
        return data  # type: ignore[no-any-return]
    groups: dict[str, Any] = {}
    for name, spec in data["competition"].items():
        if name not in NOT_SHAPE:
            groups[name] = {k: v for k, v in spec.items() if k != "describe"}
    for name, spec in data["solution"].items():
        if name not in SOLUTION_NOT_SHAPE:
            rules = {k: v for k, v in spec.items() if k != "describe"}
            groups[name] = {"level": "solution", **rules}
    return {"groups": groups}


def domains(path: Path = TAGS) -> dict[str, Any]:
    """``{"subjects": ..., "titles": ...}``: Kaggle subject paths, then title rules."""
    data = _read(path)
    if _whole(data):
        return data  # type: ignore[no-any-return]
    rule = data["competition"]["domain"]
    return {"subjects": rule["kaggle_subjects"], "titles": rule["title_rules"]}


def techniques(path: Path = TAGS) -> dict[str, Any]:
    """``{technique: {"ids": [...], "text": [...], "kind": ...}}``."""
    data = _read(path)
    if _whole(data):
        return data  # type: ignore[no-any-return]
    return dict(data["solution"]["techniques"])


def technique_kinds(path: Path = TAGS) -> dict[str, str]:
    """Each technique's kind (ML model, Validation, ...), keyed in lower case."""
    return {name.lower(): spec.get("kind", "Other") for name, spec in techniques(path).items()}


def write_up_sources(path: Path = TAGS) -> dict[str, Any]:
    """The secondary step datasets: ``{"sources", "licences", "stages"}``."""
    data = _read(path)
    return data if _whole(data) else data["write_up_sources"]  # type: ignore[no-any-return]


def tag_text(path: Path = TAGS) -> dict[str, Any]:
    """``{group: {tag: {"description", "aliases"}}}`` for free-text suggestions."""
    data = _read(path)
    if _whole(data):
        return data  # type: ignore[no-any-return]
    return {name: spec["describe"] for side in ("competition", "solution")
            for name, spec in data[side].items() if spec.get("describe")}  # fmt: skip


def reviews(path: Path = TAGS) -> list[dict[str, str]]:
    """A reviewer's ties of a verbatim quote to a tag."""
    data = _read(path)
    found = data.get("reviews") if isinstance(data, dict) else None
    return list(found or [])


def technique_table(path: Path = TECHNIQUE_MODULES) -> dict[str, tuple[str, str]]:
    """Technique -> (module, role), from the one table (grilling decisions 12 and 13)."""
    table: dict[str, dict[str, list[str]]] = yaml.safe_load(path.read_text())
    return {
        name: (module, role)
        for module, roles in table.items()
        for role, names in roles.items()
        for name in names
    }

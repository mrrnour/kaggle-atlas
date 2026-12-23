"""The tag classes, one definition (ticket 129, user 2026-12-16: "whatever is in the filter as a
class of tags should match the knowledge graph").

Each class has one name and one place in one order, and the filter panel, the layered graph, the
Sankey graph and the tag map read them from here (the page gets them as ``tag_classes``). Their
members are the values its tag group holds after ``insights.one_source``, and the page reads them
for the filter and for every graph with the same function (``classValues``), so a class means the
same thing everywhere.

The order is the graphs': what the competition is, its data, then a solution's steps in pipeline
order. ``main`` classes are open in the filter panel; the rest are under "More tag classes", in
this order. Kind of data says what the files are (formats only); whether the records are ordered
in time is its own class, Time-ordered (ADR 0022).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

COMPETITION, SOLUTION = "competition", "solution"
TIME_ORDERED, NOT_TIME_ORDERED = "Time-ordered", "Not shown as time-ordered"
# the Kind of data values: formats only (ADR 0022)
KINDS_OF_DATA = ("Tabular", "Images", "Text", "Audio", "Video", "Arrays and binary files")
# an older kind of data, as the format it is; None: not a format (time order is its own class)
OLD_KINDS: dict[str, str | None] = {
    "Time series": None, "Relational tables": "Tabular", "Binary files": "Arrays and binary files",
    "Binary-file": "Arrays and binary files"}  # fmt: skip


@dataclass(frozen=True)
class TagClass:
    """A class of tags: ``key`` is its tag group (a competition's ``tags``, a solution's
    ``tagged``) and the graphs' name for it; ``box`` the filter box (the page's F) and ``link``
    the box's parameter in a page link; ``of``: whose class it is. ``in_box``: the box its values
    are picked in when it has none of its own (user 2026-12-17: the variants are listed under their
    ML algorithm in the ML algorithm box); its ``box`` and ``link`` still read an old link.
    ``in_filters``: False keeps its tags on the page but gives it no box in the filters and none
    of its tags in Find tags (user 2026-12-19: Entity)."""

    key: str
    label: str
    of: str
    box: str
    link: str
    main: bool = False
    in_box: str = ""
    in_filters: bool = True


def _c(key: str, label: str, box: str = "", link: str = "", main: bool = False,
       in_filters: bool = True) -> TagClass:  # fmt: skip
    return TagClass(key, label, COMPETITION, box or key, link or box or key, main,
                    in_filters=in_filters)  # fmt: skip


def _s(key: str, label: str, box: str = "", link: str = "", main: bool = False,
       in_box: str = "") -> TagClass:  # fmt: skip
    return TagClass(key, label, SOLUTION, box or key, link or box or key, main, in_box)


CLASSES: tuple[TagClass, ...] = (
    _c("domain", "Domain", "domain", "dom", main=True),
    _c("task", "Task", main=True),
    _c("input_data", "Kind of data", "kind", main=True),
    _c("time", "Time-ordered", main=True),
    _c("signal", "Signal kind", "sig"),
    _c("data_structure", "Data structure"),
    _c("entity", "Entity", in_filters=False),  # user 2026-12-19: "useless" as a filter
    _c("rows", "Rows"),
    _c("size", "Data size", main=True),
    _c("imbalance", "Imbalance", "imb", main=True),
    _c("shift", "Shift"),
    _c("labels", "Labels"),
    _c("features", "Features"),
    _c("constraints", "Constraints"),
    _c("compute", "Compute"),
    _c("compute_tier", "Compute tier"),
    _s("feature_type", "Feature type", "input", "inp"),
    _s("data_loading", "Data loading and cleaning"),
    _s("sampling", "Sampling method"),
    _s("feature_engineering", "Feature engineering", "fet", main=True),
    _s("signal_form", "Signal form", "sform"),
    _s("model_family", "Model family", "family", "fam", main=True),
    _s("ml_model", "ML algorithm", "ml", main=True),
    # user 2026-12-17: Model family → ML algorithm → Variant (LightGBM, XGBoost, ResNet, DeBERTa…)
    _s("algorithm", "Variant", "impl", main=True, in_box="ml"),
    _s("training", "Training and tuning"),
    _s("validation", "Validation", "validation", "val", main=True),
    _s("metric", "Metrics"),
    _s("ensembling", "Ensembling and post-processing", "method", "ens", main=True),
    _s("run_time", "Run time"),
    _s("output", "Output"),
    _s("field", "Field or broad approach"),
)
BY_KEY = {c.key: c for c in CLASSES}


def label(key: str) -> str:
    """A class's one name; a group that is no class, by its key."""
    found = BY_KEY.get(key)
    return found.label if found else key.replace("_", " ").capitalize()


def page_classes() -> list[dict[str, Any]]:
    """The classes as the page reads them (``D.tag_classes``)."""
    return [asdict(c) for c in CLASSES]


def kinds_of_data(kinds: list[str] | tuple[str, ...]) -> list[str]:
    """Kinds of data as formats only, in their order, each once: an older kind as its format
    (Relational tables are Tabular, Binary files Arrays and binary files), Time series dropped
    (time order is the Time-ordered class)."""
    out: list[str] = []
    for kind in kinds:
        kind = kind.strip()
        found = OLD_KINDS.get(kind, kind) if kind else None
        if found and found not in out:
            out.append(found)
    return out

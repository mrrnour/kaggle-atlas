"""Shape tags: the controlled vocabulary of catalog/tags.yml applied to stored facts.

A shape tag is written only when a fixed rule of the taxonomy ties a stated value to it
(ADR-0008). The stated values are gold fields of the study, hand-checked there, so a tag
is the same fact in the controlled vocabulary: ``confidence = gold``, rankable, with the
rule and value as its evidence (ADR-0008, amendment of 2026-12-04).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from dataclasses import field as default
from pathlib import Path
from typing import Any

from kaggle_atlas import tag_rules

DEFAULT_TAXONOMY = tag_rules.TAGS  # catalog/tags.yml (ADR-0014)
EXTRACTED_BY = "kaggle_atlas.shape"
GOLD_EXTRACTOR = "kaggle_atlas.gold"  # the study tags written by the gold migration
COMPETITION_FIELDS = ("task", "metric")  # matched whole
LIST_FIELDS = ("data_types",)  # split on "; "
PROFILE_FIELDS = ("code_competition",)  # dataset_profile fields of the gold layer


@dataclass(frozen=True)
class Group:
    """One shape group: its tags, its rules and, for rows, its numeric tiers."""

    name: str
    tags: tuple[str, ...]
    rules: dict[str, dict[str, str]]
    tiers: dict[str, float]
    imbalanced_below: float | None = None
    text: dict[str, tuple[str, ...]] = default(default_factory=dict)  # tag -> patterns
    unless: dict[str, tuple[str, ...]] = default(default_factory=dict)  # tag -> tags
    counts: tuple[str, ...] = ()  # rows: number patterns
    metric_name: dict[str, tuple[str, ...]] = default(default_factory=dict)  # tag -> patterns
    level: str = "competition"  # or "solution": a tag of a solution, not of its competition


def load_taxonomy(path: Path = DEFAULT_TAXONOMY) -> dict[str, Group]:
    """The shape groups of the taxonomy, in file order."""
    data: dict[str, Any] = tag_rules.taxonomy(path)
    return {
        name: Group(
            name=name,
            tags=tuple(spec["tags"]),
            rules={field: dict(values) for field, values in (spec.get("from") or {}).items()},
            tiers={tag: float(bound) for tag, bound in (spec.get("tiers") or {}).items()},
            imbalanced_below=spec.get("imbalanced_below"),
            text={t: tuple(p) for t, p in (spec.get("text") or {}).items()},
            unless={t: tuple(p) for t, p in (spec.get("unless") or {}).items()},
            counts=tuple(spec.get("counts") or ()),
            metric_name={t: tuple(p) for t, p in (spec.get("metric_name") or {}).items()},
            level=spec.get("level", "competition"),
        )
        for name, spec in data["groups"].items()
    }


def _stated_values(con: sqlite3.Connection, slug: str, field: str) -> list[str]:
    if field in COMPETITION_FIELDS or field in LIST_FIELDS:
        (value,) = con.execute(
            f"SELECT {field} FROM competition WHERE slug = ?", (slug,)
        ).fetchone()
        if field in LIST_FIELDS:
            return [v.strip() for v in (value or "").split(";") if v.strip()]
        return [value] if value else []
    if field in PROFILE_FIELDS:
        return [v for (v,) in con.execute(
            "SELECT value FROM dataset_profile WHERE competition_slug = ? AND field = ? "
            "AND confidence = 'gold' ORDER BY id", (slug, field)) if v]  # fmt: skip
    if field == "study_tag":
        return [
            name
            for (name,) in con.execute(
                "SELECT t.name FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
                "WHERE c.competition_slug = ? AND c.extracted_by = ? ORDER BY c.id",
                (slug, GOLD_EXTRACTOR),
            )
        ]
    raise ValueError(f"taxonomy: unknown field {field!r} in a rule")


def tag_shapes(con: sqlite3.Connection, taxonomy: dict[str, Group], source_id: str) -> int:
    """Write the shape tags every rule supports; return how many were written."""
    for group in taxonomy.values():
        for tag in group.tags:
            con.execute(
                "INSERT OR IGNORE INTO tag (name, tag_group, source_id, confidence, extracted_by)"
                " VALUES (?, ?, ?, 'gold', ?)",
                (tag, group.name, source_id, EXTRACTED_BY),
            )
    written = 0
    # the study's competitions carry hand-set facts: they write no tag (ADR-0014)
    slugs = [s for (s,) in con.execute(
        "SELECT slug FROM competition WHERE confidence != 'gold' ORDER BY slug")]
    for slug in slugs:
        for group in (g for g in taxonomy.values() if g.level == "competition"):
            found: dict[str, str] = {}
            for field, mapping in group.rules.items():
                for value in _stated_values(con, slug, field):
                    if value in mapping and mapping[value] not in found:
                        found[mapping[value]] = f"rule: {field} = {value!r}"
            for tag, evidence in sorted(found.items()):
                con.execute(
                    "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, "
                    "source_id, confidence, extracted_by) SELECT ?, id, ?, 1, ?, 'gold', ? "
                    "FROM tag WHERE name = ? AND tag_group = ?",
                    (slug, evidence, source_id, EXTRACTED_BY, tag, group.name),
                )
                written += 1
    return written

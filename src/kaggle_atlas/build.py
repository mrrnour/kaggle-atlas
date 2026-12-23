"""Build the recommender database: gold layer, shape tags, then Meta Kaggle if present."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kaggle_atlas import records
from kaggle_atlas.attachments import import_files, import_links
from kaggle_atlas.code_mentions import import_mentions
from kaggle_atlas.code_steps import CodeReport, import_code_steps
from kaggle_atlas.enrich import enrich_tags
from kaggle_atlas.ensemble_study import import_ensembles
from kaggle_atlas.feature_clarity import import_feature_clarity
from kaggle_atlas.feature_study import import_feature_study
from kaggle_atlas.fill import FillReport, fill_tags
from kaggle_atlas.gold import SOURCE_ID, migrate_gold, start_from, table_counts
from kaggle_atlas.inputs import Correction, correct_modality
from kaggle_atlas.meta_kaggle import ImportReport, import_meta_kaggle
from kaggle_atlas.rules_reading import import_steps
from kaggle_atlas.shape import DEFAULT_TAXONOMY, load_taxonomy, tag_shapes
from kaggle_atlas.text_search import TextReport, index_texts
from kaggle_atlas.verify import ShapeReport, verify_shapes


@dataclass(frozen=True)
class BuildResult:
    """Row count of every table, and the Meta Kaggle report when it was imported."""

    counts: dict[str, int]
    meta_kaggle: ImportReport | None
    shapes: ShapeReport | None = None  # verified shape tags, when Meta Kaggle was imported
    fills: FillReport | None = None  # tag fills, gaps and coverage (ticket 12)
    secondary: Any = None  # secondary-source steps (ticket 09): secondary.SecondaryReport
    text: TextReport | None = None  # chunks, BM25 and vectors (ticket 16)
    # tabular modality tags the competitions' own data and overview pages correct
    modality: tuple[Correction, ...] = ()
    code: CodeReport | None = None  # steps read from the code write-ups link to (ticket 51)


def build_db(
    export: Path | None, target: Path, version: str, taxonomy: Path = DEFAULT_TAXONOMY,
    meta_kaggle: Path | None = None, texts: Path | None = None, manifest: Path | None = None,
    reviews: Path | None = None, data_files: Path | None = None,
    data_root: Path = Path("data"), cache: Path | None = None, secondary: Path | None = None,
    embeddings: Path | None = None, code: Path | None = None, state_dir: Path | None = None,
    rules_dir: Path | None = None, gold_layer: Path | None = None, gold: bool = True,
    taeyang4: Path | None = None,
) -> BuildResult:  # fmt: skip
    """Build ``target`` from the gold export and, if given, the Meta Kaggle folder.

    With Meta Kaggle, the other competitions get verified shape tags: from the official metric
    name, and from the saved texts (``texts`` + ``manifest``) and reviews when given. The rules
    reading's steps come from ``rules_dir`` when given, else from ``state_dir``.

    ADR 0023, one database per layer: the build starts from the gold layer's file
    (``gold_layer``, build/layers/gold.db), else from ``export`` as migrated here, and with
    ``gold`` off from the schema alone. TaeyanG4 comes from its layer's file (``taeyang4``,
    build/layers/taeyang4.db), else from ``secondary/taeyang4``'s CSV files.
    """
    if gold and gold_layer is None and export is not None:
        migrate_gold(export, target, version)
        shapes_source = SOURCE_ID
    else:
        shapes_source = start_from(target, gold_layer if gold else None)
    con = sqlite3.connect(target)
    con.execute("PRAGMA foreign_keys = ON")
    groups = load_taxonomy(taxonomy)
    tag_shapes(con, groups, shapes_source)
    report = import_meta_kaggle(con, meta_kaggle) if meta_kaggle else None
    shapes = verify_shapes(con, groups, texts, manifest, reviews) if meta_kaggle else None
    extra = None
    claims = taeyang4 if taeyang4 is not None else (
        secondary if secondary and (secondary / "taeyang4" / "strategies.csv").exists() else None)
    if meta_kaggle and claims is not None:
        extras = records.local_extras()  # ticket 138: TaeyanG4's import is the local build's
        if extras is None:
            raise SystemExit("TaeyanG4's claims need its import, which this copy of the atlas "
                             "does not have: build without them")  # fmt: skip
        extra = extras.import_secondary(con, claims, texts, manifest)
    # ticket 128: the atlas's own state (public.db, private.db in state_dir) adds the rest
    # tickets 99, 100: the write-ups no claim covers; user 2026-12-22: ``rules_dir``, the folder of
    # a rules reading of every write-up (the rules-only build, TaeyanG4 off)
    if meta_kaggle and (rules_dir or state_dir):
        import_steps(con, rules_dir or state_dir, manifest)
    linked = (import_code_steps(con, texts, manifest, code, state_dir)
              if meta_kaggle and texts and manifest and code and state_dir else None)  # fmt: skip
    if meta_kaggle and state_dir:  # ticket 116: code a write-up names with no link
        import_mentions(con, state_dir)
        import_files(con, state_dir)  # ticket 121: the files attached to write-ups
        import_links(con, state_dir)  # ticket 124: the links on the write-up pages
    import_feature_study(con, export if gold else None)
    import_ensembles(con)
    fills = fill_tags(con, groups, texts, manifest, data_files, data_root, cache)
    text = index_texts(con, texts if meta_kaggle else None, manifest, embeddings)
    modality = tuple(correct_modality(con))  # needs the saved pages index_texts cut
    enrich_tags(con)  # derived tags: domain, problem type, input data, model family, algorithm
    import_feature_clarity(con)  # needs the saved write-ups and the tags above
    con.commit()
    counts = table_counts(con)
    con.close()
    return BuildResult(counts, report, shapes, fills, extra, text, modality, linked)

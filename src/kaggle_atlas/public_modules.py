"""The public modules (ticket 138): the code that builds the public page and its database, and
nothing else: the Meta Kaggle import, the layers, the rules and tags, the database build and
``insights``. None of them imports a module outside this list (tests/test_public_modules.py),
so the public copy (ticket 139) is a plain copy of these files. The study (Extract, Run the
original, Replicate, Compare, the Meta-study, Download data, the app), the code that reads
TaeyanG4 and kaggle-solutions, and your state stay out; the local build reaches them through
``LOCAL_EXTRAS``, loaded by name only when the copy has it (``records.local_extras``)."""

from __future__ import annotations

LOCAL_EXTRAS = "kaggle_atlas.local_extras"

PUBLIC = (
    "kaggle_atlas",
    "kaggle_atlas.__main__",
    "kaggle_atlas.cli",
    "kaggle_atlas.public_modules",
    "kaggle_atlas.page_parts", "kaggle_atlas.local_page",
    "kaggle_atlas.about",
    "kaggle_atlas.atlas_adds",
    "kaggle_atlas.attachments",
    "kaggle_atlas.build",
    "kaggle_atlas.code_fetch",
    "kaggle_atlas.code_mentions",
    "kaggle_atlas.code_scan",
    "kaggle_atlas.code_steps",
    "kaggle_atlas.column_categories",
    "kaggle_atlas.data_card",
    "kaggle_atlas.describe",
    "kaggle_atlas.domains",
    "kaggle_atlas.enrich",
    "kaggle_atlas.ensemble_study",
    "kaggle_atlas.feature_clarity",
    "kaggle_atlas.feature_study",
    "kaggle_atlas.feature_types",
    "kaggle_atlas.fill",
    "kaggle_atlas.fill_classes",
    "kaggle_atlas.forum_search",
    "kaggle_atlas.gold",
    "kaggle_atlas.inputs",
    "kaggle_atlas.insights",
    "kaggle_atlas.kaggle_api",
    "kaggle_atlas.layers",
    "kaggle_atlas.lessons",
    "kaggle_atlas.meta_kaggle",
    "kaggle_atlas.meta_kaggle_download",
    "kaggle_atlas.normalize",
    "kaggle_atlas.page_categories",
    "kaggle_atlas.page_diff",
    "kaggle_atlas.parameters",
    "kaggle_atlas.pipeline_chart",
    "kaggle_atlas.records",
    "kaggle_atlas.rights",
    "kaggle_atlas.rules_reading",
    "kaggle_atlas.runtime",
    "kaggle_atlas.settings",
    "kaggle_atlas.shape",
    "kaggle_atlas.signal",
    "kaggle_atlas.state",
    "kaggle_atlas.tag_classes",
    "kaggle_atlas.tag_rules",
    "kaggle_atlas.task",
    "kaggle_atlas.text_search",
    "kaggle_atlas.texts",
    "kaggle_atlas.tiers",
    "kaggle_atlas.verify",
)

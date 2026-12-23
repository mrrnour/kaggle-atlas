"""Ticket 138: the code that builds the public page never imports the study code (user
2026-12-23, grilling Q4: "split for good"), so the public copy is a plain copy of files."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
OURS = ("kaggle_atlas", "kaggle_pipeline")


def module_file(name: str) -> Path | None:
    base = SRC / name.replace(".", "/")
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.exists()), None)


def imports_of(name: str) -> set[str]:
    """Every module of ours ``name`` imports, at the top or inside a function."""
    found: set[str] = set()
    path = module_file(name)
    for node in ast.walk(ast.parse(path.read_text())) if path else ():
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] in OURS}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] not in OURS:
                continue
            found.add(node.module)
            found |= {f"{node.module}.{a.name}" for a in node.names
                      if module_file(f"{node.module}.{a.name}")}  # fmt: skip
    return found


def test_the_public_modules_import_only_public_modules() -> None:
    from kaggle_atlas import public_modules

    public = set(public_modules.PUBLIC)
    assert all(module_file(m) for m in public), [m for m in public if not module_file(m)]
    outside = {(m, d) for m in public for d in imports_of(m) if d not in public}
    assert not outside, sorted(outside)
    # the local build's private parts are loaded by name, only when the copy has them
    assert public_modules.LOCAL_EXTRAS not in public
    if module_file("kaggle_atlas.cli_local"):  # the local copy: its parts are where it names them
        assert importlib.util.find_spec(public_modules.LOCAL_EXTRAS) is not None


def test_the_page_build_and_the_database_build_are_public() -> None:
    from kaggle_atlas import public_modules

    for name in ("insights", "build", "layers", "meta_kaggle", "rules_reading", "tag_rules",
                 "tag_classes", "records", "page_diff", "tiers", "attachments"):
        assert f"kaggle_atlas.{name}" in public_modules.PUBLIC, name
    for study in ("generate", "compare", "studies", "data_download", "dig", "llm_dig", "app",
                  "secondary", "kaggle_solutions", "source_layers", "user_data", "writeup_files",
                  "data_samples", "local_extras"):
        assert f"kaggle_atlas.{study}" not in public_modules.PUBLIC, study

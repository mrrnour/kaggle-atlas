"""The public copy's tests: none writes the atlas's own state (data/public.db, data/private.db)."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _state_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kaggle_atlas import state

    monkeypatch.setattr(state, "HOME", tmp_path)

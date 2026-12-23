"""The About tab's numbers (user 2026-12-16: "add a tab for about and help; about should
explain what this app is about, its advantages: search Kaggle competitions and solutions,
insights, knowledge graphs, scanning text, running code, replicating using a template,
comparison and so on"), counted at build time from the page's own data.

The tab's words are in the page template and rest on docs/USER_GUIDE.md, docs/DATA.md and
docs/adr. This module gives only what changes with the data: the competitions and solutions the
page lists, their years, domains and tasks, the steps read, the meta-studies kept in ``data/``,
the two databases' tables, and the Settings panel's steps and recommended values
(``kaggle_atlas.settings``). What the readings and code checks found is What the atlas
adds' (kaggle_atlas.atlas_adds), not repeated here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kaggle_atlas import atlas_adds, settings

Json = dict[str, Any]

NO_DOMAIN = atlas_adds.NO_DOMAIN


def meta_studies(data_dir: Path) -> int:
    """How many meta-studies the app keeps: one file each in data/studies/, and the current one
    in data/study.json when it holds solutions (a finished run is also kept by its id)."""
    ids = {p.stem for p in (data_dir / "studies").glob("*.json")}
    try:
        now = json.loads((data_dir / "study.json").read_text())
    except (OSError, ValueError):
        now = {}
    if isinstance(now, dict) and now.get("solutions"):
        ids.add(str(now.get("id") or "current"))
    return len(ids)


def _years(comps: list[Json]) -> list[int]:
    return sorted(int(c["year"]) for c in comps if str(c.get("year") or "").isdigit())


def facts(competitions: dict[str, Json], rights: Json, data_dir: Path) -> Json:
    """The About sub-tab's and Help's counts: ``competitions`` as insights.gather gives them,
    ``rights`` the Copyright sub-tab's facts (its table lists). What each feature found (an ML
    algorithm, validation, code links ...) is counted in What the atlas adds
    (kaggle_atlas.atlas_adds), and only there (user 2026-12-16: "without redundancy")."""
    every = list(competitions.values())
    solved = [c for c in every if c.get("solutions")]
    sols = [s for c in solved for s in c["solutions"]]
    years = _years(solved)  # the years of the competitions with a solution
    return {
        "competitions": len(every),
        "solved": len(solved),
        "solutions": len(sols),
        "year_from": years[0] if years else None,
        "year_to": years[-1] if years else None,
        "domains": len({c["domain"] for c in solved if c.get("domain") not in (None, "", NO_DOMAIN)}),
        "tasks": len({c["task"] for c in solved if atlas_adds.has_task(c)}),
        "steps": sum(len(s.get("steps") or []) for s in sols),
        "meta_studies": meta_studies(data_dir),
        "public_tables": len(rights.get("public") or []),
        "private_tables": len(rights.get("private") or []),
        "llm_steps": [{"step": label, "model": settings.label(model), "why": why}
                      for _, label, model, why in settings.STEPS],  # fmt: skip
        "run": dict(settings.RUN),
    }

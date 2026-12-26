"""Settings (ADR 0020, user 2026-12-13): the model each LLM step uses and the run settings, in the
app (``data/settings.json``) so they hold in every browser and from the command line.

A model choice is ``claude:<model id>`` or ``ollama:<model name>``. A solution may override every
step's model with one choice (its card's menu); "" means "as in Settings"."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CLAUDE = {  # the Claude models the panel lists, newest and most capable last
    "claude-haiku-5-5": "Haiku 5.5", "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-opus-5-5": "Opus 5.5", "claude-fable-5-2": "Fable 5.2",
}  # fmt: skip
# $ per million input and output tokens, each model's own (the Claude API's pricing page,
# platform.claude.com/docs/en/about-claude/pricing, read 2026-12-23; Haiku 5.5: prompts up to 100k)
CLAUDE_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00), "claude-fable-5-2": (8.00, 40.00),
}  # fmt: skip
# (key, label, recommended model, why): the LLM steps, in the order a solution meets them
STEPS = [
    ("describe", "Describe the problem", "claude:claude-haiku-5-5",
     "short text into a closed list of tags, while you wait"),
    ("rank", "Extract: rank the links", "claude:claude-haiku-5-5",
     "a small choice over the write-up's links"),
    ("read", "Extract: read the code", "claude:claude-sonnet-5-5",
     "follows the code across cells and cites its lines"),
    ("replicate", "Replicate in the template", "claude:claude-opus-5-5",
     "the hardest step: rewrites the code so that it runs (Opus or Fable; not Haiku)"),
    ("compare", "Compare: cuts and categories", "claude:claude-sonnet-5-5",
     "small structured answers"),
    # ticket 144: when a rule fails (no data, no code link, a run that fails), it searches further
    ("deep_search", "Deep search: when a rule fails", "claude:claude-sonnet-5-5",
     "writes search terms and judges what Kaggle and GitHub return"),
]  # fmt: skip
RUN = {  # today's values, so nothing changes until the user changes it
    "sample_rows": 16000, "seed": 42,
    "piece_minutes_sample": 15, "piece_hours_full": 6,
    "full_run_gb": 1.0, "gpu": False,  # user 2026-12-16: the full-data run under 1 GB; 0 never
    "tolerance_pct": 1.0, "study_limit": 20,  # user 2026-12-14: 1% of any metric
    # user 2026-12-18: the kaggle-solutions source (data/secondary/kaggle_solutions), on or off;
    # user 2026-12-21: a switch in the page's Settings, no rebuild (kaggle_solutions.difference)
    "kaggle_solutions": True,
    # user 2026-12-22: TaeyanG4's write-up claims (CC BY-NC-SA 4.0), on or off: off, the page and
    # Generate use the rules-only build (make db-no-taeyang4)
    "taeyang4": True,
    # user 2026-12-22 (ADR 0023: one database per layer): the gold study, on or off: off, the page
    # and Generate use the build without build/layers/gold.db (make db NO_GOLD_TOO=1); the checks
    # and calibration still read it, as the answer key
    "gold": True,
}  # fmt: skip
LIMITS = {"sample_rows": (1000, 1_000_000), "seed": (0, 2**31 - 1),
          "piece_minutes_sample": (1, 240), "piece_hours_full": (1, 72),
          "full_run_gb": (0.0, 100_000.0), "tolerance_pct": (0.0, 50.0),
          "study_limit": (1, 200)}  # fmt: skip


def rules_only(db: Path) -> Path:
    """The rules-only build beside ``db`` (TaeyanG4 off; make db-no-taeyang4)."""
    return db.with_name(db.stem + ".no-taeyang4.db")


def steps_db(db: Path, saved: dict[str, Any]) -> Path:
    """The database whose write-up steps Generate reads: the build without the layers the
    switches turn off (ADR 0023: gold, TaeyanG4) when it is there; else, with TaeyanG4 off, the
    rules-only build when it is there; else ``db``."""
    from kaggle_atlas import layers

    off = layers.off_layers(saved)
    for choice in (layers.variant(db, off), layers.variant(db, [x for x in off
                                                                if x == layers.TAEYANG4])):
        if choice != db and choice.exists():
            return choice
    return db


def defaults() -> dict[str, Any]:
    return {"models": {k: model for k, _, model, _ in STEPS}, **RUN}


def load(path: Path) -> dict[str, Any]:
    """The saved settings over the defaults; a setting this version does not know is dropped."""
    got = defaults()
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        return got
    got["models"] |= {k: v for k, v in (saved.get("models") or {}).items()
                      if k in got["models"] and isinstance(v, str) and parse(v)}  # fmt: skip
    for key, value in saved.items():
        if key in RUN and type(value) is type(RUN[key]):
            got[key] = value
        elif key in RUN and isinstance(RUN[key], float) and type(value) is int:
            got[key] = float(value)
    # user 2026-12-16: the old checkbox "Run the original on the full data too" became a size:
    # on is the full-data run under 1 GB, off is never (0 GB); a size saved already wins
    if "full_run_gb" not in saved and isinstance(saved.get("full_run"), bool):
        got["full_run_gb"] = RUN["full_run_gb"] if saved["full_run"] else 0.0
    return got


def change(path: Path, changes: dict[str, Any]) -> dict[str, Any]:
    """Apply ``changes`` (``{"models": {step: choice}}`` and run settings), check each, save."""
    got = load(path)
    for step, choice in (changes.get("models") or {}).items():
        if step not in got["models"]:
            raise ValueError(f"no LLM step {step!r}")
        if not parse(choice):
            raise ValueError(f"not a model: {choice!r} (claude:<model> or ollama:<model>)")
        got["models"][step] = choice
    for key, value in changes.items():
        if key == "models":
            continue
        if key not in RUN:
            raise ValueError(f"no setting {key!r}")
        if isinstance(RUN[key], bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} is on or off")
        elif isinstance(RUN[key], float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} is a number")
            value = float(value)
        elif isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} is a whole number")
        low, high = LIMITS.get(key, (value, value))
        if not low <= value <= high:
            raise ValueError(f"{key} is between {low} and {high}")
        got[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(got, indent=2) + "\n")
    return got


def reset(path: Path) -> dict[str, Any]:
    path.unlink(missing_ok=True)
    return defaults()


def parse(choice: str) -> tuple[str, str] | None:
    """(engine, model) of ``claude:<id>`` or ``ollama:<name>``; None when it is neither."""
    engine, _, model = choice.partition(":")
    if engine == "claude" and model in CLAUDE:
        return engine, model
    if engine == "ollama" and model:
        return engine, model
    return None


def label(choice: str) -> str:
    got = parse(choice)
    if not got:
        return choice
    return CLAUDE[got[1]] if got[0] == "claude" else f"{got[1]} (Ollama)"


GB = 10**9
CHOICES = ("auto", "on", "off")  # a solution card's Full data: Auto (the size rule), On, Off


def size_text(n: int) -> str:
    """Bytes as the page says them: GB from 0.1 GB, else MB, KB or B."""
    if n >= GB / 10:
        return f"{n / GB:.1f} GB"
    for unit, size in (("MB", 10**6), ("KB", 10**3)):
        if n >= size:
            return f"{round(n / size)} {unit}"
    return f"{n} B"


def folder_bytes(folder: Path) -> int:
    """The size on disk of every file under ``folder`` (a link counts what it points to)."""
    total, todo = 0, [folder]
    while todo:
        try:
            entries = list(os.scandir(todo.pop()))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir():
                    todo.append(Path(e.path))
                elif e.is_file():
                    total += e.stat().st_size
            except OSError:
                continue
    return total


def full_plan(size: int, threshold_gb: float, choice: str = "auto") -> dict[str, Any]:
    """User 2026-12-16: whether the original runs on the full data after the sample. The card's
    On or Off wins; Auto runs it when the data (``size`` bytes, 0: not known) is under
    ``threshold_gb`` (0: never). ``auto_on``, ``auto_why``: what Auto would do, for its label."""
    if threshold_gb <= 0:
        auto_on, auto_why = False, "0 GB in Settings"
    elif size <= 0:
        auto_on, auto_why = False, "size not known"
    else:
        auto_on = size < threshold_gb * GB
        auto_why = f"{size_text(size)} {'<' if auto_on else '≥'} {threshold_gb:g} GB"
    on, why = {"on": (True, "On on this card"),
               "off": (False, "Off on this card")}.get(choice, (auto_on, auto_why))  # fmt: skip
    return {"choice": choice, "on": on, "why": why, "auto_on": auto_on, "auto_why": auto_why,
            "size": size, "size_text": size_text(size) if size else "",
            "threshold_gb": threshold_gb}  # fmt: skip

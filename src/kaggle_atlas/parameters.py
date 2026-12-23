"""Parameter values the winners state (catalog/parameters.yml; user 2026-12-06: insights on
parameter values such as XGBoost's, early stopping, beside the number of samples and the
imbalance). From each write-up, the sentences "name = value"; from the hand-checked study, the
saved notebook settings (model_setting) as they were saved. Each value keeps its sentence."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from kaggle_atlas import normalize
from kaggle_atlas.records import has_table

RULES = Path(__file__).resolve().parents[2] / "catalog" / "parameters.yml"
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
# the hand-checked study's saved parameter names, as the write-up rules name them
SAVED_NAMES = {"learning_rate": "learning_rate", "eta": "learning_rate", "lr": "learning_rate",
               "max_depth": "max_depth", "depth": "max_depth", "num_leaves": "num_leaves",
               "n_estimators": "n_estimators", "num_boost_round": "n_estimators",
               "iterations": "n_estimators", "early_stopping_rounds": "early_stopping_rounds",
               "subsample": "subsample", "bagging_fraction": "subsample",
               "colsample_bytree": "colsample", "feature_fraction": "colsample",
               "batch_size": "batch_size", "epochs": "epochs"}  # fmt: skip


def _model(*texts: str) -> str:
    """The model a value belongs to (normalize.parameter_model): the algorithm its texts name,
    never a library ("scikit-learn" is a package: its estimator class names the algorithm)."""
    return normalize.parameter_model(*texts)


def rules(path: Path = RULES) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    params = {k: {**v, "re": re.compile(v["pattern"], re.I)} for k, v in raw["parameters"].items()}
    return {"parameters": params,
            "techniques": {k: re.compile(p, re.I) for k, p in raw["techniques"].items()},
            "networks": re.compile(raw["networks"], re.I)}  # fmt: skip


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def values_of(text: str, r: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str]]:
    """The parameter values one write-up states, and the techniques it names."""
    text = re.sub(r"<[^>]+>|&nbsp;", " ", text)
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, float]] = set()
    for sentence in _SENTENCE.split(text):
        if len(sentence) > 600:
            sentence = sentence[:600]
        library = normalize.library(sentence)
        model = _model(sentence)
        if model == normalize.NOT_NAMED and r["networks"].search(sentence):
            model = "neural network"
        for name, rule in r["parameters"].items():
            for m in rule["re"].finditer(sentence):
                value = _number(next((g for g in m.groups() if g), "") or "")
                low, high = rule["range"]
                if value is None or not low <= value <= high or (name, value) in seen:
                    continue
                seen.add((name, value))
                found.append({"param": name, "value": value, "model": model, "library": library,
                              "quote": sentence.strip()[:240]})  # fmt: skip
    named = {k for k, p in r["techniques"].items() if p.search(text)}
    return found, named


def parameter_values(con: sqlite3.Connection) -> dict[str, Any]:
    """Every stated value, per solution id: write-ups (meta-kaggle-team-ID) and the hand-checked
    study's saved settings; and the solutions that name each technique."""
    r = rules()
    out: list[dict[str, Any]] = []
    techniques: dict[str, list[str]] = defaultdict(list)
    if has_table(con, "saved_text_chunk"):
        texts: dict[int, list[str]] = defaultdict(list)
        for team, chunk in con.execute(
            "SELECT kaggle_team_id, text FROM saved_text_chunk WHERE kind = 'writeup' "
            "AND kaggle_team_id IS NOT NULL ORDER BY kaggle_team_id, position"
        ):  # fmt: skip
            texts[team].append(chunk)
        for team, parts in texts.items():
            sid = f"meta-kaggle-team-{team}"
            found, named = values_of("\n".join(parts), r)
            out += [{"sid": sid, "source": "write-up", **v} for v in found]
            for t in named:
                techniques[t].append(sid)
    if has_table(con, "model_setting") and has_table(con, "notebook_runtime"):
        for sid, library, param, value, model in con.execute(
            "SELECT r.solution_id, m.library, m.parameter, m.value, m.model FROM model_setting m "
            "JOIN notebook_runtime r ON r.notebook = m.notebook WHERE r.solution_id IS NOT NULL"
        ):  # fmt: skip
            name, number = SAVED_NAMES.get(str(param).lower()), _number(str(value))
            if name is None or number is None:
                continue
            low, high = r["parameters"][name]["range"]
            if low <= number <= high:
                out.append({"sid": sid, "source": "saved notebook", "param": name,
                            "value": number, "model": _model(str(library), str(model)),
                            "library": normalize.library(str(library)),
                            "quote": f"{model}: {param} = {value}"})  # fmt: skip
    labels = {k: v["label"] for k, v in r["parameters"].items()}
    logs = [k for k, v in r["parameters"].items() if v.get("log")]
    return {"values": out, "techniques": dict(techniques), "labels": labels, "log": logs}

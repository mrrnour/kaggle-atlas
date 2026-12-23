"""Static runtime estimate: a range, a tier and the dominant terms, without running anything.

    seconds = hardware factor x per_fit x folds x bags x (trials + 1 final refit)

``per_fit`` is the family's ``work`` formula in ``catalog/runtime.yml``, where every formula
and constant carries its source. The fit structure comes from the solution's steps; a
value the solution does not report is a stated default, marked "not reported".
"""

from __future__ import annotations

import ast
import math
import operator
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RUNTIME = Path(__file__).resolve().parents[2] / "catalog" / "runtime.yml"
TIERS: tuple[tuple[str, float], ...] = (
    ("< 10 min", 600), ("10 min–1 h", 3600), ("1–10 h", 36000), ("> 10 h", math.inf),
)  # fmt: skip
HARDWARE = ("workstation", "laptop")  # the keys of hardware in catalog/runtime.yml
NOT_ESTIMATED = "not estimated"
STATED, NOT_REPORTED = "stated", "not reported"  # GLOSSARY: stated / not reported
HOLD_OUT = "single hold-out validation"  # the split technique that means one fit, no folds
COUNTS = ("rounds", "trees", "iterations", "epochs", "parameters")


@dataclass(frozen=True)
class Family:
    """One algorithm family: its techniques, work formula, constants and their source."""

    name: str
    techniques: tuple[str, ...]
    work: str
    constants: dict[str, float]
    defaults: dict[str, float]
    uncertainty: float
    source: str


@dataclass(frozen=True)
class Hardware:
    """A hardware tier: how many times slower than the machine the constants come from."""

    factor: float
    description: str
    source: str


@dataclass(frozen=True)
class RuntimeModel:
    """catalog/runtime.yml."""

    families: dict[str, Family]
    hardware: dict[str, Hardware]
    defaults: dict[str, int]
    defaults_source: str

    def family_of(self, technique: str) -> str | None:
        """The family whose formula times ``technique``, or None."""
        return next((f.name for f in self.families.values() if technique in f.techniques), None)


@dataclass(frozen=True)
class Plan:
    """How one model family is trained: the data size and the fit structure."""

    family: str
    rows: float
    features: float
    folds: int = 1
    bags: int = 1
    trials: int = 0
    rounds: float | None = None
    trees: float | None = None
    iterations: float | None = None
    epochs: float | None = None
    parameters: float | None = None
    reported: dict[str, str] = field(default_factory=dict)  # field -> STATED / NOT_REPORTED


@dataclass(frozen=True)
class Estimate:
    """Seconds (None when not estimated), its range, the tier and the dominant terms."""

    seconds: float | None
    low: float | None
    high: float | None
    tier: str
    terms: tuple[str, ...]
    hardware: str


def load_runtime(path: Path = DEFAULT_RUNTIME) -> RuntimeModel:
    """Read catalog/runtime.yml; its tiers and hardware must be the ones the code knows."""
    raw = yaml.safe_load(path.read_text())
    families = {
        name: Family(name, tuple(f["techniques"]), " ".join(f["work"].split()),
                     {k: float(v) for k, v in (f.get("constants") or {}).items()},
                     {k: float(v) for k, v in (f.get("defaults") or {}).items()},
                     float(f["uncertainty"]), f["source"])
        for name, f in raw["families"].items()
    }  # fmt: skip
    hardware = {n: Hardware(float(h["factor"]), h["description"], h["source"])
                for n, h in raw["hardware"].items()}  # fmt: skip
    tiers = [(name, math.inf if bound is None else float(bound)) for name, bound in raw["tiers"]]
    if tuple(tiers) != TIERS:
        raise ValueError(f"{path}: tiers must be {TIERS}")
    if tuple(hardware) != HARDWARE:
        raise ValueError(f"{path}: hardware must be {HARDWARE}")
    return RuntimeModel(families, hardware, {k: int(v) for k, v in raw["defaults"].items()},
                        raw["source_of_defaults"])  # fmt: skip


def tier_of(seconds: float) -> str:
    """The tier a time falls in."""
    return next(name for name, bound in TIERS if seconds < bound)


def tier_rank(tier: str) -> int:
    """Position of a tier, fastest first; "not estimated" sorts after every tier."""
    names = [name for name, _ in TIERS]
    return names.index(tier) if tier in names else len(names)


_OPERATORS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}  # fmt: skip


def _scale(x: float, reference: float, below: float, above: float) -> float:
    return float((x / reference) ** (below if x <= reference else above))


_FUNCTIONS: dict[str, Callable[..., float]] = {"log2": math.log2, "sqrt": math.sqrt,
                                               "scale": _scale}  # fmt: skip


def evaluate(formula: str, names: dict[str, float]) -> float:
    """A work formula: numbers, names, + - * / ** and the functions above; nothing else."""

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"{formula!r}: {node.id} has no value")
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return float(_OPERATORS[type(node.op)](walk(node.left), walk(node.right)))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and not node.keywords):  # fmt: skip
            return _FUNCTIONS[node.func.id](*(walk(a) for a in node.args))
        raise ValueError(f"{formula!r}: {ast.dump(node)} is not allowed")

    return walk(ast.parse(formula, mode="eval"))


def _not_estimated(reason: str, hardware: str) -> Estimate:
    return Estimate(None, None, None, NOT_ESTIMATED, (reason,), hardware)


def estimate(plan: Plan, model: RuntimeModel, hardware: str = "workstation") -> Estimate:
    """The time to train ``plan`` on ``hardware``, as a range and a tier."""
    family = model.families.get(plan.family)
    if family is None:
        return _not_estimated(f"{plan.family}: no formula yet (not estimated)", hardware)
    names = {"rows": plan.rows, "features": plan.features, **family.constants}
    for count in COUNTS:
        value = getattr(plan, count)
        names[count] = float(value) if value is not None else family.defaults.get(count, 0.0)
    per_fit = evaluate(family.work, names) * model.hardware[hardware].factor
    fits = plan.folds * plan.bags * (plan.trials + 1)
    total = per_fit * fits
    used = set(re.findall(r"[A-Za-z_]\w*", family.work))
    counted = [f"{c} {names[c]:,.0f}" for c in COUNTS if c in used]
    terms: tuple[str, ...] = (
        f"{fits:,} fits ({plan.folds} folds x {plan.bags} bags x {plan.trials + 1} trials "
        f"incl. the final refit)",
        f"{per_fit:,.1f} s per fit ({family.name}: {plan.rows:,.0f} rows x "
        f"{plan.features:,.0f} features" + (", " + ", ".join(counted) if counted else "") + ")",
    )
    not_reported = sorted(k for k, v in plan.reported.items() if v == NOT_REPORTED)
    if not_reported:
        terms += (f"not reported, defaults used: {', '.join(not_reported)}",)
    u = family.uncertainty
    return Estimate(total, total / u, total * u, tier_of(total), terms, hardware)


def combined(estimates: list[Estimate]) -> Estimate:
    """Several model families trained one after another: their times add up."""
    if not estimates:
        return _not_estimated("no model step", "workstation")
    hardware = estimates[0].hardware
    missing = [e for e in estimates if e.seconds is None]
    if missing:
        return _not_estimated("; ".join(t for e in missing for t in e.terms), hardware)
    total = sum(e.seconds or 0.0 for e in estimates)
    low = sum(e.low or 0.0 for e in estimates)
    high = sum(e.high or 0.0 for e in estimates)
    biggest = max(estimates, key=lambda e: e.seconds or 0.0)
    terms = (
        biggest.terms
        if len(estimates) == 1
        else (f"{len(estimates)} model families; the largest: {biggest.terms[1]}", *biggest.terms)
    )
    return Estimate(total, low, high, tier_of(total), terms, hardware)


_FOLDS = re.compile(r"(\d+)\s*-?\s*folds?\b|n_splits\s*=\s*(\d+)", re.IGNORECASE)


def folds_in(text: str) -> int | None:
    """The number of folds a validation text states, if it states one."""
    found = _FOLDS.search(text or "")
    return int(found.group(1) or found.group(2)) if found else None


def plan_for(con: sqlite3.Connection, solution: str, rows: float, features: float,
             model: RuntimeModel) -> list[Plan]:  # fmt: skip
    """One plan per model step of ``solution``, at the given data size."""
    (validation,) = con.execute(
        "SELECT coalesce(validation, '') FROM solution WHERE id = ?", (solution,)
    ).fetchone()
    techniques = [name for (name,) in con.execute(
        "SELECT t.name FROM pipeline_step p JOIN technique t ON t.id = p.technique_id "
        "WHERE p.solution_id = ? ORDER BY p.position", (solution,))]  # fmt: skip
    return plans_from(techniques, validation, rows, features, model)


def plans_from(techniques: list[str], validation: str, rows: float, features: float,
               model: RuntimeModel) -> list[Plan]:  # fmt: skip
    """Plans from a solution's step techniques and validation text."""
    stated_folds = folds_in(validation)
    if stated_folds is not None:
        folds, folds_reported = stated_folds, STATED
    elif HOLD_OUT in techniques:
        folds, folds_reported = 1, STATED
    else:
        folds, folds_reported = model.defaults["folds"], NOT_REPORTED
    plans, seen = [], set()
    for technique in techniques:
        family = model.family_of(technique)
        if family is None and not _is_model(technique):
            continue
        name = family or technique
        if name in seen:
            continue
        seen.add(name)
        counts = model.families[family].defaults if family else {}
        reported = {"folds": folds_reported, "bags": NOT_REPORTED, "trials": NOT_REPORTED,
                    **{c: NOT_REPORTED for c in counts}}  # fmt: skip
        plans.append(Plan(family=name, rows=rows, features=features, folds=folds,
                          bags=model.defaults["bags"], trials=model.defaults["trials"],
                          reported=reported, **{c: v for c, v in counts.items()}))  # fmt: skip
    return plans


def _is_model(technique: str) -> bool:
    from kaggle_atlas.tag_rules import technique_table

    return technique_table().get(technique, ("", ""))[1] == "model"


def solution_estimate(techniques: list[str], validation: str, rows: float, features: float,
                      model: RuntimeModel, hardware: str = "workstation") -> Estimate:  # fmt: skip
    """The whole solution: every model family it trains, at the given data size."""
    plans = plans_from(techniques, validation, rows, features, model)
    return combined([estimate(p, model, hardware) for p in plans]) if plans else \
        _not_estimated("no model step", hardware)  # fmt: skip

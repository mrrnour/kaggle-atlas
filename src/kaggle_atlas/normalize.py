"""The normalization dictionary (catalog/normalize.yml; user 2026-12-07).

Every label the dashboard, the recommender and Generate code show passes through here: an alias
becomes its value, a value of another kind (a library shown as a model, a subject shown as a
task) is refused. A competition's Task has its own rules (kaggle_atlas.task). The raw value
stays where it is stored; only labels change.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Any

import yaml

DICTIONARY = Path(__file__).resolve().parents[2] / "catalog" / "normalize.yml"
NOT_KNOWN = "not known"
NOT_NAMED = "not named"
NOT_REPORTED = "not reported"


def key(text: str) -> str:
    """How variants are compared: case-blind; "-", "_", "/" and runs of spaces are one space."""
    return re.sub(r"[\s\-_/]+", " ", text.strip().lower())


@cache
def dictionary(path: Path = DICTIONARY) -> dict[str, Any]:
    """The dictionary, as written."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw


@cache
def _lookup(vocabulary: str) -> tuple[dict[str, str], set[str]]:
    """{key(variant or value): value}, and the keys of the values of another kind."""
    v = dictionary()[vocabulary]
    found = {key(x): x for x in v.get("values", [])}
    found.update({key(a): b for a, b in (v.get("aliases") or {}).items()})
    return found, {key(x) for x in (v.get("not_this") or {})}


def values(vocabulary: str) -> list[str]:
    """The closed set a vocabulary shows, in display order."""
    return list(dictionary()[vocabulary].get("values", []))


def label(vocabulary: str, raw: str | None) -> str | None:
    """The normalized label of a raw value: its alias's value, the value itself, or None when it
    is of another kind (not_this) or, in a vocabulary with a closed set, not known to it."""
    if raw is None or not str(raw).strip():
        return None
    found, other = _lookup(vocabulary)
    k = key(str(raw))
    if k in other:
        return None
    if k in found:
        return found[k]
    return None if dictionary()[vocabulary].get("values") else str(raw)


@cache
def _patterns(vocabulary: str, field: str = "patterns") -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple((name, re.compile(p, re.IGNORECASE))
                 for name, p in (dictionary()[vocabulary].get(field) or {}).items())  # fmt: skip


# ---- validation ----


def validation(text: str | None) -> str:
    """A solution's validation as one value of the closed set: an alias whole, else the first
    pattern its words match; a value of another kind (feature selection) is not validation."""
    if not text or not text.strip():
        return NOT_REPORTED
    whole = label("validation", text)
    if whole:
        return whole
    found, other = _lookup("validation")
    parts = [p for p in re.split(r",\s*", text) if key(p) not in other]
    named = [label("validation", p) for p in parts]
    if parts and all(named) and len(set(named)) == 1:
        return str(named[0])
    rest = ", ".join(parts)
    for name, pattern in _patterns("validation"):
        if pattern.search(rest):
            return name
    return NOT_REPORTED


# ---- libraries, algorithms and the model a parameter belongs to ----


def library(text: str | None) -> str:
    """The library a text names (first in the dictionary's order), else "not named"."""
    for name, pattern in _patterns("library"):
        if text and pattern.search(text):
            return name
    return NOT_NAMED


def algorithm(text: str | None) -> str | None:
    """The algorithm a name or estimator class runs; None for a bare library or framework."""
    if not text:
        return None
    named = label("algorithm", text)
    if named:
        return named
    for name, pattern in _patterns("algorithm", "estimators"):
        if pattern.search(text):
            return name
    return None


def parameter_model(*texts: str | None) -> str:
    """The model a stated parameter value belongs to: the algorithm the texts name (an estimator
    class or a one-algorithm library), else "neural network" for a deep-learning framework, else
    "not named". A library is never the answer."""
    lib = dictionary()["library"]
    for text in texts:
        named = library(text)
        if named in lib["runs"]:  # XGBoost, LightGBM, CatBoost: the library is the algorithm
            return str(lib["runs"][named])
        found = algorithm(text)
        if found:
            return found
    if any(library(t) in lib["networks"] for t in texts):
        return "neural network"
    return NOT_NAMED


def method_tag(name: str) -> str:
    """A method tag of the hand-checked study, renamed to what was run."""
    return str(dictionary()["method_tag"]["aliases"].get(name, name))


# ticket 130 (user 2026-12-16): Model family is a level above ML algorithm, Implementation one below
@cache
def family_members() -> dict[str, list[str]]:
    """Each Model family and its ML algorithms (catalog/normalize.yml model_family members)."""
    return {f: list(ms) for f, ms in dictionary()["model_family"]["members"].items()}


def ml_model(raw: str | None) -> str | None:
    """An ML algorithm's one name (gradient boosting, transformer…); None when it is not one."""
    return label("ml_model", raw)


def family_of(raw: str | None) -> str | None:
    """The Model family of an ML algorithm (a family's own name, or a variant of it, gives itself);
    None for anything else, a training technique included."""
    algorithm_name = ml_model(raw)
    if algorithm_name:
        return next(f for f, ms in family_members().items() if algorithm_name in ms)
    return label("model_family", raw)


def ml_model_of(implementation: str | None) -> str | None:
    """The ML algorithm an implementation runs (LightGBM: gradient boosting, ResNet / ResNeXt:
    convolutional network); None when the dictionary has none for it."""
    named = label("algorithm", implementation) or implementation
    found = dictionary()["algorithm"].get("ml_model", {}).get(named)
    return str(found) if found else None


def page_mapping() -> dict[str, dict[str, str]]:
    """What the page reads to place a value (``D.model_levels``): ``family``, an ML algorithm
    (each spelling) or a family to its family; ``ml_model``, an implementation to its ML
    algorithm."""
    family: dict[str, str] = {}
    for f, ms in family_members().items():
        family[f] = f
        family.update(dict.fromkeys(ms, f))
    for variant, value in (dictionary()["ml_model"].get("aliases") or {}).items():
        family[variant] = family[value]
    return {"family": family,
            "ml_model": {str(k): str(v) for k, v in dictionary()["algorithm"]["ml_model"].items()}}

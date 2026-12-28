"""The insights report (ticket 41): one HTML page to slice the studied competitions.

``gather`` reads everything the page shows from the database, ``render`` puts it in the page
template with ECharts inlined, and ``write_report`` does both. Domains, problem types and
pipelines exist only for the gold study's competitions; the ensemble section also counts the
write-up teams.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import math
import multiprocessing
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from typing import Any

from kaggle_atlas import (
    about,
    atlas_adds,
    attachments,
    code_fetch,
    code_mentions,
    column_categories,
    describe,
    feature_types,
    fill_classes,
    forum_search,
    normalize,
    page_diff,
    page_parts,
    records,
    rights,
    signal,
    state,
    tag_classes,
    tag_rules,
    tiers,
)
from kaggle_atlas import task as task_rules
from kaggle_atlas.data_card import data_facts
from kaggle_atlas.describe import vocabulary as describe_vocabulary
from kaggle_atlas.domains import _subject_paths
from kaggle_atlas.ensemble_study import Part, Vocabulary, load_vocabulary, stored_parts
from kaggle_atlas.feature_clarity import (
    SHOWN_STEPS,
    feature_class,
    stored_clarity,
    writeup_feature_steps,
)
from kaggle_atlas.feature_clarity import VAGUE as FE_VAGUE
from kaggle_atlas.feature_study import INPUT_CATEGORIES
from kaggle_atlas.inputs import page_inputs
from kaggle_atlas.lessons import writeup_lessons
from kaggle_atlas.parameters import parameter_values
from kaggle_atlas.pipeline_chart import page_table as pipeline_table
from kaggle_atlas.records import has_table, team_solution
from kaggle_atlas.runtime import load_runtime, solution_estimate
from kaggle_atlas.texts import ROOT, saved_text

ECHARTS_URL = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"
# jsdelivr answered 403 to this machine on 2026-12-27 and stopped the public sync: the same file from
# a second CDN, checked against the same pinned sha384, so either source gives the one file
ECHARTS_URLS = (ECHARTS_URL, "https://unpkg.com/echarts@5.5.1/dist/echarts.min.js")
ECHARTS_SHA384 = "Mx5lkUEQPM1pOJCwFtUICyX45KNojXbkWdYhkKUKsbv391mavbfoAmONbzkgYPzR"
DATA_DIR = ROOT / "data"  # each downloaded competition under <slug>/raw (git-ignored)
VENDOR = Path("build/vendor/echarts-5.5.1.min.js")
DOTS = 300  # leaderboard teams drawn as rain, evenly spaced by rank
CLOUD_POINTS = 80  # points of the density curve
TOP = 15  # ranks in the leaderboard zoom
MEASURED = "measured"  # the old report's other run times are its wrong benchmark's estimates
Json = dict[str, Any]  # one record of the page's data
NOT_REPORTED = "model not reported"
NOT_NAMED = "not named"
# Where a competition's solutions come from; one with both counts as hand-checked.
DOMAIN_FROM_GOLD = "gold study"  # domain_from of a competition the study set by hand
NO_DOMAIN = "no domain (Meta Kaggle)"  # write-up competitions: the study gave domains to its own
NOT_KNOWN = "not known"
WRITEUP_FIDELITY = "read by rules"  # a Meta Kaggle write-up team's verified steps
KS_FIDELITY = "kaggle-solutions link"  # kaggle_solutions.FIDELITY: only that list has the solution
CODE_ORIGIN = "read from code"  # a step the rules read from the code a write-up links to
CODE_EXTRACTED_BY = "kaggle_atlas.code_steps"
# tickets 99, 100: a step the rules read from a write-up no TaeyanG4 claim covers
RULES_READING_ORIGIN = "read by rules from the write-up"
RULES_READING_BY = "kaggle_atlas.rules_reading"
LINKED_TOP = 10  # a team at this rank or better whose linked code gave no step is still listed
QUOTE_CHARS = 400  # a write-up step's quote, cut to keep the page small
SANKEY_TOPS = (25, 50, 100, None)  # the Sankey's competition column: the N most solved, or all
OTHER_COMPETITIONS = "other competitions"
# A game-agent metric (no dataset to size); optimisation (Santa) is sized as any other
GAME_METRIC = re.compile(r"lux ai|lux_ai|chess|football|hungry geese|rock, paper|orbit_wars|crawl|"
                         r"llm_20_questions|kaggriculture", re.IGNORECASE)
OPTIMISATION = "Optimisation and game agents"
# A modality tag, in the words the hand-checked study uses for data types.
MODALITY = {"tabular": "Tabular", "image": "Images", "text": "Text", "video": "Video",
            "audio": "Audio"}  # fmt: skip
# A write-up step's stage, in the study's five stages.
WRITEUP_STAGE = {
    "preprocessing": "ETL", "data-selection": "ETL", "feature-engineering": "Feature engineering",
    "augmentation": "Feature engineering", "modeling": "ML model", "training": "ML model",
    "ensemble": "ML model", "validation": "Performance metric", "inference": "Output",
    "postprocessing": "Output",
}  # fmt: skip

# Model families a Sankey path ends in (the technique of a certain "ML model" step); the
# other model-stage techniques (stacking, averaging, pseudo-labelling, ...) are not families.
MODEL_FAMILIES = (
    "gradient boosting", "random forest or extra trees", "linear model", "regression model",
    "support vector machine", "nearest neighbours", "naive Bayes", "gaussian process",
    "factorisation machine", "multilayer perceptron", "attention-based tabular network",
    "convolutional network", "segmentation network", "transformer", "recurrent network",
    "multiple-instance learning", "metric learning",
)  # fmt: skip
# The algorithms of a big family, as the step's words name them; first match per name.
ALGORITHMS: dict[str, tuple[tuple[str, str], ...]] = {
    "gradient boosting": (("LightGBM", r"lightgbm|\blgbm?\b"), ("XGBoost", r"xgboost|\bxgb\b"),
                          ("CatBoost", r"catboost"),
                          # scikit-learn's two boosting estimators, by the algorithm they run; a
                          # bare "scikit-learn" names a package, not an algorithm
                          ("Histogram GBM", r"histgradientboost|\bhist[- ]?gbm?\b"),
                          ("GBM", r"(?<!hist)gradientboosting(classifier|regressor)|\bgb[rc]\b|"
                                  r"(?<!light)\bgbm\b")),
    "convolutional network": (
        ("EfficientNet", r"efficient ?net|\bb[0-7]\b"), ("ResNet / ResNeXt", r"res ?ne(?:t|xt)"),
        ("DenseNet", r"densenet"), ("Xception", r"xception"), ("Inception", r"inception"),
        ("ConvNeXt", r"convnext"), ("NFNet", r"nfnet"), ("VGG", r"\bvgg"),
        ("MobileNet", r"mobilenet"), ("RegNet", r"regnet")),
    "transformer": (("ViT", r"\bvit\b|vision transformer"), ("Swin", r"swin"),
                    ("DeBERTa", r"deberta"), ("RoBERTa", r"roberta"), ("BERT", r"\bbert\b"),
                    ("CTransPath / UNI", r"transpath|\buni\b"), ("XLM", r"\bxlm")),
}  # fmt: skip
# How predictions are combined, by the shape the page draws: the user's four kinds.
TYPE_OF_KIND = {
    "stacking": "stacking", "seed average": "bagging", "fold average": "bagging",
    "weighted average": "averaging", "simple average": "averaging", "rank average": "averaging",
    "blend": "averaging", "voting": "averaging",
}  # fmt: skip
TYPES = ("boosting", "bagging", "stacking", "averaging")
BOOSTING_FAMILY = "gradient boosting"
BAGGING_FAMILY = "random forest or extra trees"


def ensemble_type(kind: str) -> str:
    """The shape a way of combining predictions is drawn with."""
    return TYPE_OF_KIND.get(kind, "averaging")


# The ways of combining models, outermost first: a stack of seed-averaged models is a stack.
METHODS = ("stacking", "averaging", "bagging")


def combining_method(kinds: set[str]) -> str:
    """How a solution combines its models: the outermost of the ways it uses."""
    used = {ensemble_type(k) for k in kinds}
    return next(m for m in METHODS if m in used)


def _algorithms(family: str, text: str) -> list[str]:
    words = text.lower()
    return [name for name, pattern in ALGORITHMS.get(family, ()) if re.search(pattern, words)]


def model_shape(family: str | None) -> str:
    """The shape a base model is drawn with: boosting and bagging are ensembles themselves."""
    return {BOOSTING_FAMILY: "boosting", BAGGING_FAMILY: "bagging"}.get(family or "", "model")


def _rank_number(rank: object) -> object:
    """A rank the page can compare. The gold study's table stores it as text ("2"), the other
    layers as a number, and the percentile rule tests for a number, so a text rank was silently
    dropped. Anything that is not a plain whole number is passed through untouched."""
    text = str(rank).strip()
    return int(text) if text.isdigit() else rank


def _sources(text: str | None) -> list[str]:
    return re.findall(r"https?://[^\s;,)\]]+", text or "")


def _number(text: str | None) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return None


def rain_cloud(scores: Sequence[tuple[int, float, str]], higher_is_better: bool) -> Json:
    """A leaderboard as rain (dots), cloud (density) and box, plus the top ranks. Teams past
    the worse whisker (1.5 interquartile ranges) are counted but not drawn."""
    board = sorted(scores)
    values = sorted(s for _, s, _ in board)
    q1, median, q3 = statistics.quantiles(values, n=4) if len(values) > 1 else values * 3
    spread = q3 - q1
    low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
    if higher_is_better:
        kept = [b for b in board if b[1] >= low]
    else:
        kept = [b for b in board if b[1] <= high]
    shown = sorted(s for _, s, _ in kept)
    step = max(1, -(-len(kept) // DOTS))
    dots = [[s, r] for r, s, _ in kept[::step]]
    lo, hi = shown[0], shown[-1]
    width = (hi - lo) or 1.0
    band = 1.06 * (statistics.pstdev(shown) or width / 10) * len(shown) ** -0.2  # Silverman
    xs = [lo + width * i / (CLOUD_POINTS - 1) for i in range(CLOUD_POINTS)]
    density = [sum(math.exp(-0.5 * ((x - v) / band) ** 2) for v in shown) for x in xs]
    peak = max(density) or 1.0
    # user 2026-12-22 ("add mode in hover text"): the mode is the cloud's highest point, the
    # score where the drawn teams are densest; its rank, the team nearest that score
    mode = xs[density.index(max(density))]
    mode_rank = min(kept, key=lambda b: (abs(b[1] - mode), b[0]))[0]
    return {
        "teams": len(board),
        "hidden": len(board) - len(kept),
        "worst_drawn": shown[0] if higher_is_better else shown[-1],
        # user 2026-12-11: the mean of the teams drawn (those past the whisker pulled it outside
        # the cloud: Feedback Prize ELL)
        "box": {"q1": q1, "median": median, "q3": q3, "mean": statistics.fmean(shown),
                "low": max(lo, low), "high": min(hi, high), "mode": mode, "mode_rank": mode_rank},
        "dots": dots,
        "cloud": [[x, d / peak] for x, d in zip(xs, density, strict=True)],
        "top": [{"rank": r, "score": s, "team": t} for r, s, t in board[:TOP]],
        "first": board[0][1],
    }  # fmt: skip


def _leaderboards(con: sqlite3.Connection, higher: dict[str, bool]) -> dict[str, Json]:
    if not has_table(con, "leaderboard_entry"):
        return {}
    rows: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for slug, rank, score, team in con.execute(
        "SELECT competition_slug, private_rank, private_score, team FROM leaderboard_entry "
        "WHERE private_score IS NOT NULL AND private_rank IS NOT NULL "
        "AND (benchmark IS NULL OR benchmark IN ('', 'False', '0')) AND confidence = 'gold'"
    ):  # fmt: skip  user 2026-12-22: Meta Kaggle's whole boards rank a meta-study's scores only
        rows[slug].append((int(rank), float(score), team or ""))
    return {slug: rain_cloud(board, higher.get(slug, True))
            for slug, board in rows.items() if len(board) > 3}  # fmt: skip


def _rank_teams(con: sqlite3.Connection) -> dict[tuple[str, int], tuple[str, float]]:
    """Each competition's team and private score by private rank, from Meta Kaggle's teams (the
    kaggle-solutions source names its solutions by rank only)."""
    if not has_table(con, "kaggle_team"):
        return {}
    found: dict[tuple[str, int], tuple[str, float]] = {}
    for slug, rank, score, team in con.execute(
        "SELECT k.slug, t.private_rank, t.private_score, t.name FROM kaggle_team t "
        "JOIN kaggle_competition k ON k.id = t.competition_id WHERE t.private_rank IS NOT NULL "
        "AND t.private_rank <= 100 AND (t.is_benchmark IS NULL OR t.is_benchmark "
        "IN ('', 'False', '0'))"):  # fmt: skip
        number = _number(str(score))
        found[(slug, int(rank))] = (team or "", number if number is not None else math.nan)
    return found


def _runtimes(con: sqlite3.Connection) -> list[Json]:
    if not has_table(con, "notebook_runtime"):
        return []
    keys = ("notebook", "competition", "rank", "team", "solution", "libraries", "rows",
            "columns", "hours", "basis", "outcome")  # fmt: skip
    return [dict(zip(keys, row, strict=True)) for row in con.execute(
        "SELECT notebook, competition_slug, rank, team, solution_id, libraries, train_rows, "
        "columns, hours, basis, outcome FROM notebook_runtime ORDER BY competition_slug, "
        "CAST(rank AS INTEGER)")]  # fmt: skip


def _estimate(steps: list[Json], validation: str | None, size: Json, model: Any) -> Json | None:
    """The calibrated run-time estimate of a solution on the workstation (ticket 14), at the
    competition's training size; None when rows or features are not known."""
    if not (size["rows"] and size["features"]):
        return None
    found = solution_estimate([s["technique"] for s in steps if s["technique"]],
                              validation or "", float(size["rows"]), float(size["features"]),
                              model)  # fmt: skip
    if found.seconds is None:
        return None
    hours = [None if v is None else v / 3600 for v in (found.seconds, found.low, found.high)]
    return {"hours": hours[0], "low": hours[1], "high": hours[2], "tier": found.tier,
            "terms": list(found.terms)}  # fmt: skip


def _profiles(con: sqlite3.Connection) -> dict[str, dict[str, str]]:
    if not has_table(con, "dataset_profile"):
        return {}
    found: dict[str, dict[str, str]] = defaultdict(dict)
    for slug, name, value in con.execute(
            "SELECT competition_slug, field, value FROM dataset_profile ORDER BY id"):  # fmt: skip
        if value and name not in found[slug]:
            found[slug][name] = value
    return found


def _size(profile: dict[str, str], runs: list[Json]) -> dict[str, Any]:
    """Rows and features of the training data, and its size on disk; rows and features come
    from the timed notebooks when they read them, else from the profile."""
    timed = [r for r in runs if r["rows"]]
    rows = max((r["rows"] for r in timed), default=None) or _number(profile.get("rows_count"))
    cols = (max((r["columns"] for r in runs if r["columns"]), default=None)
            or _number(profile.get("columns_count")))  # fmt: skip
    return {"rows": rows, "features": cols, "size_gb": _number(profile.get("size_gb")),
            "download_gb": _number(profile.get("download_gb")),
            "rows_from": "timed notebook" if timed else "profile",
            "size_from": "hand-checked study" if profile.get("size_gb") else ""}  # fmt: skip


def _meta_kaggle_sizes(con: sqlite3.Connection, competitions: dict[str, Json]) -> None:
    """A competition without a measured size takes Meta Kaggle's: of its two byte counts the
    larger is the data on disk and the smaller the download (the file swaps the two columns for
    some competitions, e.g. IEEE-CIS). Rows and features stay unknown: they need the data."""
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    if "total_compressed_bytes" not in columns:  # a database built before sizes were imported
        return
    for slug, packed, unpacked in con.execute(
            "SELECT slug, total_compressed_bytes, total_uncompressed_bytes FROM kaggle_competition "
            "WHERE total_compressed_bytes > 0 OR total_uncompressed_bytes > 0"):  # fmt: skip
        comp = competitions.get(slug)
        if comp is None or comp["size"]["size_gb"]:
            continue
        both = [b for b in (packed, unpacked) if b]
        comp["size"] |= {"size_gb": round(max(both) / 1e9, 3),
                         "download_gb": round(min(both) / 1e9, 3), "size_from": "Meta Kaggle"}


def _tags(con: sqlite3.Connection) -> dict[str, dict[str, list[str]]]:
    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for slug, group, name in con.execute(
        "SELECT DISTINCT c.competition_slug, t.tag_group, t.name FROM competition_tag c "
        "JOIN tag t ON t.id = c.tag_id ORDER BY t.tag_group, t.name"
    ):  # fmt: skip
        shown = page_group(group)
        if shown:
            found[slug][shown].append(shown_tag(group, name))
    return found


# ADR 0021: the page's one Task group is the build's task_class tag; the recommender's 4-value
# task tag is not shown beside it (it would be a second, partial copy)
PAGE_GROUP: dict[str, str | None] = {"task_class": "task", "task": None}


def page_group(group: str) -> str | None:
    """The group a stored tag group shows under on the page, None when it is not shown."""
    return PAGE_GROUP.get(group, group)


def shown_tag(group: str, name: str) -> str:
    """A tag's label (catalog/normalize.yml): a validation tag id or rule name by its one value,
    a problem type by its closed set; the stored name otherwise."""
    if group == "validation":
        return normalize.label(group, name) or name
    if group == "task_class":
        return normalize.label("task", name) or name
    if group == "algorithm":
        return normalize.label("algorithm", name) or name
    return name


NORMALIZE_FILE = Path(__file__).resolve().parents[2] / "catalog" / "normalize.yml"


def normalize_file(path: Path = NORMALIZE_FILE) -> Json:
    """The normalization dictionary as written (every label's variants and the one name each
    becomes), for the Tags page to show; empty text when the file is not there yet."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return {"path": "catalog/" + path.name, "text": text}


def tag_list(con: sqlite3.Connection) -> list[Json]:
    """Every tag, by its group (user 2026-12-06: all tags in a tab, by category): how many
    Meta Kaggle competitions carry it, and the solutions tagged with it (method or data), so
    the page counts them for the picked category, period and prize."""
    # how many have a money prize (user 2026-12-06: prize colours on every chart)
    money = {slug for slug, (_, prize) in _category_of(con).items() if prize}
    sols: dict[int, list[str]] = defaultdict(list)
    for tid, sid in con.execute(
        "SELECT DISTINCT tag_id, solution_id FROM solution_tag ORDER BY solution_id"
    ):  # fmt: skip
        sols[tid].append(sid)
    if has_table(con, "writeup_tag"):  # the Meta Kaggle write-up teams' tags
        for tid, team in con.execute(
            "SELECT DISTINCT tag_id, kaggle_team_id FROM writeup_tag ORDER BY kaggle_team_id"
        ):  # fmt: skip
            sols[tid].append(team_solution(team))
    # which build step wrote each tag, and how often (user 2026-12-06: the Tags page explains
    # where every tag comes from)
    steps: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for table in ("competition_tag", "writeup_tag", "solution_tag"):
        if has_table(con, table):
            for tid, by, n in con.execute(
                f"SELECT tag_id, extracted_by, COUNT(*) FROM {table} GROUP BY 1, 2"  # noqa: S608
            ):  # fmt: skip
                steps[tid][by] += n
    # tags that share one label (catalog/normalize.yml: kfold-stratified and "stratified
    # validation" are both "stratified k-fold") are one entry: their competitions and solutions
    # are counted once; the stored names stay as "stored"
    comps_of: dict[int, set[str]] = defaultdict(set)
    for tid, slug in con.execute("SELECT DISTINCT tag_id, competition_slug FROM competition_tag"):
        comps_of[tid].add(slug)
    merged: dict[tuple[str, str], Json] = {}
    for tid, group, name, confidence in con.execute(
            "SELECT id, tag_group, name, confidence FROM tag ORDER BY tag_group, name"):
        shown, page = shown_tag(group, name), page_group(group)
        if page is None:
            continue
        e = merged.setdefault((page, shown), {
            "group": page, "name": shown, "confidence": confidence, "stored": [],
            "comps": set(), "solutions": [], "steps": defaultdict(int)})
        e["stored"].append(name)
        e["comps"] |= comps_of.get(tid, set())
        e["solutions"] = sorted(set(e["solutions"]) | set(sols.get(tid, [])))
        for by, n in steps.get(tid, {}).items():
            e["steps"][by] += n
        if confidence != e["confidence"]:
            e["confidence"] = "gold" if "gold" in (confidence, e["confidence"]) else confidence
    out = []
    for e in merged.values():
        comps = e.pop("comps")
        out.append({**e, "kaggle": len(comps), "kaggle_prize": len(comps & money),
                    "steps": dict(e["steps"])})  # fmt: skip
    return sorted(out, key=lambda t: (t["group"], t["name"]))


def _solution_tags(con: sqlite3.Connection) -> dict[str, dict[str, list[str]]]:
    """Each solution's tags by group: a gold solution's (solution_tag), and a Meta Kaggle
    write-up team's (writeup_tag: kaggle_atlas.enrich and the validation rules)."""
    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sid, group, name in con.execute(
        "SELECT DISTINCT s.solution_id, t.tag_group, t.name FROM solution_tag s "
        "JOIN tag t ON t.id = s.tag_id WHERE s.kind = 'method' ORDER BY t.name"
    ):  # fmt: skip
        found[sid][group].append(shown_tag(group, name))
    if has_table(con, "writeup_tag"):
        for team, group, name in con.execute(
            "SELECT DISTINCT w.kaggle_team_id, t.tag_group, t.name FROM writeup_tag w "
            "JOIN tag t ON t.id = w.tag_id ORDER BY t.name"
        ):  # fmt: skip
            found[team_solution(team)][group].append(shown_tag(group, name))
    return {sid: {g: sorted(set(n)) for g, n in groups.items()} for sid, groups in found.items()}


def _flat(tags: dict[str, list[str]]) -> list[str]:
    return sorted({name for names in tags.values() for name in names})


def _lessons(con: sqlite3.Connection) -> dict[str, list[Json]]:
    found: dict[str, list[Json]] = defaultdict(list)
    for slug, rank, author, lesson, quotes, section in con.execute(
            "SELECT competition_slug, rank, author, lesson, quotes, section FROM lesson "
            "ORDER BY id"):  # fmt: skip
        found[slug].append({"rank": rank, "author": author, "lesson": lesson,
                            "quotes": json.loads(quotes or "[]"), "section": section})  # fmt: skip
    return found


def _steps(con: sqlite3.Connection) -> dict[str, list[Json]]:
    found: dict[str, list[Json]] = defaultdict(list)
    for sid, stage, name, how, why, technique, origin, certain, learning in con.execute(
        "SELECT p.solution_id, p.stage, p.name, p.how, p.why, t.name, p.origin, p.certain, "
        "p.learning FROM pipeline_step p LEFT JOIN technique t ON t.id = p.technique_id "
        "ORDER BY p.solution_id, p.position"
    ):  # fmt: skip
        found[sid].append(
            {
                "stage": stage,
                "name": name or "",
                "how": how or "",
                "why": why or "",
                "technique": technique or "",
                "origin": origin or "",
                "certain": bool(certain),
                "learning": "" if learning in (None, "", "not learned") else learning,
            }
        )
    return found


def _models(steps: list[Json]) -> list[Json]:
    """The base models of a solution: its model-family steps, certain or not, with their algorithms
    and the shape they are drawn with."""
    models = []
    for step in steps:
        if step["stage"] == "ML model" and step["technique"] in MODEL_FAMILIES:
            family = step["technique"]
            algorithms = _algorithms(family, f"{step['name']} {step['how']}")
            models.append({"name": step["name"], "family": family, "algorithms": algorithms,
                           "certain": step["certain"], "shape": model_shape(family),
                           "text": f"{step['name']} {step['how']}"})  # fmt: skip
    return models


def ensemble_graph(models: list[Json], parts: list[Json], vocabulary: Any) -> Json:
    """How a solution's models feed its ensemble parts: each part's inputs are the base
    models its members name, or an earlier part whose kind a member names (an average of a
    stack). A member no model step names becomes a base model of its own."""
    family_shape = {"gradient boosting": "boosting", "trees": "bagging"}
    base = [{k: m[k] for k in ("name", "family", "algorithms", "shape")} for m in models]
    names = [set(vocabulary.models_in(m["text"])) for m in models]
    drawn: list[Json] = []
    for part in sorted(parts, key=lambda p: p["position"]):
        inputs: list[tuple[str, int]] = []
        for member in part["members"]:
            earlier = [i for i, p in enumerate(drawn) if p["kind"] == member]
            if earlier:
                inputs.append(("part", earlier[-1]))
                continue
            found = [i for i, n in enumerate(names) if member in n]
            if not found and member in vocabulary.models:
                family = vocabulary.models[member].family
                base.append({"name": member, "family": family, "algorithms": [],
                             "shape": family_shape.get(family, "model")})  # fmt: skip
                names.append({member})
                found = [len(base) - 1]
            inputs += [("model", i) for i in found]
        if not inputs:  # the part names no model: it combines the solution's models
            inputs = [("model", i) for i in range(len(base))]
        drawn.append({**part, "inputs": list(dict.fromkeys(inputs))})
    return {"models": base, "parts": drawn}


def _paths(models: list[Json]) -> list[tuple[str, str | None, str | None]]:
    """(model family, ML algorithm, implementation) routes of a solution through the Sankey
    (ticket 130: the family is the ML algorithm's group); a big ML algorithm without a named
    implementation goes to "not named", a small one has no implementation column."""
    paths: list[tuple[str, str | None, str | None]] = []
    for m in models:
        if not m["certain"]:
            continue
        ml = m["family"]
        family = normalize.family_of(ml) or ml
        if ml in ALGORITHMS:
            paths += [(family, ml, a) for a in (m["algorithms"] or [NOT_NAMED])]
        else:
            paths.append((family, ml, None))
    return list(dict.fromkeys(paths)) or [(NOT_REPORTED, None, None)]


def task_evidence(con: sqlite3.Connection) -> dict[str, str]:
    """Each competition's Task rule, as the build stored it (its task_class tag's evidence)."""
    return {slug: why or "" for slug, why in con.execute(
        "SELECT c.competition_slug, c.evidence FROM competition_tag c "
        "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group = 'task_class'")}  # fmt: skip


def _gold_task(study_task: str | None, metric: str | None, stored: list[str] | None = None,
               why: str = "") -> Json:  # fmt: skip
    """A competition's Task (ADR 0021): the one the build stored (kaggle_atlas.task, from every
    rule and the reviewed file), else the same rules on its study task and metric. A hand-checked
    study's own label ("Fraud detection") is its subject, kept as problem_stated."""
    if stored:
        found, found_from = stored[0], why or "the build (kaggle_atlas.task)"
    else:
        found, found_from = task_of(study_task, metric)
    return {"task": found, "task_from": found_from, "task_family": task_rules.family(found)}


def task_of(study_task: str | None, metric: str | None, texts: str = "") -> tuple[str, str]:
    """A competition's Task when the build stored none (ADR 0021; kaggle_atlas.task)."""
    return task_rules.classify(task_rules.Facts("", metric=metric or "", task_tag=study_task,
                                                texts=texts))  # fmt: skip


def main_kind(comp: Json) -> str:
    """A competition's main kind of data (kaggle_atlas.task.main_kind) from its kinds of data."""
    kinds = [k.strip() for k in (comp.get("data_types") or "").split(";") if k.strip()]
    return task_rules.main_kind(kinds, bool(comp.get("signal_kind")))


def sankeys(competitions: dict[str, Json]) -> dict[str, Json]:
    """The Sankey with the N most solved competitions drawn and the rest pooled, for each N of
    SANKEY_TOPS ("all" pools none)."""
    return {str(n or "all"): sankey(competitions, n) for n in SANKEY_TOPS}


def sankey(competitions: dict[str, Json], top_n: int | None = 25) -> Json:
    """Weighted links domain → task family → kind of data → model family → ML algorithm →
    implementation → competition (user 2026-12-07: the models before the competitions; tickets
    129 and 130: the layered graph's columns, in its order). A competition is drawn under each of
    its domains and kinds of data, and a solution with k routes counts 1/k on each, so every
    column adds up to the solutions. A route's last model node (its implementation, or its ML
    algorithm when that has no implementation column) links to the competition. Only the ``top_n`` most solved
    competitions get their own node (all of them with None); the rest are pooled as
    OTHER_COMPETITIONS. The task column uses the Task's coarse family (ADR 0021: 8 colours at
    most)."""
    weight: dict[tuple[str, str, str], float] = defaultdict(float)  # (source, target, domain)
    ranked = sorted(competitions, key=lambda c: (-len(competitions[c]["solutions"]), c))
    top = set(ranked[:top_n] if top_n else ranked)
    for slug, comp in competitions.items():
        domains, problem = domains_of(comp), comp["task_family"]
        kinds = list((comp.get("tags") or {}).get("input_data") or []) or [NOT_KNOWN]
        node = slug if slug in top else OTHER_COMPETITIONS
        for sol in comp["solutions"]:
            routes = _paths(sol["models"])
            for domain in domains:
                weight[(f"domain:{domain}", f"problem:{problem}", domain)] += 1 / len(domains)
                for kind in kinds:
                    part = 1 / (len(domains) * len(kinds))
                    weight[(f"problem:{problem}", f"kind:{kind}", domain)] += part
                    share = part / len(routes)
                    for family, ml, algorithm in routes:
                        weight[(f"kind:{kind}", f"family:{family}", domain)] += share
                        last = f"family:{family}"
                        for column, value in (("ml", ml), ("algorithm", algorithm)):
                            if value:
                                weight[(last, f"{column}:{value}", "")] += share
                                last = f"{column}:{value}"
                        weight[(last, f"competition:{node}", domain)] += share
    # the links between model columns carry no domain, so they are one band per pair
    links = [{"source": s, "target": t, "domain": d, "value": round(v, 6)}
             for (s, t, d), v in sorted(weight.items())]  # fmt: skip
    nodes = sorted({n for s, t, _ in weight for n in (s, t)})
    return {"nodes": nodes, "links": links, "top": sorted(top)}


PAIR_TOP = 10  # "placed" means the solution finished this high on the private leaderboard
PAIR_MIN = 20  # under this many solutions a pair's share is noise, and the page says so
PAIR_DRAWN = 12  # the most-combined names each level draws
PAIR_SETS = 25  # the exact stacks each level draws


class _PairScore:
    """Ticket 149: for each pair of names combined, how many ranked solutions used it and how
    many placed in the top ``PAIR_TOP``. Two levels: the ML algorithm a solution combined
    (gradient boosting, convolutional network) and the variant it ran (XGBoost, LightGBM).
    The share is of the solutions the atlas holds, which lean towards winners, so the page
    reads it against the same share over every ranked solution, never as a chance of winning."""

    LEVELS = ("family", "ml", "variant")

    def __init__(self) -> None:
        def cells() -> Any:
            return {k: defaultdict(lambda: [0, 0]) for k in self.LEVELS}

        self.pairs, self.names, self.sets, self.sizes = cells(), cells(), cells(), cells()
        self.ranked: Counter[str] = Counter()
        self.placed: Counter[str] = Counter()

    def names_of(self, solution: Json, level: str) -> list[str]:
        """What the solution ran at this level: its ML algorithms, or the variants of them.

        Most ML algorithms name no variant at all - nearest neighbours, a multilayer perceptron,
        a linear model - so at the variant level such a model stands for itself (user 2026-12-26);
        dropping it would leave only boosting and the deep nets, as if nothing else were run.
        """
        models = solution.get("models") or ()
        if level == "family":
            return sorted({normalize.family_of(m["family"]) or m["family"]
                           for m in models if m.get("family")})
        if level == "variant":
            def finest(model: Json) -> tuple[str, ...]:
                named = tuple(model["algorithms"] or ())
                return named or ((model["family"],) if model.get("family") else ())

            return sorted({a for m in models for a in finest(m)})
        return sorted({m["family"] for m in models if m.get("family")})

    def add(self, solution: Json) -> None:
        """One solution counted at both levels; unranked ones, and ones naming no model, are
        left out. A solution counts once per level: in each pair it combines, in the exact set
        it ran (the set is what a pair view cannot show), and in that set's size."""
        rank = solution.get("rank")
        if not isinstance(rank, int):
            return
        placed = rank <= PAIR_TOP
        for level in self.LEVELS:
            names = self.names_of(solution, level)
            if not names:
                continue
            self.ranked[level] += 1
            self.placed[level] += placed
            for name in names:
                self._bump(self.names[level][name], placed)
            for pair in combinations(names, 2):
                self._bump(self.pairs[level][pair], placed)
            self._bump(self.sets[level][" + ".join(names)], placed)
            self._bump(self.sizes[level][len(names)], placed)

    @staticmethod
    def _bump(cell: list[int], placed: bool) -> None:
        cell[0] += 1
        cell[1] += placed

    def group_of(self, level: str, name: str) -> str:
        """The band a name sits in: an ML algorithm's model family, a variant's ML algorithm."""
        if level == "family":
            return name  # the top of the hierarchy bands into itself
        if level == "variant":
            # a name that is itself an ML algorithm bands into itself
            return normalize.ml_model_of(name) or (name if normalize.family_of(name) else NOT_NAMED)
        return normalize.family_of(name) or NOT_NAMED

    def level(self, level: str) -> Json:
        """One level, ready for the page: the names drawn and their band, every pair of them,
        the exact sets most run, and how many names a solution runs at once."""
        names = self.names[level]
        most = sorted(names.items(), key=lambda kv: (-kv[1][0], kv[0]))
        drawn = [n for n, _ in most[:PAIR_DRAWN]]
        # the band groups the rows, so Neural networks sit together, not scattered by count
        order = sorted(drawn, key=lambda n: (self.group_of(level, n), -names[n][0]))
        # a stack under PAIR_MIN is noise, so it is counted and named, not drawn as a bar
        # whose rate the reader cannot use (user 2026-12-26: most columns read "n<20")
        ordered = sorted(self.sets[level].items(), key=lambda kv: (-kv[1][0], kv[0]))
        sets = [kv for kv in ordered if kv[1][0] >= PAIR_MIN][:PAIR_SETS]
        thin = [kv for kv in ordered if kv[1][0] < PAIR_MIN]
        ranked = self.ranked[level]
        return {
            "names": order,
            "group_of": {n: self.group_of(level, n) for n in order},
            # [a, b, solutions, placed], every pair of the drawn names that was combined
            "pairs": [[a, b, n, hit] for (a, b), (n, hit) in sorted(self.pairs[level].items())
                      if a in drawn and b in drawn],
            "each": {n: names[n] for n in order},
            # [the names joined by " + ", solutions, placed]: the whole stack, most run first
            "sets": [[s, n, hit] for s, (n, hit) in sets],
            "sets_drawn": sum(n for _, (n, _) in sets),
            # the stacks too thin to draw, so the view can say what it left out
            "sets_thin": [len(thin), sum(n for _, (n, _) in thin)],
            # [how many names at once, solutions, placed]
            "sizes": [[k, n, hit] for k, (n, hit) in sorted(self.sizes[level].items())],
            "ranked": ranked,
            "placed": self.placed[level],
            "baseline": round(100 * self.placed[level] / ranked, 1) if ranked else 0.0,
        }  # fmt: skip

    def json(self) -> Json:
        """Both levels, each with the baseline it is read against."""
        return {
            "top": PAIR_TOP, "min": PAIR_MIN,
            "levels": {k: self.level(k) for k in self.LEVELS},
        }  # fmt: skip


def _ensembles(competitions: dict[str, Json], parts: list[Part],
               vocabulary: Vocabulary) -> dict[str, Json]:  # fmt: skip
    """Over every reported solution (gold and write-up): how many combine models, per type and
    kind, the algorithm sets combined, how often two algorithms are combined, the meta-learners,
    and the types per domain tag (a competition with several counts in each)."""
    family_of = {name: m.family for name, m in vocabulary.models.items()}
    domain_of = {s["id"]: domains_of(c) for c in competitions.values() for s in c["solutions"]}
    solution_of = {s["id"]: s for c in competitions.values() for s in c["solutions"]}

    def having(family: str) -> set[str]:
        return {s["id"] for c in competitions.values() for s in c["solutions"]
                if any(m["family"] == family and m["certain"] for m in s["models"])}  # fmt: skip

    result = {}
    mine = [p for p in parts if p.solution_id in domain_of]
    by_solution: dict[str, list[Any]] = defaultdict(list)
    for p in mine:
        by_solution[p.solution_id].append(p)
    types: dict[str, set[str]] = {t: set() for t in TYPES}
    types["boosting"] = having(BOOSTING_FAMILY)
    types["bagging"] |= having(BAGGING_FAMILY)
    kinds: dict[str, set[str]] = defaultdict(set)
    for p in mine:
        types[ensemble_type(p.kind)].add(p.solution_id)
        kinds[p.kind].add(p.solution_id)
    combos: dict[str, Counter[str]] = defaultdict(Counter)
    pairs: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    used: Counter[str] = Counter()
    meta: Counter[str] = Counter()
    scored = _PairScore()  # ticket 149: the same names, by how the solution placed
    for solution in solution_of.values():
        scored.add(solution)
    for sparts in by_solution.values():
        members = sorted({m for p in sparts for m in p.members if m in family_of})
        method = combining_method({p.kind for p in sparts})
        if len(members) > 1:
            combos[" + ".join(members)][method] += 1
        used.update(members)
        for pair in combinations(members, 2):
            pairs[pair][method] += 1
        meta.update({m for p in sparts if p.kind == "stacking" for m in p.meta_learner})
    top = [m for m, _ in used.most_common(12)]
    domains: dict[str, Counter[str]] = defaultdict(Counter)
    for t, sids in types.items():
        for sid in sids:
            for d in domain_of.get(sid, ()):  # each of the competition's domain tags
                domains[d][t] += 1
    result["all"] = {
        "solutions": len(domain_of),
        "with_ensemble": len(by_solution),
        "types": {t: len(s) for t, s in types.items()},
        "kinds": {k: len(kinds.get(k, ())) for k in vocabulary.kinds},
        "kind_type": {k: ensemble_type(k) for k in vocabulary.kinds},
        "methods": list(METHODS),
        # [algorithms, solutions, {method: solutions}], most combined first
        "combinations": [[c, m.total(), dict(m)] for c, m in sorted(
            combos.items(), key=lambda kv: (-kv[1].total(), kv[0]))[:15]],
        "models": top,
        "family_of": {m: family_of[m] for m in top},
        "pairs": [[a, b, m.total(), dict(m)] for (a, b), m in pairs.items()
                  if a in top and b in top],
        "placed": scored.json(),  # ticket 149: the same pairs, by where the solution placed
        "meta_learners": meta.most_common(10),
        "domains": {d: dict(c) for d, c in sorted(domains.items())},
    }  # fmt: skip
    return result


# Ways winners combine models beyond averaging, voting and stacking (the ensemble types
# above): (key, label, one-line definition, pattern on a step's technique name).
BEYOND_AVERAGING = (
    ("pseudo", "Pseudo-labelling",
     "an ensemble labels the test rows and a new model trains on them as well",
     r"pseudo.?label"),
    ("distillation", "Knowledge distillation",
     "one small model is trained to copy an ensemble's predictions, so it runs fast",
     r"distill"),
    ("hill_climbing", "Hill-climbing selection",
     "models are added greedily while the validation score improves (Caruana's selection)",
     r"hill.?climb"),
    ("snapshot", "Snapshot ensembles",
     "checkpoints of one training run are averaged",
     r"snapshot.?ensembl"),
    ("tta", "Test-time augmentation",
     "one model averaged over augmented copies of each input (flips, crops, shifts)",
     r"test.?time.?augment|\btta\b"),
    ("box_fusion", "Detection box fusion",
     "the boxes of several detectors are merged: weighted boxes fusion, non-maximum suppression",
     r"boxes?.?fusion|non.?maximum.?suppression|\bwbf\b|\bnms\b"),
    ("chained", "Chained models",
     "models run one after another or a gate picks one: cascades, two-stage pipelines, "
     "mixtures of experts (not one detector such as Cascade R-CNN or Hybrid Task Cascade, nor a "
     "model trained in two stages)",
     r"(?<!hybrid task )\bcascade\b(?!.?r.?cnn)|two.?stage(?!.?(training|fitting|math|sft|fine))"
     r"|mixture.?of.?experts"),
)  # fmt: skip


def beyond_averaging(names: Iterable[str]) -> list[str]:
    """The BEYOND_AVERAGING keys that step technique names name, in BEYOND_AVERAGING order."""
    text = " | ".join(n.removeprefix("new:").replace("-", " ") for n in names).lower()
    return [key for key, _, _, pattern in BEYOND_AVERAGING
            if re.search(pattern, text)]  # fmt: skip


def beyond_by_team(con: sqlite3.Connection) -> dict[int, dict[str, bool]]:
    """Per Meta Kaggle team, the ways beyond averaging its used steps name, and whether a quote
    checks each (a technique no rule ties to ours is named, but not checked)."""
    found: dict[int, dict[str, bool]] = defaultdict(dict)
    if not has_table(con, "writeup_step"):
        return {}
    for team, name, verified in con.execute(
        "SELECT kaggle_team_id, technique_name, verified FROM writeup_step "
        "WHERE usage_status = 'final_used' ORDER BY kaggle_team_id"
    ):  # fmt: skip
        for key in beyond_averaging([name]):
            found[team][key] = found[team].get(key, False) or bool(verified)
    return dict(found)


def _feature_classes(con: sqlite3.Connection, competitions: dict[str, Json]) -> None:
    """Each solution's feature class, and for a vague write-up what its text says about
    features: stored by the build (kaggle_atlas.feature_clarity). A solution the build did not
    classify (a database built before that step) gets its class by the same rule, no text."""
    stored = stored_clarity(con)
    steps = writeup_feature_steps(con) if len(stored) < sum(
        len(c["solutions"]) for c in competitions.values()) else {}
    for comp in competitions.values():
        for sol in comp["solutions"]:
            row = stored.get(sol["id"])
            if row is not None:
                sol["fe_class"] = row["class"]
                if row["class"] in FE_VAGUE and row["text"] is not None:
                    sol["fe_text"] = row["text"]
                continue
            if sol["fidelity"] == WRITEUP_FIDELITY:
                names, augmented = steps.get(int(sol["id"].removeprefix("meta-kaggle-team-")),
                                             ([], False))  # fmt: skip
            else:  # hand-checked: its feature steps are named
                names = [st["name"] for st in sol["steps"] if st["stage"] == "Feature engineering"]
                augmented = False
            sol["fe_class"] = feature_class(names, augmented, comp["main_kind"])


def competition_inputs(con: sqlite3.Connection) -> dict[str, list[Json]]:
    """Each gold competition's input categories (what kind of data it gives), with the column
    or file names each rests on and where the study found them, in the study's order
    (kaggle_atlas.feature_study; user 2026-12-12)."""
    if not has_table(con, "competition_input"):
        return {}
    out: dict[str, list[Json]] = defaultdict(list)
    for slug, category, evidence, found in con.execute(
        "SELECT competition_slug, category, evidence, found_in FROM competition_input ORDER BY id"
    ):
        out[slug].append({"category": category, "evidence": evidence or "", "from": found or ""})
    rank = {c: i for i, c in enumerate(INPUT_CATEGORIES)}
    for rows in out.values():
        rows.sort(key=lambda r: rank.get(r["category"], len(rank)))
    return dict(out)


def feature_inputs(con: sqlite3.Connection) -> dict[str, list[list[Any]]]:
    """Each gold solution's feature steps per input category and feature family:
    [[category, family, steps]]. A step's input tags are inferred from its own words; a step
    that uses several categories counts in each."""
    if not all(has_table(con, t) for t in ("feature_step_tag", "technique_family")):
        return {}
    out: dict[str, list[list[Any]]] = defaultdict(list)
    for sid, category, family, n in con.execute(
        "SELECT p.solution_id, g.value, tf.family, count(DISTINCT g.step_id) "
        "FROM feature_step_tag g JOIN pipeline_step p ON p.id = g.step_id "
        "JOIN technique t ON t.id = p.technique_id "
        "JOIN technique_family tf ON tf.technique_name = t.name "
        "WHERE g.kind = 'input' GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
    ):  # fmt: skip
        out[str(sid)].append([category, family, n])
    return dict(out)


def competition_main_kinds(con: sqlite3.Connection) -> dict[str, str]:
    """The main kind of data of every competition with a solution, read as ``gather`` reads it
    (its study's data types, else its modality tags, else its input_data tag): for the build's
    feature_clarity step, which runs before any page."""
    tags = _tags(con)
    kinds: dict[str, list[str]] = {}
    for slug, data_types in con.execute(
        "SELECT slug, data_types FROM competition WHERE domain IS NOT NULL AND domain != ''"
    ):  # fmt: skip
        kinds[slug] = [k.strip() for k in (data_types or "").split(";") if k.strip()]
    if has_table(con, "writeup_step"):
        for (slug,) in con.execute(
            "SELECT DISTINCT k.slug FROM writeup_step w "
            "JOIN kaggle_team t ON t.id = w.kaggle_team_id "
            "JOIN kaggle_competition k ON k.id = t.competition_id "
            f"WHERE {SHOWN_STEPS}"  # user 2026-12-23: the steps the page shows, as feature_clarity
        ):  # fmt: skip
            kinds.setdefault(slug, [MODALITY.get(m, m.capitalize())
                                    for m in tags.get(slug, {}).get("modality", [])])  # fmt: skip
    out = {}
    for slug, found in kinds.items():
        found = found or list(tags.get(slug, {}).get("input_data", []))
        out[slug] = task_rules.main_kind(found, any(k in signal.SIGNAL_KINDS for k in found))
    return out


def _writeup_steps(con: sqlite3.Connection, code: bool = False) -> dict[int, list[Json]]:
    """Each Meta Kaggle team's verified, used steps, in the study's stages. User 2026-12-11: the
    steps read from linked code at build (``code``) are left out of the page and the tags: only
    Rule-based extraction and LLM extraction, run from the app, add what a solution's code does."""
    found: dict[int, list[Json]] = defaultdict(list)
    if not has_table(con, "writeup_step"):
        return found
    for team, stage, raw, technique, quote, by, url, reason, usage in con.execute(
        "SELECT w.kaggle_team_id, w.stage, w.technique_name, t.name, w.quote, w.extracted_by, "
        "w.matched_source, w.reason, w.usage_status FROM writeup_step w "
        "LEFT JOIN technique t ON t.id = w.technique_id "
        "WHERE w.verified = 1 AND (w.usage_status = 'final_used' OR w.extracted_by IN (?, ?)) "
        "AND (? OR w.extracted_by != ?) "
        "ORDER BY w.kaggle_team_id, w.extracted_by = ?, w.position",
        (CODE_EXTRACTED_BY, RULES_READING_BY, code, CODE_EXTRACTED_BY, CODE_EXTRACTED_BY)
    ):  # fmt: skip
        name = raw.removeprefix("new:").replace("-", " ")
        step = {
            "stage": WRITEUP_STAGE.get(stage, "ML model"), "name": name,
            "how": (quote or "")[:QUOTE_CHARS], "why": "", "technique": technique or "",
            "origin": WRITEUP_FIDELITY, "certain": True, "learning": "", "raw": raw,
        }  # fmt: skip
        if by == RULES_READING_BY:
            step["origin"] = RULES_READING_ORIGIN
        if by == CODE_EXTRACTED_BY:  # the code's detail, then its line as evidence
            detail = reason.split("; ", 1)[1] if "; " in reason else ""
            step.update(how=detail, code=(quote or "")[:QUOTE_CHARS], url=url or "",
                        origin=CODE_ORIGIN, where=reason.split("; ", 1)[0],
                        traced=usage == "final_used")  # fmt: skip
        found[team].append(step)
    for team, mine in list(found.items()):
        # a team's code steps not traced to the submission are shown only when none is traced:
        # its repository has no file the rules can follow to a submission (ticket 51)
        traced = any(st.get("traced") for st in mine)
        found[team] = [st for st in mine if st.get("traced", True) or not traced]
    return found


def code_links(con: sqlite3.Connection) -> dict[int, list[Json]]:
    """Each Meta Kaggle team's links to its own code (ticket 51): the repository, what the scan
    found (valid, holds solution code, file counts), and, once read on demand, how many steps
    the rules read from it (all, and those that lead to the submission)."""
    found: dict[int, list[Json]] = defaultdict(list)
    if not has_table(con, "solution_code_link"):
        return found
    # user 2026-12-17: where it was found, the write-up's text or its page (a build before: text)
    cols = {r[1] for r in con.execute("PRAGMA table_info(solution_code_link)")}
    where = "found_on" if "found_on" in cols else f"'{code_fetch.FOUND_TEXT}'"
    for row in con.execute(
        "SELECT kaggle_team_id, kind, repo, url, status, has_solution_code, py, ipynb, r, "
        f"commit_id, last_push, reason, fetched, steps, used, {where} FROM solution_code_link "
        "ORDER BY kaggle_team_id, kind, repo"
    ):  # fmt: skip
        team, kind, repo, url, status, has, py, ipynb, r, commit, push, reason = row[:12]
        fetched, steps, used, found_on = row[12:]
        found[team].append({
            "kind": kind, "repo": repo, "url": url, "status": status,
            "code": has == 1, "files": {"py": py or 0, "ipynb": ipynb or 0, "R": r or 0},
            "commit": (commit or "")[:12], "pushed": push or "", "reason": reason or "",
            "fetched": bool(fetched), "read": steps, "used": used, "found": found_on,
        })  # fmt: skip
    return found
    used = dict(con.execute("SELECT kaggle_team_id || ' ' || repo, count(*) FROM code_step "
                            "WHERE used = 1 GROUP BY 1"))  # fmt: skip
    for team, kind, repo, url, status, commit, steps in con.execute(
        "SELECT kaggle_team_id, kind, repo, url, status, commit_id, steps FROM code_link "
        "ORDER BY kaggle_team_id, kind, repo"
    ):  # fmt: skip
        found[team].append({"kind": kind, "repo": repo, "url": url, "status": status,
                            "commit": (commit or "")[:12], "read": steps,
                            "used": used.get(f"{team} {repo}", 0)})  # fmt: skip
    return found


def _writeup_models(steps: list[Json]) -> list[Json]:
    """A write-up team's base models: its model-family steps, each family once, with the
    algorithms its technique names and quotes name."""
    by_family: dict[str, Json] = {}
    for step in steps:
        family = step["technique"]
        if step["stage"] != "ML model" or family not in MODEL_FAMILIES:
            continue
        text = f"{step['raw'].replace('-', ' ')} {step['how']}"
        model = by_family.setdefault(family, {
            "name": family, "family": family, "algorithms": [], "certain": True,
            "shape": model_shape(family), "text": ""})  # fmt: skip
        model["algorithms"] = sorted({*model["algorithms"], *_algorithms(family, text)})
        model["text"] += " " + text
    return list(by_family.values())


def _iso_date(deadline: str | None) -> str:
    """A Meta Kaggle date ("05/25/2010 18:00:00") as 2010-05-25; empty when it has none."""
    found = re.match(r"(\d\d)/(\d\d)/(\d{4})", deadline or "")
    return f"{found[3]}-{found[1]}-{found[2]}" if found else ""


def _year(deadline: str | None) -> str | None:
    """The year of a Meta Kaggle date ("05/25/2010 18:00:00")."""
    found = re.search(r"\b(19|20)\d\d\b", deadline or "")
    return found.group(0) if found else None


def rules_steps(text: str) -> tuple[list[Json], dict[str, list[str]], list[Json]]:
    """A text read by the fixed rules (rules_reading.read_text) as a page solution's steps and
    tags, the way the build tags a write-up team (kaggle_atlas.enrich): its model steps give
    the model family and algorithms, every step its technique kind's class. For the solutions of
    the kaggle-solutions source (ticket kaggle-solutions 04), whose texts are not in the build.
    Also its models, as a write-up solution's (_writeup_models)."""
    from kaggle_atlas import rules_reading
    from kaggle_atlas.enrich import KIND_GROUP

    steps = []
    for found in rules_reading.read_text(text):
        steps.append({
            "stage": WRITEUP_STAGE.get(found["stage"], "ML model"), "name": found["technique"],
            "how": found["quote"][:QUOTE_CHARS], "why": "", "technique": found["technique"],
            "origin": RULES_READING_ORIGIN, "certain": True, "learning": "",
            "raw": found["technique"]})  # fmt: skip
    tagged: dict[str, set[str]] = defaultdict(set)
    models = _writeup_models(steps)
    for model in models:
        tagged["model_family"].add(normalize.family_of(model["family"]) or model["family"])
        tagged["algorithm"] |= set(model["algorithms"])
    kinds = tag_rules.technique_kinds()
    for step in steps:
        technique = str(step["technique"])
        group = KIND_GROUP.get(kinds.get(technique.lower(), ""))
        if group:
            tagged[group].add(technique)
    shown = {g: sorted({shown_tag(g, n) for n in names}) for g, names in sorted(tagged.items())}
    return ([{k: v for k, v in st.items() if k != "raw"} for st in steps], shown,
            [{k: v for k, v in m.items() if k != "text"} for m in models])  # fmt: skip


def _writeup_competitions(con: sqlite3.Connection, competitions: dict[str, Json],
                          tags: dict[str, dict[str, list[str]]], parts_of: dict[str, list[Json]],
                          vocabulary: Vocabulary) -> None:  # fmt: skip
    """Add every competition with a verified write-up team, and those teams as solutions; a
    team at the rank of a gold solution of the same competition is that solution, so skipped."""
    steps = _writeup_steps(con)
    if not steps:
        return
    writeup_tags = _solution_tags(con)
    task_why = task_evidence(con)
    beyond = beyond_by_team(con)
    teams = con.execute(
        "SELECT t.id, t.name, t.private_rank, t.private_score, t.writeup_topic_id, k.slug, "
        "k.title, k.metric, k.higher_is_better, k.total_teams, k.deadline_date FROM kaggle_team t "
        "JOIN kaggle_competition k ON k.id = t.competition_id "
        f"WHERE t.id IN ({', '.join('?' * len(steps))}) ORDER BY k.slug, t.private_rank, t.id",
        list(steps)).fetchall()  # fmt: skip
    slugs = sorted({t[5] for t in teams} - set(competitions))
    boards = _team_boards(con, slugs)
    found = {slug: (domain, f"{source}: {evidence}") for slug, domain, source, evidence in (
        con.execute("SELECT slug, domain, source, evidence FROM competition_domain")
        if has_table(con, "competition_domain") else [])}  # fmt: skip
    learned = writeup_lessons(con) if has_table(con, "saved_text_chunk") else {}
    linked = code_links(con)
    finds = forum_search.finds(con)
    for tid, name, rank, score, topic, slug, title, metric, higher, total, deadline in teams:
        comp = competitions.get(slug)
        if comp is None:
            groups = tags.get(slug, {})
            modality = [MODALITY.get(m, m.capitalize()) for m in groups.get("modality", [])]
            # the Task the build stored (kaggle_atlas.task), else the same rules on what is here
            comp = competitions[slug] = {
                "slug": slug, "title": title or slug, "year": _year(deadline),
                "domain": found.get(slug, (NO_DOMAIN, ""))[0],
                "domain_from": found.get(slug, (NO_DOMAIN, ""))[1],
                **_gold_task(None, metric, groups.get("task"), task_why.get(slug, "")),
                "input_type": "; ".join(modality) or NOT_KNOWN, "data_types": "; ".join(modality),
                "metric": metric or "", "higher_is_better": str(higher).lower() != "false",
                "teams": total, "url": f"https://www.kaggle.com/competitions/{slug}",
                "tags": {g: names for g, names in sorted(groups.items())}, "profile": {},
                "size": {"rows": None, "features": None, "size_gb": None, "download_gb": None,
                         "rows_from": "", "size_from": ""},
                "runs": [], "lessons": [], "leaderboard": boards.get(slug), "solutions": [],
            }  # fmt: skip
        elif any(s["fidelity"] != WRITEUP_FIDELITY and str(s["rank"]) == str(rank)
                 for s in comp["solutions"]):  # fmt: skip
            continue
        mine = steps[tid]
        models = _writeup_models(mine)
        sid = f"meta-kaggle-team-{tid}"
        found_post = finds.get(tid)
        link = forum_search.team_link(slug, topic, found_post)
        validation = ", ".join(st["name"] for st in mine if st["stage"] == "Performance metric")
        comp["solutions"].append({
            "id": sid, "rank": rank, "team": name or sid, "fidelity": WRITEUP_FIDELITY,
            "sources": [link] if topic else [],
            "score": "" if score is None else str(score), "validation": validation,
            "ensemble": "", "imbalance": "", "post_processing": "", "production": "",
            "steps": [{k: v for k, v in st.items() if k != "raw"} for st in mine],
            "models": [{k: v for k, v in m.items() if k != "text"} for m in models],
            "parts": parts_of.get(sid, []),
            "ensemble_graph": ensemble_graph(models, parts_of.get(sid, []), vocabulary),
            "tags": _flat(writeup_tags.get(sid, {})),
            "tagged": {g: n for g, n in sorted(writeup_tags.get(sid, {}).items())},
            "measured_hours": None, "estimate": None,
            "lessons": [],
            # the write-up's own sentences on what worked, what did not, and what was learned
            "writeup_lessons": learned.get(tid, []),
            "beyond": [{"key": k, "checked": c} for k, c in beyond.get(tid, {}).items()],
            "code": linked.get(tid, []),
            # Kaggle links this post to no team: the rule of the forum search that found it
            **({"found_by": forum_search.RULES[found_post.rule]} if found_post else {}),
        })  # fmt: skip
    _linked_without_steps(con, competitions, linked, set(steps))



def one_kind_source(competitions: dict[str, Json]) -> None:
    """One source for a competition's Kind of data (user 2026-12-14): its data types (the
    modality the pages and data name, with a signal's file kind), else its input_data tag when no
    type is known, as formats only (ticket 129, ADR 0022: an older kind as its format, no Time
    series). The filter, its chart, the layered graph, the Sankey graph and the tag map then
    agree, because the input_data tag says the same kinds. Time order is its own class: the time
    tag the build stored (kaggle_atlas.enrich), Time-ordered or Not shown as time-ordered."""
    for comp in competitions.values():
        tags = comp.setdefault("tags", {})
        kinds = [k.strip() for k in (comp.get("data_types") or "").split(";") if k.strip()]
        kinds = tag_classes.kinds_of_data(kinds or list(tags.get("input_data") or []))
        comp["data_types"] = "; ".join(kinds)
        if kinds:
            tags["input_data"] = kinds
        else:
            tags.pop("input_data", None)
        ordered = {"time-ordered", tag_classes.TIME_ORDERED} & set(tags.get("time") or [])
        tags["time"] = [tag_classes.TIME_ORDERED if ordered else tag_classes.NOT_TIME_ORDERED]


# the ensemble method a solution's ensembling tag names (the rest of that class is post-processing)
METHOD_TAG = {"averaging": "averaging models", "stacking": "stacking", "bagging": "bagging"}


def one_source(competitions: dict[str, Json]) -> None:
    """One source per filter (user 2026-12-14: "make sure there is no such problem for any
    filter"), written into the tag the layered graph, the tag map and Find tags read, so the
    filter and every view agree: the Kind of data and Time-ordered (one_kind_source); the Task;
    and per solution its validations (the stated kind and the validation tags), its ensemble
    methods (its parts' types and the method its ensembling tags name) and its model families
    (its certain models' and its tags')."""
    one_kind_source(competitions)
    for comp in competitions.values():
        tags = comp.setdefault("tags", {})
        if comp.get("task"):
            tags["task"] = [comp["task"]]
        for sol in comp.get("solutions", []):
            tagged = sol.setdefault("tagged", {})
            stated = sol.get("validation_kind")
            validations = sorted({*tagged.get("validation", []),
                                  *([stated] if stated and stated != "not reported" else [])})
            sol["validations"] = validations
            if validations:
                tagged["validation"] = validations
            named = {m for m, t in METHOD_TAG.items() if t in tagged.get("ensembling", [])}
            methods = sorted({p["type"] for p in sol.get("parts", [])} | named)
            sol["methods"] = methods
            other = [t for t in tagged.get("ensembling", []) if t not in METHOD_TAG.values()]
            ensembling = sorted({*other, *(METHOD_TAG[m] for m in methods if m in METHOD_TAG)})
            if ensembling:
                tagged["ensembling"] = ensembling
            model_levels(tagged, sol.get("models", []))


def model_levels(tagged: dict[str, list[str]], models: list[Json]) -> None:
    """A solution's Model family → ML algorithm → Implementation chain (ticket 130), in place:
    its ML algorithms are its ml_model tags, its certain models', its older model_family values
    and each implementation's (catalog/normalize.yml), so a solution tagged only "LightGBM" has
    gradient boosting; its Model family is each ML algorithm's group. An ml_model tag that is no
    ML algorithm (knowledge distillation, a way to train) moves to Training and tuning."""
    found: set[str] = set()
    for raw in [*tagged.get("ml_model", []), *tagged.get("model_family", []),
                *(m["family"] for m in models if m.get("certain") and m.get("family"))]:
        name = normalize.ml_model(raw)
        if name:
            found.add(name)
        elif raw in tagged.get("ml_model", []) and not normalize.family_of(raw):
            tagged["training"] = sorted({*tagged.get("training", []), raw})
    found |= {a for a in map(normalize.ml_model_of, tagged.get("algorithm", [])) if a}
    families = {normalize.family_of(n) for n in found}
    families |= {f for f in map(normalize.family_of, tagged.get("model_family", [])) if f}
    for group, values in (("ml_model", found), ("model_family", families)):
        if values:
            tagged[group] = sorted(v for v in values if v)
        else:
            tagged.pop(group, None)

CODE_GITHUB, CODE_NOTEBOOK = "code: GitHub", "code: Kaggle notebook"
CODE_BROKEN, CODE_UNCHECKED = "code: link broken", "code: not checked yet"
NO_CODE_LINK = "no code link"  # user 2026-12-16: not "write-up only", How it was rebuilt's value
# ticket 118: the write-up names its code (attached to the post, on request, in the comments)
# with no link the app finds (kaggle_atlas.code_mentions)
CODE_MENTIONED = "code: mentioned, not linked"
PROVIDES_MENTIONED = "code mentioned, not linked"
# ticket 122: a code file attached to the write-up, found by the scan (kaggle_atlas.writeup_files)
CODE_ATTACHED = "code: attached to the write-up"
_TOPIC = re.compile(r"/discussion/(\d+)")


def code_tags(solution: Json) -> list[str]:
    """Ticket 107: a solution's code tag, from its checked code links: "code: GitHub" (a
    repository or gist that holds solution code) and "code: Kaggle notebook" (a public notebook),
    both when both; else "code: not checked yet" while a link waits for its check, "code: link
    broken" when every link was checked and none is valid, "no code link" with no link. A
    hand-checked solution has no checked links: its sources say it. Ticket 118: with no GitHub
    or notebook code, a write-up that names its code with no link adds "code: mentioned, not
    linked" (in place of "no code link"). Ticket 122: a code file attached to the write-up adds
    "code: attached to the write-up" (in place of "no code link", beside any other); it also
    drops "code: link broken" (user 2026-12-17: under Provides code a broken link read as a
    contradiction, and the attached file is the code)."""
    found = _code_found(solution)
    if (solution.get("code_attached") or {}).get("hint"):  # its code files, listed in the hint
        return [t for t in found if t not in (NO_CODE_LINK, CODE_BROKEN)] + [CODE_ATTACHED]
    if solution.get("code_mentioned") and CODE_GITHUB not in found and CODE_NOTEBOOK not in found:
        return [t for t in found if t != NO_CODE_LINK] + [CODE_MENTIONED]
    return found


def _code_found(solution: Json) -> list[str]:
    links = solution.get("code") or []
    if not links:
        sources = [s for s in solution.get("sources") or [] if isinstance(s, str)]
        found = [CODE_GITHUB] * any("github.com" in s for s in sources)
        found += [CODE_NOTEBOOK] * any(tiers.NOTEBOOK.search(s) for s in sources)
        return found or [NO_CODE_LINK]
    valid = {CODE_NOTEBOOK if x["kind"] == "kernel" else CODE_GITHUB
             for x in links if x["status"] == "ok" and x.get("code")}  # fmt: skip
    if valid:
        return sorted(valid)
    if any(x["status"] not in ("ok", "not found", "empty") for x in links):
        return [CODE_UNCHECKED]
    return [CODE_BROKEN]


def provides_code(tags: list[str]) -> str:
    """User 2026-12-16: whether a solution provides code, from its code tags: "provides code"
    (a valid GitHub repository or gist, a public notebook, or, ticket 122, a code file attached
    to the write-up), "no code" (a broken link or none),
    or "not checked yet"; ticket 118: "code mentioned, not linked" when its write-up names code
    it does not link (and no link waits for its check)."""
    if CODE_GITHUB in tags or CODE_NOTEBOOK in tags or CODE_ATTACHED in tags:
        return "provides code"
    if CODE_UNCHECKED in tags:
        return "not checked yet"
    return PROVIDES_MENTIONED if CODE_MENTIONED in tags else "no code"


def tag_code(competitions: dict[str, Json], mentioned: dict[str, Json] | None = None,
             attached: dict[str, list[Json]] | None = None,
             linked: dict[str, list[Json]] | None = None) -> None:
    """Every solution's code tags (ticket 107), for the Code filter, Find tags and its badge,
    and whether it provides code, for the Provides code filter. ``mentioned``: the code each
    write-up names with no link (code_mentions.mentions, by solution); a solution with no
    GitHub or notebook code carries it with its hint (ticket 119), found by its id or by its
    write-up's topic. ``attached``: the files attached to each write-up (writeup_files.attached,
    ticket 122): its code files with their hint, and the archives the scan could not open as a
    note; a code file found, the mention gives way. ``linked`` (writeup_files.linked, ticket
    124): the datasets, notebooks and models its write-up page links to, shown on its card;
    a notebook or GitHub link there is a code link (user 2026-12-17: the build gives it its
    check, code_fetch.linked_code), so it is in its code links and not listed again."""
    by_topic = {str(m.get("topic_id")): m for m in (mentioned or {}).values()}
    files_by_topic = {str(fs[0].get("topic_id")): fs for fs in (attached or {}).values() if fs}
    links_by_topic = {str(ls[0].get("topic_id")): ls for ls in (linked or {}).values() if ls}
    for comp in competitions.values():
        for sol in comp.get("solutions") or []:
            sol.pop("code_mentioned", None)
            sol.pop("code_attached", None)
            sol.pop("writeup_links", None)
            urls = [s for s in sol.get("sources") or [] if isinstance(s, str) and _TOPIC.search(s)]
            # a reply (…#message) is not its thread's write-up: nothing of the thread is its own
            topic = _TOPIC.search(urls[0])[1] if urls and "#" not in urls[0] else ""  # type: ignore[index]
            files = (attached or {}).get(sol.get("id", "")) or files_by_topic.get(topic) or []
            code = [f for f in files if f["code"] == "yes"]
            links = (linked or {}).get(sol.get("id", "")) or links_by_topic.get(topic) or []
            mine = {(x.get("kind"), str(x.get("repo", "")).lower()) for x in sol.get("code") or []}
            links = [x for x in links if _page_code_key(x["url"]) not in mine]
            if links:
                sol["writeup_links"] = [{k: x[k] for k in ("kind", "title", "url")} for x in links]
            closed = [f["name"] for f in files if f["code"] == attachments.NOT_OPENED]
            if code or closed:
                sol["code_attached"] = {
                    **({"hint": attachments.hint(code, urls[0] if urls else "")} if code else {}),
                    **({"not_opened": closed} if closed else {})}  # fmt: skip
            said = (mentioned or {}).get(sol.get("id", "")) or by_topic.get(topic)
            found = _code_found(sol)
            if said and not code and CODE_GITHUB not in found and CODE_NOTEBOOK not in found:
                url = urls[0] if urls else ""
                sol["code_mentioned"] = {**said, "hint": code_mentions.hint(said, url)}
            sol["code_tags"] = code_tags(sol)
            sol["provides_code"] = provides_code(sol["code_tags"])


def _page_code_key(url: str) -> tuple[str, str] | None:
    """A write-up page's link as a code link's (kind, repo), None when it is no code."""
    code = code_fetch.page_code(url)
    return (code[0], code[1].lower()) if code else None


def _linked_without_steps(con: sqlite3.Connection, competitions: dict[str, Json],
                          linked: dict[int, list[Json]], shown: set[int]) -> None:  # fmt: skip
    """A top team with no step here whose write-up links to code that the scan found is listed
    under its competition, with the link and how to read it, never dropped (ticket 51)."""
    teams = [t for t, links in linked.items()
             if t not in shown and any(x["status"] == "ok" for x in links)]  # fmt: skip
    finds = forum_search.finds(con)
    for start in range(0, len(teams), 500):
        chunk = teams[start : start + 500]
        for tid, name, rank, slug, topic in con.execute(
            "SELECT t.id, t.name, t.private_rank, k.slug, t.writeup_topic_id FROM kaggle_team t "
            "JOIN kaggle_competition k ON k.id = t.competition_id "
            f"WHERE t.id IN ({', '.join('?' * len(chunk))}) AND t.private_rank <= ?",
            [*chunk, LINKED_TOP]):  # fmt: skip
            comp = competitions.get(slug)
            if comp is None:
                continue
            comp.setdefault("linked_code", []).append({
                "rank": rank, "team": name or f"team {tid}", "id": f"meta-kaggle-team-{tid}",
                "links": [x for x in linked[tid] if x["status"] == "ok"],
                "writeup": forum_search.team_link(slug, topic, finds.get(tid)) if topic else "",
            })  # fmt: skip
    for comp in competitions.values():
        comp.setdefault("linked_code", []).sort(key=lambda x: (x["rank"], x["team"]))


def _team_boards(con: sqlite3.Connection, slugs: list[str]) -> dict[str, Json]:
    """Leaderboards of Meta Kaggle competitions, from their teams' private scores."""
    rows: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    higher: dict[str, bool] = {}
    for start in range(0, len(slugs), 500):
        chunk = slugs[start : start + 500]
        for slug, rank, score, team, up in con.execute(
            "SELECT k.slug, t.private_rank, t.private_score, t.name, k.higher_is_better "
            "FROM kaggle_team t JOIN kaggle_competition k ON k.id = t.competition_id "
            f"WHERE k.slug IN ({', '.join('?' * len(chunk))}) AND t.private_rank IS NOT NULL "
            "AND t.private_score IS NOT NULL AND (t.is_benchmark IS NULL OR t.is_benchmark "
            "IN ('', 'False', '0'))", chunk):  # fmt: skip
            number = _number(str(score))
            if number is not None and math.isfinite(number):
                rows[slug].append((int(rank), number, team or ""))
                higher[slug] = str(up).lower() != "false"
    return {slug: rain_cloud(board, higher[slug]) for slug, board in rows.items() if len(board) > 3}


def domains_of(comp: Json) -> list[str]:
    """A competition's domains, one definition for every chart (user 2026-12-07: the Domains
    sub-tab and the old "Competitions per domain" disagreed): its domain tags, else the domain
    the build gave it (the gold study's label, a Kaggle tag), else no domain. The page's dmOf is
    the same."""
    return list((comp.get("tags") or {}).get("domain") or []) or [comp["domain"]]


WELL_COVERED = 3  # solutions a competition needs before its solutions say what tends to work
DEPTH = ((1, 1, "1 solution"), (2, 2, "2 solutions"), (3, 4, "3-4 solutions"),
         (5, 9, "5-9 solutions"), (10, None, "10 or more"))  # fmt: skip
NOT_IN_META_KAGGLE = "not in Meta Kaggle"


def coverage(con: sqlite3.Connection, competitions: dict[str, Json]) -> Json:
    """How many Kaggle competitions there are, how many have a solution here, and how many
    solutions each has: one write-up shows a competition was solved one way, not what works."""
    known = {row[0] for row in con.execute("SELECT slug FROM kaggle_competition")}
    counts = {slug: len(c["solutions"]) for slug, c in competitions.items()}
    total, solved = len(known | set(counts)), sum(n > 0 for n in counts.values())
    depth = [{"label": label, "competitions": sum(low <= n and (high is None or n <= high)
                                                  for n in counts.values() if n)}
             for low, high, label in DEPTH]  # fmt: skip
    top10 = sum(any(str(s["rank"]).isdigit() and int(s["rank"]) <= 10 for s in c["solutions"])
                for c in competitions.values())  # fmt: skip
    return {"total": total, "with_solutions": solved, "share": solved / total if total else 0.0,
            "depth": depth, "well_covered": sum(n >= WELL_COVERED for n in counts.values()),
            "well_covered_at": WELL_COVERED, "with_top10": top10}  # fmt: skip


MONEY = ("USD", "EUR", "GBP")  # Meta Kaggle reward types that are money
# Kaggle's own kinds of competition (Meta Kaggle's host segment; each competition has one), in
# plain words after Kaggle's competition docs (https://www.kaggle.com/docs/competitions).
CATEGORIES = {
    "Featured": "Kaggle's main competitions: a company's or organisation's real prediction "
                "problem, usually with prize money",
    "Research": "experimental or scientific problems, often set by researchers; prizes are "
                "smaller or none, sometimes conference slots",
    "Recruitment": "a company's real problem with a job interview as the reward",
    "Playground": "practice problems for fun, often synthetic data; small or no prizes",
    "Getting Started": "the easiest, for learning the basics (Titanic, House Prices); no "
                       "prizes, a rolling leaderboard",
    "Analytics": "judged on an analysis or a report, not on a leaderboard score",
    "Community": "set by Kaggle users themselves: classrooms, courses, meetups, datathons",
    NOT_IN_META_KAGGLE: "competitions studied here that Meta Kaggle does not list",
}  # fmt: skip


def _category_of(con: sqlite3.Connection) -> dict[str, tuple[str, bool]]:
    """Each Meta Kaggle competition's category, and whether it has a money prize."""
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    # a database built before the prize was imported has no reward columns
    reward = "reward_type, reward_quantity" if "reward_type" in columns else "NULL, NULL"
    query = f"SELECT slug, COALESCE(host_segment, 'unknown'), {reward} FROM kaggle_competition"
    return {slug: (segment, kind in MONEY and (amount or 0) > 0)
            for slug, segment, kind, amount in con.execute(query)}  # fmt: skip


def _prize_amounts(con: sqlite3.Connection) -> dict[str, list[Any]]:
    """Each competition's money prize as [currency, amount] (user 2026-12-09: Pipelines shows the
    amount, not "yes"); only the money ones (MONEY, above 0)."""
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    if "reward_type" not in columns:
        return {}
    return {slug: [kind, round(amount)] for slug, kind, amount in con.execute(
        "SELECT slug, reward_type, reward_quantity FROM kaggle_competition")
        if kind in MONEY and (amount or 0) > 0}  # fmt: skip


YEAR_BASIS = ("the year of the deadline; for a rolling competition (Titanic, Digit Recognizer: "
              "a placeholder deadline more than a year after the newest launch in Meta Kaggle) "
              "the year it launched")


def competition_year(deadline: str | None, enabled: str | None,
                     latest: int | None = None) -> tuple[int | None, str]:  # fmt: skip
    """The year a Meta Kaggle competition belongs to, and which date gave it: the deadline's,
    or the launch's when there is no deadline or the deadline is a rolling competition's
    placeholder (more than a year after ``latest``, the newest launch year)."""
    end, start = _year(deadline), _year(enabled)
    if end and not (start and latest and int(end) > latest + 1):
        return int(end), "deadline"
    return (int(start), "launch") if start else (None, "")


def _years_of(con: sqlite3.Connection) -> dict[str, int | None]:
    query = "SELECT slug, deadline_date, enabled_date FROM kaggle_competition"
    rows = con.execute(query).fetchall()
    launched = [int(y) for _, _, enabled in rows if (y := _year(enabled))]
    latest = max(launched, default=None)
    return {slug: competition_year(deadline, enabled, latest)[0]
            for slug, deadline, enabled in rows}  # fmt: skip


def unsolved(con: sqlite3.Connection, competitions: dict[str, Json]) -> Json:
    """Every Meta Kaggle competition with no solution here (user 2026-12-08: a tab for them), one
    row each: slug, title, category, year, money prize, teams, domain, Task, metric. The
    same sources as the cube, so the page's category, period and money-prize filters apply."""
    found, year_of = _category_of(con), _years_of(con)
    solved = {slug for slug, c in competitions.items() if c["solutions"]}

    def first(group: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for slug, name in con.execute(
            "SELECT c.competition_slug, t.name FROM competition_tag c "
            "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group = ? ORDER BY t.name", (group,)
        ):  # fmt: skip
            out.setdefault(slug, name)
        return out

    domain, problem, family = first("domain"), first("task_class"), first("metric")
    # user 2026-12-09: where the competition's own tags say nothing, the classes of
    # catalog/competition_classes.csv (kaggle_atlas.fill_classes: a rule, else a local model)
    filled = fill_classes.load()
    # user 2026-12-08: open or closed; a closed one has a final leaderboard (its winner's score)
    # but no solution here. Open: its deadline is after the day the page is built
    today = datetime.date.today().isoformat()
    winner = {cid: (name, score) for cid, name, score in con.execute(
        "SELECT competition_id, name, private_score FROM kaggle_team "
        "WHERE private_rank = 1 AND private_score IS NOT NULL ORDER BY id DESC")}  # fmt: skip
    # user 2026-12-08: the prize itself when it is money ("USD 100000"), else empty
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    reward = "reward_type, reward_quantity" if "reward_type" in columns else "NULL, NULL"
    rows = []
    for cid, slug, title, teams, metric, deadline, currency, money in con.execute(
        "SELECT id, slug, title, total_teams, COALESCE(metric, ''), deadline_date, "
        f"{reward} FROM kaggle_competition ORDER BY slug"
    ):  # fmt: skip
        if slug in solved:
            continue
        category, prize = found.get(slug, ("unknown", False))
        fill = filled.get(slug, {})
        dom, dom_from = (domain[slug], "") if slug in domain else (fill.get("domain", ""), "filled")
        # the build's Task (ADR 0021) already read the fill; "filled" says when it came from it
        kind = problem.get(slug, "")
        filled_task = normalize.label("task", fill.get("problem_type"))
        kind_from = "filled" if kind and filled_task == kind and kind != task_rules.CUSTOM else ""
        end = _iso_date(deadline)
        name, score = winner.get(cid, ("", None))
        rows.append([slug, title or slug, category, year_of.get(slug), prize, teams or 0,
                     dom, kind, metric, end,
                     "open" if end and end > today else "closed", name or "", score,
                     f"{currency} {money:.0f}" if currency in MONEY and (money or 0) > 0
                     else "",
                     dom_from if dom else "", kind_from if kind else "",
                     family.get(slug) or ("custom or other metric" if metric
                                          else "no metric (judged)")])  # fmt: skip
    names = ["slug", "title", "category", "year", "prize", "teams", "domain", "task", "metric",
             "deadline", "status", "winner", "score", "amount", "domain_from", "task_from",
             "metric_family"]
    return {"columns": names, "rows": rows}


def years(con: sqlite3.Connection, competitions: dict[str, Json]) -> Json:
    """Per year and Kaggle category: competitions, how many have a solution here (once each),
    solutions and money prizes; competitions without a year apart. Adds up to the category
    table."""
    found = _category_of(con)
    for slug in competitions:
        found.setdefault(slug, (NOT_IN_META_KAGGLE, False))
    fields = ("competitions", "with_solutions", "solutions", "prize")
    rows: dict[tuple[int, str], Json] = {}
    undated: dict[str, Json] = {}
    year_of = _years_of(con)
    for slug, (name, prize) in found.items():
        comp = competitions.get(slug)
        year = year_of.get(slug) if slug in year_of else (comp or {}).get("end_year")
        row = (rows.setdefault((year, name), {"year": year, "category": name,
                                              **dict.fromkeys(fields, 0)})
               if year else undated.setdefault(name, dict.fromkeys(fields, 0)))  # fmt: skip
        solved = len(comp["solutions"]) if comp else 0
        row["competitions"] += 1
        row["with_solutions"] += solved > 0
        row["solutions"] += solved
        row["prize"] += prize
    return {"rows": [rows[k] for k in sorted(rows)], "undated": undated, "basis": YEAR_BASIS}


# Bands of the size of the data to process (GB on disk: Meta Kaggle's larger byte count, or the
# hand-checked study's measure), cut where processing on one machine changes; each band runs up to,
# not including, its upper edge. Most competitions are under 10 MB, so that end is split at 1 MB.
SIZE_BANDS = (
    ("Tiny", 0.001, "under 1 MB", "seconds, anything works"),
    ("Very small", 0.01, "1–10 MB", "seconds, anything works"),
    ("Small", 0.1, "10–100 MB", "seconds in pandas"),
    ("Medium", 1.0, "100 MB–1 GB", "minutes in pandas on a laptop"),
    ("Large", 10.0, "1–10 GB", "fits in 16–32 GB RAM with care: smaller dtypes, Polars, chunks"),
    ("Very large", 100.0, "10–100 GB",
     "does not fit a laptop's memory: chunks, Dask/Spark, or a large cloud machine"),
    ("Huge", float("inf"), "100 GB or more", "streamed from disk, usually images or video on GPUs"),
)  # fmt: skip
SIZE_SOURCE = ("Meta Kaggle's byte counts of each competition's data (the larger of the two, as "
               "the file swaps them for some competitions); the hand-checked study's measure "
               "where it has one")


# When a size contradicts what is known about the data, it is "doubtful": in no band, left out of
# the size charts. Meta Kaggle counts only the files Kaggle hosts, so a competition whose data lives
# elsewhere (Google Cloud, a sponsor's site) or is hidden until scoring (code competitions) shows a
# few bytes. The rules, first match wins; the hand-checked study's measure is never doubtful:
SIZE_DOUBTS = {
    "game": "a game-agent competition (Lux AI, Hungry Geese, ...): there is no dataset to process",
    "stub": "under 1 KB: the files Kaggle counts are stubs; the data is hosted elsewhere or hidden",
    "media": "images, video or signals in under 10 MB: the data is hosted elsewhere",
    "too small": "under 10 KB for a problem with winning solutions: the test data is hidden "
                 "(a code competition) or hosted elsewhere",
}  # fmt: skip
STUB_GB, MEDIA_GB, TOO_SMALL_GB = 1e-6, 0.01, 1e-5  # 1 KB, 10 MB, 10 KB
MEDIA_INPUTS = ("Images", "Video", "Signal", "Audio")
# Read by hand: sizes the rules would doubt that are right
SIZE_RIGHT = {
    "drawing-with-llms": "its input is a few text prompts; the images (SVG) are the output",
}  # fmt: skip


def size_doubt(gb: float | None, source: str, inputs: str, kind: str | None,
               solved: bool, metric: str = "") -> str | None:  # fmt: skip
    """The SIZE_DOUBTS key of a size that contradicts the data, else None. ``inputs`` names the
    data's input ("Images; Text"); ``kind`` is the Task, None when not known; a game agent is
    told by its ``metric``. An optimisation (Santa) is never "too small": its instance file is the
    whole data."""
    if not gb or source == "hand-checked study":
        return None
    if kind == OPTIMISATION and GAME_METRIC.search(metric or ""):
        return "game"
    if gb < STUB_GB:
        return "stub"
    if gb < MEDIA_GB and any(m in (inputs or "") for m in MEDIA_INPUTS):
        return "media"
    if solved and gb < TOO_SMALL_GB and kind != OPTIMISATION:
        return "too small"
    return None


def size_band(gb: float | None) -> str | None:
    """The SIZE_BANDS band of a data size in GB; None when no size is known."""
    if not gb:
        return None
    return next(name for name, upper, _, _ in SIZE_BANDS if gb < upper)


def _sizes_of(con: sqlite3.Connection) -> dict[str, float]:
    """Meta Kaggle's data size in GB per competition (the larger of its two byte counts)."""
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    if "total_compressed_bytes" not in columns:
        return {}
    query = "SELECT slug, total_compressed_bytes, total_uncompressed_bytes FROM kaggle_competition"
    return {slug: max(b for b in (packed, unpacked) if b) / 1e9
            for slug, packed, unpacked in con.execute(query) if packed or unpacked}  # fmt: skip


def _media_tags(con: sqlite3.Connection) -> dict[str, str]:
    """Per competition, its modality tags as inputs ("Images; Video"), for the size check."""
    names = {"image": "Images", "video": "Video", "audio": "Audio", "signal": "Signal",
             "text": "Text", "tabular": "Tabular"}  # fmt: skip
    found: dict[str, list[str]] = defaultdict(list)
    for slug, name in con.execute(
            "SELECT DISTINCT c.competition_slug, t.name FROM competition_tag c "
            "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group = 'modality'"):  # fmt: skip
        found[slug].append(names.get(name, name))
    return {slug: "; ".join(sorted(v)) for slug, v in found.items()}


# the imbalance of a competition, honestly (user 2026-12-07): the measured minority share's tier
# where the dataset profile has one (few do), else the tier of its imbalance tag, else whether it
# is tagged imbalanced at all; "not marked" does not mean balanced
IMBALANCE_CLASSES = ("Minority under 1%", "Minority 1–10%", "Minority 10–30%",
                     "Minority 30% or more", "Imbalanced (share not measured)",
                     "Not marked imbalanced")  # fmt: skip
_IMBALANCE_TIERS = ((1.0, "minority under 1%"), (10.0, "minority 1-10%"), (30.0, "minority 10-30%"),
                    (100.01, "minority 30%+ (near balanced)"))  # fmt: skip


def imbalance_class(profile: dict[str, str], tags: list[str]) -> tuple[str, float | None]:
    """The competition's imbalance class (IMBALANCE_CLASSES) and its measured minority share."""
    share = _number(profile.get("minority_share"))
    if share is not None:
        percent = share * 100 if share <= 1 else share
        tier = next(i for i, (top, _) in enumerate(_IMBALANCE_TIERS) if percent < top)
        return IMBALANCE_CLASSES[tier], share if share <= 1 else share / 100
    for i, (_, tag) in enumerate(_IMBALANCE_TIERS):
        if tag in tags:
            return IMBALANCE_CLASSES[i], None
    return IMBALANCE_CLASSES[4 if "imbalanced" in tags else 5], None


def cube(con: sqlite3.Connection, competitions: dict[str, Json]) -> Json:
    """Counts per Kaggle category, year, money prize and size band (SIZE_BANDS; None when no size
    is known or it is doubtful, SIZE_DOUBTS): competitions, how many have a solution here (once
    each) and solutions. Adds up to the category table, so the page can count any mix of the
    filters. Sets each competition's ``size_band``, ``size_bytes`` (the size the band is of; None
    when it has no band), ``size_doubt`` and ``prize``; lists the
    competitions whose size is doubtful, with the reason."""
    found, amounts = _category_of(con), _prize_amounts(con)
    for slug in competitions:
        found.setdefault(slug, (NOT_IN_META_KAGGLE, False))
    meta, year_of, media = _sizes_of(con), _years_of(con), _media_tags(con)
    titles = dict(con.execute("SELECT slug, title FROM kaggle_competition"))
    # each competition's one domain and Task, so every chart can split by them, not only by
    # category (user 2026-12-06: domain first everywhere, the user picks)
    domain_of = dict(con.execute("SELECT slug, domain FROM competition_domain")) if has_table(
        con, "competition_domain") else {}  # fmt: skip
    domain_tag: dict[str, str] = {}
    for slug, name in con.execute(
        "SELECT c.competition_slug, t.name FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
        "WHERE t.tag_group = 'domain' ORDER BY t.name"
    ):  # fmt: skip
        domain_tag.setdefault(slug, name)
    problem_of: dict[str, str] = {}
    for slug, name in con.execute(
        "SELECT c.competition_slug, t.name FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
        "WHERE t.tag_group = 'task_class' ORDER BY t.name"
    ):  # fmt: skip
        problem_of.setdefault(slug, name)
    imbalance_tags: dict[str, list[str]] = defaultdict(list)
    for slug, name in con.execute(
        "SELECT c.competition_slug, t.name FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
        "WHERE t.tag_group = 'imbalance' ORDER BY t.name"
    ):  # fmt: skip
        imbalance_tags[slug].append(name)
    fields = ("competitions", "with_solutions", "solutions")
    rows: dict[tuple[str, int | None, bool, str | None, bool, str, str, str, str], Json] = {}
    doubtful: list[Json] = []
    for slug, (name, prize) in found.items():
        comp = competitions.get(slug)
        size = (comp or {}).get("size", {})
        gb = size.get("size_gb") or meta.get(slug)
        solved = len(comp["solutions"]) if comp else 0
        inputs = ((comp.get("problem_input") or comp.get("input_type") or "") if comp
                  else media.get(slug, ""))  # fmt: skip
        doubt = None if slug in SIZE_RIGHT else size_doubt(
            gb, size.get("size_from") or "Meta Kaggle", inputs,
            comp.get("task") if comp else None, solved > 0, (comp or {}).get("metric") or "")
        band = None if doubt else size_band(gb)
        if comp is not None:
            comp["size_band"], comp["size_doubt"], comp["prize"] = band, doubt, prize
            # the exact size behind the band, in bytes (user 2026-12-16: "Large · 3.1 GB")
            comp["size_bytes"] = round(gb * 1e9) if band and gb else None
            comp["prize_amount"] = amounts.get(slug)
        year = year_of.get(slug) if slug in year_of else (comp or {}).get("end_year")
        if doubt:
            doubtful.append({"slug": slug, "title": (comp or {}).get("title") or titles.get(slug)
                             or slug, "category": name, "year": year, "prize": prize,
                             "reason": doubt, "bytes": round((gb or 0) * 1e9),
                             "solutions": solved})  # fmt: skip
        # the same domain every chart uses (domains_of): the domain tag, else the build's
        dom = domains_of(comp)[0] if comp else (domain_tag.get(slug) or domain_of.get(slug)
                                                 or NO_DOMAIN)  # fmt: skip
        prob = (comp or {}).get("task") or problem_of.get(slug) or NOT_KNOWN
        # the main kind of data is known only for a competition here (its kinds of data)
        area = (comp.get("main_kind") or task_rules.NONE_STATED) if comp else NOT_KNOWN
        imb, share = imbalance_class(
            (comp or {}).get("profile") or {},
            ((comp or {}).get("tags") or {}).get("imbalance") or imbalance_tags.get(slug, []))
        row = rows.setdefault((name, year, prize, band, bool(doubt), dom, prob, area, imb), {
            "category": name, "year": year, "prize": prize, "band": band,
            "doubtful": bool(doubt), "domain": dom, "task": prob, "main": area, "imb": imb,
            **dict.fromkeys(fields, 0)})  # fmt: skip
        if comp is not None:  # its own keys, so a split counts it in its Meta Kaggle group
            comp["cube"] = {"domain": dom, "task": prob, "category": name, "main": area,
                            "year": year, "band": band, "doubtful": bool(doubt), "imb": imb}
            comp["imbalance_class"], comp["imbalance_share"] = imb, share
        row["competitions"] += 1
        row["with_solutions"] += solved > 0
        row["solutions"] += solved
    keys = sorted(rows, key=lambda k: (k[0], k[1] or 0, k[2], k[3] or "", *k[4:]))
    doubtful.sort(key=lambda d: (-d["solutions"], d["reason"], d["slug"]))
    return {"rows": [rows[k] for k in keys], "fields": list(fields),
            "bands": [[name, label, tier] for name, _, label, tier in SIZE_BANDS],
            "size_source": SIZE_SOURCE, "doubts": SIZE_DOUBTS, "doubtful": doubtful}


def categories(con: sqlite3.Connection, competitions: dict[str, Json]) -> Json:
    """One row per Kaggle category: competitions, how many have a solution here (a competition
    counts once, however many solutions it has), the share, the solutions, and how many have a
    money prize; most competitions first, and the total."""
    found = _category_of(con)
    for slug in competitions:
        found.setdefault(slug, (NOT_IN_META_KAGGLE, False))
    rows: dict[str, Json] = {}
    for slug, (name, prize) in found.items():
        row = rows.setdefault(name, {"category": name, "definition": CATEGORIES.get(name, name),
                                     "competitions": 0, "with_solutions": 0, "solutions": 0,
                                     "prize": 0})  # fmt: skip
        solved = len(competitions[slug]["solutions"]) if slug in competitions else 0
        row["competitions"] += 1
        row["with_solutions"] += solved > 0
        row["solutions"] += solved
        row["prize"] += prize
    ordered = sorted(rows.values(), key=lambda r: (-r["competitions"], r["category"]))
    total = {k: sum(r[k] for r in ordered)
             for k in ("competitions", "with_solutions", "solutions", "prize")}  # fmt: skip
    for row in [*ordered, total]:
        row["share"] = row["with_solutions"] / row["competitions"] if row["competitions"] else 0.0
    return {"rows": ordered, "total": total}


def category_views(competitions: dict[str, Json], parts: list[Part],
                   vocabulary: Vocabulary) -> dict[str, Json]:  # fmt: skip
    """The page's aggregates for the competitions of one category each: what the Sankey,
    Ensembles and Coverage draw when a category is picked (all categories: the top level)."""
    names = sorted({c["category"] for c in competitions.values()})
    views = {}
    for name in names:
        studied = {s: c for s, c in competitions.items()
                   if c["category"] == name and c["solutions"]}  # fmt: skip
        views[name] = {"sankeys": sankeys(studied),
                       "ensembles": _ensembles(studied, parts, vocabulary)}  # fmt: skip
    return views


def gather(con: sqlite3.Connection, kaggle_solutions: Path | None = None,
           public: bool = False) -> Json:  # fmt: skip
    """Everything the page shows, as plain JSON-able data. ``public`` (ticket 138): none of the
    local build's private parts (``records.local_extras``). ``kaggle_solutions``: the folder of
    the kaggle-solutions source, read only when given."""
    profiles, tags, lessons = _profiles(con), _tags(con), _lessons(con)
    task_why = task_evidence(con)
    steps, solution_tags = _steps(con), _solution_tags(con)
    runtimes = _runtimes(con)
    runs_of: dict[str, list[Json]] = defaultdict(list)
    for run in runtimes:
        runs_of[run["competition"]].append(run)
    measured = {r["solution"]: r["hours"] for r in runtimes
                if r["solution"] and r["hours"] and r["basis"] == MEASURED}  # fmt: skip
    runtime_model = load_runtime()
    vocabulary, parts = load_vocabulary(), stored_parts(con)
    parts_of: dict[str, list[Json]] = defaultdict(list)
    for p in parts:
        if p.source in ("gold", "writeup"):
            parts_of[p.solution_id].append(
                {"kind": p.kind, "type": ensemble_type(p.kind), "members": list(p.members),
                 "meta": list(p.meta_learner), "from": p.members_from,
                 "evidence": p.evidence, "position": p.position})  # fmt: skip
    competitions: dict[str, Json] = {}
    rows = con.execute(
        "SELECT slug, title, year, domain, task, problem_type, input_type, data_types, metric, "
        "higher_is_better, teams FROM competition WHERE domain IS NOT NULL AND domain != '' "
        "ORDER BY domain, slug").fetchall()  # fmt: skip
    higher = {r[0]: str(r[9]).lower() != "false" for r in rows}
    boards = _leaderboards(con, higher)
    for slug, title, year, domain, task, problem, inputs, data_types, metric, _, teams in rows:
        size = _size(profiles.get(slug, {}), runs_of.get(slug, []))
        sols = []
        for (sid, rank, team, fidelity, sources, score, validation, ensemble, imbalance,
             post, production) in con.execute(
                "SELECT id, rank, team, fidelity, sources, reported_score, validation, "
                "ensemble, imbalance, post_processing, production_notes FROM solution "
                "WHERE competition_slug = ? ORDER BY CAST(rank AS INTEGER), id", (slug,),
        ):  # fmt: skip
            mine = steps.get(sid, [])
            models = _models(mine)
            sols.append({
                # the gold study stores its rank as text, so the page's percentile rule, which
                # tests for a number, dropped all 106 of them - the most carefully read solutions
                # in the atlas, 85 of them inside the top 1% (user 2026-12-27)
                "id": sid, "rank": _rank_number(rank), "team": team, "fidelity": fidelity,
                "sources": _sources(sources), "score": score, "validation": validation,
                "ensemble": ensemble, "imbalance": imbalance, "post_processing": post,
                "production": production, "steps": mine,
                "models": [{k: v for k, v in m.items() if k != "text"} for m in models],
                "parts": parts_of.get(sid, []),
                "ensemble_graph": ensemble_graph(models, parts_of.get(sid, []), vocabulary),
                "tags": _flat(solution_tags.get(sid, {})),
                "tagged": {g: n for g, n in sorted(solution_tags.get(sid, {}).items())},
                "measured_hours": measured.get(sid),
                "estimate": _estimate(mine, validation, size, runtime_model),
                "lessons": [i for i, le in enumerate(lessons.get(slug, []))
                            if str(le["rank"]) == str(rank)],
            })  # fmt: skip
        competitions[slug] = {
            "slug": slug, "title": title or slug, "year": year, "domain": domain,
            "domain_from": DOMAIN_FROM_GOLD,
            "problem_stated": problem, "input_type": inputs, "data_types": data_types,
            **_gold_task(task, metric, tags.get(slug, {}).get("task"), task_why.get(slug, "")),
            "metric": metric, "higher_is_better": higher[slug], "teams": teams,
            "url": f"https://www.kaggle.com/competitions/{slug}",
            "tags": {g: names for g, names in sorted(tags.get(slug, {}).items())},
            "profile": profiles.get(slug, {}), "size": size,
            "runs": runs_of.get(slug, []), "lessons": lessons.get(slug, []),
            "leaderboard": boards.get(slug), "solutions": sols,
        }  # fmt: skip
    _writeup_competitions(con, competitions, tags, parts_of, vocabulary)
    added = {}  # user 2026-12-18: the kaggle-solutions source, its own folder, on or off
    extras = None if public else records.local_extras()
    if kaggle_solutions is not None and extras is not None:
        added = extras.ks_apply(competitions, kaggle_solutions, rules_steps, _rank_teams(con))
    for sol in (s for c in competitions.values() for s in c["solutions"]):
        if "beyond" not in sol:  # a hand-checked solution: its steps are checked
            names = [f"{st.get('technique', '')} | {st.get('name', '')}" for st in sol["steps"]]
            sol["beyond"] = [{"key": k, "checked": True} for k in beyond_averaging(names)]
    for sol in (s for c in competitions.values() for s in c["solutions"]):
        sol["validation_kind"] = normalize.validation(sol["validation"])
    _meta_kaggle_sizes(con, competitions)
    for slug, comp in competitions.items():  # the Data card (user 2026-12-07)
        comp["data_card"] = data_facts(_data_page(slug), comp["profile"], comp["tags"])
    category, year_of, pages = _category_of(con), _years_of(con), page_inputs(con)
    for slug, comp in competitions.items():
        comp["category"] = category.get(slug, (NOT_IN_META_KAGGLE, False))[0]
        page = pages.get(slug)
        comp["problem_input"] = page[0] if page else comp["input_type"]
        comp["problem_input_from"] = (f"its data and overview pages ({page[1]})" if page
                                      else "its modality tags")  # fmt: skip
        own = str(comp.get("year") or "")
        comp["end_year"] = year_of[slug] if slug in year_of else (
            int(own) if own.isdigit() else None)
    inputs, fe_inputs = competition_inputs(con), feature_inputs(con)
    for slug, comp in competitions.items():
        if slug in inputs:
            comp["inputs"] = inputs[slug]
        for sol in comp["solutions"]:
            if str(sol["id"]) in fe_inputs:
                sol["fe_inputs"] = fe_inputs[str(sol["id"])]
    # ticket 65: signal competitions get a sub-kind and each solution its forms;
    # ticket 66: and each gets its file kind back (Audio, Tabular, Arrays and binary files)
    signal_pages: dict[str, str] = defaultdict(str)
    data_pages: dict[str, str] = defaultdict(str)
    if has_table(con, "saved_text_chunk"):
        for slug, kind, text in con.execute("SELECT competition_slug, kind, text FROM "
                                            "saved_text_chunk WHERE kind IN ('overview', 'data')"):
            signal_pages[slug] += " " + text
            if kind == "data":
                data_pages[slug] += " " + text
    signal.apply(competitions, signal_pages, data_pages)
    one_source(competitions)
    for comp in competitions.values():  # ADR 0021: one kind of data for like-problem views
        comp["main_kind"] = main_kind(comp)
    _feature_classes(con, competitions)
    tiers.annotate(competitions)  # ticket 95: each solution's tier and gap to 1st, one source
    # ticket 107: each solution's code tag; ticket 118: and the code its write-up names unlinked
    # ticket 122: and the code files attached to its write-up
    # ticket 124: and the links on its write-up page
    # ticket 138: the attached files and page links come from scanning Kaggle's write-up pages,
    # which the public page leaves out
    tag_code(competitions, code_mentions.mentions(con), {} if public else attachments.attached(con),
             {} if public else attachments.linked(con))  # fmt: skip
    studied = {s: c for s, c in competitions.items() if c["solutions"]}
    solutions = [s for c in competitions.values() for s in c["solutions"]]
    domains = sorted({d for c in competitions.values() for d in domains_of(c)} - {NO_DOMAIN})
    if any(NO_DOMAIN in domains_of(c) for c in competitions.values()):
        domains.append(NO_DOMAIN)  # last, and drawn grey
    return {
        "title": "Kaggle Solution Atlas",
        "kaggle_solutions": added,  # what the kaggle-solutions source added; {} when off
        "domains": domains,
        "no_domain": NO_DOMAIN, "imbalance_classes": list(IMBALANCE_CLASSES),
        "coverage": coverage(con, competitions),
        "tags": (tags_listed := tag_list(con)),
        # ticket 62: the table the page reads a problem description with (kaggle_atlas.describe)
        "describe": describe_vocabulary(tags_listed),
        # the normalization dictionary, shown on the Tags page (user 2026-12-07)
        "normalize": normalize_file(),
        # each vocabulary's closed set, in display order (catalog/normalize.yml)
        "vocabularies": {v: normalize.values(v) for v in (
            "task", "validation", "ml_model", "model_family", "algorithm", "library",
            "parameter_model")},
        # stated parameter values (kaggle_atlas.parameters; user 2026-12-06)
        "params": parameter_values(con),
        "categories": categories(con, competitions),
        # the gold study's input categories and the feature families (user 2026-12-12)
        "input_categories": list(INPUT_CATEGORIES),
        "feature_families": [n for (n,) in con.execute(
            "SELECT name FROM feature_family ORDER BY position")]
        if has_table(con, "feature_family") else [],
        # user 2026-12-22: the pipeline chart's feature families (kaggle_atlas.pipeline_chart)
        "pipeline_families": pipeline_table(),
        "years": years(con, competitions),
        "cube": cube(con, competitions),
        "unsolved": unsolved(con, competitions),
        # ADR 0021: the Task's closed list, its placeholders and coarse families; the main kinds
        "tasks": list(task_rules.TASKS), "task_placeholders": list(task_rules.PLACEHOLDERS),
        "task_families": {t: task_rules.family(t) for t in task_rules.TASKS},
        # an old link's problem type, by its variant (catalog/normalize.yml task aliases)
        "task_aliases": {normalize.key(k): v for k, v in
                         (normalize.dictionary()["task"].get("aliases") or {}).items()},
        "main_kinds": [m for m, _ in task_rules.MAIN_KINDS] + [task_rules.NONE_STATED],
        # ticket 129: the tag classes, one name, box and place each (kaggle_atlas.tag_classes)
        "tag_classes": tag_classes.page_classes(),
        # ticket 130: an ML algorithm's Model family, an implementation's ML algorithm
        "model_levels": normalize.page_mapping(),
        "beyond_averaging": [list(b[:3]) for b in BEYOND_AVERAGING],
        # ticket 95: the complexity tiers' names (kaggle_atlas.tiers.TIERS; none: not known)
        "tiers": {str(k): v for k, v in tiers.TIERS.items() if k is not None},
        # user 2026-12-17: the ML algorithms of each one-model tier (tiers.SMALL ... DEEP), so the
        # page reads a tier from the ML algorithms your decisions left (the page's tierOf)
        "tier_groups": {str(t): sorted(g) for t, g in ((1, tiers.SMALL), (2, tiers.TREE),
                                                       (3, tiers.MLP), (4, tiers.DEEP))},
        # ticket 96: the Gap to 1st filter's bands, in order
        "gap_bands": tiers.GAP_BANDS,
        # user 2026-12-14: the Your study filter's statuses, from the one list the app sets
        "work_statuses": list(extras.WORK_STATUSES) if extras else [],
        # what the page needs to draw the Sankey and Ensembles itself for a period
        "model_family": {name: m.family for name, m in vocabulary.models.items()},
        "big_families": list(ALGORITHMS),
        "views": category_views(competitions, parts, vocabulary),
        "competitions": competitions,
        "sankeys": sankeys(studied),
        "ensembles": _ensembles(studied, parts, vocabulary),
        "counts": {"competitions": len(competitions), "studied": len(studied),
                   "solutions": len(solutions),
                   "gold": sum(s["fidelity"] not in (WRITEUP_FIDELITY, KS_FIDELITY)
                               for s in solutions),  # fmt: skip
                   "kaggle_solutions": sum(s["fidelity"] == KS_FIDELITY for s in solutions),
                   "writeups": sum(s["fidelity"] == WRITEUP_FIDELITY for s in solutions),
                   "tasks": len({c["task"] for c in studied.values()}),
                   "with_domain": sum(c["domain"] != NO_DOMAIN for c in studied.values()),
                   "domain_sources": dict(Counter(
                       c["domain_from"].split(":")[0] for c in studied.values()
                       if c["domain"] != NO_DOMAIN))},
    }  # fmt: skip


def echarts(path: Path = VENDOR) -> str:
    """ECharts, downloaded once and checked against its pinned sha384."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for i, url in enumerate(ECHARTS_URLS):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
                    path.write_bytes(response.read())
                break
            except OSError:  # urllib's HTTPError and URLError are OSErrors
                if i == len(ECHARTS_URLS) - 1:
                    raise
    body = path.read_bytes()
    digest = base64.b64encode(hashlib.sha384(body).digest()).decode()
    if digest != ECHARTS_SHA384:
        path.unlink()
        raise ValueError("the downloaded ECharts does not match its pinned sha384")
    return body.decode("utf-8")


STUDY_PART = re.compile(r"<!--@([A-Z_]+)-->\n(.*?)(?=<!--@|\Z)", re.S)


def _study_parts() -> dict[str, str]:
    """The study's parts (insights_study.html), each the text after its ``<!--@NAME-->``."""
    study = files("kaggle_atlas").joinpath("insights_study.html").read_text()
    return dict(STUDY_PART.findall(study))


def page_template(public: bool = False) -> str:
    """The page's template (ticket 138): insights_page.html with the study joined in. Each
    part of the study goes in at the page's ``<!--STUDY_NAME-->``, or takes the place of its
    ``<!--STUDY_NAME:-->...<!--:STUDY_NAME-->`` (what the page says without the study). The
    public page (ticket 131) leaves the slots empty and keeps what the page says without it."""
    page = files("kaggle_atlas").joinpath("insights_page.html").read_text()
    parts = {} if public else _study_parts()
    slots = set(re.findall(r"<!--STUDY_([A-Z_]+):?-->", page))
    assert public or slots == set(parts), sorted(slots ^ set(parts))
    for name in sorted(slots):
        text = parts.get(name, "")
        region = re.compile(rf"<!--STUDY_{name}:-->(.*?)<!--:STUDY_{name}-->", re.S)
        found = region.search(page)
        if found:
            kept = found.group(1) if public else text.rstrip("\n")
            page = page[:found.start()] + kept + page[found.end():]
            continue
        slot = f"<!--STUDY_{name}-->"
        assert page.count(slot) == 1, slot
        page = page.replace(slot, text)
    return page


def render(data: Json, script: str, public: bool = False, parts: list[str] | None = None) -> str:
    """The page: the template with the data as JSON and ECharts inlined. Every "<" of the data
    is escaped as \\u003c (still JSON), and "</script" in ECharts, so neither can end or
    change how the browser reads its script element. ``public``: without the study (ticket 131);
    ``parts``: the sources of the data's part files (page_parts), loaded before the page's code."""
    template = page_template(public)
    loads = "".join(f'<script src="{src}" charset="utf-8"></script>' for src in parts or [])
    template = template.replace("<!--PARTS-->", "<script>window.ATLAS_PARTS = [];</script>"
                                + loads + "\n" if parts else "")  # fmt: skip
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return (template.replace("/*ECHARTS*/", script.replace("</script", "<\\/script"))
            .replace("/*DATA*/", payload)
            .replace("<!--TITLE-->", data.get("title", "").replace("<", "&lt;")))  # fmt: skip


CALIBRATION_TABLE = "## Current runtime.yml formula against the measured fits"


def runtime_calibration(report: Path) -> list[Json]:
    """The runtime model's error per library (ticket 14): the median and worst ratio of its
    estimate to the measured seconds, from ``calibrate``'s report; empty when it was not run."""
    if not report.exists():
        return []
    text = report.read_text(encoding="utf-8")
    if CALIBRATION_TABLE not in text:
        return []
    found = []
    for line in text.split(CALIBRATION_TABLE, 1)[1].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[\d.]+", cells[1]):
            found.append({"library": cells[0], "median": float(cells[1]),
                          "worst": float(cells[2]), "fits": int(cells[3])})  # fmt: skip
        elif found and not line.startswith("|"):
            break
    return found


def _data_page(slug: str, texts: Path | None = None) -> str:
    """The competition's saved data page (data/private.db's saved texts), or nothing."""
    return saved_text(f"competition/{slug}/data.md", texts) or ""


FT_COLUMNS = 8  # columns shown per feature type of a competition


def competition_feature_types(comps: dict[str, Json], data_dir: Path, db: Path,
                              texts: Path | None = None) -> None:  # fmt: skip
    """User 2026-12-13: each competition's feature types (input categories): the gold study's,
    its downloaded files' (column_categories.json: rule, LLM extraction), else the columns its
    saved data page names, by rule; per category its most trusted source and a few columns."""
    for slug, comp in comps.items():
        columns = feature_types.competition_columns(data_dir, slug, db, _data_page(slug, texts))
        hand = [(i["category"], i["evidence"]) for i in comp.get("inputs", [])]
        found = column_categories.competition_types(columns, hand)
        for t in found:
            t["more"] = max(0, len(t["columns"]) - FT_COLUMNS)
            t["columns"] = t["columns"][:FT_COLUMNS]
        comp["feature_types"] = found


def meta_kaggle_as_of(data_dir: Path = DATA_DIR) -> str:
    """Ticket 104: the header's "Meta Kaggle as of" date: the last update's Meta Kaggle date, else
    the newest Meta Kaggle file here; "" when there is neither."""
    try:
        found = json.loads((data_dir / "last_update.json").read_text()).get("meta_kaggle")
    except (OSError, ValueError, AttributeError):
        found = None
    if found:
        return str(found)[:10]
    stamps = [p.stat().st_mtime for p in (data_dir / "meta-kaggle").glob("*.csv")]
    if not stamps:
        return ""
    return datetime.datetime.fromtimestamp(max(stamps), datetime.UTC).date().isoformat()


def _cut(text: str) -> str:
    return text if len(text) <= state.QUOTE_CHARS else text[: state.QUOTE_CHARS - 1].rstrip() + "…"


def public_quotes(data: Json) -> int:
    """Ticket 134: cut every text someone else wrote (a write-up's, a data page's, a forum
    post's) to ``state.QUOTE_CHARS`` on the public page, as data/public.db keeps them (the
    2026-12-18 copyright check); the atlas's own texts stay whole. Returns how many were cut."""
    cut = 0

    def at(holder: Any, key: Any) -> None:
        nonlocal cut
        if isinstance(holder, (dict, list)) and isinstance(holder[key], str) \
                and len(holder[key]) > state.QUOTE_CHARS:  # fmt: skip
            holder[key] = _cut(holder[key])
            cut += 1

    def each(items: Any, *keys: str) -> None:
        for item in items or []:
            for key in keys:
                if isinstance(item, dict) and key in item:
                    at(item, key)

    for comp in (data.get("competitions") or {}).values():
        each(comp.get("lessons"), "lesson")
        for lesson in comp.get("lessons") or []:
            for i in range(len(lesson.get("quotes") or [])):
                at(lesson["quotes"], i)
        card = comp.get("data_card") or {}
        each(card.get("files"), "note")
        if "excerpt" in card:
            at(card, "excerpt")
        for sol in comp.get("solutions") or []:
            each(sol.get("steps"), "how", "why")
            each(sol.get("writeup_lessons"), "text")
            for i in range(len((sol.get("fe_text") or {}).get("sentences") or [])):
                at(sol["fe_text"]["sentences"], i)
            if "quote" in (sol.get("code_mentioned") or {}):
                at(sol["code_mentioned"], "quote")
            for key in ("ensemble", "validation"):
                if key in sol:
                    at(sol, key)
    each((data.get("params") or {}).get("values"), "quote")
    return cut


def _gathered(db: Path, source: Path | None, public: bool = False) -> Json:
    """``gather`` on its own read-only connection, so it can run in a process of its own."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        data = gather(con, source, public)
        if public:  # ticket 134: in every build, so the switches' differences are cut too
            public_quotes(data)
        return data
    finally:
        con.close()


def _steps_of(data: Json, origin: str) -> int:
    return sum(st.get("origin") == origin for c in data["competitions"].values()
               for s in c.get("solutions") or [] for st in s.get("steps") or [])  # fmt: skip


def switches(made: dict[tuple[bool, bool | None], Json], ks_on: bool,
             t4_on: bool) -> tuple[Json | None, Json | None]:  # fmt: skip
    """The page's two source switches from its data as each build gives it, keyed (TaeyanG4 on,
    kaggle-solutions on; None when there is no such list): what turns the data with both into
    the data without kaggle-solutions (``ks_switch.undo``), into the rules-only build's
    (``t4_switch.undo``), and that into the rules-only build's without kaggle-solutions
    (``t4_switch.ks_undo``). None for a switch whose other build is not there."""
    ks = (True, True) in made
    on = made[True, True if ks else None]
    ks_switch = None if not ks else {
        "on": ks_on,  # until this browser chooses
        "solutions": on["kaggle_solutions"].get("solutions", 0),
        "code": on["kaggle_solutions"].get("code links", 0),
        "undo": page_diff.difference(on, made[True, False]),
    }  # fmt: skip
    plain = made.get((False, True if ks else None))
    t4_switch = None if plain is None else {
        "on": t4_on,
        "steps": _steps_of(on, WRITEUP_FIDELITY),
        "steps_off": _steps_of(plain, RULES_READING_ORIGIN),
        "undo": page_diff.difference(on, plain),
        "ks_undo": page_diff.difference(plain, made[False, False]) if ks else None,
    }  # fmt: skip
    return ks_switch, t4_switch


def switch_key(t4: bool, ks: bool | None) -> str:
    """The page's key of a (TaeyanG4 on, kaggle-solutions on) pair: "10", "1" with no list."""
    return f"{int(t4)}{'' if ks is None else int(ks)}"


def gold_competitions(db: Path) -> set[str] | None:
    """The competitions the gold layer's file holds (its own and its solutions'); None without it."""
    from kaggle_atlas import layers

    if not layers.has(db, "competition"):
        return None
    return ({r["slug"] for r in layers.rows(db, "competition")}
            | {r["competition_slug"] for r in layers.rows(db, "solution")})  # fmt: skip


def _gold_only(on: Json, off: Json, gold: set[str]) -> tuple[Json, list[str]]:
    """``off``'s competitions with only the gold study's from it, every other one as ``on`` has
    it; and the others that differ."""
    a, b = on["competitions"], off["competitions"]
    wider = sorted(s for s in {*a, *b} - gold if a.get(s) != b.get(s))
    kept = {s: b[s] if s in gold else a[s] for s in b if s in gold or s in a}
    kept |= {s: c for s, c in a.items() if s not in kept and s not in gold}
    return {**off, "competitions": kept}, wider


def gold_switch_of(full: dict[tuple[bool, bool | None], Json],
                   no_gold: dict[tuple[bool, bool | None], Json], data: Json,
                   on: bool, gold: set[str] | None = None) -> Json | None:  # fmt: skip
    """ADR 0023: the page's gold switch: for each position of the other two switches, what turns
    that data into the data of the build without the gold layer's file (``undo``, by
    ``switch_key``). None when no such build is there. Only the gold study's competitions
    (``gold``; else those whose domain it set) change: another one that differs means the two
    builds were made from different code, which is said, and it stays as it is."""

    pairs = [k for k in no_gold if k in full]
    if not pairs:
        return None
    layered = getattr(atlas_adds, "add_layers", None)  # About's layers, when it draws them
    if layered is not None and all("adds" in v for v in no_gold.values()):
        layered({k: (v["competitions"], v["adds"]) for k, v in no_gold.items()})
    first = full[pairs[0]]
    if gold is None:
        gold = {s for s, c in first["competitions"].items()
                if c.get("domain_from") == DOMAIN_FROM_GOLD}  # fmt: skip
    # the keys ``full`` has: not the switches ``data`` was given since (the page has them already)
    off, wider = {}, set()
    for k in pairs:
        made = json.loads(json.dumps({key: {**data, **no_gold[k]}[key] for key in full[k]}))
        off[k], others = _gold_only(full[k], made, gold)
        wider |= set(others)
    if wider:
        print(f"warning: without the gold layer, {len(wider)} competitions outside the gold "
              f"study's {len(gold)} differ too ({', '.join(sorted(wider)[:3])}, ...): its builds "
              "were made from different code. The gold switch changes only the gold study's "
              "competitions; make them again with `make db NO_GOLD_TOO=1`.", file=sys.stderr)  # fmt: skip
    return {"on": on, "solutions": first["counts"].get("gold", 0),
            "competitions": sum(1 for c in first["competitions"].values()
                                if c.get("domain_from") == DOMAIN_FROM_GOLD),
            "undo": {switch_key(*k): page_diff.difference(full[k], off[k])
                     for k in pairs}}  # fmt: skip


def code_commit() -> str:
    """The commit of the code that builds the page (short), or "" outside a git checkout;
    ATLAS_CODE_COMMIT when set (the public sync: the public repo's commit, not the atlas's)."""
    if os.environ.get("ATLAS_CODE_COMMIT"):
        return os.environ["ATLAS_CODE_COMMIT"]
    done = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True,
                          text=True, cwd=Path(__file__).parent, check=False)  # fmt: skip
    return done.stdout.strip() if done.returncode == 0 else ""


def _has_secondary(db: Path) -> bool:
    """Whether ``db`` holds a TaeyanG4 step (the local build does; the public copy's never)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        if not records.has_table(con, "writeup_step"):
            return False
        return con.execute("SELECT 1 FROM writeup_step WHERE extracted_by = ? LIMIT 1",
                           (records.SECONDARY_BY,)).fetchone() is not None  # fmt: skip
    finally:
        con.close()


def write_report(db: Path, out: Path, data_dir: Path = DATA_DIR,
                 state_dir: Path | None = None, public: bool = False) -> Json:  # fmt: skip
    """Write the page; return the counts it shows. Samples of the
    competitions downloaded under ``data_dir`` are cached next to the page (samples.json).
    ``public`` (ticket 131): the page to share, without the study and none of your state."""
    from kaggle_atlas import layers, settings

    # user 2026-12-18: the kaggle-solutions source; user 2026-12-21: a switch in the page, so the
    # data is made with and without it, at the same time, and the page keeps both. User
    # 2026-12-22: the same for TaeyanG4, from the rules-only build beside ``db`` when it is there,
    # and (ADR 0023, one database per layer) for the gold study, from the builds without its file;
    # kaggle-solutions from its layer's file when it was made
    extras = None if public else records.local_extras()  # ticket 138: the local build's own
    ks = extras.ks_source(db, data_dir) if extras else None
    plain = settings.rules_only(db)
    t4s: tuple[bool, ...] = (True, False)
    own = db  # ticket 142: the public copy has no TaeyanG4, so ``db`` holds none of its steps
    if public:  # ticket 132: the atlas's own layers only, whatever data/settings.json says
        if plain.exists():
            own = plain
        elif not db.exists() or _has_secondary(db):
            raise SystemExit(f"The public page reads {plain}, the build without TaeyanG4: make it "
                             "first with `make db-no-taeyang4`")  # fmt: skip
        ks, t4s = None, (False,)

    def build_of(gold: bool, t4: bool) -> Path:
        if public and own == db:  # the build without TaeyanG4 is ``db``: no ".no-taeyang4"
            return db if gold else layers.variant(db, [layers.GOLD])
        return layers.variant(db, [x for x, on in ((layers.GOLD, gold), (layers.TAEYANG4, t4))
                                   if not on])  # fmt: skip

    jobs = [(g, t4, k) for g in (True, False) for t4 in t4s
            if (g and (t4 or build_of(g, t4).exists())) or (not g and build_of(g, t4).exists())
            for k in ((True, False) if ks else (None,))]  # fmt: skip

    def job(key: tuple[bool, bool, bool | None]) -> tuple[Path, Path | None, bool]:
        return build_of(key[0], key[1]), (ks if key[2] else None), public

    # at most four at once: each holds a whole build's data (the machine has other work)
    with ProcessPoolExecutor(max(1, min(4, len(jobs) - 1)),
                             mp_context=multiprocessing.get_context("spawn")) as other:  # fmt: skip
        waiting = {key: other.submit(_gathered, *job(key)) for key in jobs[1:]}
        every = {jobs[0]: _gathered(*job(jobs[0]))} | {k: w.result() for k, w in waiting.items()}
    # keyed (TaeyanG4 on, kaggle-solutions on) as before; the builds without the gold layer apart
    made = {(t4, k): v for (g, t4, k), v in every.items() if g}
    no_gold = {(t4, k): v for (g, t4, k), v in every.items() if not g}
    data = made[jobs[0][1:]]  # the build with every layer: (gold on,) TaeyanG4 on, the list on
    # its database: ``db`` itself, but on the public page the build without TaeyanG4 (ticket 142:
    # the public copy makes no other)
    first = build_of(*jobs[0][:2])
    con = sqlite3.connect(f"file:{first}?mode=ro", uri=True)
    tag_paths = _subject_paths(data_dir / "meta-kaggle")
    if not tag_paths:  # user 2026-12-23: a page built in a git worktree read 0 Kaggle tags
        print(f"warning: no Meta Kaggle tag files (Tags.csv, CompetitionTags.csv) in "
              f"{data_dir / 'meta-kaggle'}: About's Meta Kaggle task, domain and kind counts read "
              "0; build the page from the folder that holds data/meta-kaggle/.", file=sys.stderr)
    try:
        given = atlas_adds.meta_kaggle(con, tag_paths)
    finally:
        con.close()
    comps = data["competitions"]
    competition_feature_types(comps, data_dir, first)
    # ADR 0023: without the gold layer, its input categories are gone: measured once from that build
    off_first = next(iter(no_gold), None)
    if off_first is not None:
        competition_feature_types(no_gold[off_first]["competitions"], data_dir,
                                  build_of(False, off_first[0]))  # fmt: skip
    for others, source in ((list(made.values())[1:], comps),
                           (list(no_gold.values())[1:],
                            no_gold[off_first]["competitions"] if no_gold else {})):  # fmt: skip
        for other_data in others:  # the same in every build of each kind
            for slug, comp in other_data["competitions"].items():
                if slug in source:
                    comp["feature_types"] = source[slug]["feature_types"]
    # ticket 138: rows of the competitions' own data: never on the public page (Kaggle's rules 7.B)
    data["samples"] = extras.build_samples(
        sorted(comps), data_dir, first, out.parent / "samples.json",
        {s: c["data_card"] for s, c in comps.items()}) if extras else {}  # fmt: skip
    # the calibration of your own runs: the local page's (ticket 131: none on the public page)
    data["calibration"] = {} if public else runtime_calibration(
        db.parent / "reports" / "runtime_calibration.md")
    # ticket 53: your tags and notes, as saved now; never on the public page (ticket 131)
    data["user"] = extras.read_snapshot(state_dir) if extras else {}
    if public:
        data["public"] = True
    data["meta_kaggle_as_of"] = meta_kaggle_as_of(data_dir)  # ticket 104: the header's date
    # ticket 141: About's footer names the code and the Meta Kaggle the page was built from
    data["built_from"] = {"commit": code_commit(), "meta_kaggle": data["meta_kaggle_as_of"]}
    # user 2026-12-16: the Copyright tab: licences, what stays private, counted from the two files
    data["rights"] = rights.facts(state_dir)
    if public:  # the write-up page scan's count: the local page's Copyright section 3 only
        data["rights"].pop("scanned", None)
    for each in [*made.values(), *no_gold.values()]:
        solved = each["competitions"]
        # user 2026-12-16: About → What the atlas adds: Meta Kaggle beside the atlas, per area
        gone = atlas_adds.gone(data_dir, solved)
        each["adds"] = atlas_adds.areas(solved, given, gone, keep_ids=True)
        # user 2026-12-23: the card's "Where each value comes from", from the one place About's
        # record reads too; in every build, so the source switches carry it
        for comp in solved.values():
            comp["sources"] = atlas_adds.competition_sources(comp)
        # user 2026-12-16: About and Help: what the app does; their counts, none of the above
        each["about"] = about.facts(solved, data["rights"], data_dir)
    # user 2026-12-22: each field's layers (Meta Kaggle, kaggle-solutions, the gold study,
    # TaeyanG4), from the builds with and without each source
    atlas_adds.add_layers({k: (v["competitions"], v["adds"]) for k, v in made.items()})
    saved = settings.load(data_dir / "settings.json")
    ks_on, t4_on = bool(saved.get("kaggle_solutions")), bool(saved.get("taeyang4"))
    full = {k: json.loads(json.dumps({key: {**data, **v}[key] for key in data}))
            for k, v in made.items()}  # fmt: skip
    ks_switch, t4_switch = (None, None) if public else switches(full, ks_on, t4_on)
    if ks_switch:
        data["ks_switch"] = ks_switch
    if t4_switch:
        data["t4_switch"] = t4_switch
    gold_on = saved.get("gold") is not False
    gold_switch = gold_switch_of(full, no_gold, data, gold_on,
                                 gold_competitions(layers.path(layers.GOLD, db.parent / "layers")))
    if gold_switch:
        data["gold_switch"] = gold_switch
    shown = (False if public else t4_on or not t4_switch), (ks_on if ks else None)
    counts = (made if gold_on or not gold_switch else no_gold).get(shown, made[shown])["counts"]
    # ticket 132: the sources the page holds (About, Settings): the public page, its own only
    data["sources"] = ["meta_kaggle", "atlas"] + [
        name for name, held in (("gold", bool(atlas_adds._gold(comps)[0]) or bool(gold_switch)),
                                ("kaggle_solutions", bool(ks)), ("taeyang4", not public))
        if held]  # fmt: skip
    if public:  # user 2026-12-23: Describe the problem asks the LLM from the browser (no app)
        data["describe_llm"] = describe.browser()
    out.parent.mkdir(parents=True, exist_ok=True)
    # ticket 141: the competitions and the switches' undo in files beside the page, written
    # before it (the app reads the page's time to know its data changed)
    data["parts"] = page_parts.write(out, data)
    out.write_text(render(data, echarts(), public, page_parts.sources(out, data["parts"])),
                   encoding="utf-8")  # fmt: skip
    return dict(counts)

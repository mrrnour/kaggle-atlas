"""Scores, tiers and gaps to 1st (ticket 95; ticket 138: split out of ``studies``, so the page
build never imports the meta-study): built once and written into the page data
(``annotate``), so the page's columns and filters and the meta-study's picks read the same
values. Also which competitions are like one (ticket 90) and the two picks (ticket 91), which
the meta-study reads. Nothing here asks an LLM."""

from __future__ import annotations

import re
from typing import Any

Json = dict[str, Any]


def categories(comp: Json) -> list[str]:
    return [t["category"] for t in comp.get("feature_types") or [] if t.get("category")]


def similar(comps: dict[str, Json], slug: str) -> list[Json]:
    """The competitions like ``slug``: the same Task, at least half its input categories."""
    target = comps.get(slug)
    if target is None:
        raise KeyError(slug)
    return like(comps, categories(target), target.get("task") or "",
                target.get("domain") or "", skip={slug})  # fmt: skip


def like(comps: dict[str, Json], wanted: list[str], task: str, domain: str = "",
         skip: set[str] | None = None) -> list[Json]:  # fmt: skip
    """The competitions of ``task`` that share at least half of ``wanted``."""
    cats = set(wanted)
    if not cats or not task:
        return []
    found = []
    for other, comp in comps.items():
        if other in (skip or set()) or comp.get("task") != task:
            continue
        shared = cats & set(categories(comp))
        if 2 * len(shared) < len(cats):
            continue
        same_domain = bool(domain) and comp.get("domain") == domain
        why = (f"{len(shared)} of {len(cats)} input categories shared: "
               f"{', '.join(c for c in wanted if c in shared)}")
        if same_domain:
            why += f"; the same domain ({domain})"
        found.append({"slug": other, "title": comp.get("title") or other, "why": why,
                      "shared": len(shared), "same_domain": same_domain,
                      "solutions": len(comp.get("solutions") or [])})
    return sorted(found, key=lambda f: (not f["same_domain"], -f["shared"], f["slug"]))


NUMBER = r"(-?\d*\.?\d+(?:[eE]-?\d+)?)"
SINGLE = re.compile(r"single[^;.]{0,40}?private\D{0,6}?(\d*\.\d+)", re.I)


def _plausible(value: float, first: float | None) -> bool:
    """A number in the write-up's text that can be a leaderboard score: near the winner's (a
    band label such as "LB 9520" or a count is not)."""
    if first is None or first == 0:
        return True
    return 0.5 <= value / first <= 2.0


def score_of(solution: Json, comp: Json | None = None) -> float | None:
    """The solution's private score: the leaderboard's at its rank (top 15), else a number given
    alone (Meta Kaggle's), else "private <number>" in the study's text, if near the winner's."""
    board = (comp or {}).get("leaderboard") or {}
    by_rank = {str(t.get("rank")): t.get("score") for t in board.get("top") or []}
    if by_rank.get(str(solution.get("rank"))) is not None:
        return float(by_rank[str(solution.get("rank"))])
    text = str(solution.get("score") or "").strip()
    first = board.get("first")
    if re.fullmatch(NUMBER, text):
        return float(text)
    # a rank below the top 15 cannot beat the 15th's score: such a number is public or CV
    known = [t["score"] for t in board.get("top") or [] if t.get("score") is not None]
    higher = (comp or {}).get("higher_is_better") is not False
    floor = (min(known) if higher else max(known)) if known else None
    for found in re.finditer(r"private\D{0,12}?" + NUMBER, text, re.I):
        value = float(found.group(1))
        beats = floor is not None and (value > floor if higher else value < floor)
        if _plausible(value, first) and not beats:
            return value
    return None


def single_score(solution: Json, comp: Json | None = None) -> float | None:
    """A single model's private score in the write-up ("best single LightGBM private 0.80891")."""
    found = SINGLE.search(str(solution.get("score") or ""))
    if not found:
        return None
    value = float(found.group(1))
    first = ((comp or {}).get("leaderboard") or {}).get("first")
    return value if _plausible(value, first) else None


def models_of(solution: Json) -> list[str]:
    """The ML algorithms of its final blend: each model's algorithms, else its name."""
    names: list[str] = []
    for m in solution.get("models") or []:
        names += m.get("algorithms") or [m.get("name") or m.get("family") or "a model"]
    if not names:
        names = list((solution.get("tagged") or {}).get("ml_model") or [])
    return list(dict.fromkeys(names))


# ticket 95 (user 2026-12-14): how complex a solution is, as a tier, and its gap to 1st place;
# built once here, written into the page data (``annotate``) and read by the picks, so the page's
# columns and filters and the meta-study agree
TIERS: dict[int | None, str] = {
    1: "1 one small ML algorithm", 2: "2 one tree model", 3: "3 one MLP",
    4: "4 one deep network", 5: "5 ensemble, classic ML only",
    6: "6 ensemble with a neural network", None: "not known"}  # fmt: skip
# one small ML algorithm: linear, naive Bayes, nearest neighbours, SVM, factorisation machine
SMALL = {"linear model", "regression model", "naive Bayes", "nearest neighbours",
         "support vector machine", "factorisation machine", "gaussian process"}  # fmt: skip
TREE = {"gradient boosting", "random forest or extra trees"}
MLP = {"multilayer perceptron"}
DEEP = {"attention-based tabular network", "convolutional network", "segmentation network",
        "transformer", "recurrent network", "multiple-instance learning", "metric learning"}


def _one_tier(family: str) -> int | None:
    """The tier of one model of ``family``."""
    return (1 if family in SMALL else 2 if family in TREE else 3 if family in MLP
            else 4 if family in DEEP else None)  # fmt: skip


def _certain(solution: Json) -> list[Json]:
    return [m for m in solution.get("models") or [] if m.get("certain", True) and m.get("family")]


def families(solution: Json) -> list[str]:
    """Its certain ML algorithms: its certain models' and its ML algorithm tags (the ML
    algorithms the ML algorithm filter reads; ticket 130, insights.one_source)."""
    found = {m["family"] for m in _certain(solution)}
    found |= set((solution.get("tagged") or {}).get("ml_model") or [])
    return sorted(f for f in found if _one_tier(f) is not None)


def tier(solution: Json) -> int | None:
    """1 one small ML algorithm, 2 one tree model, 3 one MLP, 4 one deep network, 5 an ensemble
    of classic ML algorithms only (two boosting libraries count), 6 an ensemble with a neural
    network; None when no certain model family is named."""
    fams = families(solution)
    if not fams:
        return None
    models = _certain(solution)
    algorithms = {a for m in models for a in m.get("algorithms") or []}
    if len(models) > 1 or len(algorithms) > 1 or len(fams) > 1:
        return 6 if any(f in MLP or f in DEEP for f in fams) else 5
    return _one_tier(fams[0])


def complexity(solution: Json, as_tier: int | None = None) -> tuple[int, int, int]:
    """What "simpler" sorts by (ticket 95): the tier (not known last), then fewer models and
    parts, then the better rank. ``as_tier`` sorts it as another tier (its single model's)."""
    try:
        rank = int(solution.get("rank") or 10**6)
    except (TypeError, ValueError):
        rank = 10**6
    size = len(solution.get("models") or []) + len(solution.get("parts") or [])
    found = tier(solution) if as_tier is None else as_tier
    return (found if found is not None else 7, size, rank)


def first_score(comp: Json) -> tuple[float, str] | None:
    """1st place's private score: the leaderboard's rank 1, else the best score among the
    competition's solutions here; and where it comes from."""
    board = comp.get("leaderboard") or {}
    first = next((t.get("score") for t in board.get("top") or [] if str(t.get("rank")) == "1"),
                 board.get("first"))  # fmt: skip
    if first is not None:
        return float(first), "the leaderboard's 1st private score"
    scores = [v for s in comp.get("solutions") or [] if (v := score_of(s, comp)) is not None]
    if not scores:
        return None
    higher = comp.get("higher_is_better") is not False
    return (max if higher else min)(scores), "the best score of its solutions here"


def gap_of(value: float | None, comp: Json, first: tuple[float, str] | None = None) -> Json | None:
    """How far ``value`` is below 1st place: in % of 1st's score (the metric's direction
    respected) and in the metric's own units; None without a score."""
    first = first or first_score(comp)
    if value is None or first is None:
        return None
    best, where = first
    higher = comp.get("higher_is_better") is not False
    below = best - value if higher else value - best
    return {"pct": below / max(abs(best), 1e-12) * 100, "abs": abs(best - value),
            "first": best, "from": where}


def gap_to_first(solution: Json, comp: Json) -> Json | None:
    return gap_of(score_of(solution, comp), comp)


def single_tier(solution: Json) -> int | None:
    """The tier of the single model a write-up scores: the family of the ML algorithm or family
    its sentence names, else its only family; None when that is not certain."""
    found = SINGLE.search(str(solution.get("score") or ""))
    said = found.group(0).lower() if found else ""
    for m in _certain(solution):
        names = [*(m.get("algorithms") or []), m["family"]]
        if any(n and n.lower() in said for n in names):
            return _one_tier(m["family"])
    fams = families(solution)
    return _one_tier(fams[0]) if len(fams) == 1 else None


# ticket 96: the Gap to 1st filter's bands; a band means "at most", so ≤5% holds ≤1% and ≤2% too
BANDS = (1, 2, 5, 10)
GAP_BANDS = [*(f"≤{b}%" for b in BANDS), f">{BANDS[-1]}%", "not known"]


def gap_bands(pct: float | None) -> list[str]:
    """The bands a gap of ``pct`` % below 1st place is in."""
    if pct is None:
        return ["not known"]
    found = [f"≤{b}%" for b in BANDS if pct <= b + 1e-9]
    return found or [f">{BANDS[-1]}%"]


def band_key(pct: float) -> str:
    """The narrowest band holding ``pct`` (the Settings tolerance): "1", "2", "5", "10", "any"."""
    return next((str(b) for b in BANDS if pct <= b + 1e-9), "any")


def annotate(comps: dict[str, Json]) -> None:
    """Write each solution's tier and gap to 1st into the page data (ticket 95): the columns,
    the filters and the picks read these; a write-up's own single-model score gets its own."""
    for comp in comps.values():
        first = first_score(comp)
        for s in comp.get("solutions") or []:
            s["tier"] = tier(s)
            s["gap"] = gap_of(score_of(s, comp), comp, first)
            single = single_score(s, comp)
            if single is not None:
                s["single"] = {"score": single, "tier": single_tier(s),
                               "gap": gap_of(single, comp, first)}
            else:
                s.pop("single", None)
            s["gap_bands"] = gap_bands(s["gap"]["pct"] if s["gap"] else None)
            s["code_kinds"] = code_kinds(s)  # ticket 97: the Code column
        # ticket 96: per band, the simplest solution within it (the meta-study's own pick)
        limits: list[tuple[str, float | None]] = [(str(b), b / 100) for b in BANDS]
        comp["simplest"] = {key: (simplest(comp, gap) or {}).get("id")
                            for key, gap in [*limits, ("any", None)]}


Option = tuple[tuple[int, ...], Json, float, float | None]


def _options(comp: Json, gap: float | None) -> list[Option]:
    """The scored solutions within ``gap`` (a share of 1st place's score) of 1st place, each as
    (how simple, solution, its score, its single model's score or None); a write-up's single
    model within the gap counts, as simple as its own tier. ``gap`` None: any gap."""
    first = first_score(comp)
    options: list[Option] = []

    def near(v: float | None) -> bool:
        found = gap_of(v, comp, first)
        return found is not None and (gap is None or found["pct"] <= gap * 100 + 1e-9)

    for s in comp.get("solutions") or []:
        v = score_of(s, comp)
        if v is None:
            continue
        if near(v):
            options.append((complexity(s), s, v, None))
        single = single_score(s, comp)
        if near(single):
            options.append((complexity(s, single_tier(s)), s, v, single))
    return options


def simplest(comp: Json, gap: float | None) -> Json | None:
    """Ticket 96: the simplest solution within ``gap`` of 1st place (the tier, then fewer models
    and parts, then the rank); None when none is."""
    options = _options(comp, gap)
    return min(options, key=lambda o: o[0])[1] if options else None


def picks(comp: Json, gap: float = 0.01) -> list[Json]:
    """Ticket 91: the simplest solution within ``gap`` of 1st place's score, and the best here;
    each with why. A write-up's single-model score counts: a team whose single model is within
    the gap is as simple as that model's tier. No score, no pick; none scored, none picked."""
    higher = comp.get("higher_is_better") is not False
    scored = [(s, v) for s in comp.get("solutions") or [] if (v := score_of(s, comp)) is not None]
    if not scored:
        return []
    best_s, best = (max if higher else min)(scored, key=lambda sv: sv[1])
    first = first_score(comp)
    options = _options(comp, gap)

    def said(s: Json, v: float, role: str, single: float | None = None) -> Json:
        names = models_of(s)
        what = (f"{len(names)} ML algorithm{'s' * (len(names) != 1)} ({', '.join(names[:4])})"
                if names else "its ML algorithms not stated")
        why = f"rank {s.get('rank')}, private {v:.5g}, {what}, tier {TIERS[tier(s)]}"
        if single is not None:
            why += (f"; its single model scored {single:.5g} (the write-up), tier "
                    f"{TIERS[single_tier(s)]}")
        found = gap_of(single if single is not None else v, comp, first)
        if role == "simplest" and found is not None:
            to = "1st place" if found["from"].startswith("the leaderboard") else "the best here"
            why += (f"; {found['pct']:.2g}% below {to} ({found['first']:.5g}), within "
                    f"{gap * 100:.3g}% of it ({abs(found['first']) * gap:.4g})")
        return {"id": s["id"], "role": role, "rank": s.get("rank"), "team": s.get("team"),
                "score": v, "tier": tier(s), "ml_algorithms": names, "why": why}

    if not options:
        return [said(best_s, best, "best")]
    _, simple_s, simple, single = min(options, key=lambda o: o[0])
    if simple_s is best_s:
        return [said(best_s, best, "best and simplest", single)]
    return [said(simple_s, simple, "simplest", single), said(best_s, best, "best")]


# a Kaggle notebook (kaggle.com/<user>/<notebook>), not a competition's page or discussion
# kaggle.com itself, not a subdomain: blog.kaggle.com/2012/01/… is a winner interview, not a
# notebook (47 of 54 "notebooks" were such posts, user 2026-12-23 meta-study)
NOTEBOOK = re.compile(
    r"(?<![\w.-])(?:www\.)?kaggle\.com/(?!c/|competitions/|discussions?/|datasets/)[\w-]+/[\w-]+")


def has_notebook(solution: Json) -> bool:
    """Its sources link a Kaggle notebook: the only code the original step can run."""
    return any(NOTEBOOK.search(s) for s in solution.get("sources") or [] if isinstance(s, str))


ATTACHED = "attached code"  # ticket 125: a code file attached to the write-up that runs here


def code_kinds(solution: Json) -> list[str]:
    """Ticket 97: the code it links: a Kaggle notebook, GitHub (a repository GitHub still has,
    or a github.com source), attached code that runs here (ticket 125), or none."""
    found = ["Kaggle notebook"] if has_notebook(solution) else []
    files = ((solution.get("code_attached") or {}).get("hint") or {}).get("files") or []
    if any(c.get("status") == "ok" and c.get("code") and c.get("kind") != "kernel"
           for c in solution.get("code") or []) or any(  # fmt: skip
            "github.com" in s for s in solution.get("sources") or [] if isinstance(s, str)):
        found.append("GitHub")
    if any(f.get("runnable") for f in files):  # ticket 125: attached code that runs here
        found.append(ATTACHED)
    return found or ["none"]

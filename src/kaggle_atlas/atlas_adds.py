"""What the atlas adds to Meta Kaggle (user 2026-12-16): per area (competitions, solutions,
code), per field, how many competitions or solutions Meta Kaggle gives a value for,
as its files state it, and how many the atlas does; and where the atlas corrected Meta Kaggle.
It is a sub-tab of About; the atlas's size (each area's total) is stated on About's own sub-tab,
so the facts here count fields, not the totals (user 2026-12-16: no number in two places).
The tab opens on one overview of the three areas (user 2026-12-17): each area's coverage, the share
of field × item pairs with a value, per side; a button per area opens its fields.

Meta Kaggle's side reads only what its files give: Competitions.csv (the metric, the two byte
counts), Teams.csv (WriteUpForumTopicId, the private score) and Kaggle's own tags
(CompetitionTags.csv: the "task", "subject" and "data type" branches). The atlas's side reads the
page's data (insights.gather), with the same rules as the Pipelines filter each field links to.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kaggle_atlas import forum_search
from kaggle_atlas import task as task_rules
from kaggle_atlas.records import GONE, has_table, team_of
from kaggle_atlas.state import QUOTE_CHARS

Json = dict[str, Any]

NO_DOMAIN = "no domain (Meta Kaggle)"  # insights.NO_DOMAIN
LISTED = "kaggle-solutions link"  # insights.KS_FIDELITY: only that list has the solution
NOT_MARKED = "Not marked imbalanced"  # insights.IMBALANCE_CLASSES' last
NOT_STATED = "not stated"  # a solution's fe_class with no feature engineering
CODE_GITHUB, CODE_NOTEBOOK = "code: GitHub", "code: Kaggle notebook"  # insights.code_tags
CODE_BROKEN, CODE_MENTIONED = "code: link broken", "code: mentioned, not linked"
CODE_ATTACHED = "code: attached to the write-up"
PROVIDES = "provides code"  # insights.provides_code
DOUBTFUL = "Size doubtful"  # the Data size filter's value of a doubtful size (the page's DOUBTFUL)
# the ensembling tags a method is read from (the page's METHOD_OF_TAG)
METHOD_OF_TAG = {"averaging models": "averaging", "stacking": "stacking", "bagging": "bagging"}
# user 2026-12-22 ("it is exaggerated about the atlas"): what counts as new. A value is new when the
# atlas got it from outside Meta Kaggle's tables: a write-up read (its steps, ML algorithms,
# validation, ensemble, feature engineering), code searched and its links checked, data downloaded
# and measured (size, imbalance, gone), a tag put in one vocabulary where Kaggle gave none. A value
# computed only from values already counted (Meta Kaggle's scores, the solution's own ML
# algorithms) is derived: it is counted in its own layer, never as the atlas's own work.
# user 2026-12-22 ("change Competitions to Competition tags, it is more related, isn't it?"): each
# area named for what its fields hold. A competition's are tags (Task, Domain, Kind of data,
# Imbalance) and facts (Metric, Data size, Data no longer on Kaggle); a solution's, its steps and
# what they are tagged with; code's, its links and their state.
# user 2026-12-23 ("remove your runs"): your runs are no area: About counts what the atlas adds.
COMPETITION_TITLE = "Competition tags and facts"
SOLUTION_TITLE = "Solution steps and tags"
CODE_TITLE = "Code links"
DERIVED = {"simple": "computed from its ML algorithms and ensemble (the fields above)",
           "gap": "computed from the private scores Meta Kaggle gives",
           "task": "where only Meta Kaggle's metric name gave it (a rule on the metric)"}


def _from_metric(comp: Json) -> bool:
    """The competition's Task came from a rule on its metric alone (DERIVED["task"]): its
    evidence names the metric (task_rules), not a tag, the pages, the data or the catalog."""
    return str(comp.get("task_from") or "").startswith("the metric")
# Kaggle's tag branches (Tags.FullPath's first part) that hold a Task, a domain, a kind of data
TASK_BRANCH, SUBJECT_BRANCH, DATA_TYPE_BRANCH = "task", "subject", "data type"


@dataclass
class MetaKaggle:
    """What Meta Kaggle's files give, per competition slug and per team id."""

    metric: set[str] = field(default_factory=set)
    branches: dict[str, set[str]] = field(default_factory=dict)  # slug -> tag branches
    sized: set[str] = field(default_factory=set)  # a byte count above 0
    swapped: set[str] = field(default_factory=set)  # compressed above uncompressed
    writeup: set[int] = field(default_factory=set)  # teams with WriteUpForumTopicId
    scored: set[int] = field(default_factory=set)  # teams with a private score
    team_of_solution: dict[str, int] = field(default_factory=dict)  # a gold solution's team
    paths: dict[str, list[str]] = field(default_factory=dict)  # slug -> Kaggle's tag paths
    size_bytes: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)


def meta_kaggle(con: sqlite3.Connection, tag_paths: dict[int, list[str]]) -> MetaKaggle:
    """Meta Kaggle as given: ``tag_paths`` is each competition id's Kaggle tag paths
    (domains._subject_paths of the Meta Kaggle folder)."""
    mk = MetaKaggle()
    columns = {row[1] for row in con.execute("PRAGMA table_info(kaggle_competition)")}
    sizes = ("total_compressed_bytes, total_uncompressed_bytes"
             if "total_compressed_bytes" in columns else "NULL, NULL")  # fmt: skip
    for cid, slug, metric, packed, unpacked in con.execute(
            f"SELECT id, slug, metric, {sizes} FROM kaggle_competition"):  # fmt: skip
        if (metric or "").strip():
            mk.metric.add(slug)
        if packed or unpacked:
            mk.sized.add(slug)
        if packed and unpacked and packed > unpacked:
            mk.swapped.add(slug)
        mk.branches[slug] = {p.split(" > ")[0] for p in tag_paths.get(cid, [])}
        mk.paths[slug] = list(tag_paths.get(cid, []))
        mk.size_bytes[slug] = (packed, unpacked)
    # the build gives a team its forum find in the same column (forum_search.import_finds): the
    # atlas's work, not Meta Kaggle's link
    finds = forum_search.finds(con)
    for tid, topic, score in con.execute(
            "SELECT id, writeup_topic_id, private_score FROM kaggle_team "
            "WHERE writeup_topic_id IS NOT NULL OR private_score IS NOT NULL"):  # fmt: skip
        if topic and tid not in finds:
            mk.writeup.add(tid)
        if score is not None:
            mk.scored.add(tid)
    if has_table(con, "solution_team"):
        mk.team_of_solution = {sid: tid for sid, tid in con.execute(
            "SELECT solution_id, kaggle_team_id FROM solution_team")}  # fmt: skip
    return mk


def gone(data_dir: Path, slugs: Iterable[str]) -> set[str]:
    """The competitions whose data is no longer on Kaggle (data/<slug>/gone.json)."""
    return {slug for slug in slugs if (data_dir / slug / GONE).exists()}


# ---- the atlas's side: the Pipelines filters' getters, as the page reads them ----

def _domains(comp: Json) -> list[str]:
    tagged = (comp.get("tags") or {}).get("domain") or []
    return list(tagged) or [comp.get("domain") or NO_DOMAIN]


def has_task(comp: Json) -> bool:
    task = comp.get("task")
    return bool(task) and task not in task_rules.PLACEHOLDERS


def has_domain(comp: Json) -> bool:
    return any(d != NO_DOMAIN for d in _domains(comp))


def has_kinds(comp: Json) -> bool:
    return any(t.strip() for t in (comp.get("data_types") or "").split(";"))


def families(sol: Json) -> list[str]:
    """Its ML algorithms (ticket 130: insights.one_source puts every one in ml_model)."""
    tagged = sol.get("tagged") or {}
    if "ml_model" in tagged or "model_family" in tagged:
        return list(tagged.get("ml_model") or tagged.get("model_family") or [])
    return [m["family"] for m in sol.get("models") or [] if m.get("certain")]


def methods(sol: Json) -> list[str]:
    if sol.get("methods") is not None:
        return sorted({METHOD_OF_TAG[t] for t in (sol.get("tagged") or {}).get("ensembling") or []
                       if t in METHOD_OF_TAG})  # fmt: skip
    return sorted({p["type"] for p in sol.get("parts") or []})


def _team(sol: Json, mk: MetaKaggle) -> int | None:
    return team_of(str(sol.get("id", ""))) or mk.team_of_solution.get(str(sol.get("id", "")))


def _field(key: str, label: str, mk: int | set[str], atlas: int | set[str],
           link: Json | None = None, note: str = "", derived: str = "",
           derived_ids: set[str] | None = None) -> Json:  # fmt: skip
    """A field's counts; given as sets (the items with a value: competition slugs, solution
    ids) they are also kept, under ``_ids``, for its layers (``add_layers``), which drops them.
    ``derived``: what the atlas computes the field from (DERIVED's rule), when it adds nothing new;
    with ``derived_ids`` only those items' values are computed (``derived_some``), the rest new."""
    ids = {"mk": mk, "atlas": atlas} if isinstance(atlas, set) else None
    if ids is not None and derived_ids is not None:
        ids["drv"] = derived_ids
    return {"key": key, "label": label, "mk": len(mk) if isinstance(mk, set) else mk,
            "atlas": len(atlas) if isinstance(atlas, set) else atlas,
            **({"link": link} if link else {}), **({"note": note} if note else {}),
            **({("derived_some" if derived_ids is not None else "derived"): derived}
               if derived else {}),
            **({"_ids": ids} if ids else {})}  # fmt: skip


def _ids(items: Iterable[Json], key: str, keep: Any) -> set[str]:
    """The items ``keep`` says have a value, by ``key`` (slug or id)."""
    return {str(x.get(key)) for x in items if keep(x)}


def _count(n: int, total: int) -> str:
    """A count in a fact: "every" when it is the area's total (that number is About's)."""
    return "every" if n == total and n else f"{n:,}"


def competitions_area(comps: list[Json], mk: MetaKaggle, gone_slugs: set[str]) -> Json:
    """Area 1: the competitions with a solution in the atlas."""
    n = len(comps)
    slugs = [c["slug"] for c in comps]

    def branch(name: str) -> set[str]:
        return {s for s in slugs if name in mk.branches.get(s, set())}

    sized = [c for c in comps if c.get("size_band")]
    hand = sum((c.get("size") or {}).get("size_from") == "hand-checked study" for c in comps)
    doubts = Counter(c["size_doubt"] for c in comps if c.get("size_doubt"))
    swapped = sum(s in mk.swapped for s in slugs)
    task_mk, task_atlas = branch(TASK_BRANCH), _ids(comps, "slug", has_task)
    fields = [
        _field("metric", "Metric", {s for s in slugs if s in mk.metric},
               _ids(comps, "slug", lambda c: bool((c.get("metric") or "").strip())),
               note="Meta Kaggle's EvaluationAlgorithmName, kept as given"),
        _field("task", "Task", task_mk, task_atlas, {"f": "task"},
               "Meta Kaggle: a Kaggle tag under task; the atlas: the Task class (ADR 0021), from "
               "the task tag, the metric or the pages", DERIVED["task"],
               {c["slug"] for c in comps if _from_metric(c)}),
        _field("domain", "Domain", branch(SUBJECT_BRANCH), _ids(comps, "slug", has_domain),
               {"f": "domain"}, "Meta Kaggle: a Kaggle tag under subject"),
        _field("kind", "Kind of data", branch(DATA_TYPE_BRANCH), _ids(comps, "slug", has_kinds),
               {"f": "kind"}, "Meta Kaggle: a Kaggle tag under data type"),
        _field("size", "Data size", {s for s in slugs if s in mk.sized},
               _ids(sized, "slug", bool), {"f": "size"},
               "Meta Kaggle: a byte count above 0; the atlas: a size it trusts (doubtful ones "
               "set aside)"),
        _field("imb", "Imbalance", set(), _ids(
            comps, "slug", lambda c: (c.get("imbalance_class") or NOT_MARKED) != NOT_MARKED),
               {"f": "imb"}, "measured minority share or an imbalance tag"),
        _field("gone", "Data no longer on Kaggle", set(), {s for s in slugs if s in gone_slugs},
               note="found when a download holds only a sample submission"),
    ]
    fixes = [
        {"label": "Meta Kaggle's two byte counts swapped (the larger is taken as the data)",
         "n": swapped},
        {"label": "size from the hand-checked study instead of Meta Kaggle's", "n": hand},
        {"label": "size doubtful, set aside: " + ", ".join(
            f"{k} {v:,}" for k, v in sorted(doubts.items())) if doubts else
         "size doubtful, set aside", "n": sum(doubts.values()),
         "link": {"f": "size", "is": [DOUBTFUL]}},
    ]  # fmt: skip
    fact = (f"Meta Kaggle gives the metric for {_count(fields[0]['mk'], n)} competition"
            f"{'' if fields[0]['mk'] == n else 's'} but a task tag for {_count(len(task_mk), n)}; "
            f"the atlas sets a Task for {_count(len(task_atlas), n)}.")
    return {"key": "competitions", "title": COMPETITION_TITLE, "unit": "competitions", "total": n,
            "scope": "every competition with a solution",
            "fields": fields, "fixes": [f for f in fixes if f["n"]], "fact": fact}  # fmt: skip


def solutions_area(sols: list[Json], mk: MetaKaggle) -> Json:
    """Area 2: the solutions (write-ups and hand-checked studies)."""
    n = len(sols)
    teams = [_team(s, mk) for s in sols]
    scored = sum(t in mk.scored for t in teams if t is not None)
    linked = {str(s.get("id")) for s, t in zip(sols, teams, strict=True)
              if t is not None and t in mk.writeup}  # fmt: skip
    writeup_mk = len(linked)
    by_rules = sum(s.get("fidelity") == "read by rules" and bool(s.get("steps")) for s in sols)
    stepped = sum(bool(s.get("steps")) for s in sols)
    listed = sum(s.get("fidelity") == LISTED and bool(s.get("steps")) for s in sols)
    fields = [
        _field("writeup", "Write-up, its steps", linked,
               _ids(sols, "id", lambda s: s.get("steps")),
               note=f"Meta Kaggle: Teams.WriteUpForumTopicId, a link to the text; the atlas: "
                    f"steps extracted (read by rules {by_rules:,}, hand-checked study "
                    f"{stepped - by_rules - listed:,}"
                    + (f", from kaggle-solutions {listed:,})" if listed else ")")),
        _field("family", "ML algorithm", set(), _ids(sols, "id", families),
               {"f": "family"}, "its model family"),
        _field("validation", "Validation", set(),
               _ids(sols, "id", lambda s: (s.get("tagged") or {}).get("validation")),
               {"f": "validation"}),
        _field("method", "Ensemble", set(), _ids(sols, "id", methods), {"f": "method"},
               "averaging, stacking, bagging or boosting stated"),
        _field("fe", "Feature engineering", set(),
               _ids(sols, "id", lambda s: (s.get("fe_class") or NOT_STATED) != NOT_STATED),
               {"f": "fe"}),
        _field("simple", "Complexity tier", set(),
               _ids(sols, "id", lambda s: s.get("tier") is not None), {"f": "simple"},
               derived=DERIVED["simple"]),
        _field("gap", "Gap to 1st", set(), _ids(sols, "id", lambda s: s.get("gap") is not None),
               {"f": "gap"},
               f"Meta Kaggle gives the private score of {scored:,}, not the gap",
               derived=DERIVED["gap"]),
    ]
    fact = (f"Meta Kaggle links a write-up for {_count(writeup_mk, n)} solution"
            f"{'' if writeup_mk == n else 's'} and states nothing of what is in it; the atlas "
            f"extracts steps for {_count(stepped, n)}{' one' if stepped == n else ''}.")
    return {"key": "solutions", "title": SOLUTION_TITLE, "unit": "solutions", "total": n,
            "scope": "every solution",
            "fields": fields, "fixes": [], "fact": fact}  # fmt: skip


def code_area(sols: list[Json]) -> Json:
    """Area 3: the code each solution provides. Meta Kaggle lists none."""
    n = len(sols)

    def tagged(tag: str) -> set[str]:
        return _ids(sols, "id", lambda s: tag in (s.get("code_tags") or []))

    links = Counter(x.get("status") for s in sols for x in s.get("code") or [])
    checked = sum(links.values())
    broken = checked - links.get("ok", 0)
    provides = sum(s.get("provides_code") == PROVIDES for s in sols)
    fields = [
        _field("provides", "Provides code", set(),
               _ids(sols, "id", lambda s: s.get("provides_code") == PROVIDES),
               {"f": "hascode", "is": [PROVIDES]}),
        _field("github", "GitHub, working", set(), tagged(CODE_GITHUB),
               {"f": "code", "is": [CODE_GITHUB]}, "a repository or gist that holds code"),
        _field("notebook", "Kaggle notebook", set(), tagged(CODE_NOTEBOOK),
               {"f": "code", "is": [CODE_NOTEBOOK]}),
        _field("broken", "Link broken", set(), tagged(CODE_BROKEN),
               {"f": "code", "is": [CODE_BROKEN]}, "every link checked, none valid"),
        _field("mentioned", "Code mentioned, not linked", set(), tagged(CODE_MENTIONED),
               {"f": "code", "is": [CODE_MENTIONED]}),
        _field("attached", "Files attached to the write-up", set(), tagged(CODE_ATTACHED),
               {"f": "code", "is": [CODE_ATTACHED]}, "from the write-up files scan"),
        _field("linked", "Notebooks or datasets linked on the write-up page", set(),
               # user 2026-12-17: a notebook or GitHub link there is now among its code links
               _ids(sols, "id", lambda s: bool(s.get("writeup_links")) or any(
                   x.get("found") == "write-up page" for x in s.get("code") or [])),
               note="from the write-up files scan"),
    ]
    fact = (f"Meta Kaggle lists no code; the atlas finds code for {_count(provides, n)} "
            f"solution{'' if provides == n else 's'} and checked {checked:,} links: {broken:,} broken or not found.")
    fixes = [{"label": "links checked and found broken or missing", "n": broken}] if broken else []
    return {"key": "code", "title": CODE_TITLE, "unit": "solutions", "total": n,
            "scope": "every solution", "fields": fields,
            "fixes": fixes, "fact": fact,
            "note": "Attached files and page links come from the write-up files scan; they "
                    "update when the atlas is rebuilt."}  # fmt: skip


def coverage(area: Json) -> Json:
    """The overview's measure (user 2026-12-17: one chart of the areas): per side, the share
    of field × item pairs with a value, in percent to one decimal: the detail's bars summed over
    its fields, over fields × the area's items. Every field weighs the same. Rounded half up, as
    the page's adCoverage rounds it when it recounts the fields."""
    cells = len(area["fields"]) * area["total"]

    def pct(side: str) -> float:
        return math.floor(1000 * sum(f[side] for f in area["fields"]) / cells + 0.5) / 10 \
            if cells else 0.0  # fmt: skip

    return {"mk": pct("mk"), "atlas": pct("atlas")}


def areas(competitions: dict[str, Json], mk: MetaKaggle, gone_slugs: set[str],
          keep_ids: bool = False) -> Json:  # fmt: skip
    """The tab's three areas over the competitions with a solution and all their solutions.
    ``keep_ids``: each field keeps its items (``_ids``) for ``add_layers``, which drops them."""
    comps = [c for c in competitions.values() if c.get("solutions")]
    sols = [s for c in comps for s in c["solutions"]]
    found = [competitions_area(comps, mk, gone_slugs), solutions_area(sols, mk), code_area(sols)]
    if not keep_ids:
        found = [{**a, "fields": [_public(f) for f in a["fields"]]} for a in found]
    out: Json = {"areas": [{**a, "coverage": coverage(a)} for a in found]}
    if keep_ids:  # Meta Kaggle as given, for the record ``example`` follows (add_layers drops it)
        out["_mk"] = {c["slug"]: {"tags": mk.paths.get(c["slug"], []),
                                  "bytes": list(mk.size_bytes.get(c["slug"], (None, None)))}
                      for c in comps if any(_is_gold(s) for s in c["solutions"])}  # fmt: skip
    return out


def _public(f: Json) -> Json:
    return {k: v for k, v in f.items() if k != "_ids"}


# ---- user 2026-12-22: the layers on top of Meta Kaggle ("show three layers, the gold study,
# Farid and TaeyanG4, and what they add to Meta Kaggle ... a stacked bar to show what each of the
# three layers brings, a colour each"). Each of the atlas's values is put in one layer, the first
# that holds: the gold study's (a solution of its hand-checked study, or a size it measured);
# kaggle-solutions' (a solution only its list has, or a value gone when the list is off);
# TaeyanG4's (a value gone when TaeyanG4 is off); Meta Kaggle's, as given (its files give that
# field of that item); else the atlas's own work (rules, code search, cleaning), which the page
# reckons as the rest, so the layers always add up to the atlas's count. A derived field
# (DERIVED) is all in "drv". ----
LAYERS = ("mk", "drv", "own", "ks", "gold", "t4")  # the bar's order; "own" is the rest
READ_BY_RULES = "read by rules"  # insights.WRITEUP_FIDELITY: a Meta Kaggle write-up's solution
GOLD_SIZE = "hand-checked study"  # a competition's size_from when the gold study measured it


def _is_gold(sol: Json) -> bool:
    return sol.get("fidelity") not in (READ_BY_RULES, LISTED)


def _gold(competitions: dict[str, Json]) -> tuple[set[str], set[str]]:
    """The gold study's solutions (any fidelity but a write-up's or kaggle-solutions') and the
    competitions whose size it measured."""
    sols = {str(s.get("id")) for c in competitions.values() for s in c.get("solutions") or []
            if _is_gold(s)}  # fmt: skip
    sized = {slug for slug, c in competitions.items()
             if (c.get("size") or {}).get("size_from") == GOLD_SIZE}  # fmt: skip
    return sols, sized


def _listed(competitions: dict[str, Json]) -> set[str]:
    return {str(s.get("id")) for c in competitions.values() for s in c.get("solutions") or []
            if s.get("fidelity") == LISTED}  # fmt: skip


def _field_ids(adds: Json) -> dict[tuple[str, str], Json]:
    return {(a["key"], f["key"]): f.get("_ids") for a in adds["areas"] for f in a["fields"]}


def _gone(have: set[str], other: dict[tuple[str, str], Json] | None,
          key: tuple[str, str]) -> set[str]:  # fmt: skip
    """The items with a value in this build and none in the build ``other`` (None: no such)."""
    there = (other or {}).get(key)
    return have - there["atlas"] if other is not None and there else set()


def _split(have: set[str], layers: list[tuple[str, set[str]]]) -> dict[str, int]:
    """Each item of ``have`` in the first layer that holds it; counts in LAYERS' order."""
    left, out = set(have), {}
    for name, items in layers:
        hit = left & items
        left -= hit
        out[name] = len(hit)
    return {k: out[k] for k in LAYERS if k in out}


def add_layers(made: dict[tuple[bool, bool | None], tuple[dict[str, Json], Json]]) -> None:
    """Give every field of every build's areas its ``layers`` (counts per layer but the atlas's
    own), and drop the item sets. ``made``: per (TaeyanG4 on, kaggle-solutions on; None when
    there is no such list), that build's competitions and its ``areas(..., keep_ids=True)``."""
    ids = {key: _field_ids(adds) for key, (_, adds) in made.items()}
    raw = next((a["_mk"] for _, a in made.values() if "_mk" in a), {})
    for _, adds in made.values():
        adds.pop("_mk", None)
    # the build with the most layers; the public build (ticket 133) has only (False, None)
    full = next((k for k in ((True, True), (True, None), (False, True), (False, None))
                 if k in made), None)  # fmt: skip
    if full is not None:
        plain = None if not full[0] else next(
            (k for k in ((False, full[1]), (False, False), (False, None)) if k in made), None)
        found = example(made[full][0], made[plain][0] if plain else None, raw)
        for _, adds in made.values():
            if found:  # the same in every build: the switches carry no difference of it
                adds["example"] = found
    for (t4, ks), (comps, adds) in made.items():
        gold_sols, gold_sized = _gold(comps)
        listed = _listed(comps) if ks else set()
        ks_off = ids.get((t4, False)) if ks else None
        t4_off = ids.get((False, ks)) if t4 else None
        for a in adds["areas"]:
            for f in a["fields"]:
                own = f.pop("_ids", None)
                if own is None:
                    continue
                key, have = (a["key"], f["key"]), own["atlas"]
                if f.get("derived"):  # computed from values already counted: its own layer
                    f["layers"] = {"mk": len(have & own["mk"]), "drv": len(have - own["mk"])}
                    continue
                gold = (gold_sized if key == ("competitions", "size") else
                        gold_sols if a["key"] != "competitions" else set())  # fmt: skip
                f["layers"] = _split(have, [
                    ("gold", gold),
                    ("ks", (listed | _gone(have, ks_off, key)) if ks else set()),
                    ("t4", _gone(have, t4_off, key) if t4 else set()),
                    ("mk", own["mk"]),
                    *([("drv", own["drv"])] if "drv" in own else [])])  # a Kaggle tag wins


# ---- user 2026-12-22 ("they don't have the same unit, they are not comparable: instead of adding
# numbers, show raw data getting better and more curated"): About's build strip follows one record,
# a competition and one of its solutions, through the layers. Every value is the build's own,
# picked by the rules below; none is typed in. Quotes are the write-up's sentences, cut to
# state.QUOTE_CHARS; TaeyanG4's own text (CC BY-NC-SA 4.0) is not shown, only its marks. ----
STAGES = ("mk", "own", "gold", "t4", "ks")  # the strip's order, left to right
EXAMPLE_STEPS = 6  # the followed solution's rules reading, at most this many steps


def _clip(text: str) -> str:
    """A sentence as the card shows it: one line, its Markdown marks off, at most QUOTE_CHARS."""
    text = " ".join(re.sub(r"^[#>*\s]+|\*\*|__", "", text or "").split())
    return text if len(text) <= QUOTE_CHARS else text[: QUOTE_CHARS - 1].rstrip() + "…"


def _leaf(path: str) -> str:
    return path.split(" > ")[-1]


def _techniques(sol: Json) -> list[str]:
    seen: list[str] = []
    for st in sol.get("steps") or []:
        if st.get("technique") and st["technique"] not in seen:
            seen.append(st["technique"])
    return seen


def _rank(sol: Json) -> int:
    try:
        return int(str(sol.get("rank")))
    except ValueError:
        return 10**9


def _followed(comp: Json, plain: dict[str, Json]) -> tuple[Json, Json | None] | None:
    """The competition's solution to follow, with the same solution as the build without
    TaeyanG4 gives it: one the rules read from its write-up, that provides code and whose
    steps TaeyanG4 changes; the fewer steps (to read on one card) and the better rank first."""
    cands = [(s, plain.get(str(s.get("id")))) for s in comp.get("solutions") or []
             if s.get("fidelity") == READ_BY_RULES and s.get("steps")]  # fmt: skip
    cands = [(s, b) for s, b in cands if b is None or 2 <= len(_techniques(b)) <= EXAMPLE_STEPS]
    return min(cands, key=_followed_key) if cands else None


def example(comps: dict[str, Json], plain: dict[str, Json] | None,
            raw: dict[str, Json]) -> Json | None:  # fmt: skip
    """The record the strip follows: a competition the gold study checked (and that
    kaggle-solutions adds to, when it is there), and one of its solutions the rules read and
    TaeyanG4 covers. ``comps``: the build with every layer; ``plain``: the build without
    TaeyanG4 (None: none); ``raw``: Meta Kaggle's tags and byte counts (areas' ``_mk``).
    Per field, its value after each layer that changes it (``at``: a STAGES key)."""
    best = None
    for slug, comp in comps.items():
        sols = comp.get("solutions") or []
        gold = [s for s in sols if _is_gold(s)]
        if not gold or slug not in raw:
            continue
        before = {str(s.get("id")): s for s in ((plain or {}).get(slug) or {}).get("solutions")
                  or []}  # fmt: skip
        found = _followed(comp, before)
        if found is None:
            continue
        listed = [s for s in sols if s.get("fidelity") == LISTED]
        key = (not listed, *_followed_key(found), -len(gold), slug)
        if best is None or key < best[0]:
            best = (key, slug, found, gold, listed)
    if best is None:
        return None
    _, slug, (sol, before), _, _ = best
    return _record(comps[slug], raw[slug], sol, before)


def _followed_key(found: tuple[Json, Json | None]) -> tuple:
    """Changed by TaeyanG4 first, then one that provides code, then the more of the rules' steps
    TaeyanG4 drops and the more it keeps (up to 2 and 3: enough to see), the better rank."""
    sol, before = found
    on, off = _techniques(sol), _techniques(before) if before else []
    return (before is None or on == off, sol.get("provides_code") != PROVIDES,
            -min(len(set(off) - set(on)), 2), -min(len(on), 3), _rank(sol))  # fmt: skip


def _v(at: str, text: str = "", **more: Any) -> Json:
    return {"at": at, **({"text": text} if text else {}), **{k: v for k, v in more.items() if v}}


def _steps_items(sol: Json, mark: str, gone: Iterable[str] = (),
                 quoted: Iterable[str] = ()) -> list[Json]:  # fmt: skip
    """A solution's steps, a technique once, with its sentence unless ``quoted`` (shown before);
    then the techniques ``gone``."""
    items, seen, said = [], set(), set(quoted)
    for st in sol.get("steps") or []:
        t = st.get("technique")
        if not t or t in seen or len(items) >= EXAMPLE_STEPS:
            continue
        seen.add(t)
        q = "" if t in said else _clip(st.get("how") or "")
        items.append({"t": t, "mark": mark, **({"q": q} if q else {})})
    return items + [{"t": t, "mark": "gone"} for t in gone]


def _families(sol: Json | None) -> str:
    return ", ".join(sorted(set(families(sol)))) if sol else ""


def _code(sol: Json) -> str:
    tags = [t.removeprefix("code: ") for t in sol.get("code_tags") or []
            if t.startswith("code: ")]  # fmt: skip
    return ", ".join(tags) + (": the link works" if sol.get("provides_code") == PROVIDES else "")


def _source_note(prefix: str, where: str) -> str:
    """Where a value was read, in a few words: a Kaggle tag's leaf, a title rule's word."""
    if where.startswith("Kaggle tag: "):
        return f"from Kaggle's tag “{_leaf(where.removeprefix('Kaggle tag: '))}”"
    if where.startswith("title rule: "):
        return f"from the title (“{where.removeprefix('title rule: ')}”)"
    return f"{prefix} {where}" if where else ""


def competition_sources(comp: Json) -> list[Json]:
    """User 2026-12-23: each of a competition's values as the page uses it, with a short note on
    how it was found and the layer that gave it (``at``: a STAGES key, or "drv" for a value
    computed from the metric name alone). One place for both About's record strip (its last
    version of each competition field) and the competition card's "Where each value comes
    from"; ``of``: "competition" or "others" (its other solutions). Only values there are."""
    rows: list[Json] = []

    def row(key: str, label: str, of: str, at: str, text: str, note: str = "") -> None:
        if text:
            rows.append({"key": key, "label": label, "of": of, "at": at, "text": text,
                         **({"note": note} if note else {})})

    row("metric", "Metric", "competition", "mk", comp.get("metric") or "")
    task_from = comp.get("task_from") or ""
    row("task", "Task", "competition", "drv" if task_from.startswith("the metric") else "own",
        comp.get("task") or "",
        f"computed from {task_from}" if task_from.startswith("the metric")
        else "from the task tag" if task_from == "task tag"
        else f"inferred: {task_from}" if task_from else "")
    row("kind", "Kind of data", "competition", "own", comp.get("main_kind") or "")
    domain_from = comp.get("domain_from") or ""
    if domain_from == "gold study":
        row("domain", "Domain", "competition", "gold", comp.get("domain") or "", "; ".join(
            x for x in (comp.get("problem_stated"), comp.get("input_type")) if x))
    elif domain_from:
        row("domain", "Domain", "competition", "own", comp.get("domain") or "",
            _source_note("from the", domain_from))
    size = comp.get("size") or {}
    gb, down, band = size.get("size_gb"), size.get("download_gb"), comp.get("size_band")
    sized = "".join([f"{gb:,} GB" if gb else "", f", {down:,} GB to download" if gb and down
                     else "", f": {band}" if gb and band else ""])  # fmt: skip
    by_gold = size.get("size_from") == GOLD_SIZE
    row("size", "Data size", "competition", "gold" if by_gold else "own", sized,
        "measured by hand" if by_gold else "from Meta Kaggle's byte count"
        if size.get("size_from") == "Meta Kaggle" else "")
    imbalance = (comp.get("data_card") or {}).get("imbalance") or {}
    if imbalance.get("value") not in (None, "", "not known"):
        row("imbalance", "Imbalance", "competition", "own", str(imbalance["value"]),
            _source_note("measured from", str(imbalance.get("from") or "")))
    sols = comp.get("solutions") or []
    gold = [s for s in sols if _is_gold(s)]
    if gold:
        first = min(gold, key=_rank)
        checked = sum(1 for st in first.get("steps") or [] if st.get("origin") == "stated")
        row("checked", "Checked by hand", "others", "gold",
            f"{len(gold):,} of its write-ups; rank {first.get('rank')}, {first.get('team')}: "
            f"{checked:,} steps checked against the write-up",
            _clip(f"ensemble: {first['ensemble']}") if first.get("ensemble") else "")
    listed = [s for s in sols if s.get("fidelity") == LISTED]
    if listed:
        top = min(listed, key=_rank)
        more = f" ({len(listed):,} in all)" if len(listed) > 1 else ""
        row("added", "Added solution", "others", "ks",
            f"{top.get('team')}, rank {top.get('rank')}, {top.get('score')}{more}",
            "Meta Kaggle links no write-up to this team")
        rows[-1]["link"] = (top.get("sources") or [""])[0]
    return rows


def _record(comp: Json, raw: Json, sol: Json, before: Json | None) -> Json:
    tags = raw.get("tags") or []

    def branch(name: str) -> str:
        return ", ".join(_leaf(p) for p in tags if p.split(" > ")[0] == name)

    def fld(key: str, label: str, of: str, *versions: Json | None) -> Json:
        return {"key": key, "label": label, "of": of,
                "v": [v for v in versions if v and (v.get("text") or v.get("items"))]}  # fmt: skip

    # the competition's values as they end, as its card shows them (competition_sources)
    ends = {r["key"]: r for r in competition_sources(comp)}

    def last(key: str) -> Json | None:
        r = ends.get(key)
        return _v(r["at"], r["text"], note=r.get("note", ""), link=r.get("link", "")) if r else None

    packed, unpacked = (list(raw.get("bytes") or []) + [None, None])[:2]
    given = (f"{unpacked:,} bytes ({packed:,} compressed)" if unpacked and packed else
             f"{(unpacked or packed):,} bytes" if unpacked or packed else "")  # fmt: skip
    read, t4 = before or sol, before is not None
    on, off = _techniques(sol), _techniques(before) if before else []
    fields = [
        fld("metric", "Metric", "competition", last("metric")),
        fld("task", "Task", "competition", _v("mk", branch(TASK_BRANCH), tag=True), last("task")),
        fld("kind", "Kind of data", "competition", _v("mk", branch(DATA_TYPE_BRANCH), tag=True),
            last("kind")),
        fld("domain", "Domain", "competition", _v("mk", branch(SUBJECT_BRANCH), tag=True),
            last("domain")),
        fld("size", "Data size", "competition", _v("mk", given), last("size")),
        fld("imbalance", "Imbalance", "competition", last("imbalance")),
        fld("result", "Team, rank, private score", "solution",
            _v("mk", f"{sol.get('team')}, rank {sol.get('rank')}, {sol.get('score')}")),
        fld("writeup", "Write-up", "solution", _v("mk", "the team's post",
                                                  link=(sol.get("sources") or [""])[0])),
        fld("steps", "Steps", "solution",
            _v("own", note="read by fixed rules, each with its sentence",
               items=_steps_items(read, "mentioned")),
            _v("t4", note="✓ used in the final, by TaeyanG4's checked claims, in the rules' "
                          "place; ✗ a step of the rules no claim backs",
               items=_steps_items(sol, "final", [t for t in off if t not in on], off))
            if t4 and on != off else None),
        fld("family", "ML algorithm", "solution", _v("own", _families(read)),
            _v("t4", _families(sol)) if t4 and _families(sol) != _families(before) else None),
        fld("ensemble", "Ensemble", "solution", _v("own", ", ".join(methods(read))),
            _v("t4", ", ".join(methods(sol))) if t4 and methods(sol) != methods(read) else None),
        fld("code", "Code", "solution", _v("own", _code(sol))),
        fld("checked", "Checked by hand", "others", last("checked")),
        fld("added", "Added solution", "others", last("added")),
    ]  # fmt: skip
    return {"competition": {"slug": comp.get("slug"), "title": comp.get("title"),
                            "year": comp.get("year"), "url": comp.get("url")},
            "solution": {"id": sol.get("id"), "team": sol.get("team"), "rank": sol.get("rank")},
            "fields": [f for f in fields if f["v"]]}  # fmt: skip

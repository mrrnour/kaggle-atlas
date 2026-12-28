"""Ensemble structure (ticket 33): how each solution combines its models, insights across
solutions, and an ensemble proposal for a set of matched competitions.

An **ensemble part** is one way a solution combines predictions: its kind (stacking,
weighted average, rank average, seed average, fold average, simple average, blend, voting),
the models it combines, and for stacking the meta-learner. A solution can have several,
nested: "stacking: [catboost, xgboost] → lightgbm; simple average: [stacking, random forest]".

- Gold solutions: one part per "stacking" or "averaging models" step, read from the step's
  own words (``catalog/ensembles.yml``). When the step names no model, the members are the
  models named in the solution's own model steps.
- Write-up teams: one part per verified ensemble label (stacking, weighted-averaging, ...);
  the members are the team's verified final models.

Every part is inferred. A proposal counts only rankable parts (a reviewed gold step or a
verified write-up step), so made-up steps never shape it.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote as url_quote

import yaml

from kaggle_atlas.feature_study import Table
from kaggle_atlas.records import MADE_UP, Row, gold_step_why, has_table, team_solution

DEFAULT_VOCABULARY = Path(__file__).resolve().parents[2] / "catalog" / "ensembles.yml"
SOURCE = "catalog:ensembles"
EXTRACTED_BY = "kaggle_atlas.ensemble_study"
STACKING, BLEND = "stacking", "blend"
GOLD_COMBINE = {"stacking": STACKING, "averaging models": BLEND}  # gold technique -> kind
TOP = 3  # a gold solution ranked this or better counts as a top solution
BASE_SHARE = 0.15  # a proposal trains a base model this share of the solutions combine
UNKNOWN_WEIGHTS = re.compile(r"(?:how the )?weights?[^.;]{0,30}not reported")
STACKED_WITH = re.compile(r"stack(?:ed|ing)? (?:them )?with ([^.;]+)", re.IGNORECASE)
TRAINED_ON = re.compile(
    r"([^.;:]+?)\s+(?:trained |fitted )?on (?:the )?(?:\S+ )?(?:out-of-fold|oof|base|"
    r"hold-?out|first-level|level-1|predictions|probabilities|ranked)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Kind:
    what: str
    labels: tuple[str, ...]
    pattern: re.Pattern[str] | None  # names it in a gold averaging step


@dataclass(frozen=True)
class Model:
    family: str
    pattern: re.Pattern[str]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Vocabulary:
    kinds: dict[str, Kind]  # in display order
    models: dict[str, Model]

    def models_in(self, text: str) -> list[str]:
        """The models a text names, in the order they first appear."""
        words = text.lower()
        found = [(m.start(), name) for name, model in self.models.items()
                 if (m := model.pattern.search(words))]  # fmt: skip
        return self.specific([name for _, name in sorted(found)])

    def specific(self, names: list[str]) -> list[str]:
        """The names without an "other ..." model whose family another name already covers.
        "gbdt", "GBM" and "gradient boosting" are what LightGBM, XGBoost and CatBoost are too:
        "LightGBM (goss, dart, gbdt)" named one model, and counting a second one drew a LightGBM
        + other gradient boosting pair from 3 Fraud solutions (user 2026-12-27)."""
        def vague(n: str) -> bool:
            return n.startswith("other ") and n in self.models

        named = {self.models[n].family for n in names if n in self.models and not vague(n)}
        return [n for n in names if not (vague(n) and self.models[n].family in named)]

    def average_kind(self, *texts: str) -> tuple[str, str]:
        """(kind, the words it rests on) of a gold averaging step; "blend" when none. The
        texts are tried in order (name, how, quote), so the step's own name wins; "weights:
        not reported" says nothing about how, so it is not read as a weighted average."""
        for text in texts:
            words = UNKNOWN_WEIGHTS.sub(" ", text.lower())
            for name, kind in self.kinds.items():
                if kind.pattern is not None and (found := kind.pattern.search(words)):
                    return name, found.group(0)
        return BLEND, "no way of combining named"

    def meta_learner(self, name: str, how: str) -> list[str]:
        """The second-level models of a gold stacking step: named in the step's name, after
        "stacked with", before "on the out-of-fold ...", or before its first "on" or "of"."""
        if found := self.models_in(name):
            return found
        for pattern in (STACKED_WITH, TRAINED_ON):
            if (match := pattern.search(how)) and (found := self.models_in(match.group(1))):
                return found
        return self.models_in(_split_on(how)[0])

    def kind_of_label(self, label: str) -> str | None:
        return next((n for n, k in self.kinds.items() if label in k.labels), None)

    def model_of_label(self, label: str) -> str | None:
        return next((n for n, m in self.models.items() if label in m.labels), None)


def load_vocabulary(path: Path = DEFAULT_VOCABULARY) -> Vocabulary:
    raw = yaml.safe_load(path.read_text())
    kinds = {str(n): Kind(str(k["what"]), tuple(k.get("labels") or ()),
                          re.compile(k["pattern"]) if k.get("pattern") else None)
             for n, k in raw["kinds"].items()}  # fmt: skip
    models = {str(n): Model(str(m["family"]), re.compile(m["pattern"]),
                            tuple(m.get("labels") or ()))
              for n, m in raw["models"].items()}  # fmt: skip
    return Vocabulary(kinds, models)


@dataclass(frozen=True)
class Part:
    solution_id: str
    competition: str
    source: str  # gold or writeup
    position: int
    kind: str
    meta_learner: tuple[str, ...]  # stacking only
    members: tuple[str, ...]
    members_from: str  # step, solution models or team models
    evidence: str
    rankable: bool
    rank: int | None = None  # the solution's place on the private leaderboard

    def sentence(self) -> str:
        members = f"[{', '.join(self.members)}]" if self.members else "[models not named]"
        if self.members and self.members_from != "step":
            members += "*"  # the solution's or team's own models: the step names none
        meta = f" → {', '.join(self.meta_learner)}" if self.meta_learner else ""
        return f"{self.kind}: {members}{meta}"


def _gold_parts(con: sqlite3.Connection, vocabulary: Vocabulary) -> list[Part]:
    models_of: dict[str, list[str]] = {}
    for sid, text in con.execute(
        "SELECT solution_id, group_concat(coalesce(name, '') || ' ' || coalesce(how, ''), ' ') "
        "FROM pipeline_step WHERE stage = 'ML model' AND coalesce(origin, '') != ? GROUP BY 1",
        (MADE_UP,),
    ):  # fmt: skip
        models_of[sid] = vocabulary.models_in(text or "")
    parts = []
    for sid, slug, position, technique, name, how, quote, origin, reviewed, rank in con.execute(
        "SELECT p.solution_id, s.competition_slug, p.position, t.name, coalesce(p.name, ''), "
        "coalesce(p.how, ''), coalesce(p.quote, ''), coalesce(p.origin, ''), s.reviewed_entry, "
        "s.rank "
        "FROM pipeline_step p JOIN technique t ON t.id = p.technique_id "
        "JOIN solution s ON s.id = p.solution_id WHERE t.name IN ('stacking', 'averaging models') "
        "ORDER BY p.solution_id, p.position"
    ):  # fmt: skip
        text = f"{name}. {how} {quote}"
        meta: list[str] = []
        if GOLD_COMBINE[technique] == STACKING:
            kind, evidence = STACKING, name or how[:80]
            meta = vocabulary.meta_learner(name, how)
            members = [m for m in vocabulary.models_in(how + " " + quote) if m not in meta]
        else:
            kind, evidence = vocabulary.average_kind(name, how, quote)
            members = vocabulary.models_in(text)
            if re.search(r"\bstack", text.lower()):
                members = [STACKING, *members]
        members_from = "step"
        if not [m for m in members if m != STACKING]:
            members = [*members, *(m for m in models_of.get(sid, []) if m not in meta)]
            members_from = "solution models"
        parts.append(Part(sid, slug, "gold", position, kind, tuple(meta), tuple(members),
                          members_from, evidence,
                          not gold_step_why(origin, reviewed is not None),
                          int(rank) if str(rank or "").isdigit() else None))  # fmt: skip
    return parts


def _split_on(how: str) -> tuple[str, str]:
    """(what comes before the first "on" or "of", what comes after)."""
    found = re.search(r"\b(?:on|of)\b", how)
    return (how[: found.start()], how[found.end() :]) if found else (how, "")


def _writeup_parts(con: sqlite3.Connection, vocabulary: Vocabulary) -> list[Part]:
    if not has_table(con, "writeup_step"):
        return []
    models: dict[int, list[str]] = {}
    for team, label in con.execute(
        "SELECT kaggle_team_id, technique_name FROM writeup_step WHERE module = 'models' "
        "AND verified = 1 AND usage_status = 'final_used' ORDER BY kaggle_team_id, position"
    ):  # fmt: skip
        if (model := vocabulary.model_of_label(label)) and model not in models.get(team, []):
            models.setdefault(team, []).append(model)
    parts, seen = [], set()
    for team, slug, position, label, quote, rankable, rank in con.execute(
        "SELECT w.kaggle_team_id, k.slug, w.position, w.technique_name, coalesce(w.quote, ''), "
        "w.rankable, t.private_rank FROM writeup_step w "
        "JOIN kaggle_team t ON t.id = w.kaggle_team_id "
        "JOIN kaggle_competition k ON k.id = t.competition_id WHERE w.module = 'ensemble' "
        "AND w.usage_status = 'final_used' ORDER BY w.kaggle_team_id, w.position"
    ):  # fmt: skip
        kind = vocabulary.kind_of_label(label)
        if kind is None or (team, kind) in seen:
            continue
        seen.add((team, kind))
        parts.append(Part(team_solution(team), slug, "writeup", position, kind, (),
                          tuple(vocabulary.specific(models.get(team, []))), "team models",
                          quote or label,
                          bool(rankable), rank))  # fmt: skip
    return parts


def ensemble_parts(con: sqlite3.Connection, vocabulary: Vocabulary) -> list[Part]:
    return _gold_parts(con, vocabulary) + _writeup_parts(con, vocabulary)


def import_ensembles(con: sqlite3.Connection, path: Path = DEFAULT_VOCABULARY) -> int:
    """Store every solution's ensemble parts (the build calls this); returns how many."""
    vocabulary = load_vocabulary(path)
    con.execute("INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, "
                "official) VALUES (?, 'Ensemble vocabulary', 'catalog', ?, NULL, 'own-work', 0)",
                (SOURCE, path.name))  # fmt: skip
    parts = ensemble_parts(con, vocabulary)
    con.executemany(
        "INSERT INTO ensemble_part (solution_id, competition_slug, source, position, kind, "
        "meta_learner, members, members_from, evidence, rankable, rank, source_id, confidence, "
        "extracted_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'inferred', ?)",
        [(p.solution_id, p.competition, p.source, p.position, p.kind, ", ".join(p.meta_learner),
          ", ".join(p.members), p.members_from, p.evidence, int(p.rankable), p.rank, SOURCE,
          EXTRACTED_BY) for p in parts],
    )  # fmt: skip
    return len(parts)


def _ranked[T: str | tuple[str, tuple[str, ...]]](
    counts: Counter[T], top: int | None = None
) -> list[tuple[T, int]]:
    """Most counted first, ties by name, so the output is the same in every process
    (``Counter.most_common`` keeps insertion order, which follows set order)."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]


def _split(value: str) -> tuple[str, ...]:
    return tuple(v for v in value.split(", ") if v)


def stored_parts(con: sqlite3.Connection, *, rankable_only: bool = False,
                 competitions: Sequence[str] | None = None,
                 using: str | None = None) -> list[Part]:  # fmt: skip
    """Ensemble parts read back from the database: only rankable ones, only of these
    competitions, or every part of the solutions that combine models the way ``using``."""
    if not has_table(con, "ensemble_part"):
        return []
    where, params = ["1 = 1"], []
    if rankable_only:
        where.append("rankable = 1")
    if competitions is not None:
        where.append(f"competition_slug IN ({', '.join('?' * len(competitions))})")
        params += list(competitions)
    if using is not None:
        where.append("solution_id IN (SELECT solution_id FROM ensemble_part WHERE kind = ?)")
        params.append(using)
    return [Part(sid, slug, source, position, kind, _split(meta), _split(members), frm,
                 evidence, bool(rankable), rank)
            for sid, slug, source, position, kind, meta, members, frm, evidence, rankable, rank
            in con.execute(
                "SELECT solution_id, competition_slug, source, position, kind, meta_learner, "
                "members, members_from, evidence, rankable, rank FROM ensemble_part WHERE "
                + " AND ".join(where) + " ORDER BY solution_id, position", params)]  # fmt: skip


def structure(parts: Sequence[Part]) -> str:
    """A solution's parts in one line: "stacking: [catboost, xgboost] → lightgbm; ..."; the
    same part written twice (three fold models averaged alike) is shown once."""
    return "; ".join(dict.fromkeys(p.sentence() for p in parts))


@dataclass(frozen=True)
class Proposal:
    """An ensemble recipe drawn from the rankable ensemble parts of some competitions."""

    solutions: int  # solutions with a rankable ensemble part
    base_models: tuple[tuple[str, int], ...]  # model, solutions that combine it
    combine: tuple[tuple[str, int], ...]  # kind, solutions that use it
    meta_learners: tuple[tuple[str, int], ...]  # stacking meta-learners, solutions
    examples: tuple[tuple[str, str, str], ...]  # (solution id, competition, structure)
    with_models: int = 0  # of the solutions, those whose parts name their models

    def recipe(self) -> str:
        """The proposal in words."""
        if not self.base_models or not self.combine:
            return "Too few rankable ensembles in these competitions to propose one."
        enough = max(2, round(BASE_SHARE * self.with_models))
        common = [m for m, n in self.base_models if n >= enough] or [self.base_models[0][0]]
        models = ", ".join(common[:4])
        main = [k for k, _ in self.combine if k not in ("seed average", "fold average")]
        fitted = bool(main) and main[0] in (STACKING, "weighted average")
        oof = ", with out-of-fold predictions to fit the combination on" if fitted else ""
        steps = [f"Train {models} as base models{oof}."]
        if main:
            kind, n = next((k, n) for k, n in self.combine if k == main[0])
            how = f"Combine them by {kind} ({n} of {self.solutions} solutions did)"
            if kind == STACKING and self.meta_learners:
                how += f", with {self.meta_learners[0][0]} as the meta-learner"
            steps.append(how + ".")
            others = [f"{k} ({n})" for k, n in self.combine if k in main[1:3]]
            if others:
                steps.append("Alternatives seen: " + ", ".join(others) + ".")
        for kind, n in self.combine:
            if kind in ("seed average", "fold average"):
                steps.append(f"Also {kind} each model ({n} of {self.solutions}).")
        return " ".join(steps)


def propose(con: sqlite3.Connection, competitions: Sequence[str],
            examples: int = 5) -> Proposal:  # fmt: skip
    """The ensemble proposal from the rankable parts of ``competitions`` (the matches, best
    first). Counts are solutions, so a solution with many parts counts once per kind. The
    examples are the best-placed gold solutions first."""
    wanted = list(dict.fromkeys(competitions))
    if not wanted:
        return Proposal(0, (), (), (), ())
    parts = stored_parts(con, rankable_only=True, competitions=wanted)
    by_solution: dict[str, list[Part]] = {}
    for part in parts:
        by_solution.setdefault(part.solution_id, []).append(part)
    models: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    metas: Counter[str] = Counter()
    for solution in by_solution.values():
        models.update({m for p in solution for m in p.members if m != STACKING})
        kinds.update({p.kind for p in solution})
        metas.update({m for p in solution for m in p.meta_learner})
    order = {slug: i for i, slug in enumerate(wanted)}

    def place(s: list[Part]) -> tuple[bool, int, int, str]:
        return (s[0].source != "gold", s[0].rank or 10**6, order[s[0].competition],
                s[0].solution_id)  # fmt: skip

    shown = sorted(by_solution.values(), key=place)[:examples]
    picked = tuple((s[0].solution_id, s[0].competition, structure(s)) for s in shown)
    return Proposal(len(by_solution), tuple(_ranked(models)), tuple(_ranked(kinds)),
                    tuple(_ranked(metas)), picked,
                    sum(any(p.members for p in v) for v in by_solution.values()))  # fmt: skip


# The /ensembles page (ticket 34): insights across solutions. Counts are distinct solutions.

TAG_NOTE = ("Parts are read by rules from the steps' words and the write-ups' labels "
            "(inferred); counts are distinct solutions with a rankable part.")  # fmt: skip


def kind_url(kind: str) -> str:
    return f"/ensembles/kind/{url_quote(kind, safe='')}"


def _share(part: int, whole: int) -> str:
    return f"{round(100 * part / whole)}%" if whole else "–"


def _by_solution(parts: Sequence[Part]) -> dict[str, list[Part]]:
    grouped: dict[str, list[Part]] = {}
    for part in parts:
        grouped.setdefault(part.solution_id, []).append(part)
    return grouped


def kind_table(con: sqlite3.Connection, vocabulary: Vocabulary) -> Table:
    """Each way of combining: what it is, how many solutions use it, from which source, and
    its share among top-3 solutions against the rest."""
    solutions = _by_solution(stored_parts(con, rankable_only=True))
    top = [s for s in solutions.values() if s[0].rank is not None and s[0].rank <= TOP]
    rest = [s for s in solutions.values() if s[0].rank is None or s[0].rank > TOP]
    rows = []
    for name, kind in vocabulary.kinds.items():
        using = [s for s in solutions.values() if any(p.kind == name for p in s)]
        gold = sum(s[0].source == "gold" for s in using)
        in_top = sum(any(p.kind == name for p in s) for s in top)
        in_rest = sum(any(p.kind == name for p in s) for s in rest)
        rows.append(Row(kind_url(name) if using else "", (name, kind.what, len(using), gold,
                                                         len(using) - gold,
                                         _share(in_top, len(top)), _share(in_rest, len(rest))),
                        True))  # fmt: skip
    rows.sort(key=lambda r: -int(str(r.cells[2])))
    note = (f"{TAG_NOTE} Of {len(solutions)} solutions, {len(top)} placed in the top {TOP}. "
            "A solution can combine in several ways (seeds averaged, then stacked).")  # fmt: skip
    return Table("Ways of combining models", note,
                 ("Kind", "What it is", "Solutions", "Gold", "Write-ups",
                  f"Share of top-{TOP} solutions", "Share of the rest"), rows)  # fmt: skip


def modality_table(con: sqlite3.Connection) -> Table:
    """Per modality of the competition: how often solutions stack or average, and the base
    models they combine most."""
    modality: dict[str, set[str]] = {}
    for slug, name in con.execute(
        "SELECT ct.competition_slug, t.name FROM competition_tag ct JOIN tag t ON t.id = ct.tag_id "
        "WHERE t.tag_group = 'modality' AND ct.rankable = 1"
    ):  # fmt: skip
        modality.setdefault(name, set()).add(slug)
    solutions = _by_solution(stored_parts(con, rankable_only=True))
    rows = []
    for name, slugs in sorted(modality.items()):
        group = [s for s in solutions.values() if s[0].competition in slugs]
        if not group:
            continue

        def share(kind: str, group: list[list[Part]] = group) -> str:
            return _share(sum(any(p.kind == kind for p in s) for s in group), len(group))

        models = Counter(m for s in group for m in {m for p in s for m in p.members}
                         if m != STACKING)  # fmt: skip
        top = ", ".join(f"{m} ({n})" for m, n in _ranked(models, 4))
        rows.append(Row("", (name, len(group), len({s[0].competition for s in group}),
                             share(STACKING), share("weighted average"), share("simple average"),
                             share("seed average"), top), True))  # fmt: skip
    rows.sort(key=lambda r: -int(str(r.cells[1])))
    return Table("By modality", TAG_NOTE + " A competition with several modalities counts in each.",
                 ("Modality", "Solutions", "Competitions", "Stacking", "Weighted average",
                  "Simple average", "Seed average", "Most combined base models"), rows)  # fmt: skip


def member_set_table(con: sqlite3.Connection, shown: int = 20) -> Table:
    """The base-model sets solutions combine most often, per kind; only parts whose own words
    or team name the models."""
    counts: Counter[tuple[str, tuple[str, ...]]] = Counter()
    for solution in _by_solution(stored_parts(con, rankable_only=True)).values():
        counts.update({(p.kind, tuple(sorted(p.members))) for p in solution if len(p.members) > 1})
    rows = [Row(kind_url(kind), (kind, "[" + ", ".join(members) + "]", n), True)
            for (kind, members), n in _ranked(counts, shown)]  # fmt: skip
    return Table("Most common combinations", TAG_NOTE + " Only parts that combine two or more "
                 "named models; a write-up part's members are the team's final models.",
                 ("Kind", "Base models", "Solutions"), rows)  # fmt: skip


def meta_learner_table(con: sqlite3.Connection) -> Table:
    """The second-level models of stacking parts (gold steps name them; write-ups do not)."""
    counts: Counter[str] = Counter()
    bases: dict[str, Counter[str]] = {}
    for solution in _by_solution(stored_parts(con, rankable_only=True)).values():
        for meta in {m for p in solution for m in p.meta_learner}:
            counts[meta] += 1
            bases.setdefault(meta, Counter()).update(
                {m for p in solution if meta in p.meta_learner for m in p.members}
            )
    rows = [Row("", (meta, n, ", ".join(m for m, _ in _ranked(bases[meta], 4))), True)
            for meta, n in _ranked(counts)]  # fmt: skip
    return Table("Stacking meta-learners", TAG_NOTE + " Gold stacking steps only: the write-ups' "
                 "labels do not say which model stacks.",
                 ("Meta-learner", "Solutions", "Base models it stacks most"), rows)  # fmt: skip


def kind_steps(con: sqlite3.Connection, kind: str, shown: int = 200) -> Table | None:
    """Every solution that combines models this way, best placed first, with its whole
    ensemble structure and the words the part rests on; None for an unknown kind."""
    solutions = _by_solution(stored_parts(con, using=kind))
    if not solutions:
        return None
    ordered = sorted(solutions.values(), key=lambda s: (s[0].source != "gold",
                     s[0].rank if s[0].rank is not None else 10**6, s[0].solution_id))  # fmt: skip
    rows = []
    for solution in ordered[:shown]:
        mine = next(p for p in solution if p.kind == kind)
        rankable = any(p.rankable for p in solution if p.kind == kind)
        rows.append(Row(f"/browse/solution/{mine.solution_id}",
                        (mine.solution_id, mine.competition, mine.rank or "–", mine.source,
                         structure(solution), mine.evidence[:200]),
                        rankable, "" if rankable else "its step is not rankable"))  # fmt: skip
    note = f"{TAG_NOTE} {len(solutions)} solutions" + (
        f"; the first {shown} are shown." if len(solutions) > shown else "."
    )
    return Table(f"Solutions that use {kind}", note,
                 ("Solution", "Competition", "Rank", "Source", "Ensemble structure",
                  "Evidence"), rows, show_rankable=True)  # fmt: skip

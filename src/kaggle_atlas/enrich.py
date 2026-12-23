"""Tags read from the original data that no shape rule writes (ADR-0014; user 2026-12-06: "I want
all of them when they are available: domain, problem type, input data, model family, algorithm").

Per competition, from Meta Kaggle and its saved pages:
- domain        the domain rules of catalog/tags.yml (competition_domain: Kaggle subject tags,
                then title words)
- task_class    its Task (ADR 0021; kaggle_atlas.task): a reviewed row, a title rule, its task tag,
                its official Meta Kaggle metric and saved texts, the unsolved fill
- time          "time-ordered" when no rule wrote it but its Task is Forecasting or the
                hand-checked study's kinds of data name Time series (ADR 0022, task.time_order)
- input_data    what its saved data and overview pages name, else its modality tags; for a
                signal, its file kind (ticket 66: Audio, Tabular, Arrays and binary files;
                kaggle_atlas.signal), since Signal is a layer beside the input, not an input

- rows          a stated row count's tier (rows group), when no measured or page rule wrote one:
                its competition pages first, then its write-ups (user 2026-12-06)
- imbalance     the minority share's tier (``share`` and ``share_tiers``): measured, then stated
                in its pages, then in its write-ups; and "imbalanced" said in a write-up

Per Meta Kaggle write-up team, from its verified write-up steps used in the final solution:
- model_family and algorithm   its model steps
- the technique's kind group   (ml_model, validation, sampling, ...: tags.yml solution.techniques)

The gold study writes none of these. Every row is ``inferred``. A rows or imbalance tag that is one
of its group's taxonomy tags (rows-1m-plus, imbalanced, ...) is rankable: it replaces the study's
hand-set tag the recommender ranked on (ADR-0014); the rest are for the page only. A second run
first removes its own rows.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter

from kaggle_atlas import fill_classes, normalize, signal, tag_rules, task
from kaggle_atlas.inputs import page_inputs
from kaggle_atlas.records import has_table
from kaggle_atlas.verify import SCALE, _readable

EXTRACTED_BY = "kaggle_atlas.enrich"
SOURCE = "derived-tags"
NOT_KNOWN = {"", "not known", "not named", "unknown"}

# a technique's kind -> its group
KIND_GROUP = {
    "Data loading and cleaning": "data_loading",
    "Sampling and imbalance": "sampling",
    "Feature engineering": "feature_engineering",
    "ML model": "ml_model",
    "Training and tuning": "training",
    "Validation": "validation",
    "Metrics": "metric",
    "Ensembling and post-processing": "ensembling",
    "Output": "output",
    "Field or broad approach": "field",
}
MODALITY = {"tabular": "Tabular", "image": "Images", "text": "Text", "video": "Video",
            "audio": "Audio", "binary-file": signal.ARRAYS}  # fmt: skip (ticket 66: was "Binary files")


def _source(con: sqlite3.Connection) -> None:
    licence = con.execute(
        "SELECT licence_id FROM source ORDER BY id LIKE 'meta-kaggle%' DESC").fetchone()
    con.execute(
        "INSERT OR IGNORE INTO source (id, name, kind, version, licence_id) VALUES (?, ?, ?, ?, ?)",
        (SOURCE, "Tags read from Meta Kaggle's own fields (kaggle_atlas.enrich)", "derived", "1",
         licence[0]))  # fmt: skip


def _clear(con: sqlite3.Connection) -> None:
    for table in ("competition_tag", "writeup_tag"):
        con.execute(f"DELETE FROM {table} WHERE extracted_by = ?", (EXTRACTED_BY,))  # noqa: S608
    con.execute(
        "DELETE FROM tag WHERE extracted_by = ? AND id NOT IN (SELECT tag_id FROM competition_tag "
        "UNION SELECT tag_id FROM solution_tag UNION SELECT tag_id FROM writeup_tag)",
        (EXTRACTED_BY,))  # fmt: skip


class _Writer:
    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con
        groups = tag_rules.taxonomy()["groups"]
        self.rankable = {(g, t) for g in ("rows", "imbalance") for t in groups[g]["tags"]}
        self.ids: dict[tuple[str, str], int] = {}
        self.counts: Counter[str] = Counter()

    def tag(self, group: str, name: str) -> int:
        key = (group, name)
        if key not in self.ids:
            row = self.con.execute(
                "SELECT id FROM tag WHERE tag_group = ? AND name = ?", key).fetchone()
            if row is None:
                self.con.execute(
                    "INSERT INTO tag (name, tag_group, source_id, confidence, extracted_by) "
                    "VALUES (?, ?, ?, 'inferred', ?)",
                    (name, group, SOURCE, EXTRACTED_BY))  # fmt: skip
                row = self.con.execute("SELECT last_insert_rowid()").fetchone()
            self.ids[key] = int(row[0])
        return self.ids[key]

    def competition(self, slug: str, group: str, name: str, evidence: str) -> None:
        self.con.execute(
            "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, source_id, "
            "confidence, extracted_by) VALUES (?, ?, ?, ?, ?, 'inferred', ?)",
            (slug, self.tag(group, name), evidence, int((group, name) in self.rankable), SOURCE,
             EXTRACTED_BY))  # fmt: skip
        self.counts[group] += 1

    def team(self, team: int, group: str, name: str, evidence: str) -> None:
        self.con.execute(
            "INSERT INTO writeup_tag (kaggle_team_id, tag_id, evidence, rankable, source_id, "
            "confidence, extracted_by) VALUES (?, ?, ?, 0, ?, 'inferred', ?)",
            (team, self.tag(group, name), evidence, SOURCE, EXTRACTED_BY))  # fmt: skip
        self.counts[group] += 1


def _competition_tags(con: sqlite3.Connection, out: _Writer) -> None:
    tags: dict[str, dict[str, list[str]]] = {}
    for slug, group, name in con.execute(
        "SELECT c.competition_slug, t.tag_group, t.name FROM competition_tag c "
        "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group IN ('task', 'modality', 'time') "
        "ORDER BY t.name"
    ):  # fmt: skip
        tags.setdefault(slug, {}).setdefault(group, []).append(name)
    if has_table(con, "competition_domain"):
        for slug, domain, source, evidence in con.execute(
            "SELECT slug, domain, source, evidence FROM competition_domain ORDER BY slug"
        ).fetchall():  # fmt: skip
            out.competition(slug, "domain", domain, f"{source}: {evidence}")
    pages = page_inputs(con)
    # each competition's saved overview, data and evaluation texts: an umbrella
    # "classification" is resolved from what they say (catalog/normalize.yml)
    texts: dict[str, list[str]] = {}
    signal_pages: dict[str, dict[str, str]] = {}  # overview and data words, and the data page alone
    if has_table(con, "saved_text_chunk"):
        for slug, kind, text in con.execute(
            "SELECT competition_slug, kind, text FROM saved_text_chunk "
            "WHERE kind IN ('overview', 'data', 'metric') ORDER BY competition_slug, kind, position"
        ):  # fmt: skip
            texts.setdefault(slug, []).append(text)
            words = signal_pages.setdefault(slug, {"pages": "", "data": ""})
            if kind != "metric":
                words["pages"] += " " + text
            if kind == "data":
                words["data"] += " " + text

    def input_kind(slug: str, title: str, name: str) -> tuple[str, str]:
        """The input a tag names, and a note; a signal becomes its file kind (ticket 66)."""
        if name != signal.SIGNAL:
            return name, ""
        modality = [MODALITY.get(m, m.capitalize()) for m in tags.get(slug, {}).get("modality", [])]
        words = signal_pages.get(slug, {"pages": "", "data": ""})
        sub = signal.sub_kind({"slug": slug, "title": title.split(" | ")[0],
                               "data_types": "; ".join(modality)}, words["pages"])  # fmt: skip
        kind, why = signal.file_kind(slug, sub, words["data"])
        return kind, f"; a signal ({sub}), so its file kind: {why}"
    # the hand-checked study's task and kinds of data, for its competitions (ADR 0021)
    gold: dict[str, tuple[str, list[str]]] = {}
    if has_table(con, "competition"):
        for slug, study_task, data_types in con.execute(
            "SELECT slug, task, data_types FROM competition"
        ):  # fmt: skip
            gold[slug] = (study_task or "", [k.strip() for k in (data_types or "").split(";")
                                              if k.strip()])  # fmt: skip
    reviewed, filled = task.load_reviewed(), fill_classes.load()
    for slug, metric, title in con.execute(
        "SELECT slug, coalesce(metric, ''), coalesce(title, '') || ' | ' || coalesce(subtitle, '') "
        "FROM kaggle_competition ORDER BY slug"
    ).fetchall():  # fmt: skip
        groups = tags.get(slug, {})
        study_task, study_kinds = gold.get(slug, ("", []))
        page = pages[slug][0] if slug in pages and pages[slug][0] else ""
        modality = [MODALITY.get(m, m.capitalize()) for m in groups.get("modality", [])]
        page_kind = input_kind(slug, title, page) if page else ("", "")
        # the kinds the page shows (insights.one_kind_source): the study's, else the input the
        # saved page names (a signal as its file kind), else the modality tags
        kinds = study_kinds or ([page_kind[0]] if page else modality)
        facts = task.Facts(
            slug, title=title, metric=metric,
            task_tag=next(iter(groups.get("task", [])), None) or study_task or None,
            texts="\n".join(texts.get(slug, [])), kinds=tuple(kinds),
            time_ordered="time-ordered" in groups.get("time", []),
            filled=filled.get(slug, {}).get("problem_type", ""))  # fmt: skip
        found, why = task.classify(facts, reviewed)
        out.competition(slug, "task_class", found, why)
        time = task.time_order(facts, found)
        if time:
            out.competition(slug, "time", "time-ordered", time)
        if page:
            name, note = page_kind
            out.competition(slug, "input_data", name, f"saved page: {pages[slug][1]}{note}")
        else:
            for name, note in dict.fromkeys(input_kind(slug, title, MODALITY.get(m, m.capitalize()))
                                            for m in tags.get(slug, {}).get("modality", [])):
                out.competition(slug, "input_data", name, f"its modality tag{note}")


def _team_tags(con: sqlite3.Connection, out: _Writer) -> None:
    from kaggle_atlas.insights import _writeup_models, _writeup_steps

    for team, steps in sorted(_writeup_steps(con).items()):
        found: set[tuple[str, str]] = set()
        for model in _writeup_models(steps):
            # ticket 130: the ML algorithm's group (catalog/normalize.yml model_family)
            found.add(("model_family", normalize.family_of(model["family"]) or model["family"]))
            found |= {("algorithm", a) for a in model["algorithms"]}
        for group, name in sorted(found):
            out.team(team, group, name, "a model step of the write-up, used")
    kinds = tag_rules.technique_kinds()
    if has_table(con, "writeup_step"):
        for team, name in con.execute(
            "SELECT DISTINCT w.kaggle_team_id, t.name FROM writeup_step w JOIN technique t "
            "ON t.id = w.technique_id WHERE w.usage_status = 'final_used' ORDER BY 1, 2"
        ).fetchall():  # fmt: skip
            kind_group = KIND_GROUP.get(kinds.get(name.lower(), ""))
            if kind_group:
                out.team(team, kind_group, name, "a write-up step, used")


# a saved text's kind, in the order its statements win
TEXT_ORDER = {"data": 0, "overview": 1, "metric": 2, "writeup": 3}
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def _tier(tiers: dict[str, float], value: float) -> str | None:
    for tag, bound in sorted(tiers.items(), key=lambda t: float(t[1])):
        if value < float(bound):
            return tag
    return None


def _stated(con: sqlite3.Connection, out: _Writer) -> None:
    """Rows and the minority share as their texts state them, where nothing measured them."""
    groups = tag_rules.taxonomy()["groups"]
    rows, imbalance = groups["rows"], groups["imbalance"]
    counts = [re.compile(p, re.IGNORECASE) for p in rows.get("counts") or []]
    shares = [re.compile(p, re.IGNORECASE) for p in imbalance.get("share") or []]
    words = [re.compile(p, re.IGNORECASE) for ps in (imbalance.get("text") or {}).values()
             for p in ps]  # fmt: skip
    share_not = re.compile(imbalance.get("share_not") or "(?!)", re.IGNORECASE)
    about_data = re.compile(rows.get("stated_context") or ".", re.IGNORECASE)
    min_rows = float(rows.get("min_rows") or 0)
    has = {(slug, g) for slug, g in con.execute(
        "SELECT DISTINCT c.competition_slug, t.tag_group FROM competition_tag c "
        "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group IN ('rows', 'imbalance')")}  # fmt: skip
    measured = dict(con.execute(
        "SELECT competition_slug, value FROM dataset_profile WHERE field = 'minority_share' "
        "AND extracted_by = 'kaggle_atlas.measure'"))  # fmt: skip
    below = 100 * float(imbalance.get("imbalanced_below") or 0.1)

    def share(slug: str, percent: float, evidence: str) -> None:
        tier = _tier(imbalance["share_tiers"], percent)
        if tier:
            out.competition(slug, "imbalance", tier, evidence)
        if (slug, "imbalance") not in has:  # the rankable tag, unless a page rule wrote one
            has.add((slug, "imbalance"))
            out.competition(slug, "imbalance", "imbalanced" if percent < below else "balanced",
                            evidence)  # fmt: skip

    for slug, value in sorted(measured.items()):
        share(slug, 100 * float(value), f"measured minority share {float(value):.2%}")
    if not has_table(con, "saved_text_chunk"):
        return
    best: dict[tuple[str, str], tuple[int, float, str, str]] = {}  # (slug, what) -> pick
    said: dict[str, str] = {}  # slug -> a write-up sentence saying the data is imbalanced
    for slug, kind, text in con.execute(
        "SELECT competition_slug, kind, text FROM saved_text_chunk "
        "WHERE competition_slug IS NOT NULL ORDER BY competition_slug, kind, position"
    ):  # fmt: skip
        order = TEXT_ORDER.get(kind, 9)
        for sentence in (_readable(x.strip()) for x in SENTENCE.split(text) if x.strip()):
            for pattern in counts:
                hit = pattern.search(sentence) if about_data.search(sentence) else None
                if hit:
                    number = float(hit.group(1).replace(",", ""))
                    number *= SCALE.get((hit.group(2) or "").lower(), 1.0)
                    if number < min_rows:
                        continue
                    old = best.get((slug, "rows"))
                    # the earliest kind of text wins; within it, the largest count (training set)
                    if old is None or (order, -number) < (old[0], -old[1]):
                        best[(slug, "rows")] = (order, number, kind, sentence[:300])
            for pattern in shares:
                hit = None if share_not.search(sentence) else pattern.search(sentence)
                if hit and 0 < float(hit.group(1)) <= 100:
                    old = best.get((slug, "share"))
                    if old is None or order < old[0]:
                        best[(slug, "share")] = (order, float(hit.group(1)), kind, sentence[:300])
            if kind == "writeup" and slug not in said and any(w.search(sentence) for w in words):
                said[slug] = sentence[:300]
    for (slug, what), (_, number, kind, quote) in sorted(best.items()):
        if what == "rows" and (slug, "rows") not in has:
            tier = _tier(rows["tiers"], number)
            if tier:
                out.competition(slug, "rows", tier,
                                f"{number:,.0f} rows stated in its {kind}: {quote}")  # fmt: skip
        if what == "share" and slug not in measured:
            share(slug, number, f"minority {number:g}% stated in its {kind}: {quote}")
    for slug, quote in sorted(said.items()):
        if (slug, "imbalance") not in has:
            out.competition(slug, "imbalance", "imbalanced", f"said in a write-up: {quote}")


def enrich_tags(con: sqlite3.Connection) -> Counter[str]:
    """Write the tags read from the original data; return how many per group."""
    _source(con)
    _clear(con)
    out = _Writer(con)
    _competition_tags(con, out)
    _stated(con, out)
    _team_tags(con, out)
    return out.counts

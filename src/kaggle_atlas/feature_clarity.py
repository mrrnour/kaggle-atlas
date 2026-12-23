"""How clearly each solution states its feature engineering (user 2026-12-07), stored by the
build so the insights page, the knowledge graph and anyone with SQL read the same rows.

Each solution gets one class from its steps (a write-up team's every used step, quote-checked or
not, and every step the rules read from its write-up, never its code's; a gold solution's
feature-engineering steps). The write-up teams classified are those the page shows:

- **specific**: at least one named feature technique other than the generic one;
- **generic only**: its only feature step is the generic "feature engineering";
- **augmentation only**: no feature step, but data augmentation (its stage, or the technique
  "augmentation"), for images, text or signals, whose feature work it is (on tables it
  is not, so "not stated");
- **not stated**: no feature step at all.

A write-up whose class is vague (generic only, not stated) also gets up to three of its own
sentences about features (``lessons.feature_sentence_cues``, ``catalog/lessons.yml``),
verbatim, with the sha256 of the saved text. All of it is read by rules, so inferred and
never rankable: the score does not read it. No language model is involved.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from typing import Any

from kaggle_atlas.lessons import RULES, _rules, feature_sentence_cues
from kaggle_atlas.records import has_table, team_solution

Json = dict[str, Any]

FE_CLASSES = ("specific", "generic only", "augmentation only", "not stated")
VAGUE = ("generic only", "not stated")
GENERIC_FE = {"feature-engineering"}
# augmentation as a feature-engineering technique: the rules reading's name and the catalog's
AUGMENTATION = {"augmentation", "data-augmentation"}
# user 2026-12-23: a write-up team's steps the class reads: used (quote-checked or not, as
# before) or read by the rules, never a code step (the page leaves those out since 2026-12-11).
# Every step the rules read is 'mentioned': reading only 'final_used' ones (on the public build,
# code steps alone) kept 107 of 6,229 solutions specific while the page's chart counted 1,044.
CLASS_STEPS = ("w.extracted_by != 'kaggle_atlas.code_steps' AND (w.usage_status = 'final_used' "
               "OR w.extracted_by = 'kaggle_atlas.rules_reading')")  # fmt: skip
# the teams the page shows (insights._writeup_steps): those with a quote-checked such step
SHOWN_STEPS = f"w.verified = 1 AND {CLASS_STEPS}"
# ADR 0021: augmentation is the feature work of images and video, text and signals, by the main
# kind of data (kaggle_atlas.task.main_kind)
AUGMENTED_KINDS = {"Images and video", "Text", "Audio and signals"}
SOURCE = "catalog:feature_clarity"
EXTRACTED_BY = "kaggle_atlas.feature_clarity"
UNKNOWN_KIND = "none stated"


def feature_class(feature_steps: list[str], augmented: bool, main_kind: str) -> str:
    """The class (FE_CLASSES, rule above) of a solution's feature engineering."""
    names = {n.strip().lower().replace(" ", "-") for n in feature_steps}
    if names - GENERIC_FE:
        return "specific"
    if names:
        return "generic only"
    return "augmentation only" if augmented and main_kind in AUGMENTED_KINDS else "not stated"


def writeup_feature_steps(con: sqlite3.Connection) -> dict[int, tuple[list[str], bool]]:
    """Per Meta Kaggle team, its feature-engineering techniques (CLASS_STEPS) and whether it
    augments."""
    found: dict[int, tuple[list[str], bool]] = {}
    if not has_table(con, "writeup_step"):
        return found
    for team, stage, name in con.execute(
        "SELECT w.kaggle_team_id, w.stage, w.technique_name FROM writeup_step w "
        f"WHERE {CLASS_STEPS} AND w.stage IN ('feature-engineering', 'augmentation') "
        "ORDER BY w.kaggle_team_id, w.position"
    ):  # fmt: skip
        names, augmented = found.get(team, ([], False))
        name = name.removeprefix("new:")
        if stage == "augmentation" or name in AUGMENTATION:
            found[team] = (names, True)
        else:
            found[team] = ([*names, name], augmented)
    return found


Solution = tuple[str, str, str, list[str], bool, int | None]


def _solutions(con: sqlite3.Connection) -> list[Solution]:
    """(solution id, competition, source, feature steps, augmented, team) of every solution."""
    gold_steps: dict[str, list[str]] = defaultdict(list)
    for sid, name in con.execute("SELECT solution_id, coalesce(name, '') FROM pipeline_step "
                                 "WHERE stage = 'Feature engineering' "
                                 "ORDER BY solution_id, position"):  # fmt: skip
        gold_steps[sid].append(name)
    found: list[Solution] = [(sid, slug, "gold", gold_steps.get(sid, []), False, None)
             for sid, slug in con.execute("SELECT id, competition_slug FROM solution "
                                          "ORDER BY id")]  # fmt: skip
    if not has_table(con, "writeup_step"):
        return found
    steps = writeup_feature_steps(con)
    for team, slug in con.execute(
        "SELECT DISTINCT w.kaggle_team_id, k.slug FROM writeup_step w "
        "JOIN kaggle_team t ON t.id = w.kaggle_team_id "
        "JOIN kaggle_competition k ON k.id = t.competition_id "
        f"WHERE {SHOWN_STEPS} ORDER BY w.kaggle_team_id"
    ):  # fmt: skip
        names, augmented = steps.get(team, ([], False))
        found.append((team_solution(team), slug, "writeup", names, augmented, team))
    return found


Said = tuple[list[tuple[str, str]], str, str]  # (sentence, cue) pairs, source id, sha256


def _writeup_sentences(con: sqlite3.Connection, teams: set[int]) -> dict[int, Said]:
    """For each of ``teams``, its saved write-up's sentences about features with their cues,
    and the saved text's source id and sha256."""
    if not teams or not has_table(con, "saved_text_chunk"):
        return {}
    rules = _rules(RULES)
    texts: dict[int, list[str]] = defaultdict(list)
    origin: dict[int, tuple[str, str]] = {}
    for team, chunk, sha, source in con.execute(
        "SELECT kaggle_team_id, text, text_sha256, source_id FROM saved_text_chunk "
        "WHERE kind = 'writeup' AND kaggle_team_id IS NOT NULL ORDER BY kaggle_team_id, position"
    ):  # fmt: skip
        if team in teams:
            texts[team].append(chunk)
            origin.setdefault(team, (source, sha))
    return {team: (feature_sentence_cues("\n".join(parts), rules), *origin[team])
            for team, parts in texts.items()}  # fmt: skip


def import_feature_clarity(con: sqlite3.Connection) -> int:
    """Store every solution's class and a vague write-up's sentences (the build calls this
    after the saved texts are cut and the tags derived); returns how many solutions. Running
    it again gives the same rows."""
    from kaggle_atlas.insights import competition_main_kinds  # insights reads these tables

    areas = competition_main_kinds(con)
    con.execute("INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, "
                "official) VALUES (?, 'Feature clarity rules', 'catalog', ?, NULL, "
                "'own-work', 0)", (SOURCE, RULES.name))  # fmt: skip
    con.execute("DELETE FROM feature_sentence")
    con.execute("DELETE FROM feature_clarity")
    solutions = [(*s, areas.get(s[1], UNKNOWN_KIND)) for s in _solutions(con)]
    classes = [feature_class(names, augmented, area)
               for _, _, _, names, augmented, _, area in solutions]  # fmt: skip
    said = _writeup_sentences(con, {s[5] for s, klass in zip(solutions, classes, strict=True)
                                    if s[5] is not None and klass in VAGUE})  # fmt: skip
    rows = []
    for (sid, slug, source, names, augmented, team, area), klass in zip(solutions, classes,
                                                                         strict=True):  # fmt: skip
        _, text_source, sha = said.get(team, ([], None, None)) if team else ([], None, None)
        rows.append((sid, slug, source, klass, ", ".join(names), int(augmented), area, sha,
                     text_source, SOURCE, EXTRACTED_BY))  # fmt: skip
    con.executemany(
        "INSERT INTO feature_clarity (solution_id, competition_slug, source, class, "
        "feature_steps, augmented, main_kind, text_sha256, text_source_id, rankable, "
        "source_id, confidence, extracted_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'inferred', ?)", rows)  # fmt: skip
    con.executemany(
        "INSERT INTO feature_sentence (solution_id, position, sentence, cue, text_sha256, "
        "source_id, confidence, extracted_by) VALUES (?, ?, ?, ?, ?, ?, 'inferred', ?)",
        [(team_solution(team), i, sentence, cue, sha, source, EXTRACTED_BY)
         for team, (found, source, sha) in sorted(said.items())
         for i, (sentence, cue) in enumerate(found)])  # fmt: skip
    return len(rows)


def stored_clarity(con: sqlite3.Connection) -> dict[str, Json]:
    """Each solution's stored class and, for a vague write-up with a saved text, what it says
    about features: {"class", "text": {"sentences" ([] when nothing), "source", "sha256"} or
    None when no saved text was read}."""
    if not has_table(con, "feature_clarity"):
        return {}
    found: dict[str, Json] = {
        sid: {"class": klass,
              "text": {"sentences": [], "source": source, "sha256": sha} if sha else None}
        for sid, klass, sha, source in con.execute(
            "SELECT solution_id, class, text_sha256, text_source_id FROM feature_clarity")
    }  # fmt: skip
    for sid, sentence in con.execute("SELECT solution_id, sentence FROM feature_sentence "
                                     "ORDER BY solution_id, position"):  # fmt: skip
        found[sid]["text"]["sentences"].append(sentence)
    return found

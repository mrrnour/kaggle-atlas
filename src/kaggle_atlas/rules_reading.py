"""Rules reading (tickets 99, 100, 108; full-pass decisions 2, 6, 7): the fixed rules read the
saved write-ups no TaeyanG4 claim covers; given the import step's database (``db``), a write-up
whose claims none of which is verified (the build's own ``secondary.verdict``) is read too. With
``every`` (user 2026-12-22) every one is read: the rules-only build, or a build merged with
TaeyanG4's verified claims, one step per team and technique, the claim's when both name it (it
says whether the method was used). make db does not merge: measured against the gold study it
lifted recall from 21.1% to 24.8% and cut precision from 77.7% to 59.0%.

Each technique of ``catalog/tags.yml`` with a text rule gives a step when a sentence of the
write-up matches it (the sentence split and rules the TaeyanG4 check uses); that sentence is its
quote, the technique's kind its stage. No LLM, no network, no code fetched (code links are checked
by the code scan, decision 4). What is found is atlas data, ``rules_step`` in data/public.db
(ticket 128): the build adds it to the write-up's team (inferred, never rankable). No Studied
mark, no proposals (decision 7).

Incremental (decision 2): data/private.db's ``read_log`` keeps each write-up's sha256, when it was
read and the fingerprint of the rules that read it; a run reads only the new, changed, never-read
ones and those read by other rules (user 2026-12-22: 47 teams kept the Dec 15 rules' empty reading
after the rules changed), and drops those no longer in the set. ``rebuild_all`` reads every one."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kaggle_atlas import records, state, tag_rules
from kaggle_atlas.meta_kaggle import LICENCE
from kaggle_atlas.texts import read_manifest, saved_texts
from kaggle_atlas.verify import sentences

EXTRACTED_BY = "kaggle_atlas.rules_reading"
SOURCE = "rules-reading:writeups"
READER = "rules reading"  # its name in read_log
TEAM = "meta-kaggle-team-"
TOPIC = re.compile(r"/discussion/(\d+)")
# a technique's kind (tags.yml) as a write-up stage (tags.yml write_up_sources.stages)
STAGE = {"ML model": "modeling", "Feature engineering": "feature-engineering",
         "Sampling and imbalance": "data-selection", "Validation": "validation",
         "Ensembling and post-processing": "ensemble", "Training and tuning": "training",
         "Data loading and cleaning": "preprocessing"}  # fmt: skip

Progress = Callable[[str, int, int], None]
READ_VERSION = "1"  # bump when read_text's logic changes (the rules' text is in the fingerprint)


def rules_fingerprint() -> str:
    """What reads a write-up: each technique's text rules and kind, and read_text's version."""
    rules = {t: [spec.get("text") or [], spec.get("kind", "")]
             for t, spec in sorted(tag_rules.techniques().items())}  # fmt: skip
    said = json.dumps([READ_VERSION, rules, STAGE], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(said.encode()).hexdigest()[:16]


@dataclass
class Report:
    read: int = 0
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    dropped: int = 0
    steps: int = 0

    def summary(self) -> str:
        return (f"rules reading: {self.read:,} write-ups read ({self.new:,} new, {self.changed:,} "
                f"changed), {self.unchanged:,} unchanged, {self.dropped:,} dropped; "
                f"{self.steps:,} steps found")  # fmt: skip


def read_text(text: str) -> list[dict[str, str]]:
    """The steps the rules find in one write-up: each technique once, its first sentence."""
    out = []
    readable = sentences(text)
    for technique, spec in tag_rules.techniques().items():
        hit = next(((s, p) for s, r in readable for p in spec.get("text") or []
                    if re.search(p, r, re.IGNORECASE)), None)  # fmt: skip
        if hit:
            stage = STAGE.get(spec.get("kind", ""), "modeling")
            out.append({"technique": technique, "stage": stage,
                        "module": tag_rules.write_up_sources()["stages"].get(stage, "models"),
                        "quote": hit[0], "rule": f"/{hit[1]}/"})  # fmt: skip
    return out


def load_read(where: Path | None = None) -> list[dict[str, str]]:
    """Each write-up read: its team, the hash of its text, when, and the rules that read it."""
    if not state.exists(where):
        return []
    con = state.connect(where)
    try:
        return [{"team_id": sid.removeprefix(TEAM), "sha256": r["sha256"], "read_at": r["read_at"],
                 "rules": r["detail"]} for sid, r in state.log_of(con, READER).items()]  # fmt: skip
    finally:
        con.close()


def load_steps(where: Path | None = None) -> list[dict[str, str]]:
    """The steps found, by team and position, each with its quote in full and the hash of the
    text it was read from."""
    read = {r["team_id"]: r["sha256"] for r in load_read(where)}
    found = [{**r, "team_id": r["solution_id"].removeprefix(TEAM)}
             for r in state.read("rules_step", where)]  # fmt: skip
    return [{**r, "sha256": read.get(r["team_id"], "")} for r in found]


def _save(where: Path | None, kept: dict[str, dict[str, str]],
          steps: list[dict[str, str]]) -> None:  # fmt: skip
    con = state.connect(where)
    try:
        with con:
            state.set_log(con, READER, {TEAM + t: {**r, "detail": r.get("rules", "")}
                                        for t, r in kept.items()})  # fmt: skip
            state.write(con, "rules_step", ({**s, "solution_id": TEAM + s["team_id"]}
                                            for s in steps))  # fmt: skip
    finally:
        con.close()


def read(texts: Path, manifest: Path, strategies: Path, where: Path | None = None,
         rebuild_all: bool = False, progress: Progress | None = None,
         now: str | None = None, db: Path | None = None,
         every: bool = False) -> Report:  # fmt: skip
    """Read by rules the write-ups no claim covers (with ``db``, Meta Kaggle's teams: no verified
    claim; with ``every``, every saved write-up: the rules-only build, or a merged one):
    the new, changed, never-read ones and those other rules read (all of them with
    ``rebuild_all``); keep the rest; drop the ones no longer in the set."""
    say = progress or (lambda text, done, total: None)
    when = now or datetime.now(UTC).isoformat(timespec="seconds")
    claimed: set[str] = set()
    if not every:  # ticket 138: which write-ups TaeyanG4's claims cover is the local build's
        extras = records.local_extras()
        if extras is None:
            raise SystemExit("Without TaeyanG4 (this copy of the atlas), read every write-up: "
                             "rules-read --every")  # fmt: skip
        claimed = extras.covered(texts, manifest, strategies, db)
    wanted = {r["team_id"]: r for r in read_manifest(manifest)
              if r["kind"] == "writeup" and r["team_id"] and r["topic_id"] not in claimed}
    before = {r["team_id"]: r for r in load_read(where)}
    steps = [s for s in load_steps(where) if s["team_id"] in wanted]
    report = Report(dropped=len(set(before) - set(wanted)))
    rules = rules_fingerprint()
    todo = [t for t, r in wanted.items()
            if rebuild_all or before.get(t, {}).get("sha256") != r["sha256"]
            or before.get(t, {}).get("rules") != rules]  # fmt: skip
    report.unchanged = len(wanted) - len(todo)
    redo = set(todo)
    steps = [s for s in steps if s["team_id"] not in redo]
    kept = {t: r for t, r in before.items() if t in wanted and t not in redo}
    with saved_texts(texts) as saved:
        got = {team: saved(wanted[team]["path"]) for team in todo}
    for n, team in enumerate(todo):
        if n % 50 == 0:
            say(f"reading write-up {n + 1:,} of {len(todo):,} by rules", n, len(todo))
        row = wanted[team]
        text = got[team]
        if text is None:
            continue
        found = read_text(text)
        report.new += team not in before
        report.changed += team in before
        steps += [{"team_id": team, "position": str(i + 1), **s, "sha256": row["sha256"]}
                  for i, s in enumerate(found)]  # fmt: skip
        kept[team] = {"team_id": team, "sha256": row["sha256"], "read_at": when, "rules": rules}
    report.read = report.new + report.changed
    say("rules reading done", len(todo), len(todo))
    steps.sort(key=lambda s: (int(s["team_id"]), int(s["position"])))
    _save(where, kept, steps)
    report.steps = len(steps)
    return report


def import_steps(con: sqlite3.Connection, where: Path | None, manifest: Path | None) -> int:
    """Add the rules reading's steps to their teams (at build): only a team in the database whose
    saved write-up still has the text that was read. Merged with TaeyanG4 (user 2026-12-22): a
    technique a verified claim already gives the team is left to the claim (it says whether the
    method was used); one the team tried and dropped is not added. Returns how many were added."""
    steps = load_steps(where)
    if not steps or manifest is None or not manifest.exists():
        return 0
    current = {r["team_id"]: r["sha256"] for r in read_manifest(manifest)
               if r["kind"] == "writeup" and r["team_id"]}  # fmt: skip
    teams = {str(r[0]) for r in con.execute("SELECT id FROM kaggle_team")}
    con.execute(
        "INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, official) "
        "VALUES (?, 'Saved write-ups read by the fixed rules (rules reading)', 'saved-text', ?, "
        "NULL, ?, 0)", (SOURCE, "rules_step in data/public.db", LICENCE[0]))  # fmt: skip
    con.executemany(
        "INSERT OR IGNORE INTO technique (name, source_id, confidence, extracted_by) "
        "VALUES (?, ?, 'inferred', ?)",
        [(t, SOURCE, EXTRACTED_BY) for t in sorted({s["technique"] for s in steps})])
    ids = dict(con.execute("SELECT name, id FROM technique"))
    # a method a verified claim says the team tried and dropped is not one it used; one a
    # verified claim already gives the team keeps the claim's step alone
    dropped = set(con.execute(
        "SELECT kaggle_team_id, technique_id FROM writeup_step WHERE verified = 1 "
        "AND technique_id IS NOT NULL "
        "AND usage_status IN ('final_used', 'tested_rejected', 'failed')"))  # fmt: skip
    rows = [(int(s["team_id"]), f"rules:{s['team_id']}:{s['position']}", int(s["position"]),
             s["stage"], s["module"], s["technique"].replace(" ", "-"), ids.get(s["technique"]),
             "mentioned", s["quote"], s["rule"], "saved write-up", s["sha256"], 1, 0,
             "rules reading: a sentence of the write-up matches the technique's rule", SOURCE,
             "inferred", EXTRACTED_BY)
            for s in steps
            if s["team_id"] in teams and current.get(s["team_id"]) == s["sha256"]
            and (int(s["team_id"]), ids.get(s["technique"])) not in dropped]  # fmt: skip
    con.executemany(
        "INSERT INTO writeup_step (kaggle_team_id, strategy_id, position, stage, module, "
        "technique_name, technique_id, usage_status, quote, rule, matched_source, "
        "matched_sha256, verified, rankable, reason, source_id, confidence, extracted_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)  # fmt: skip
    return len(rows)

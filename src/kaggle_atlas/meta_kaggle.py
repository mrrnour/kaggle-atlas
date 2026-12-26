"""Import Meta Kaggle (Apache-2.0, ADR-0011) into the imported layer.

Competitions and teams are official metadata, so their source is marked ``official``
(verified by source). Gold rows are never changed: a competition already in the gold
layer keeps its row, and every field where Meta Kaggle disagrees is recorded in
``resolution_conflict``. Gold solutions are resolved to official teams by competition
and private leaderboard rank; the team name then decides between "rank and name" and
"rank only" (our team names are descriptive, Kaggle's are what the team chose).
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kaggle_atlas import forum_search
from kaggle_atlas.domains import import_domains

csv.field_size_limit(sys.maxsize)

EXTRACTED_BY = "kaggle_atlas.meta_kaggle"
LICENCE = ("apache-2.0", "Apache License 2.0", "https://www.apache.org/licenses/LICENSE-2.0")
URL = "https://www.kaggle.com/datasets/kaggle/meta-kaggle"
COMPETITIONS = "meta-kaggle:Competitions"
TEAMS = "meta-kaggle:Teams"
# Keep teams up to this private rank, plus every team with a write-up topic.
MAX_RANK = 100
# Row counts measured in references/research/recommender_source_inventory.md (2026-12-04).
INVENTORY = {
    "Competitions.csv": 13_044,
    "Teams.csv": 9_712_497,
    "ForumTopics.csv": 517_210,
    "Forums.csv": 970_014,
}
# Gold competition column ← Meta Kaggle column, compared for the conflict report.
COMPARED = (
    ("title", "Title"),
    ("metric", "EvaluationAlgorithmName"),
    ("higher_is_better", "EvaluationAlgorithmIsMax"),
    ("public_share_percent", "LeaderboardPercentage"),
    ("teams", "TotalTeams"),
)

Conflict = tuple[str, str, str, str, str]  # entity kind, entity id, field, ours, theirs


@dataclass
class ImportReport:
    """What the import read, kept and found in disagreement."""

    row_counts: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)
    teams_read: int = 0
    teams_kept: int = 0
    teams_without_competition: int = 0
    forum_finds: int = 0  # write-ups Kaggle links to no team, found in the forums
    boards: dict[str, int] = field(default_factory=dict)  # whole leaderboards loaded, rows each
    resolutions: dict[str, int] = field(default_factory=dict)
    conflicts: list[Conflict] = field(default_factory=list)

    def markdown(self) -> str:
        """The report as Markdown, for GATE 1."""
        lines = ["# Meta Kaggle import", "", "## Row counts against the source inventory", ""]
        for name, (expected, found) in self.row_counts.items():
            if found is None:
                lines.append(f"- {name}: inventory {expected or 0:,}, file missing")
            elif expected is None:
                lines.append(f"- {name}: found {found:,} (not counted in the inventory)")
            elif found == expected:
                lines.append(f"- {name}: inventory {expected:,}, found {found:,}")
            else:
                lines.append(f"- {name}: inventory {expected:,}, found {found:,} "
                             f"(differs by {found - expected:+,})")  # fmt: skip
        lines += [
            "",
            "## Teams",
            "",
            f"- read {self.teams_read:,}, kept {self.teams_kept:,} (private rank <= "
            f"{MAX_RANK} or a write-up topic)",
            f"- skipped, competition not in Competitions.csv: {self.teams_without_competition:,}",
            f"- write-ups found by the forum search (ranks 1 to {forum_search.MAX_RANK}): "
            f"{self.forum_finds:,}",
            "",
            "## Gold solutions resolved to official teams",
            "",
        ]
        lines += [f"- {kind}: {count}" for kind, count in sorted(self.resolutions.items())]
        lines += ["", "## Conflicts (gold kept, Meta Kaggle differs)", ""]
        lines += ["| Kind | Entity | Field | Ours | Meta Kaggle |", "|---|---|---|---|---|"]
        lines += [
            f"| {k} | {e} | {f} | {o} | {t} |".replace("\n", " ")
            for k, e, f, o, t in self.conflicts
        ]
        return "\n".join(lines) + "\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> csv.DictReader[str]:
    return csv.DictReader(path.open(newline="", encoding="utf-8"))


def _int(value: str | None) -> int | None:
    return int(float(value)) if value else None


def _add_source(con: sqlite3.Connection, path: Path) -> str:
    """One source per file read, with its date and hash."""
    source_id = f"meta-kaggle:{path.stem}"  # e.g. COMPETITIONS, TEAMS
    date = datetime.fromtimestamp(path.stat().st_mtime, UTC).date().isoformat()
    con.execute(
        "INSERT INTO source (id, name, kind, version, url, licence_id, sha256, official) "
        "VALUES (?, ?, 'meta-kaggle', ?, ?, ?, ?, 1)",
        (source_id, f"Meta Kaggle {path.name}", f"downloaded {date}", URL, LICENCE[0],
         _sha256(path)),
    )  # fmt: skip
    return source_id


def _float(value: str | None) -> float | None:
    """A number from a CSV cell; None when empty or not a number."""
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _import_competitions(con: sqlite3.Connection, folder: Path, report: ImportReport) -> None:
    source = _add_source(con, folder / "Competitions.csv")
    prov = (source, "imported", EXTRACTED_BY)
    gold = {
        row[0]: row
        for row in con.execute(
            "SELECT slug, title, metric, higher_is_better, public_share_percent, teams "
            "FROM competition WHERE confidence = 'gold'"
        )
    }
    count = 0
    for r in _rows(folder / "Competitions.csv"):
        count += 1
        get = r.get
        con.execute(
            "INSERT INTO kaggle_competition VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (int(r["Id"]), r["Slug"], get("Title"), get("Subtitle"), get("HostSegmentTitle"),
             get("EnabledDate"), get("DeadlineDate"), get("EvaluationAlgorithmName"),
             get("EvaluationAlgorithmAbbreviation"), get("EvaluationAlgorithmIsMax"),
             get("LeaderboardPercentage"), _int(get("TotalTeams")),
             _int(get("TotalCompetitors")), _int(get("TotalSubmissions")), get("LicenseName"),
             _int(get("ForumId")), get("FinalLeaderboardHasBeenVerified"),
             get("RewardType") or None, _float(get("RewardQuantity")),
             _int(get("TotalCompressedBytes")), _int(get("TotalUncompressedBytes")), *prov),
        )  # fmt: skip
        if r["Slug"] in gold:
            ours = gold[r["Slug"]]
            for position, (column, theirs_column) in enumerate(COMPARED, start=1):
                mine, theirs = ours[position], get(theirs_column) or ""
                if str(mine if mine is not None else "") != theirs:
                    report.conflicts.append(("competition", r["Slug"], column, str(mine), theirs))
            continue
        deadline = get("DeadlineDate") or ""
        con.execute(
            "INSERT INTO competition (slug, title, year, metric, higher_is_better, "
            "public_share_percent, teams, source_id, confidence, extracted_by) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (r["Slug"], get("Title"), deadline[6:10] or None, get("EvaluationAlgorithmName"),
             get("EvaluationAlgorithmIsMax"), get("LeaderboardPercentage"),
             _int(get("TotalTeams")), *prov),
        )  # fmt: skip
    report.row_counts["Competitions.csv"] = (INVENTORY["Competitions.csv"], count)


def _import_teams(con: sqlite3.Connection, folder: Path, report: ImportReport) -> None:
    source = _add_source(con, folder / "Teams.csv")
    prov = (source, "imported", EXTRACTED_BY)
    known = {i for (i,) in con.execute("SELECT id FROM kaggle_competition")}
    kept = []
    for r in _rows(folder / "Teams.csv"):
        report.teams_read += 1
        rank, topic = _int(r.get("PrivateLeaderboardRank")), _int(r.get("WriteUpForumTopicId"))
        if not ((rank is not None and rank <= MAX_RANK) or topic):
            continue
        competition = int(r["CompetitionId"])
        if competition not in known:
            report.teams_without_competition += 1
            continue
        kept.append(
            (int(r["Id"]), competition, r.get("TeamName"), rank,
             _int(r.get("PublicLeaderboardRank")), r.get("Medal"), r.get("IsBenchmark"), topic,
             r.get("ScoreFirstSubmittedDate"), r.get("LastSubmissionDate"),
             _int(r.get("PrivateLeaderboardSubmissionId")),
             _int(r.get("PublicLeaderboardSubmissionId")), None, None, *prov)
        )  # fmt: skip
    marks = ", ".join("?" * len(kept[0])) if kept else ""
    if kept:
        con.executemany(f"INSERT INTO kaggle_team VALUES ({marks})", kept)
    report.teams_kept = len(kept)
    report.row_counts["Teams.csv"] = (INVENTORY["Teams.csv"], report.teams_read)


def load_members(con: sqlite3.Connection, folder: Path) -> int:
    """Each kept team's members, from TeamMemberships.csv and Users.csv, into
    kaggle_team_member (a load before is replaced); nothing when either file is missing.
    Returns the rows loaded."""
    memberships, users = folder / "TeamMemberships.csv", folder / "Users.csv"
    if not (memberships.exists() and users.exists()):
        return 0
    kept = {i for (i,) in con.execute("SELECT id FROM kaggle_team")}
    team_users: list[tuple[int, int]] = []
    for r in _rows(memberships):
        team, user = _int(r.get("TeamId")), _int(r.get("UserId"))
        if team in kept and user is not None:
            team_users.append((team, user))  # type: ignore[arg-type]
    wanted = {u for _, u in team_users}
    named = {}
    for r in _rows(users):
        user = _int(r.get("Id"))
        if user in wanted and r.get("UserName"):
            named[user] = (r["UserName"], r.get("DisplayName") or None)
    con.execute("INSERT OR IGNORE INTO licence (id, name, url) VALUES (?, ?, ?)", LICENCE)
    for path in (memberships, users):
        if not con.execute("SELECT 1 FROM source WHERE id = ?",
                           (f"meta-kaggle:{path.stem}",)).fetchone():  # fmt: skip
            _add_source(con, path)
    source = f"meta-kaggle:{memberships.stem}"
    con.execute("DELETE FROM kaggle_team_member WHERE extracted_by = ?", (EXTRACTED_BY,))
    rows = {(team, *named[user]) for team, user in team_users if user in named}
    con.executemany("INSERT OR IGNORE INTO kaggle_team_member VALUES (?, ?, ?, ?, 'imported', ?)",
                    [(*r, source, EXTRACTED_BY) for r in sorted(rows)])  # fmt: skip
    return len(rows)


def _import_scores(con: sqlite3.Connection, folder: Path, report: ImportReport) -> None:
    """The private and public score of each kept team's leaderboard submissions."""
    path = folder / "Submissions.csv"
    if not path.exists():
        report.row_counts["Submissions.csv"] = (None, None)
        return
    _add_source(con, path)
    wanted: dict[int, list[tuple[int, str]]] = {}
    for team, private, public in con.execute(
        "SELECT id, private_submission_id, public_submission_id FROM kaggle_team"
    ):
        if private:
            wanted.setdefault(private, []).append((team, "private_score"))
        if public:
            wanted.setdefault(public, []).append((team, "public_score"))
    count = 0
    for r in _rows(path):
        count += 1
        for team, column in wanted.get(int(r["Id"]), ()):
            value = r.get("PrivateScoreFullPrecision" if column == "private_score"
                          else "PublicScoreFullPrecision")  # fmt: skip
            con.execute(
                f"UPDATE kaggle_team SET {column} = ? WHERE id = ?",
                (float(value) if value else None, team),
            )
    report.row_counts["Submissions.csv"] = (None, count)


def _normalised(name: str) -> str:
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def same_team(ours: str, theirs: str) -> bool:
    """Whether our team description names the official team.

    Our descriptions take the forms "Team (members)", "Someone's variant (Team)",
    "Team: who" and "Name, solo". The official name must equal the whole description or
    one of those parts; a name merely contained in ours ("Kaz" in "KazAnova") is not enough.
    """
    official = _normalised(theirs)
    if not official:
        return False
    head, _, rest = ours.partition(" (")
    parts = {ours, head, rest.rsplit(")", 1)[0], ours.split(":")[0], ours.split(",")[0]}
    return official in {_normalised(p) for p in parts}


def _resolve_solutions(con: sqlite3.Connection, report: ImportReport) -> None:
    """Link each gold solution to the official team at its rank."""
    solutions = con.execute(
        "SELECT s.id, s.competition_slug, s.rank, s.team, t.id, t.name "
        "FROM solution s LEFT JOIN kaggle_competition k ON k.slug = s.competition_slug "
        "LEFT JOIN kaggle_team t ON t.competition_id = k.id "
        "AND t.private_rank = CAST(s.rank AS INTEGER) ORDER BY s.id, t.id"
    ).fetchall()
    for sid, slug, rank, ours, team_id, theirs in solutions:
        if team_id is None:
            kind = "no official team at that rank"
        else:
            same = same_team(ours, theirs or "")
            kind = "rank and name" if same else "rank only"
            con.execute(
                "INSERT INTO solution_team VALUES (?, ?, ?, ?, 'imported', ?)",
                (sid, team_id, kind, TEAMS, EXTRACTED_BY),
            )
            if not same:
                report.conflicts.append(("solution", f"{slug}/{rank}", "team", ours, theirs))
        report.resolutions[kind] = report.resolutions.get(kind, 0) + 1


# user 2026-12-22 ("16 : > 100, show a more accurate rank"): kaggle_team keeps the top 100 and
# the written-up teams, so a score of ours below rank 100 had no rank; a competition's whole
# private leaderboard goes into leaderboard_entry, every team with a private rank, beside the
# gold study's boards (never replaced)
def _scores(path: Path, wanted: set[int]) -> dict[int, tuple[float | None, float | None]]:
    """Private and public score of the wanted submissions. Submissions.csv has no free text, so
    a line is parsed only when its first field is a wanted id (one pass over 2.7 GB)."""
    found: dict[int, tuple[float | None, float | None]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        head = next(csv.reader([handle.readline()]))
        private, public = (head.index("PrivateScoreFullPrecision"),
                           head.index("PublicScoreFullPrecision"))  # fmt: skip
        for line in handle:
            first = line[1:line.find('"', 1)] if line.startswith('"') else line.split(",", 1)[0]
            if not first.isdigit() or int(first) not in wanted:
                continue
            row = next(csv.reader([line]))
            found[int(first)] = (_float(row[private]), _float(row[public]))
    return found


def _written_up(con: sqlite3.Connection) -> list[str]:
    return [s for (s,) in con.execute(
        "SELECT DISTINCT k.slug FROM kaggle_team t JOIN kaggle_competition k "
        "ON k.id = t.competition_id WHERE t.writeup_topic_id IS NOT NULL ORDER BY k.slug")]


def load_boards(con: sqlite3.Connection, folder: Path,
                slugs: list[str] | None = None) -> dict[str, int]:
    """Each competition's whole private leaderboard from Teams.csv and Submissions.csv, into
    leaderboard_entry (by default every competition with a written-up team); a competition with
    the gold study's board is skipped, one loaded before is replaced. Returns the rows per slug."""
    gold = {s for (s,) in con.execute(
        "SELECT DISTINCT competition_slug FROM leaderboard_entry WHERE confidence = 'gold'")}
    ids = {i: s for i, s in con.execute("SELECT id, slug FROM kaggle_competition")}
    chosen = {i: s for i, s in ids.items()
              if s in set(slugs if slugs is not None else _written_up(con)) - gold}  # fmt: skip
    if not chosen or not (folder / "Submissions.csv").exists():
        return {}
    teams = []
    for r in _rows(folder / "Teams.csv"):
        competition = _int(r.get("CompetitionId"))
        rank = _int(r.get("PrivateLeaderboardRank"))
        if competition in chosen and rank is not None:
            teams.append((chosen[competition], rank, r.get("TeamName"),
                          _int(r.get("PrivateLeaderboardSubmissionId")),
                          _int(r.get("PublicLeaderboardSubmissionId")),
                          _int(r.get("PublicLeaderboardRank")), r.get("IsBenchmark")))  # fmt: skip
    scores = _scores(folder / "Submissions.csv",
                     {i for t in teams for i in (t[3], t[4]) if i is not None})  # fmt: skip
    con.execute("INSERT OR IGNORE INTO licence (id, name, url) VALUES (?, ?, ?)", LICENCE)
    if not con.execute("SELECT 1 FROM source WHERE id = ?", (TEAMS,)).fetchone():
        _add_source(con, folder / "Teams.csv")
    marks = ", ".join("?" * len(chosen))
    con.execute(f"DELETE FROM leaderboard_entry WHERE extracted_by = ? AND competition_slug IN "
                f"({marks})", (EXTRACTED_BY, *chosen.values()))  # fmt: skip
    con.executemany(
        "INSERT INTO leaderboard_entry (competition_slug, private_rank, team, private_score, "
        "public_score, public_rank, benchmark, source_id, confidence, extracted_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'imported', ?)",
        [(slug, rank, name, scores.get(private, (None, None))[0],
          scores.get(public, (None, None))[1], public_rank, bench, TEAMS, EXTRACTED_BY)
         for slug, rank, name, private, public, public_rank, bench in teams])  # fmt: skip
    counts: dict[str, int] = {}
    for team in teams:
        counts[team[0]] = counts.get(team[0], 0) + 1
    return dict(sorted(counts.items()))


def _count(path: Path) -> int | None:
    if not path.exists():
        return None
    return sum(1 for _ in _rows(path))


def import_meta_kaggle(con: sqlite3.Connection, folder: Path) -> ImportReport:
    """Import competitions, teams and their scores from ``folder``; return the report."""
    report = ImportReport()
    con.execute("INSERT INTO licence (id, name, url) VALUES (?, ?, ?)", LICENCE)
    _import_competitions(con, folder, report)
    for name in ("Tags.csv", "CompetitionTags.csv"):  # Kaggle subject tags, for domains
        if (folder / name).exists():
            _add_source(con, folder / name)
    import_domains(con, folder)
    _import_teams(con, folder, report)
    load_members(con, folder)
    report.forum_finds = forum_search.import_finds(con, folder)
    _import_scores(con, folder, report)
    report.boards = load_boards(con, folder)
    _resolve_solutions(con, report)
    for name in ("ForumTopics.csv", "Forums.csv"):
        path = folder / name
        if path.exists():
            _add_source(con, path)
        report.row_counts[name] = (INVENTORY[name], _count(path))
    con.executemany(
        "INSERT INTO resolution_conflict (entity_kind, entity_id, field, ours, theirs, "
        "source_id) VALUES (?, ?, ?, ?, ?, ?)",
        [(*c, COMPETITIONS if c[0] == "competition" else TEAMS) for c in report.conflicts],
    )
    return report

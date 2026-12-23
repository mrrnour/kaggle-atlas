"""Solutions Kaggle has not linked to their team, found in the competition's own forum.

Meta Kaggle's ``Teams.WriteUpForumTopicId`` names a team's official write-up, and most teams have
none. This search reads Meta Kaggle's forum files (offline) for a message by the *leader* of a
team at ranks 1 to ``MAX_RANK`` that has no official write-up, by four rules, best first:

- ``title``: the leader's post whose title names the team's rank ("3rd place solution");
- ``words``: the leader's post after the end, with a solution-like title, or its rank in its text;
- ``code``: a message after the end that links 1 to 3 repositories, one of which no other
  competition's forum links, and calls it the team's own;
- ``reply``: a long reply within 60 days of the end that describes the team's method.

A post that is some team's official write-up is never taken; a reply under one can be.
``import_finds`` gives a found team its topic and records it in ``forum_find``, so a find is always
told from an official link.
Tested on teams with an official write-up: references/research/2026-12-20-forum-search-rules.py.
"""

from __future__ import annotations

import html
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

MAX_RANK = 50
RULES = {  # best first; what the page says
    "title": "the team leader's post names the team's rank in its title",
    "words": "the team leader's own post after the end reads as a solution",
    "code": "the team leader links the team's code after the end",
    "reply": "the team leader describes the method in a reply after the end",
}
EXTRACTED_BY = "kaggle_atlas.forum_search"
NEEDS = {
    "Teams.csv": ["Id", "CompetitionId", "TeamLeaderId", "PrivateLeaderboardRank",
                  "WriteUpForumTopicId", "LastSubmissionDate"],
    "ForumTopics.csv": ["Id", "ForumId", "FirstForumMessageId", "Title"],
    "ForumMessages.csv": ["Id", "ForumTopicId", "PostUserId", "PostDate", "Message"],
}  # fmt: skip
# messages the rules take that are not the team's solution, read by hand on 2026-12-20
REJECTED = {
    "177870": "shares only a stacking snippet",
    "191817": "a complaint about the data leak",
    "228564": "links other people's papers and code",
    "453975": "a comment on another team's method",
    "3128428": "a summary of the other teams' solutions",
    "3451674": "answers about a paper, not the entry",
}
DAY = 86400
REPLY_DAYS = 60

TITLE = re.compile(r"(?i)(?<![\d.])#?(\d{1,3})\s*(?:st|nd|rd|th)[ -]*"
                   r"(?:place|position|rank|solution)")  # fmt: skip
RANK = re.compile(r"(?i)(?<![\d.])#?\s*(\d{1,4})\s*(?:st|nd|rd|th)\b"
                  r"|\b(?:rank|place|position|top)\s*#?\s*(\d{1,4})\b|#(\d{1,4})\b")  # fmt: skip
WORD_RANKS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
# titles of threads where solutions are shared: only there is a reply read
SHARING = (r"(?i)solution|approach|shar(?:e|ing)|congrat|what (?:did|worked|was)|method|write-?up"
           r"|code|top |winner|how did|after competition|post[- ]competition|wrap")  # fmt: skip
LIKE = re.compile(
    r"(?i)\bsolutions?\b|\bapproach(?:es)?\b|write[ -]?ups?\b|\b(?:our|my) (?:model|method|code"
    r"|pipeline)|\bwhat worked|\bcode (?:release|sharing|shared)|\bcode (?:for|of|to)\b"
    r"|\bhow (?:we|i) (?:won|did|got)|\bsummary\b|\boverview\b|\bdescription\b|post[- ]?mortem"
    r"|\bgithub\b|lessons learn|\bmethodology|(?:gold|silver|bronze) medal")
# a title that asks, collects or complains is no solution
ASK = re.compile(
    r"(?i)\?|^\s*(?:any|anyone|please|pls|share|post your|what|which|where|when|why|is|are|can"
    r"|could|does|did|should|will|congrat|question|request|looking for|waiting|call for)\b"
    r"|solutions? (?:thread|sharing|collection|list)|your (?:solution|approach|code)"
    r"|all (?:the )?(?:solutions|gold)|top (?:solutions|teams|\d+ solutions)|solutions? file"
    r"|sample solution|benchmark|collection|compil|winners? (?:solution|approach)"
    r"|winning (?:solution|approach|model)s?|\bvs\b|disqualif|cheat|leak|deadline"
    r"|submi(?:t|ssion)|sharing solutions")
HOSTS = r"(?i)(?:github\.com|bitbucket\.org|gitlab\.com)/"
REPO = re.compile(HOSTS + r"([\w.-]+)/([\w.-]+)")
MINE = re.compile(
    r"(?i)\b(?:my|our|mine|ours|i|we|i've|we've)\b[^.!?\n]{0,120}\b(?:code|solution|repo"
    r"|repository|approach|models?|write-?up|description|implementation|scripts?|source"
    r"|kernel|published|uploaded|shared|posted)\b|\b(?:code|solution|repo|write-?up|description"
    r"|source)\b[^.!?\n]{0,60}\b(?:is|are|here|available|at|on)\b")
OURS = re.compile(
    r"(?i)\b(?:my|our)\b[^.\n]{0,60}\b(?:solution|approach|models?|submission|ensemble|pipeline"
    r"|features|method)\b|\b(?:i|we) (?:used|trained|ensembled|blended|built|stacked|finished"
    r"|ended)\b")
METHOD = re.compile(
    r"(?i)xgboost|lightgbm|\bgbm\b|random forest|neural|\bcnn\b|lstm|resnet|bert|ensembl|blend"
    r"|stack|logistic|features?|cross[- ]validation|\bcv\b|augment|svm|regression|\bnet\b|epochs?")


@dataclass(frozen=True)
class Find:
    """One team's solution found in the forum: where, by which rule."""

    team_id: int
    topic_id: int
    message_id: int
    rule: str
    is_reply: bool  # a message inside a thread, not the post that opens it


@dataclass(frozen=True)
class _Team:
    id: str
    rank: int
    last: datetime | None  # its last submission


Row = dict[str, Any]


def link(slug: str, topic: int, reply: int | None = None) -> str:
    """A write-up's address: its topic, and the message inside it for a reply."""
    url = f"https://www.kaggle.com/competitions/{slug}/discussion/{topic}"
    return f"{url}#{reply}" if reply else url


def _batches(folder: Path, name: str) -> Iterator[pa.RecordBatch]:
    columns = NEEDS[name]
    yield from pacsv.open_csv(
        folder / name, read_options=pacsv.ReadOptions(block_size=1 << 26),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            include_columns=columns, column_types={c: pa.string() for c in columns}))  # fmt: skip


def _has_files(folder: Path) -> bool:
    """Whether every file is there with the columns the search reads."""
    for name, columns in NEEDS.items():
        if not (folder / name).exists():
            return False
        with (folder / name).open(encoding="utf-8") as handle:
            if not set(columns) <= {c.strip().strip('"') for c in handle.readline().split(",")}:
                return False
    return True


def _date(text: str | None) -> datetime | None:
    for form in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
        try:
            return datetime.strptime(text or "", form)
        except ValueError:
            pass
    return None


def _id(value: str | None) -> str:
    """An id as Meta Kaggle writes it, "12" or "12.0"."""
    return str(int(float(value))) if value else ""


def _plain(text: str | None) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(text or "")).split())


def ranks_in(text: str) -> set[int]:
    """The ranks a text names: "3rd", "place 3", "#3", "third place"."""
    return ({int(next(v for v in m if v)) for m in RANK.findall(text)}
            | {n for w, n in WORD_RANKS.items()
               if re.search(rf"(?i)\b{w}[ -](?:place|prize)", text)})  # fmt: skip


def repos_in(text: str | None) -> set[str]:
    return {f"{a}/{b}".lower().removesuffix(".git").rstrip(".")
            for a, b in REPO.findall(html.unescape(text or ""))}  # fmt: skip


def _after(when: datetime | None, end: datetime | None, last: datetime | None = None) -> bool:
    """After the end (a day's slack); a competition that closes to entries weeks before its
    deadline (agents') also counts from the team's own last entry."""
    if not when or not end:
        return False
    gap = (when - end).total_seconds()
    return gap >= -DAY or (gap >= -30 * DAY and last is not None and when >= last)


def _by_title(title: str, text: str, teams: list[_Team]) -> _Team | None:
    named = TITLE.search(title)
    if not named or len(text) <= 200:
        return None
    return next((t for t in teams if t.rank == int(named[1])), None)


def _by_words(title: str, text: str, when: datetime | None, end: datetime | None,
              teams: list[_Team]) -> _Team | None:  # fmt: skip
    if ASK.search(title):
        return None
    named = ranks_in(title)
    team = min((t for t in teams if not named or t.rank in named), key=lambda t: t.rank,
               default=None)  # fmt: skip
    if not team or len(text) < (200 if named else 400) or not _after(when, end, team.last):
        return None
    says = named or LIKE.search(title) or (
        len(text) > 1500 and team.rank in ranks_in(_plain(text)[:1500]))  # fmt: skip
    return team if says else None


def _is_code(text: str, when: datetime | None, end: datetime | None,
             forums: dict[str, set[str]]) -> bool:  # fmt: skip
    repos = repos_in(text)
    return (len(repos) <= 3 and any(len(forums[r]) == 1 for r in repos) and _after(when, end)
            and bool(MINE.search(_plain(text))))  # fmt: skip


def _is_method(text: str, when: datetime | None, end: datetime | None) -> bool:
    if not when or not end or not _after(when, end) or (when - end).days > REPLY_DAYS:
        return False
    plain = _plain(text)
    return (len(plain) >= 500 and len(OURS.findall(plain)) >= 2
            and len({m.lower() for m in METHOD.findall(plain)}) >= 3)  # fmt: skip


def _messages(folder: Path, topics: dict[str, Row]) -> tuple[list[Row], list[Row], list[Row]]:
    """The messages of these topics the rules read: the opening ones, those that link a
    repository, and the long replies in threads where solutions are shared."""
    wanted = pa.array(sorted(topics), pa.string())
    first = pa.array(sorted(t["first"] for t in topics.values() if t["first"]), pa.string())
    share = pa.array(sorted(i for i, t in topics.items() if re.search(SHARING, t["Title"] or "")),
                     pa.string())  # fmt: skip
    opening: list[Row] = []
    linking: list[Row] = []
    replies: list[Row] = []
    for batch in _batches(folder, "ForumMessages.csv"):
        batch = batch.filter(pc.is_in(batch["ForumTopicId"], value_set=wanted))
        opens = pc.is_in(batch["Id"], value_set=first)
        opening += batch.filter(opens).to_pylist()
        linking += batch.filter(pc.fill_null(
            pc.match_substring_regex(batch["Message"], HOSTS), False)).to_pylist()  # fmt: skip
        long = pc.fill_null(pc.greater(pc.utf8_length(batch["Message"]), 500), False)
        replies += batch.filter(pc.and_(pc.and_(long, pc.invert(opens)), pc.is_in(
            batch["ForumTopicId"], value_set=share))).to_pylist()  # fmt: skip
    return opening, linking, replies


def _teams(folder: Path, authors: set[str], max_rank: int
           ) -> tuple[dict[tuple[str, str], list[_Team]], set[str]]:  # fmt: skip
    """The top teams with no official write-up by (competition, leader), and every topic that
    is some team's official write-up."""
    found: dict[tuple[str, str], list[_Team]] = defaultdict(list)
    linked: set[str] = set()
    wanted = pa.array(sorted(authors), pa.string())
    for batch in _batches(folder, "Teams.csv"):
        has_topic = pc.fill_null(pc.not_equal(batch["WriteUpForumTopicId"], ""), False)
        linked |= {_id(t) for t in batch.filter(has_topic)["WriteUpForumTopicId"].to_pylist()}
        ranked = pc.fill_null(pc.not_equal(batch["PrivateLeaderboardRank"], ""), False)
        batch = batch.filter(pc.and_(pc.and_(ranked, pc.invert(has_topic)), pc.is_in(
            batch["TeamLeaderId"], value_set=wanted)))  # fmt: skip
        for r in batch.to_pylist():
            rank = int(float(r["PrivateLeaderboardRank"]))
            if rank <= max_rank:
                found[r["CompetitionId"], r["TeamLeaderId"]].append(
                    _Team(r["Id"], rank, _date(r["LastSubmissionDate"])))  # fmt: skip
    return found, linked


def search(folder: Path, competitions: dict[int, tuple[int, str]],
           max_rank: int = MAX_RANK) -> list[Find]:  # fmt: skip
    """Each unlinked top team's solution in ``folder``'s forum files, one per team: the best
    rule, then the oldest message. ``competitions``: forum id -> (competition id, deadline)."""
    if not competitions or not _has_files(folder):
        return []
    forums = {str(f): (str(c), _date(end)) for f, (c, end) in competitions.items()}
    topics = {}
    for batch in _batches(folder, "ForumTopics.csv"):
        kept = batch.filter(pc.is_in(batch["ForumId"], value_set=pa.array(list(forums))))
        for t in kept.to_pylist():
            topics[t["Id"]] = {**t, "first": _id(t["FirstForumMessageId"])}
    opening, linking, replies = _messages(folder, topics)
    teams, linked = _teams(folder, {m["PostUserId"] for m in (*opening, *linking, *replies)
                                    if m["PostUserId"]}, max_rank)  # fmt: skip
    where: dict[str, set[str]] = defaultdict(set)  # repository -> competitions that link it
    for m in linking:
        for repo in repos_in(m["Message"]):
            where[repo].add(topics[m["ForumTopicId"]]["ForumId"])
    order = {rule: i for i, rule in enumerate(RULES)}
    best: dict[str, tuple[tuple[int, int], Find]] = {}

    def keep(rule: str, team: _Team, m: Row) -> None:
        key = (order[rule], int(m["Id"]))
        if team.id not in best or key < best[team.id][0]:
            topic = topics[m["ForumTopicId"]]
            best[team.id] = (key, Find(int(team.id), int(m["ForumTopicId"]), int(m["Id"]), rule,
                                       m["Id"] != topic["first"]))  # fmt: skip

    for kind, messages in (("open", opening), ("code", linking), ("reply", replies)):
        for m in messages:
            if m["Id"] in REJECTED:
                continue
            topic = topics[m["ForumTopicId"]]
            competition, end = forums[topic["ForumId"]]
            mine = teams.get((competition, m["PostUserId"]))
            if not mine or (kind == "open" and m["ForumTopicId"] in linked):
                continue
            title, text, when = topic["Title"] or "", m["Message"] or "", _date(m["PostDate"])
            top = min(mine, key=lambda t: t.rank)
            if kind == "open":
                if team := _by_title(title, text, mine):
                    keep("title", team, m)
                elif team := _by_words(title, text, when, end, mine):
                    keep("words", team, m)
            elif kind == "code" and _is_code(text, when, end, where):
                keep("code", top, m)
            elif kind == "reply" and _is_method(text, when, end):
                keep("reply", top, m)
    return sorted((f for _, f in best.values()), key=lambda f: f.team_id)


def import_finds(con: sqlite3.Connection, folder: Path) -> int:
    """Search the forums and give each found team its topic; an official one is never changed.
    Each find is a row of ``forum_find``. Returns how many there are."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS forum_find (kaggle_team_id INTEGER PRIMARY KEY, "
        "topic_id INTEGER NOT NULL, message_id INTEGER NOT NULL, rule TEXT NOT NULL, "
        "is_reply INTEGER NOT NULL, extracted_by TEXT NOT NULL)")  # fmt: skip
    competitions = {forum: (cid, end) for cid, forum, end in con.execute(
        "SELECT id, forum_id, deadline_date FROM kaggle_competition "
        "WHERE forum_id IS NOT NULL")}  # fmt: skip
    kept = 0
    for f in search(folder, competitions):
        changed = con.execute("UPDATE kaggle_team SET writeup_topic_id = ? "
                              "WHERE id = ? AND writeup_topic_id IS NULL",
                              (f.topic_id, f.team_id)).rowcount  # fmt: skip
        if changed:
            con.execute("INSERT INTO forum_find VALUES (?, ?, ?, ?, ?, ?)",
                        (f.team_id, f.topic_id, f.message_id, f.rule, int(f.is_reply),
                         EXTRACTED_BY))  # fmt: skip
            kept += 1
    return kept


def finds(con: sqlite3.Connection) -> dict[int, Find]:
    """The finds in a database by team; none in one built before the search."""
    try:
        rows = con.execute("SELECT kaggle_team_id, topic_id, message_id, rule, is_reply "
                           "FROM forum_find").fetchall()  # fmt: skip
    except sqlite3.OperationalError:
        return {}
    return {r[0]: Find(r[0], r[1], r[2], r[3], bool(r[4])) for r in rows}


def team_link(slug: str, topic: int, find: Find | None) -> str:
    """The address of a team's write-up, official or found."""
    return link(slug, topic, find.message_id if find and find.is_reply else None)

"""Saved texts: our local copies of competition texts and write-ups that quotes are checked
against (GLOSSARY: saved text). The texts are kept in data/private.db (``saved_text``, ticket
128: never shared), by the path git's ``catalog/texts_manifest.csv`` lists (path, url, source,
sha256); ``make texts`` rebuilds them. Every ``texts`` argument here and in the readers is the
folder of private.db (None: ``kaggle_atlas.state.HOME``, data/).

Sources, in the order of GATE 0 decision 2: competition texts from Meta Kaggle
``Competitions.csv``; write-ups through ``Teams.WriteUpForumTopicId`` →
``ForumTopics.FirstForumMessageId`` → ``ForumMessages.Id``; for a team the forum search found
(kaggle_atlas.forum_search), the message it found. The Hugging Face datasets
(habedi first) are the next sources, for write-ups whose message is not in Meta Kaggle.
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from kaggle_atlas import forum_search, state

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "catalog" / "texts_manifest.csv"
COLUMNS = ("path", "kind", "competition", "rank", "team_id", "topic_id", "url", "source",
           "sha256", "bytes")  # fmt: skip
COMPETITION_TEXTS = {  # kind -> (Competitions.csv column, page)
    "overview": ("Overview", "overview"),
    "data": ("DatasetDescription", "data"),
    # Kaggle's generic description of the evaluation algorithm, not the competition's own
    # evaluation page, so its URL is the overview the algorithm is named on.
    "metric": ("EvaluationAlgorithmDescription", "overview"),
}
KAGGLE = "https://www.kaggle.com/competitions"


class MissingText(FileNotFoundError):
    """The manifest lists a text that is not saved here (run make texts)."""


class HashMismatch(ValueError):
    """A saved text differs from the one the manifest recorded."""


@dataclass
class TextsReport:
    """What a build saved, and the write-ups it could not save."""

    competitions: int = 0
    competition_texts: int = 0
    writeups: int = 0
    missing: list[tuple[str, int, int]] = field(default_factory=list)  # slug, rank, topic

    def markdown(self) -> str:
        lines = ["# Saved texts", "",
                 f"- competitions: {self.competitions:,} ({self.competition_texts:,} texts: "
                 "overview, data, metric where not empty)",
                 f"- saved write-up texts: {self.writeups:,} "
                 "(first message of the team's write-up topic)",
                 "- write-ups whose message is not in ForumMessages.csv: "
                 f"{len(self.missing):,}"]  # fmt: skip
        lines += [f"  - {slug} rank {rank}: topic {topic}" for slug, rank, topic in self.missing]
        return "\n".join(lines) + "\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    with path.open(newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def read_manifest(path: Path = DEFAULT_MANIFEST) -> list[dict[str, str]]:
    """The manifest's rows, one per saved text."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


Reader = Callable[[str], "str | None"]


@contextmanager
def saved_texts(texts: Path | None = None) -> Iterator[Reader]:
    """A reader of saved texts by their manifest path (None: not saved), on one connection."""
    if not state.exists(texts):
        yield lambda path: None
        return
    con = state.connect(texts)
    try:
        def get(path: str) -> str | None:
            row = con.execute("SELECT text FROM saved_text WHERE path = ?", (path,)).fetchone()
            return row[0] if row else None

        yield get
    finally:
        con.close()


def save_folder(folder: Path, texts: Path | None = None) -> int:
    """Save every file under ``folder`` (the old data/texts) as a saved text, by its path there;
    returns how many."""
    return state.save_texts(((p.relative_to(folder).as_posix(), p.read_bytes().decode("utf-8"))
                             for p in sorted(folder.rglob("*"))
                             if p.is_file() and ".db" not in p.name), texts)  # fmt: skip


def saved_text(path: str, texts: Path | None = None) -> str | None:
    """One saved text by its manifest path; None when it is not saved."""
    return state.load_text(path, texts)


def checked(row: dict[str, str], text: str | None) -> str:
    """A manifest row's saved text, checked against its hash."""
    if text is None:
        raise MissingText(f"{row['path']} is not saved (run make texts)")
    got = _sha256(text.encode("utf-8"))
    if got != row["sha256"]:
        raise HashMismatch(f"{row['path']}: sha256 {got} != manifest {row['sha256']}")
    return text


def read_saved(row: dict[str, str], texts: Path | None = None, read: Reader | None = None) -> str:
    """The saved text of a manifest row, checked against its hash (``read``: an open
    ``saved_texts`` reader, for many rows)."""
    return checked(row, read(row["path"]) if read else saved_text(row["path"], texts))


def _save(saved: list[tuple[str, str]], relative: str, text: str,
          entry: dict[str, str]) -> dict[str, str]:  # fmt: skip
    data = text.encode("utf-8")
    saved.append((relative, text))
    return {**entry, "path": relative, "sha256": _sha256(data), "bytes": str(len(data))}


def build_texts(db: Path, meta_kaggle: Path, texts: Path | None = None,
                manifest: Path = DEFAULT_MANIFEST) -> TextsReport:  # fmt: skip
    """Save the texts from the Meta Kaggle files and write the manifest; same input, same bytes."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    teams = con.execute(
        "SELECT k.slug, t.private_rank, t.id, t.writeup_topic_id FROM kaggle_team t "
        "JOIN kaggle_competition k ON k.id = t.competition_id "
        "WHERE t.writeup_topic_id IS NOT NULL ORDER BY k.slug, t.private_rank, t.id"
    ).fetchall()
    gold = {
        slug for (slug,) in con.execute("SELECT slug FROM competition WHERE confidence = 'gold'")
    }
    finds = forum_search.finds(con)
    con.close()
    report, entries = TextsReport(), []
    saved: list[tuple[str, str]] = []
    wanted = {slug for slug, *_ in teams} | gold
    for r in _rows(meta_kaggle / "Competitions.csv"):
        if r["Slug"] not in wanted:
            continue
        report.competitions += 1
        for kind, (column, page) in COMPETITION_TEXTS.items():
            if (r.get(column) or "").strip():
                entries.append(_save(saved, f"competition/{r['Slug']}/{kind}.md", r[column], {
                    "kind": kind, "competition": r["Slug"], "rank": "", "team_id": "",
                    "topic_id": "", "url": f"{KAGGLE}/{r['Slug']}/{page}",
                    "source": "meta-kaggle:Competitions"}))  # fmt: skip
                report.competition_texts += 1
    topics = {topic for *_, topic in teams}
    first: dict[int, int] = {}
    for r in _rows(meta_kaggle / "ForumTopics.csv"):
        if int(r["Id"]) in topics and r.get("FirstForumMessageId"):
            first[int(r["Id"])] = int(float(r["FirstForumMessageId"]))
    wanted_messages = set(first.values()) | {f.message_id for f in finds.values()}
    messages: dict[int, str] = {}
    for r in _rows(meta_kaggle / "ForumMessages.csv"):
        if int(r["Id"]) in wanted_messages:
            messages[int(r["Id"])] = r.get("RawMarkdown") or r.get("Message") or ""
    for slug, rank, team, topic in teams:
        find = finds.get(team)
        text = messages.get(find.message_id if find else first.get(topic, -1), "")
        if not text.strip():
            report.missing.append((slug, rank, topic))
            continue
        # a reply shares its topic with the thread's own team: its own path, and no topic id
        reply = find.message_id if find and find.is_reply else None
        name = f"{topic}-{reply}" if reply else str(topic)
        entries.append(_save(saved, f"writeup/{slug}/{name}.md", text, {
            "kind": "writeup", "competition": slug, "rank": "" if rank is None else str(rank),
            "team_id": str(team), "topic_id": "" if reply else str(topic),
            "url": forum_search.link(slug, topic, reply),
            "source": "meta-kaggle:ForumMessages"}))  # fmt: skip
        report.writeups += 1
    state.save_texts(saved, texts)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(entries, key=lambda e: e["path"]))
    return report


def check_texts(manifest: Path = DEFAULT_MANIFEST, texts: Path | None = None
                ) -> tuple[int, list[str], list[str]]:  # fmt: skip
    """(texts that match, missing paths, paths whose hash differs)."""
    ok, missing, changed = 0, [], []
    with saved_texts(texts) as read:
        rows = read_manifest(manifest)
        found = {row["path"]: read(row["path"]) for row in rows}
    for row in rows:
        try:
            checked(row, found[row["path"]])
            ok += 1
        except MissingText:
            missing.append(row["path"])
        except HashMismatch:
            changed.append(row["path"])
    return ok, missing, changed

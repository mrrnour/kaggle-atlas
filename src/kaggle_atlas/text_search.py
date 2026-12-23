"""Text search (ticket 16): BM25 and bge-small vectors over saved texts and tag text.

Saved texts (competition overview, data and metric pages, and team write-ups) are cut into
overlapping word windows (`saved_text_chunk`), indexed with SQLite FTS5 for BM25, and
embedded once with ``BAAI/bge-small-en-v1.5`` at a pinned revision (384 dimensions, CLS
pooling, L2-normalised, fixed threads and batch size; cached by text sha256 across builds).
A query is ranked both ways, exact NumPy cosine for vectors, and fused by reciprocal rank,
ties broken on ids. Free text only *suggests* tags (aliases + BM25 + vectors over
``catalog/tags.yml``); nothing enters the intake until the user confirms it.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from kaggle_atlas import tag_rules
from kaggle_atlas.records import team_solution
from kaggle_atlas.texts import MissingText, checked, read_manifest, saved_texts

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMENSIONS = 384
THREADS = 8
BATCH = 32
MAX_TOKENS = 512
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge, for queries
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
CANDIDATES = 200  # chunks taken from each ranking before fusion
RRF_K = 60
TAG_SIMILARITY = 0.6  # a tag's vector must be at least this close to be suggested
TAG_TEXT = tag_rules.TAGS  # each group's describe (ADR-0014)
SOURCE = "catalog:tag_text"
EXTRACTED_BY = "kaggle_atlas.text_search"
MULTI_VALUED = frozenset({"modality"})  # intake fields that take several tags
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "were",
        "where",
        "which",
        "while",
        "with",
        "you",
        "your",
    }
)


def chunk(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Overlapping windows of ``size`` words; the last window ends at the last word."""
    words = text.split()
    if not words:
        return []
    step, parts, start = size - overlap, [], 0
    while True:
        parts.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            return parts
        start += step


class Embedder:
    """bge-small-en-v1.5 at the pinned revision; deterministic for a fixed thread count."""

    def __init__(self, tokenizer: object, model: object) -> None:
        self.tokenizer, self.model = tokenizer, model

    @staticmethod
    @cache
    def load() -> Embedder:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)  # type: ignore[no-untyped-call]
        model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
        return Embedder(tokenizer, model)

    def embed(self, texts: Sequence[str], query: bool = False) -> np.ndarray:
        import torch

        before = torch.get_num_threads()
        torch.set_num_threads(THREADS)
        out = []
        try:
            with torch.inference_mode():
                for i in range(0, len(texts), BATCH):
                    batch = [QUERY_PREFIX + t if query else t for t in texts[i : i + BATCH]]
                    tokens = self.tokenizer(batch, padding=True, truncation=True,  # type: ignore[operator]
                                            max_length=MAX_TOKENS, return_tensors="pt")  # fmt: skip
                    cls = self.model(**tokens).last_hidden_state[:, 0]  # type: ignore[operator]
                    out.append(torch.nn.functional.normalize(cls, dim=-1).numpy())
        finally:
            torch.set_num_threads(before)
        if not out:
            return np.zeros((0, DIMENSIONS), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def embed_cached(texts: Sequence[str], cache_path: Path) -> np.ndarray:
    """Vectors of ``texts``, reusing those cached for this revision and caching the rest."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    store = sqlite3.connect(cache_path)
    try:
        store.execute("CREATE TABLE IF NOT EXISTS vector (revision TEXT, sha256 TEXT, "
                      "vector BLOB, PRIMARY KEY (revision, sha256))")  # fmt: skip
        keys = [_sha(t) for t in texts]
        known: dict[str, bytes] = {}
        for i in range(0, len(keys), 900):
            part = keys[i : i + 900]
            known |= dict(store.execute(
                f"SELECT sha256, vector FROM vector WHERE revision = ? AND sha256 IN "
                f"({','.join('?' * len(part))})", (REVISION, *part)))  # fmt: skip
        missing = sorted({k: t for k, t in zip(keys, texts, strict=True) if k not in known}.items())
        if missing:
            embedder = Embedder.load()
            for i in range(0, len(missing), 1024):
                batch = missing[i : i + 1024]
                blobs = [v.tobytes() for v in embedder.embed([t for _, t in batch])]
                done = {k: b for (k, _), b in zip(batch, blobs, strict=True)}
                store.executemany("INSERT OR REPLACE INTO vector VALUES (?, ?, ?)",
                                  [(REVISION, k, b) for k, b in done.items()])  # fmt: skip
                store.commit()
                known |= done
                if len(missing) > 2048:
                    print(f"embedded {i + len(batch):,} of {len(missing):,}", file=sys.stderr)
    finally:
        store.close()
    return np.stack([np.frombuffer(known[k], dtype=np.float32) for k in keys]) if keys else (
        np.zeros((0, DIMENSIONS), dtype=np.float32))  # fmt: skip


@dataclass
class TextReport:
    chunks: int = 0
    texts: int = 0
    tags: int = 0
    embedded: bool = False
    missing: int = 0  # manifest rows whose text is not saved


def _store_vectors(con: sqlite3.Connection, owner: str, ids: list[int], texts: list[str],
                   cache_path: Path) -> None:  # fmt: skip
    vectors = embed_cached(texts, cache_path)
    con.executemany(
        "INSERT INTO embedding (owner, owner_id, model, revision, dims, vector) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(owner, i, MODEL, REVISION, DIMENSIONS, v.tobytes())
         for i, v in zip(ids, vectors, strict=True)])  # fmt: skip


def index_texts(con: sqlite3.Connection, texts: Path | None, manifest: Path | None,
                embeddings: Path | None, tag_text: Path = TAG_TEXT) -> TextReport:  # fmt: skip
    """Tag documents always; chunks of the saved texts when given; vectors when a cache is."""
    report = TextReport(embedded=embeddings is not None)
    con.execute("INSERT OR IGNORE INTO source (id, name, kind, version, url, licence_id, "
                "official) VALUES (?, 'Tag descriptions and aliases', 'catalog', ?, NULL, "
                "'own-work', 0)", (SOURCE, str(tag_text.name)))  # fmt: skip
    ids = {(g, n): i for i, g, n in con.execute("SELECT id, tag_group, name FROM tag")}
    docs = []
    for group, tags in tag_rules.tag_text(tag_text).items():
        for name, spec in tags.items():
            if (group, name) in ids:
                text = f"{group}: {name.replace('-', ' ')}. {spec['description']}"
                docs.append((ids[(group, name)], text, json.dumps(spec.get("aliases") or [])))
    docs.sort()
    con.executemany("INSERT INTO tag_document VALUES (?, ?, ?, ?, 'gold', ?)",
                    [(i, t, a, SOURCE, EXTRACTED_BY) for i, t, a in docs])  # fmt: skip
    con.execute("INSERT INTO tag_fts (tag_fts) VALUES ('rebuild')")
    report.tags = len(docs)
    if embeddings is not None and docs:
        _store_vectors(con, "tag", [i for i, _, _ in docs], [t for _, t, _ in docs], embeddings)
    if texts is None or manifest is None or not manifest.exists():
        return report
    sources = {s for (s,) in con.execute("SELECT id FROM source")}
    teams = {t for (t,) in con.execute("SELECT id FROM kaggle_team")}
    rows = []
    with saved_texts(texts) as read:
        listed = [(row, read(row["path"]))
                  for row in sorted(read_manifest(manifest), key=lambda r: r["path"])
                  if row["source"] in sources]  # fmt: skip
    for row, saved in listed:
        try:
            text = checked(row, saved)
        except MissingText:
            report.missing += 1
            continue
        team = int(row["team_id"]) if row["team_id"] else None
        report.texts += 1
        for position, part in enumerate(chunk(text)):
            rows.append((team if team in teams else None, row["competition"], row["kind"],
                         row["sha256"], position, part, row["source"]))  # fmt: skip
    con.executemany(
        "INSERT INTO saved_text_chunk (kaggle_team_id, competition_slug, kind, text_sha256, "
        "position, text, source_id, confidence, extracted_by) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 'imported', ?)",
        [(*r, EXTRACTED_BY) for r in rows])  # fmt: skip
    con.execute("INSERT INTO chunk_fts (chunk_fts) VALUES ('rebuild')")
    report.chunks = len(rows)
    if embeddings is not None and rows:
        ids_texts = con.execute("SELECT id, text FROM saved_text_chunk ORDER BY id").fetchall()
        _store_vectors(con, "chunk", [i for i, _ in ids_texts], [t for _, t in ids_texts],
                       embeddings)  # fmt: skip
    return report


def fts_query(text: str) -> str:
    """Free text as an FTS5 query: every content word, quoted, OR-ed; '' when none."""
    words = sorted({w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS})
    return " OR ".join(f'"{w}"' for w in words)


def _fuse(*rankings: Sequence[int]) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
    return fused


def _matrix(con: sqlite3.Connection, owner: str) -> tuple[np.ndarray, np.ndarray]:
    rows = con.execute("SELECT owner_id, vector FROM embedding WHERE owner = ? "
                       "ORDER BY owner_id", (owner,)).fetchall()  # fmt: skip
    if not rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, DIMENSIONS), dtype=np.float32)
    return (np.array([i for i, _ in rows], dtype=np.int64),
            np.stack([np.frombuffer(v, dtype=np.float32) for _, v in rows]))  # fmt: skip


def _nearest(ids: np.ndarray, matrix: np.ndarray, query: np.ndarray, n: int,
             floor: float = -1.0) -> list[tuple[int, float]]:  # fmt: skip
    """Exact cosine search: the ``n`` closest ids (ids ascending break ties)."""
    if not len(ids):
        return []
    sims = matrix @ query
    order = np.argsort(-sims, kind="stable")[:n]
    return [(int(ids[i]), float(sims[i])) for i in order if sims[i] >= floor]


@dataclass(frozen=True)
class Passage:
    """A retrieved chunk: the text an Option B answer may cite (ticket 20)."""

    chunk_id: int
    competition: str
    solution: str  # the write-up's solution id, or "" for a competition page
    kind: str  # writeup, overview, data or metric
    text: str

    @property
    def cite(self) -> str:
        """The id an answer cites: the solution, or the competition page."""
        return self.solution or f"competition/{self.competition}/{self.kind}"


Chunk = tuple[str, str, str, str]  # competition, text, kind, solution id ("" for a page)


class TextIndex:
    """The hybrid text term: each competition's best chunk for a query."""

    def __init__(self, db: Path) -> None:
        self.db = db
        self._loaded: tuple[np.ndarray, np.ndarray, dict[int, Chunk]] | None = None
        self._warming = threading.Lock()

    def warm(self) -> None:
        """Load the chunks and the vector model (20 s the first time), once whoever asks first."""
        with self._warming:
            if len(self._load()[0]):
                Embedder.load()

    def _load(self) -> tuple[np.ndarray, np.ndarray, dict[int, Chunk]]:
        if self._loaded is None:
            con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
            try:
                ids, matrix = _matrix(con, "chunk")
                chunks = {
                    i: (slug, text, kind,
                        team_solution(team) if team is not None else sid or "")
                    for i, slug, text, kind, team, sid in con.execute(
                        "SELECT id, competition_slug, text, kind, kaggle_team_id, solution_id "
                        "FROM saved_text_chunk")
                }  # fmt: skip
            finally:
                con.close()
            self._loaded = (ids, matrix, chunks)
        return self._loaded

    def _ranked(
        self, text: str, within: Sequence[str] | None = None, kinds: Sequence[str] | None = None
    ) -> list[tuple[int, float]]:
        """Chunk ids by BM25 and vectors fused (RRF), best first, ties on the id; only the
        chunks of the competitions ``within`` and of the ``kinds`` when given."""
        ids, matrix, chunks = self._load()
        query = fts_query(text)
        where, args = "", []
        for column, values in (("competition_slug", within), ("kind", kinds)):
            if values is not None:
                where += f" AND c.{column} IN ({','.join('?' * len(set(values)))})"
                args += sorted(set(values))
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        try:
            lexical = [i for (i,) in con.execute(
                "SELECT f.rowid FROM chunk_fts f JOIN saved_text_chunk c ON c.id = f.rowid "
                f"WHERE chunk_fts MATCH ?{where} ORDER BY bm25(chunk_fts), f.rowid LIMIT ?",
                (query, *args, CANDIDATES))] if query else []  # fmt: skip
        finally:
            con.close()
        semantic = []
        if len(ids):
            mask = np.array([
                (within is None or chunks[int(i)][0] in within)
                and (kinds is None or chunks[int(i)][2] in kinds) for i in ids
            ], dtype=bool)  # fmt: skip
            if mask.any():
                vector = Embedder.load().embed([text], query=True)[0]
                semantic = [i for i, _ in _nearest(ids[mask], matrix[mask], vector, CANDIDATES)]
        return sorted(_fuse(lexical, semantic).items(), key=lambda kv: (-kv[1], kv[0]))

    def passages(
        self, text: str, n: int, within: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
    ) -> list[Passage]:  # fmt: skip
        """The ``n`` best chunks for the text, best first (see ``_ranked``)."""
        _, _, chunks = self._load()
        found = []
        for key, _ in self._ranked(text, within, kinds)[:n]:
            slug, chunk_text, kind, solution = chunks[key]
            found.append(Passage(key, slug, solution, kind, chunk_text))
        return found

    def competitions(self, text: str, within: Sequence[str] | None = None,
                     n: int = 10) -> list[str]:  # fmt: skip
        """The ``n`` competitions whose best chunk fits the text best, best first."""
        self.warm()
        _, _, chunks = self._load()
        return list(dict.fromkeys(chunks[i][0] for i, _ in self._ranked(text, within)))[:n]

    def closeness(self, text: str) -> dict[str, tuple[float, str]]:
        """Competition -> (fused score scaled to the best competition's, best chunk)."""
        _, _, chunks = self._load()
        best: dict[str, tuple[float, int]] = {}
        for key, score in self._ranked(text):
            slug = chunks[key][0]
            if slug not in best:
                best[slug] = (score, key)
        top = max((s for s, _ in best.values()), default=0.0)
        return (
            {slug: (round(s / top, 6), chunks[k][1]) for slug, (s, k) in best.items()}
            if top
            else {}
        )


@dataclass(frozen=True)
class Suggestion:
    group: str
    tag: str
    score: float
    why: tuple[str, ...]  # alias, BM25 and/or vector evidence


def _phrase(alias: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(alias.lower())}(?!\w)")


def suggest_tags(db: Path, text: str, k: int = 10) -> list[Suggestion]:
    """Tags the free text points to, best first: named by an alias, or found by both BM25
    and vectors; one per single-valued intake field. A suggestion only: never added to an
    intake until the user confirms it."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        docs = {i: (g, n, json.loads(a)) for i, g, n, a in con.execute(
            "SELECT d.tag_id, t.tag_group, t.name, d.aliases FROM tag_document d "
            "JOIN tag t ON t.id = d.tag_id ORDER BY d.tag_id")}  # fmt: skip
        why: dict[int, list[str]] = {}
        found: list[tuple[int, int]] = []  # (position in text, tag id)
        lowered = text.lower()
        for tag_id, (_, _, aliases) in docs.items():
            hits = [(m.start(), alias) for alias in aliases
                    for m in [_phrase(alias).search(lowered)] if m]  # fmt: skip
            if hits:
                position, alias = min(hits)
                found.append((position, tag_id))
                why.setdefault(tag_id, []).append(f"alias {alias!r}")
        aliased = [tag_id for _, tag_id in sorted(found)]
        query = fts_query(text)
        lexical = [i for (i,) in con.execute(
            "SELECT rowid FROM tag_fts WHERE tag_fts MATCH ? ORDER BY bm25(tag_fts), rowid",
            (query,))] if query else []  # fmt: skip
        for tag_id in lexical:
            why.setdefault(tag_id, []).append("BM25 on its description")
        ids, matrix = _matrix(con, "tag")
    finally:
        con.close()
    semantic = []
    if len(ids):
        vector = Embedder.load().embed([text], query=True)[0]
        for tag_id, similarity in _nearest(ids, matrix, vector, 5, TAG_SIMILARITY):
            semantic.append(tag_id)
            why.setdefault(tag_id, []).append(f"vector similarity {similarity:.2f}")
    fused = _fuse(aliased, lexical, semantic)
    picked: list[Suggestion] = []
    for tag_id, score in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0])):
        group, name, _ = docs[tag_id]
        # An alias names the tag outright; otherwise two of BM25 and vectors must agree.
        if tag_id not in aliased and (tag_id not in lexical or tag_id not in semantic):
            continue
        if group not in MULTI_VALUED and any(p.group == group for p in picked):
            continue  # one value per single-valued intake field
        picked.append(Suggestion(group, name, round(score, 6), tuple(why[tag_id])))
    return picked[:k]

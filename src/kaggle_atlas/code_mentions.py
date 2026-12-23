"""Code mentioned, not linked (tickets 116 to 119, user 2026-12-16): a write-up can name its code
with no link the app finds: a file attached to the post ("The exact PLR40 submission is attached
below as `plr40_attack.py`"), code "available on request", code "in the comments". Meta Kaggle has
no attachment table, so such a solution looked like it had no code at all.

Rules first: each sentence of a saved write-up (URLs and code blocks left out) is read for
"attached", "on request" and "in the comments". A sentence that also names code (a file with a
code extension, or a code word) is a mention; an image or figure attachment is not; a sentence
the rules cannot settle (an "attachment" that may be a data file) is unclear and goes to the LLM,
whose answer is kept only when its quote is the write-up's own words (``ask``).

The rows go to ``code_mention`` in data/public.db (ticket 128): one per write-up, its kind
(attached, on_request, elsewhere; ``none`` when the LLM said the unclear words are not about code,
so it is not asked again), the file names it names, its quote and who found it (``rules``,
``llm:<model>``, or ``review:`` for a row a person wrote, which is never replaced). Every write-up
read is logged with its text's hash in data/private.db's ``read_log``, so an update reads only the
new and changed ones. The build loads the mentions into ``code_mention``; the page tags a solution
"code: mentioned, not linked" when it has no GitHub or Kaggle notebook code (``insights``), and
``hint`` says where to get the code, the one wording the card and the Meta-study row show.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kaggle_atlas import state
from kaggle_atlas.texts import read_manifest, saved_texts

READER = "code mentions"  # its name in read_log
KINDS = ("attached", "on_request", "elsewhere")
NONE = "none"  # the LLM read the unclear words: not about the team's code
MIN_QUOTE = 12

_URL = re.compile(r"!?\[[^\]]*\]\([^)]*\)|<?https?://\S+|www\.\S+")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SPLIT = re.compile(r"(?<=[.!?])\s+")
CODE_FILE = re.compile(r"(?<![\w/.-])[A-Za-z0-9_][\w.-]*\.(?:py|ipynb|R|r|zip|tar\.gz|tgz|7z|"
                       r"rar)\b")  # fmt: skip
_CODE = re.compile(r"\b(?:source code|codes?|scripts?|notebooks?|kernels?|implementations?|"
                   r"repo(?:sitory)?)\b", re.I)  # fmt: skip
_IMAGE = re.compile(r"\b(?:images?|pictures?|photos?|figures?|fig|plots?|charts?|graphs?|"
                    r"screenshots?|diagrams?|slides?|ppt|pptx|pdf|papers?|tables?|png|jpe?g|"
                    r"gif|videos?|visuali[sz]ations?)\b", re.I)  # fmt: skip
# "attached to the backbone", "attached at the end of CNN's feature map": a part, not a file
_NOT_FILE = (
    r"(?!\s+(?:to|at the end of|on top of|after|before|with|on)\s+(?:a|an|the|each|"
    r"every|its|their|this|that|our|my|your|\w+'s)\s+(?!post|discussion|topic|"
    r"write-?up|thread|message|appendix))"
)
_ATTACH = re.compile(rf"\battach(?:ed|ment|ments)\b{_NOT_FILE}", re.I)
_NOUN = (
    r"(?:source code|code|codes|scripts?|notebooks?|implementations?|solution files?|"
    r"(?:java|python|r|matlab|julia|c\+\+|source|code) files?|jupyter notebooks?|zip)"
)
_ATTACHED_CODE = re.compile(
    rf"\b{_NOUN}\b(?:\s+[\w-]+){{0,3}}?\s+(?:is|are|was|were|has been|have been|be|been)\s+"
    rf"(?:also\s+|now\s+|all\s+)?attached\b{_NOT_FILE}"
    rf"|\b{_NOUN}\s+attached\b{_NOT_FILE}"
    rf"|\battached\s+(?:[\w-]+\s+){{0,2}}?{_NOUN}\b"
    rf"|\b(?:I|we|I've|we've|I have|we have)\s+attached\s+(?:a|an|the|my|our)\s+"
    rf"(?:[\w-]+\s+){{0,2}}?(?:{_NOUN}|file)\b", re.I)  # fmt: skip
_SEE_ATTACHED = re.compile(r"\b(?:see|find|download(?:ed)?|in|from|check)\s+the\s+"
                           r"attach(?:ed|ment|ments)\b|^\W*attached\s+(?:is|are|you(?:'ll)? "
                           r"find)\b", re.I)  # fmt: skip
# "with the following datasets attached": Kaggle's inputs of a notebook, not a file in the post
_INPUTS_ATTACHED = re.compile(r"\b(?:datasets?|inputs?|competition|models?|weights|GPUs?|TPUs?|"
                              r"accelerators?|internet)\b(?:\s+\S+){0,3}?\s+attached\b",
                              re.I)  # fmt: skip
# user 2026-12-17: "the attached GitHub repository", "attached the notebook link", "attached in
# the links below": "attached" of a link, not of a file in the post
_LINKED = re.compile(r"\battach(?:ed|ment)\b(?:\W+\w+){0,4}?\W+(?:links?|urls?|github|"
                     r"repo(?:sitory)?)\b", re.I)  # fmt: skip
_NEGATION = re.compile(r"\b(?:no|not|never|without|nor)\b|n't\b", re.I)
_REQUEST = re.compile(r"\b(?:up)?on request\b|\b(?:DM|PM|message|contact|e-?mail|ping|reach out "
                      r"to)\s+(?:me|us)\b", re.I)  # fmt: skip
_COMMENTS = re.compile(r"\bin (?:the |a )?(?:comments?|comment section|replies)\b", re.I)
_POSTED = re.compile(r"\b(?:posted|shared|attached|available|added|uploaded|put|published)\s+"
                     r"(?:below\s+)?in (?:the |a )?(?:comments?|comment section|replies)\b",
                     re.I)  # fmt: skip
_LEAD = re.compile(r"^(?:\s|[-*+#>|]|<[^>]*>|&nbsp;)*")


@dataclass(frozen=True)
class Mention:
    kind: str  # attached, on_request or elsewhere
    files: tuple[str, ...]  # the file names it names, in order
    quote: str  # the write-up's own words


@dataclass
class Found:
    mention: Mention | None = None
    unclear: list[str] = field(default_factory=list)  # sentences the LLM is asked about


def sentences(text: str) -> Iterable[str]:
    """The write-up's sentences, each its own words, outside code blocks; a URL is blanked
    before reading (an attachment's address is not a sentence about attachments)."""
    fenced = False
    for line in text.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        masked = _URL.sub(lambda m: " " * len(m[0]), line)
        start = 0
        for gap in [*_SPLIT.finditer(masked), None]:
            end = gap.start() if gap else len(masked)
            if masked[start:end].strip():
                yield _trim(line, masked, start, end)
            start = gap.end() if gap else end


def _trim(line: str, masked: str, start: int, end: int) -> str:
    """The sentence's own words; leading markup (a list's dash, a heading's #, an HTML tag)
    left out."""
    lead = _LEAD.match(masked[start:end])
    return line[start + (lead.end() if lead else 0) : end].rstrip()


Said = tuple[str, Mention | None]  # (kind, the mention when the rules settle it, else unclear)


def _attached(sentence: str, masked: str, files: tuple[str, ...], code: bool) -> Said | None:
    if not _ATTACH.search(masked) or _INPUTS_ATTACHED.search(masked):
        return None
    if _NEGATION.search(masked) or _LINKED.search(masked):  # "no ... is attached"; a link
        return None
    if (
        files
        or (code and _SEE_ATTACHED.search(masked))
        or (_ATTACHED_CODE.search(masked) and (code or not _IMAGE.search(masked)))
    ):
        return "attached", Mention("attached", files, sentence)
    if _IMAGE.search(masked) and not code:
        return None
    return "attached", None


def _read(sentence: str, masked: str) -> list[Said]:
    """What one sentence says about where code is: each kind it names, settled by the rules or
    unclear; empty when it says nothing about code being somewhere."""
    files = tuple(dict.fromkeys(CODE_FILE.findall(masked)))
    code = bool(files) or bool(_CODE.search(masked))
    said = [x for x in [_attached(sentence, masked, files, code)] if x]
    if _REQUEST.search(masked):
        said.append(("on_request", Mention("on_request", (), sentence) if code else None))
    if _COMMENTS.search(masked) and code:
        said.append(("elsewhere", Mention("elsewhere", (), sentence)
                     if _POSTED.search(masked) else None))  # fmt: skip
    return said


def find(text: str) -> Found:
    """The write-up's code mention by rules: the first settled one, attached before on request
    before elsewhere (an attached mention lists every file name the attached sentences name);
    else the unclear sentences, for the LLM."""
    settled: dict[str, list[Mention]] = {k: [] for k in KINDS}
    unclear: list[str] = []
    for sentence in sentences(text):
        masked = _URL.sub(lambda m: " " * len(m[0]), sentence)
        said = _read(sentence, masked)
        for kind, mention in said:
            if mention is not None:
                settled[kind].append(mention)
        if said and all(m is None for _, m in said):
            unclear.append(sentence)
    for kind in KINDS:
        if settled[kind]:
            first = settled[kind][0]
            files = tuple(dict.fromkeys(f for m in settled[kind] for f in m.files))
            return Found(Mention(kind, files, first.quote))
    return Found(None, list(dict.fromkeys(unclear)))


@dataclass
class Report:
    read: int = 0  # write-ups read now (new or changed)
    kinds: dict[str, int] = field(default_factory=dict)  # the mentions the rules found now
    unclear: int = 0  # write-ups with no mention but unclear words, for the LLM
    skipped: int = 0  # write-ups whose team has valid GitHub or notebook code

    def summary(self) -> str:
        found = ", ".join(f"{n} {k}" for k, n in sorted(self.kinds.items())) or "none"
        return (
            f"code mentions: {self.read} write-ups read (new or changed), mentions by rules: "
            f"{found}; {self.unclear} unclear for the LLM; {self.skipped} skipped (their team "
            "has GitHub or notebook code)"
        )


def _load(where: Path | None = None) -> dict[str, dict[str, str]]:
    """The saved mentions, by solution."""
    return {r["solution_id"]: r for r in state.read("code_mention", where)}


def _save(rows: dict[str, dict[str, str]], where: Path | None = None,
          seen: dict[str, str] | None = None) -> None:  # fmt: skip
    """Save every mention (and, given, each write-up read and its text's hash)."""
    con = state.connect(where)
    try:
        with con:
            state.write(con, "code_mention", (rows[k] for k in sorted(rows)))
            if seen is not None:
                state.set_log(con, READER, {sid: {"sha256": sha} for sid, sha in seen.items()})
    finally:
        con.close()


def with_code(texts: Path, manifest: Path) -> set[int]:
    """The teams whose write-up links GitHub or Kaggle notebook code the checks found valid."""
    from kaggle_atlas.code_fetch import linked_code
    from kaggle_atlas.code_scan import checks, scan_key

    checked = checks()
    return {link.team_id for link in linked_code(texts, manifest)
            if (got := checked.get(scan_key(link.kind, link.repo), {})).get("status") == "ok"
            and got.get("has_solution_code") == "1"}  # fmt: skip


def write_ups(texts: Path, manifest: Path) -> list[dict[str, str]]:
    """The saved write-ups of teams with no valid code link: the ones read. A manifest row with
    no topic or hash (an older manifest) takes its file's name and its text's hash; each with
    its ``text``."""
    teams = with_code(texts, manifest)
    found = []
    with saved_texts(texts) as read:
        for r in read_manifest(manifest):
            if r["kind"] != "writeup" or not r.get("team_id") or int(r["team_id"]) in teams:
                continue
            text = read(r["path"])
            if text is None:
                continue
            sha = r.get("sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest()
            found.append({**r, "topic_id": r.get("topic_id") or Path(r["path"]).stem,
                          "sha256": sha, "text": text})
    return found


def _sid(write_up: dict[str, str]) -> str:
    return f"meta-kaggle-team-{write_up['team_id']}"


def _row(write_up: dict[str, str], mention: Mention, source: str) -> dict[str, str]:
    return {"solution_id": _sid(write_up), "kind": mention.kind,
            "files": "; ".join(mention.files), "quote": mention.quote, "source": source}


def scan(texts: Path, manifest: Path, refresh: bool = False,
         progress: Callable[[str], None] | None = None,
         where: Path | None = None) -> Report:  # fmt: skip
    """Read by rules every saved write-up with no valid code link that is new or changed since
    the last scan (all with ``refresh``), into the reviewed file; a ``review:`` row is kept as
    it is, the other rows of a changed write-up are dropped and found again."""
    report = Report(skipped=sum(r["kind"] == "writeup" for r in read_manifest(manifest)))
    wanted = write_ups(texts, manifest)
    report.skipped -= len(wanted)
    if state.exists(where):
        con = state.connect(where)
        try:
            seen = {k: v["sha256"] for k, v in state.log_of(con, READER).items()}
        finally:
            con.close()
    else:
        seen = {}
    rows = _load(where)
    fresh = [w for w in wanted if refresh or seen.get(_sid(w)) != w.get("sha256")]
    for i, write_up in enumerate(fresh, 1):
        topic = _sid(write_up)
        if progress and i % 200 == 0:
            progress(f"code mentions: {i} of {len(fresh)} write-ups")
        seen[topic] = write_up.get("sha256", "")
        if rows.get(topic, {}).get("source", "").startswith("review:"):
            continue
        rows.pop(topic, None)
        found = find(write_up["text"])
        if found.mention:
            rows[topic] = _row(write_up, found.mention, "rules")
            report.kinds[found.mention.kind] = report.kinds.get(found.mention.kind, 0) + 1
        elif found.unclear:
            report.unclear += 1
    report.read = len(fresh)
    _save(rows, where, seen)
    return report


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": [*KINDS, NONE]},
        "files": {"type": "array", "items": {"type": "string"}},
        "quote": {"type": "string"},
    },
    "required": ["kind", "files", "quote"],
    "additionalProperties": False,
}
PROMPT = """A Kaggle competition write-up has no link to its team's code. These sentences of it may
say that the team's code is somewhere else:

{sentences}

Does the write-up say the team's own solution code (a script, notebook, source files or an archive
of them, not data, images, documents, submissions or model weights) is
- "attached": attached to the post as a file,
- "on_request": available on request (ask the author),
- "elsewhere": posted somewhere else without a link (the comments, another post),
- "none": none of these (an attached image, a data file, a model part "attached" to another)?
Answer kind, the code file names it names (exactly as written; none: []), and quote: the one
sentence that says it, copied exactly from above (none: "")."""
MAX_SENTENCES = 8


def _plain(text: str) -> str:
    return " ".join(str(text).lower().split())


def ask(text: str, unclear: list[str], complete: Callable[[str], str]) -> Mention | None:
    """The LLM's mention for a write-up's unclear sentences, kept only when its quote is the
    write-up's own words (at least ``MIN_QUOTE`` characters); the file names kept are those the
    text names. None: no code, a quote not in the text, or an answer that is not one."""
    prompt = PROMPT.format(sentences="\n".join(f"- {s}" for s in unclear[:MAX_SENTENCES]))
    try:
        answer = json.loads(complete(prompt))
    except (ValueError, OSError):
        return None
    if not isinstance(answer, dict):
        return None
    kind, quote = answer.get("kind"), str(answer.get("quote") or "").strip()
    if kind not in KINDS or len(quote) < MIN_QUOTE or _plain(quote) not in _plain(text):
        return None
    files = tuple(dict.fromkeys(str(f) for f in answer.get("files") or []
                                if str(f).strip() and str(f) in text))  # fmt: skip
    return Mention(str(kind), files, quote)


@dataclass
class Settled:
    asked: int = 0  # write-ups asked (with dry_run: that would be asked)
    kept: int = 0  # mentions kept (quote-checked)
    dropped: int = 0  # answers of no code, or whose quote is not in the text
    failed: int = 0  # the LLM did not answer (asked again next time)
    kinds: dict[str, int] = field(default_factory=dict)


def unclear_write_ups(texts: Path, manifest: Path, where: Path | None = None
                      ) -> list[tuple[dict[str, str], str, list[str]]]:  # fmt: skip
    """The write-ups with no valid code link and no row yet whose rules left unclear words:
    (manifest row, text, unclear sentences)."""
    done = set(_load(where))
    found = []
    for write_up in write_ups(texts, manifest):
        if _sid(write_up) in done:
            continue
        text = write_up["text"]
        unclear = find(text).unclear
        if unclear:
            found.append((write_up, text, unclear))
    return found


def settle(texts: Path, manifest: Path, complete: Callable[[str], str] | None,
           model: str, dry_run: bool = False,
           log: Callable[[str], None] | None = None,
           where: Path | None = None) -> Settled:  # fmt: skip
    """Ask the LLM about each write-up the rules left unclear, once: a kept answer is a row with
    source ``llm:<model>``; an answer of no code, or one whose quote is not in the text, is a
    ``none`` row, so it is not asked again; a failure is asked again next time."""
    todo = unclear_write_ups(texts, manifest, where)
    report = Settled(asked=len(todo))
    if dry_run or not todo:
        return report
    assert complete is not None
    rows = _load(where)
    for i, (write_up, text, unclear) in enumerate(todo, 1):
        prompt_ok = True
        try:
            mention = ask(text, unclear, _raising(complete))
        except _Failed:
            prompt_ok, mention = False, None
        topic = _sid(write_up)
        if not prompt_ok:
            report.failed += 1
        elif mention is None:
            report.dropped += 1
            rows[topic] = _row(write_up, Mention(NONE, (), ""), f"llm:{model}")
        else:
            report.kept += 1
            report.kinds[mention.kind] = report.kinds.get(mention.kind, 0) + 1
            rows[topic] = _row(write_up, mention, f"llm:{model}")
        if log:
            said = "failed" if not prompt_ok else mention.kind if mention else NONE
            log(f"{i}/{len(todo)} {write_up['competition']} {write_up['topic_id']}: {said}")
        _save(rows, where)
    return report


class _Failed(Exception):
    """The LLM did not answer (an engine error), unlike an answer that is not kept."""


def _raising(complete: Callable[[str], str]) -> Callable[[str], str]:
    def call(prompt: str) -> str:
        try:
            return complete(prompt)
        except (ValueError, OSError) as problem:
            raise _Failed(str(problem)) from problem

    return call


def import_mentions(con: sqlite3.Connection, where: Path | None = None) -> int:
    """The build's step: the saved mentions (not the ``none`` rows, quotes in full) of the teams
    the database knows, into ``code_mention``; returns how many."""
    con.execute(
        "CREATE TABLE IF NOT EXISTS code_mention (solution_id TEXT PRIMARY KEY, "
        "kaggle_team_id INTEGER NOT NULL, topic_id INTEGER NOT NULL, competition TEXT NOT NULL, "
        "kind TEXT NOT NULL CHECK (kind IN ('attached', 'on_request', 'elsewhere')), "
        "files TEXT NOT NULL, quote TEXT NOT NULL, source TEXT NOT NULL)")  # fmt: skip
    con.execute("DELETE FROM code_mention")
    teams = writeup_teams(con)
    rows = [(r["solution_id"], *teams[r["solution_id"]], r["kind"], r["files"], r["quote"],
             r["source"])
            for r in state.read("code_mention", where)
            if r["kind"] in KINDS and r["solution_id"] in teams]  # fmt: skip
    con.executemany("INSERT OR REPLACE INTO code_mention VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def writeup_teams(con: sqlite3.Connection) -> dict[str, tuple[int, int, str]]:
    """Each Meta Kaggle team with a write-up, by solution id: its id, topic and competition."""
    return {f"meta-kaggle-team-{team}": (team, topic, slug) for team, topic, slug in con.execute(
        "SELECT t.id, t.writeup_topic_id, k.slug FROM kaggle_team t "
        "JOIN kaggle_competition k ON k.id = t.competition_id "
        "WHERE t.writeup_topic_id IS NOT NULL")}  # fmt: skip


def mentions(con: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """Each solution's code mention, as the page carries it."""
    try:
        found = con.execute("SELECT solution_id, topic_id, kind, files, quote, source "
                            "FROM code_mention").fetchall()  # fmt: skip
    except sqlite3.OperationalError:  # a database built before ticket 116
        return {}
    return {sid: {"kind": kind, "files": [f for f in files.split("; ") if f], "topic_id": topic,
                  "quote": quote, "source": source}
            for sid, topic, kind, files, quote, source in found
            if not (kind == "attached" and _LINKED.search(quote or ""))}  # fmt: skip


_IN_COMMENTS = re.compile(r"\bcomments?\b|\breplies\b", re.I)


def hint(mention: dict[str, Any], url: str) -> dict[str, str]:
    """User 2026-12-16: where to get the code a write-up names with no link, the one wording
    the card (Original, its Code badge) and the Meta-study row show: ``said``, then a link to the
    write-up, then ``do``; ``text`` is the whole sentence."""
    files = ", ".join(mention.get("files") or [])
    kind = mention.get("kind")
    if kind == "attached":
        said = "The write-up says its code is attached" + (f" ({files})" if files else "")
        do = "to download it"
    elif kind == "on_request":
        said, do = "The write-up says its code is available on request", "to ask its team for it"
    elif _IN_COMMENTS.search(str(mention.get("quote") or "")):
        said, do = "The write-up says its code is in the comments", "to find it"
    else:
        said, do = "The write-up says where its code is, with no link", "to read where"
    return {"said": said, "do": do, "url": url, "text": f"{said}: open the write-up ↗ {do}."}

"""A competition's input, read from the words and file types of its own saved data and
overview pages, and the correction it makes to a wrong "tabular" modality tag.

The taxonomy's tabular rule fires on any ``.csv`` (and every competition ships a submission
CSV), and the other modalities' rules need narrow phrases, so many image, text and signal
competitions were tagged tabular. Where the pages decide (``input_from_pages``), the tabular
tag is replaced by the modality they name, quoting one of their sentences that the rule ties
to it, so the new tag is verified and rankable like the one it replaces (ADR-0008).
"""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass

from kaggle_atlas.records import has_table
from kaggle_atlas.verify import sentences

EXTRACTED_BY = "kaggle_atlas.inputs"

# Words and file types on a competition's data page (counted twice) and overview page that
# name its input; the input with the highest count wins when it reaches INPUT_SCORE.
INPUT_WORDS = {
    "Images": r"\.(jpe?g|png|tiff?|dcm|dicom|nii|bmp|svs)\b|\bimages?\b|x-ray|\bmri\b|"
              r"\bct scans?\b|microscop|satellite|\bpixels?\b|whole.slide|tomogra",
    "Video": r"\.(mp4|avi|mov)\b|\bvideos?\b|\bframes\b",
    "Signal": r"\.(wav|mp3|ogg|flac)\b|\baudio\b|recordings?|soundscape|\beeg\b|spectrogram|"
              r"\bsignals?\b|gravitational|waveform|seismic",
    "Text": r"\btext\b|\bessays?\b|\bsentences?\b|\btweets?\b|\bcomments?\b|\bexcerpts?\b|"
            r"\bprompts?\b|\bLLM\b|language model|(?<!other )\bwords?\b|\btranslat",
}  # fmt: skip
INPUT_SCORE = 12


# What is markup, not prose: HTML tags with their attributes (style="text-align: ...") and
# LaTeX commands (\text{...}), which the words above would otherwise count.
MARKUP = re.compile(r"<[^>]*>|\\+[a-zA-Z]+")


def input_from_pages(data: str, overview: str) -> tuple[str | None, str]:
    """The input a competition's data and overview pages name, and the evidence (counts)."""
    def count(pattern: str, text: str) -> int:
        return len(re.findall(pattern, MARKUP.sub(" ", text), re.IGNORECASE))

    score = {kind: 2 * count(p, data) + count(p, overview) for kind, p in INPUT_WORDS.items()}
    best = max(score, key=lambda k: score[k])
    if score[best] < INPUT_SCORE:
        return None, ""
    return best, ", ".join(f"{k} {v}" for k, v in score.items() if v)


def page_inputs(con: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    """Per competition, the input its saved data and overview pages name (input_from_pages)."""
    if not has_table(con, "saved_text_chunk"):
        return {}
    pages: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    query = ("SELECT competition_slug, kind, text FROM saved_text_chunk "
             "WHERE kind IN ('data', 'overview') ORDER BY competition_slug, kind, position")
    for slug, kind, text in con.execute(query):
        pages[slug][kind].append(text)
    found = {}
    for slug, kinds in pages.items():
        kind, evidence = input_from_pages(" ".join(kinds["data"]), " ".join(kinds["overview"]))
        if slug in REVIEWED:  # a reviewed decision: its input, or none (the tags decide)
            modality, reason = REVIEWED[slug]
            kind = next((k for k, m in MODALITY_OF_INPUT.items() if m == modality), None)
            evidence = f"reviewed: {reason}"
        if kind:
            found[slug] = (kind, evidence)
    return found


# Of the signal inputs, those that are sound: the rest (gravitational waves, EEG, sensors)
# are "signal".
AUDIO_WORDS = r"\.(wav|mp3|ogg|flac)\b|\baudio\b|soundscape|\bspeech\b|\bsounds?\b"
MODALITY_OF_INPUT = {"Images": "image", "Video": "video", "Text": "text", "Signal": "signal"}

# Reviewed by hand where the word counts mislead (2026-12-06): the modality the pages show,
# or None to keep the tabular tag, with the reason.
REVIEWED: dict[str, tuple[str | None, str]] = {
    "afsis-soil-properties": (None, "infrared spectra and Landsat values as table columns"),
    "flavours-of-physics": (None, "'signal' is a physics signal against background; the data "
                                  "is a table of measured features"),
    "autonomous-agent-prediction-beta": (None, "'words' only in 'in other words'"),
    "cmi-detect-behavior-with-sensor-data": ("signal", "wrist sensors (IMU, thermopile, "
                                             "time-of-flight); its 'pixels' are sensor cells"),
    "benetech-making-graphs-accessible": ("image", "chart images; the text is their labels"),
}  # fmt: skip


# Reviewed by hand (user 2026-12-14): a wrong modality tag other than tabular, replaced by the
# one the data page shows: (modality, the words that quote it, the reason).
REPLACED: dict[str, tuple[str, str, str]] = {
    "asl-signs": ("tabular", r"landmark|\.parquet",
                  "hand landmarks per frame in parquet files; the text rule fired on 'sign'"),
    "google-smartphone-decimeter-challenge": (
        "tabular", r"accelerometer|gyroscope|GPS",
        "GNSS and IMU readings per epoch; the text rule fired on 'Raw sentences'"),
    "smartphone-decimeter-2022": (
        "tabular", r"accelerometer|gyroscope|GPS",
        "GNSS and IMU readings per epoch; the text rule fired on 'Raw sentences'"),
}  # fmt: skip


@dataclass(frozen=True)
class Correction:
    """A competition's tabular modality tag replaced by the one its pages name."""

    slug: str
    old: str
    new: str
    evidence: str


def _pages(con: sqlite3.Connection) -> dict[str, list[tuple[str, str, str, str]]]:
    """Per competition, its data then overview chunks: (kind, text, source id, text sha256)."""
    pages: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for slug, kind, text, source, sha in con.execute(
        "SELECT competition_slug, kind, text, source_id, text_sha256 FROM saved_text_chunk "
        "WHERE kind IN ('data', 'overview') ORDER BY competition_slug, kind, position"
    ):  # fmt: skip
        pages[slug].append((kind, text, source, sha))
    return pages


def _modality(kind: str, chunks: list[tuple[str, str, str, str]]) -> tuple[str, str]:
    """The modality tag of a page input, and the pattern that ties a sentence to it."""
    if kind != "Signal":
        return MODALITY_OF_INPUT[kind], INPUT_WORDS[kind]
    data = MARKUP.sub(" ", " ".join(t for k, t, _, _ in chunks if k == "data"))
    overview = MARKUP.sub(" ", " ".join(t for k, t, _, _ in chunks if k == "overview"))

    def score(pattern: str) -> int:
        return (2 * len(re.findall(pattern, data, re.IGNORECASE))
                + len(re.findall(pattern, overview, re.IGNORECASE)))  # fmt: skip

    if 2 * score(AUDIO_WORDS) >= score(INPUT_WORDS["Signal"]):
        return "audio", AUDIO_WORDS
    return "signal", INPUT_WORDS["Signal"]


def _quote(pattern: str, chunks: list[tuple[str, str, str, str]]) -> tuple[str, str, str] | None:
    """The first sentence of the pages (data first) the pattern matches: (quote, source, sha)."""
    for kind in ("data", "overview"):
        for k, text, source, sha in chunks:
            if k != kind:
                continue
            for sentence, _ in sentences(text):
                if re.search(pattern, MARKUP.sub(" ", sentence), re.IGNORECASE):
                    return sentence, source, sha
    return None


def correct_modality(con: sqlite3.Connection) -> list[Correction]:
    """Replace the tabular modality tag of every competition whose pages name another input."""
    if not has_table(con, "saved_text_chunk"):
        return []
    pages = _pages(con)
    tabular = {slug: (row, evidence) for slug, row, evidence in con.execute(
        "SELECT c.competition_slug, c.id, c.evidence FROM competition_tag c "
        "JOIN tag t ON t.id = c.tag_id WHERE t.tag_group = 'modality' AND t.name = 'tabular'")}
    tag_ids = {name: i for i, name in con.execute(
        "SELECT id, name FROM tag WHERE tag_group = 'modality'")}  # fmt: skip
    changed = []
    for slug in sorted(tabular):
        chunks = pages.get(slug, [])
        kind, counts = input_from_pages(" ".join(t for k, t, _, _ in chunks if k == "data"),
                                        " ".join(t for k, t, _, _ in chunks if k == "overview"))
        if kind is None:
            continue
        modality, pattern = _modality(kind, chunks)
        reviewed = REVIEWED.get(slug)
        if reviewed is not None:
            if reviewed[0] is None:
                continue
            modality, pattern = reviewed[0], INPUT_WORDS[next(
                k for k, m in MODALITY_OF_INPUT.items() if m == reviewed[0])] + "|" + pattern
        found = _quote(pattern, chunks)
        if found is None or modality not in tag_ids:
            continue
        quote, source, sha = found
        rule = f"reviewed: {reviewed[1]}" if reviewed else f"page inputs ({counts})"
        evidence = (f"quote: {quote!r}; rule: {modality} <- {rule}; "
                    f"replaces tabular ({tabular[slug][1]})")
        con.execute("DELETE FROM competition_tag WHERE id = ?", (tabular[slug][0],))
        con.execute(
            "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, "
            "source_id, confidence, extracted_by, matched_source, matched_sha256) "
            "SELECT ?, ?, ?, 1, ?, 'imported', ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM "
            "competition_tag WHERE competition_slug = ? AND tag_id = ?)",
            (slug, tag_ids[modality], evidence, source, EXTRACTED_BY, source, sha,
             slug, tag_ids[modality]))  # fmt: skip
        changed.append(Correction(slug, "tabular", modality, evidence))
    return changed + _replace_reviewed(con, pages, tag_ids)


def _replace_reviewed(con: sqlite3.Connection, pages: dict[str, list[tuple[str, str, str, str]]],
                      tag_ids: dict[str, int]) -> list[Correction]:  # fmt: skip
    """The REPLACED decisions: every other modality tag of the competition gives way to the
    reviewed one, which quotes its page; a competition already corrected is left alone."""
    changed = []
    for slug, (modality, words, reason) in sorted(REPLACED.items()):
        have = con.execute(
            "SELECT c.id, t.name FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
            "WHERE c.competition_slug = ? AND t.tag_group = 'modality'", (slug,)).fetchall()
        wrong = [(row, name) for row, name in have if name != modality]
        found = _quote(words, pages.get(slug, []))
        if not wrong or found is None or modality not in tag_ids:
            continue
        quote, source, sha = found
        evidence = (f"quote: {quote!r}; rule: {modality} <- reviewed: {reason}; "
                    f"replaces {', '.join(n for _, n in wrong)}")
        con.executemany("DELETE FROM competition_tag WHERE id = ?", [(r,) for r, _ in wrong])
        con.execute(
            "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, "
            "source_id, confidence, extracted_by, matched_source, matched_sha256) "
            "SELECT ?, ?, ?, 1, ?, 'imported', ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM "
            "competition_tag WHERE competition_slug = ? AND tag_id = ?)",
            (slug, tag_ids[modality], evidence, source, EXTRACTED_BY, source, sha,
             slug, tag_ids[modality]))  # fmt: skip
        changed.append(Correction(slug, ", ".join(n for _, n in wrong), modality, evidence))
    return changed

"""Verified shape tags for competitions outside the gold layer (ADR-0008, ticket 08).

A tag is verified when a sentence of the competition's saved overview or data text matches a
pattern the taxonomy keeps for that tag, or when a reviewer ties a quote found word for word
there to the tag (catalog/tags.yml). The metric, and the task where the metric only
fits one task, come from Meta Kaggle's official metric name. A quote found word for word with
no rule or reviewer tying it to a tag is not enough: the text exists, but not its meaning.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from kaggle_atlas import tag_rules
from kaggle_atlas.shape import Group
from kaggle_atlas.texts import read_manifest, read_saved, saved_texts

EXTRACTED_BY = "kaggle_atlas.verify"
TEXT_KINDS = ("overview", "data")  # the saved texts a shape quote may come from
METRIC_SOURCE = "meta-kaggle:Competitions"
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "billion": 1e9}
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# Removed before matching (the quote keeps them): tags and their attributes, URLs, the targets
# of Markdown links and images, and LaTeX, which hold file names and words of their own.
_MARKUP = re.compile(r"<[^>]*>?|https?://\S+|\]\([^)]*\)|\\\(.*?\\\)|\$\$.*?\$\$")


def _readable(sentence: str) -> str:
    return _MARKUP.sub(" ", sentence)


def sentences(text: str) -> list[tuple[str, str]]:
    """Each sentence of ``text`` as written, with the readable form rules are matched on."""
    return [(s, _readable(s)) for s in (p.strip() for p in _SENTENCE.split(text)) if s]


@dataclass(frozen=True)
class RuleMatch:
    """One sentence tied to a tag by one rule."""

    group: str
    tag: str
    quote: str
    rule: str


@dataclass
class ShapeReport:
    """What verification wrote, and how the rules fare on the gold sample."""

    tags_by_group: dict[str, int] = field(default_factory=dict)
    competitions_tagged: int = 0
    rejected_reviews: list[tuple[str, str, str]] = field(default_factory=list)  # slug, tag, quote
    gold_rejected: dict[str, list[str]] = field(default_factory=dict)  # slug -> group/tag
    gold_extra: dict[str, list[str]] = field(default_factory=dict)
    gold_checked: int = 0

    def markdown(self) -> str:
        """The report for build/reports/shape_rules.md."""
        lines = ["# Verified shape tags", "",
                 "- competitions with at least one verified tag: "
                 f"{self.competitions_tagged:,}"]  # fmt: skip
        lines += [
            f"- {group}: {count:,} tags" for group, count in sorted(self.tags_by_group.items())
        ]
        rejected = sum(len(v) for v in self.gold_rejected.values())
        extra = sum(len(v) for v in self.gold_extra.values())
        lines += ["", f"## Rules on the gold sample ({self.gold_checked} competitions with texts)",
                  "", f"- gold tags the rules reject (correct rows not found): {rejected}",
                  f"- tags the rules find that gold does not have: {extra}", ""]  # fmt: skip
        for slug in sorted(set(self.gold_rejected) | set(self.gold_extra)):
            lines.append(f"- {slug}: rejected {', '.join(self.gold_rejected.get(slug, [])) or '-'}"
                         f"; extra {', '.join(self.gold_extra.get(slug, [])) or '-'}")  # fmt: skip
        lines += ["", "## Reviews rejected (quote not found word for word)", ""]
        lines += [f'- {slug} {tag}: "{quote}"' for slug, tag, quote in self.rejected_reviews]
        return "\n".join(lines + ([] if self.rejected_reviews else ["- none"])) + "\n"


def tier_for(group: Group, number: float) -> str | None:
    """The tier tag of ``group`` that ``number`` falls in, or None above every bound."""
    return next((tag for tag, bound in group.tiers.items() if number < bound), None)


def evidence(m: RuleMatch) -> str:
    """The evidence text of a rule match: the quoted sentence and the rule."""
    return f"quote: {m.quote!r}; rule: {m.tag} <- {m.rule}"


def rule_matches(text: str, taxonomy: dict[str, Group], level: str = "competition"
                 ) -> list[RuleMatch]:  # fmt: skip
    """Every (sentence, rule) pair of ``text`` that ties a sentence to a tag of ``level``."""
    found = []
    for sentence in (s.strip() for s in _SENTENCE.split(text) if s.strip()):
        readable = _readable(sentence)
        for group in taxonomy.values():
            if group.level != level:
                continue
            for tag, patterns in group.text.items():
                for pattern in patterns:
                    if re.search(pattern, readable, re.IGNORECASE):
                        found.append(RuleMatch(group.name, tag, sentence, f"/{pattern}/"))
                        break
            for pattern in group.counts:
                hit = re.search(pattern, readable, re.IGNORECASE)
                if hit:
                    number = float(hit.group(1).replace(",", ""))
                    number *= SCALE.get((hit.group(2) or "").lower(), 1.0)
                    tier = tier_for(group, number)
                    if tier:
                        found.append(RuleMatch(group.name, tier, sentence, f"/{pattern}/"))
    return found


def chosen(
    matches: list[RuleMatch], taxonomy: dict[str, Group]
) -> dict[tuple[str, str], RuleMatch]:
    """The first match per tag, without tags another matched tag excludes (``unless``)."""
    first: dict[tuple[str, str], RuleMatch] = {}
    for m in matches:
        first.setdefault((m.group, m.tag), m)
    matched = {tag for _, tag in first}
    return {(g, t): m for (g, t), m in first.items()
            if not set(taxonomy[g].unless.get(t, ())) & matched}  # fmt: skip


def _metric_matches(name: str, taxonomy: dict[str, Group]) -> list[RuleMatch]:
    found = []
    for group in taxonomy.values():
        for tag, patterns in group.metric_name.items():
            pattern = next((p for p in patterns if re.fullmatch(p, name)), None)
            if pattern:
                found.append(RuleMatch(group.name, tag, name, f"/{pattern}/"))
    return found


def _insert(con: sqlite3.Connection, slug: str, m: RuleMatch, evidence: str, source: str,
            matched: tuple[str | None, str | None]) -> None:  # fmt: skip
    con.execute(
        "INSERT INTO competition_tag (competition_slug, tag_id, evidence, rankable, source_id, "
        "confidence, extracted_by, matched_source, matched_sha256) "
        "SELECT ?, id, ?, 1, ?, 'imported', ?, ?, ? FROM tag WHERE name = ? AND tag_group = ?",
        (slug, evidence, source, EXTRACTED_BY, *matched, m.tag, m.group),
    )


def verify_shapes(con: sqlite3.Connection, taxonomy: dict[str, Group], texts: Path | None,
                  manifest: Path | None, reviews: Path | None = None) -> ShapeReport:  # fmt: skip
    """Write the verified shape tags of every competition, the study's too (ADR-0014): from its
    saved texts and Meta Kaggle's official metric; return the report."""
    report = ShapeReport()
    gold = {s for (s,) in con.execute("SELECT slug FROM competition WHERE confidence = 'gold'")}
    saved: dict[str, list[tuple[str, str, str]]] = {}  # slug -> (text, source, sha256)
    if texts is not None and manifest is not None and manifest.exists():
        with saved_texts(texts) as read:
            for row in read_manifest(manifest):
                if row["kind"] in TEXT_KINDS:
                    saved.setdefault(row["competition"], []).append(
                        (read_saved(row, read=read), row["source"], row["sha256"])
                    )
    known_sources = {s for (s,) in con.execute("SELECT id FROM source")}
    tagged = set()
    for slug, metric in con.execute(
        "SELECT c.slug, coalesce(k.metric, CASE WHEN c.confidence = 'gold' THEN '' "
        "ELSE c.metric END, '') FROM competition c "
        "LEFT JOIN kaggle_competition k ON k.slug = c.slug ORDER BY c.slug"
    ).fetchall():
        written: set[tuple[str, str]] = set()
        per_text = [(source, sha, rule_matches(text, taxonomy))
                    for text, source, sha in saved.get(slug, [])]  # fmt: skip
        picked = chosen([m for _, _, ms in per_text for m in ms], taxonomy)
        for key, m in sorted(picked.items()):
            source, sha = next((s, h) for s, h, ms in per_text if m in ms)
            _insert(con, slug, m, evidence(m), source, (source, sha))
            written.add(key)
        if METRIC_SOURCE in known_sources:  # official metadata: the metric, and a task it implies
            for m in _metric_matches(metric, taxonomy):
                if (m.group, m.tag) not in written:
                    _insert(con, slug, m, f"official metric: {metric!r}; rule: {m.tag} <- {m.rule}",
                            METRIC_SOURCE, (None, None))  # fmt: skip
                    written.add((m.group, m.tag))
        for group, _ in written:
            report.tags_by_group[group] = report.tags_by_group.get(group, 0) + 1
        if written:
            tagged.add(slug)
    for review in _reviews(reviews):
        slug, quote = review["competition"], review["quote"]
        hit = next(((s, h) for text, s, h in saved.get(slug, []) if quote in text), None)
        if hit is None:
            report.rejected_reviews.append((slug, review["tag"], quote))
            continue
        m = RuleMatch(review["group"], review["tag"], quote, "")
        if con.execute(
            "SELECT 1 FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
            "WHERE c.competition_slug = ? AND t.tag_group = ? AND t.name = ?",
            (slug, m.group, m.tag)).fetchone():  # fmt: skip
            continue  # a rule already wrote it: the review adds nothing
        if con.execute(
            "SELECT 1 FROM competition_tag c JOIN tag t ON t.id = c.tag_id "
            "WHERE c.competition_slug = ? AND t.tag_group = ? AND t.name = ?",
            (slug, m.group, m.tag)).fetchone():  # fmt: skip
            continue  # a rule already wrote this tag
        before = con.total_changes
        _insert(con, slug, m, f"quote: {quote!r}; reviewer: {review['reviewer']}", hit[0], hit)
        if con.total_changes == before:  # the tag is not in the taxonomy
            report.rejected_reviews.append((slug, review["tag"], quote))
            continue
        report.tags_by_group[m.group] = report.tags_by_group.get(m.group, 0) + 1
        tagged.add(slug)
    report.competitions_tagged = len(tagged)
    _check_gold(con, taxonomy, saved, gold, report)
    return report


def _reviews(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    return tag_rules.reviews(path)


def _check_gold(con: sqlite3.Connection, taxonomy: dict[str, Group],
                saved: dict[str, list[tuple[str, str, str]]], gold: set[str],
                report: ShapeReport) -> None:  # fmt: skip
    """Run the text rules on the gold competitions and compare with their gold tags."""
    ruled = {g.name for g in taxonomy.values() if g.text or g.counts}
    for slug in sorted(gold & set(saved)):
        report.gold_checked += 1
        truth = {(g, t) for g, t in con.execute(  # the study's own tags, put aside
            "SELECT tag_group, name FROM gold_tag WHERE subject = ? "
            "AND subject_kind = 'competition'", (slug,))
            if g in ruled and t in taxonomy[g].tags}  # fmt: skip
        found = set(chosen([m for text, _, _ in saved[slug]
                             for m in rule_matches(text, taxonomy)], taxonomy))  # fmt: skip
        if truth - found:
            report.gold_rejected[slug] = [f"{g}/{t}" for g, t in sorted(truth - found)]
        if found - truth:
            report.gold_extra[slug] = [f"{g}/{t}" for g, t in sorted(found - truth)]

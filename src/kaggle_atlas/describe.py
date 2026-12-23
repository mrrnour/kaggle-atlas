"""Describe the problem (tickets 62-64, user 2026-12-08): free text -> the tags it points to,
from the closed list of tags the Tags tab shows; the page then filters every tab by them.

This is classification into a closed set, not retrieval: no document is fetched for a model.
Ticket 62 reads the text by rules, instantly, in the page (the same table, matched here the
same way, so the test of ticket 64 measures what the page does): a tag's own names, the
aliases ``catalog/tags.yml`` gives the intake tags, the normalization dictionary's variants,
the technique rules' patterns and the domain rules' words."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from typing import Any

from kaggle_atlas import normalize, tag_rules
from kaggle_atlas.enrich import KIND_GROUP

Json = dict[str, Any]
# the normalization vocabularies that name a tag group's values
VOCABULARY = {"task": "task", "validation": "validation",
              "model_family": "model_family", "algorithm": "algorithm"}  # fmt: skip
MIN_PHRASE = 3  # shorter phrases ("ai", "cv") match too much


def _spaced(text: str) -> str:
    return " ".join(re.sub(r"[-_/]+", " ", text.lower()).split())


def _domain_words() -> dict[str, list[str]]:
    """Each domain's words: its title rules' words and its Kaggle subjects' last parts."""
    raw = tag_rules.domains()
    words: dict[str, list[str]] = {}
    for rule in raw["titles"]:
        words.setdefault(rule["domain"], []).extend(rule["words"])
    for path, domain in raw["subjects"].items():
        words.setdefault(domain, []).append(path.split(" > ")[-1])
    return words


def vocabulary(tags: list[Json]) -> list[Json]:
    """For each tag of ``tags`` (insights.tag_list: group, name, stored): the phrases and the
    patterns that name it. Phrases match as whole words, ignoring case."""
    text = tag_rules.tag_text()
    dictionary = normalize.dictionary()
    techniques = tag_rules.techniques()
    kinds = tag_rules.technique_kinds()
    domains = _domain_words()
    out = []
    for tag in tags:
        group, name, stored = tag["group"], tag["name"], tag.get("stored") or [tag["name"]]
        phrases = {_spaced(name)} | {_spaced(s) for s in stored}
        for s in stored:
            phrases |= {_spaced(a) for a in (text.get(group, {}).get(s) or {}).get("aliases", [])}
        vocab = dictionary.get(VOCABULARY.get(group, ""), {})
        for variant, value in (vocab.get("aliases") or {}).items():
            if value == name or value in stored:
                phrases.add(_spaced(variant))
                # a Task's old id (binary-classification) has its describe aliases in tags.yml
                phrases |= {_spaced(x) for x in
                            (text.get(group, {}).get(variant) or {}).get("aliases", [])}
        if group == "domain":
            phrases |= {_spaced(w) for w in domains.get(name, [])}
        patterns: list[str] = []
        for technique in {name, *stored}:
            spec = techniques.get(technique)
            if spec and KIND_GROUP.get(kinds.get(technique.lower(), "")) == group:
                patterns += list(spec.get("text") or [])
        out.append({"group": group, "name": name,
                    "phrases": sorted(p for p in phrases if len(p) >= MIN_PHRASE),
                    "patterns": patterns})  # fmt: skip
    return out


def read_rules(text: str, table: list[Json]) -> list[Json]:
    """The tags ``text`` names by the rules of ``vocabulary``, in the order they first appear,
    each with why: the phrase or the rule that matched."""
    spaced = _spaced(text)
    lowered = text.lower()
    found = []
    for tag in table:
        hits = []
        for phrase in tag["phrases"]:
            m = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", spaced)
            if m:
                hits.append((m.start(), f"names it: '{phrase}'"))
        for pattern in tag["patterns"]:
            m = re.search(pattern, lowered, re.IGNORECASE)
            if m:
                hits.append((m.start(), f"a rule finds '{m.group(0)}'"))
        if hits:
            position, why = min(hits)
            found.append((position, {"group": tag["group"], "name": tag["name"], "why": why}))
    return [tag for _, tag in sorted(found, key=lambda item: (item[0], item[1]["name"]))]


def page_table(con: sqlite3.Connection) -> list[Json]:
    """The table the page reads text with: every tag the Tags tab lists."""
    from kaggle_atlas.insights import tag_list

    return vocabulary(tag_list(con))


# ticket 63: an LLM reads the words into tags from the same closed list (Ollama, or Claude)
MAX_TEXT = 2_000  # characters of description given
CLAUDE_OUTPUT = 900  # output tokens assumed for the estimate (up to 4 readings)

# user 2026-12-20 ("describe problem is not powerful enough ... outliers, extreme values: I should
# understand what it means, for example fraud, extreme imbalance"): the LLM reads as an expert data
# scientist and gives a few readings of the problem; each is a filter of problem tags (all classes
# must hold, so few) plus the methods winners of such problems use, shown but not filtered on.
# 2026-12-21: text that is no data problem ("write a birthday card") gets no reading, not invented
# ones; tuned on 40 practice questions (research/2026-12-21-describe-off-topic-tuning.py).
PROMPT = """You are an expert Kaggle grandmaster and data scientist. A user describes a problem in
their own words, often loosely, with typos. Work out what they could mean in practice, as an
expert would: which kinds of past competitions, and whose winning solutions, would teach them the
most.

First decide whether the text describes a problem to solve with data: something to predict, detect,
measure, sort, find, generate or play well, from records, sensors, images, sound, text or a game.
Short, vague or misspelled text still counts when it names such a thing. It does not count when the
user wants something else: a fact, advice, a product, a website, help with a complaint or a task
done for them, or when it is chat or random keys. Do not stretch it into a data problem that the
user did not mention. When it does not count, answer with an empty list of readings.

Otherwise give 2 to 4 distinct readings, the most likely first. Each reading is one concrete kind of
problem. For example "outliers and extreme values" can mean fraud or anomaly detection (a rare
positive class), an extremely imbalanced target, or a regression target with extreme values
that needs a robust loss.

For each reading give:
- title: a few words;
- why: one sentence on why it fits the description;
- filter: 2 to 4 tags of the problem (classes {problem}) that select those competitions. Tags of
  different classes must ALL hold and tags of one class mean ANY of them, so pick only tags any
  such competition has; leave out a class you are unsure of. Prefer broad tags: for class
  imbalance "imbalanced", unless the description gives the minority's share;
- methods: up to 4 tags of the methods winners of such problems use (classes {methods}).

Use only tags from the list, as written, with their class.

Tags, by class:
{tags}

Description:
{text}
"""

PROBLEM = ("domain", "task", "input_data", "modality", "imbalance", "time", "metric",
           "data_structure", "entity")  # fmt: skip
READINGS = 4

OLLAMA_CTX = 8_192  # the expert prompt and its readings; 4k cut the answer short
_TAG = {"type": "object", "additionalProperties": False, "required": ["group", "name"],
        "properties": {"group": {"type": "string"}, "name": {"type": "string"}}}
# The answer's JSON schema. The names are not an enum: 161 of them made Ollama 3x slower
# (13 s against 4 s); checked_readings holds every answer to the list instead.
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["readings"],
          "properties": {"readings": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["title", "why", "filter", "methods"],
              "properties": {"title": {"type": "string"}, "why": {"type": "string"},
                             "filter": {"type": "array", "items": _TAG},
                             "methods": {"type": "array", "items": _TAG}}}}}}  # fmt: skip


def prompt(text: str, table: list[Json]) -> str:
    groups: dict[str, list[str]] = {}
    for t in table:
        groups.setdefault(t["group"], []).append(t["name"])
    listed = "\n".join(f"- {g}: {'; '.join(sorted(ns))}" for g, ns in sorted(groups.items()))
    methods = sorted(g for g in groups if g not in PROBLEM)
    return PROMPT.format(tags=listed, text=text.strip()[:MAX_TEXT],
                         problem=", ".join(g for g in PROBLEM if g in groups),
                         methods=", ".join(methods))  # fmt: skip


def browser(claude: dict[str, str] | None = None,
            prices: dict[str, tuple[float, float]] | None = None) -> Json:
    """User 2026-12-23: what the public page needs to ask the LLM from the browser itself (Claude
    with the visitor's own key, or the visitor's own Ollama), as the app's /api/describe does: the
    prompt, the answer's schema and what its check holds it to; the Claude models and their
    prices; Settings' recommended model for this step."""
    from kaggle_atlas.settings import CLAUDE, CLAUDE_PRICES, STEPS

    claude, prices = claude or CLAUDE, prices or CLAUDE_PRICES
    default = next(model for key, _, model, _ in STEPS if key == "describe")
    return {"prompt": PROMPT, "schema": SCHEMA, "problem": list(PROBLEM), "readings": READINGS,
            "max_text": MAX_TEXT, "ollama_ctx": OLLAMA_CTX, "claude_output": CLAUDE_OUTPUT,
            "claude": dict(claude), "prices": {m: list(p) for m, p in prices.items()},
            "default": default.removeprefix("claude:")}  # fmt: skip


def checked_readings(answer: Json, table: list[Json], by: str) -> tuple[list[Json], int]:
    """The answer's readings, each tag held to the list (class and name together, problem
    classes in the filter, the others in methods); a tag off the list is dropped and counted, a
    reading left with no filter tag is dropped too. The reading's own sentence is each tag's why."""
    known = {(t["group"], t["name"]) for t in table}
    readings: list[Json] = []
    dropped = 0
    for item in (answer.get("readings") or [])[:READINGS]:
        title, why = str(item.get("title", "")).strip(), str(item.get("why", "")).strip()
        kept: dict[str, list[Json]] = {"filter": [], "methods": []}
        for part in kept:
            for tag in item.get(part) or []:
                key = (str(tag.get("group", "")), str(tag.get("name", "")))
                if key not in known or (key[0] in PROBLEM) != (part == "filter"):
                    dropped += 1
                elif all((t["group"], t["name"]) != key for t in kept[part]):
                    kept[part].append({"group": key[0], "name": key[1],
                                       "why": f"{title}: {why}", "by": by})
        if kept["filter"]:
            readings.append({"title": title, "why": why, **kept})
        else:
            dropped += 1
    return readings, dropped


def search_text(text: str, readings: Sequence[Json]) -> str:
    """What the text search is asked: the user's words, then each reading's title and why (user
    2026-12-21). In the test of methods this found the most right competitions in the first ten."""
    return f"{text}. " + " ".join(f"{r['title']}. {r['why']}" for r in readings)


def read_llm(text: str, table: list[Json], complete: Any, by: str) -> tuple[list[Json], int]:
    """Ask ``complete`` (prompt -> JSON text) for the expert's readings; keep the checked ones."""
    import json

    raw = complete(prompt(text, table))
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("the model did not answer in JSON") from None
    return checked_readings(answer, table, by)

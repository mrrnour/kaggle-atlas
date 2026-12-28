"""Ticket 143: the public repo's README (docs/public/README.md, exported as README.md)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# here docs/public/README.md; in the public copy, its README.md
README = next(p for p in (ROOT / "docs" / "public" / "README.md", ROOT / "README.md") if p.exists())

# names the public repo never ships: the study's tools, the secondary sources, the company
NEVER = ["TaeyanG4", "taeyang4", "kaggle-solutions", "kaggle_solutions", "Farid", "Aurora",
         "Datasphere", "Extract", "Replicate", "Run the original", "Meta-study", "meta-study",
         "Studied solution", "make app", "private.db", "kaggle-solution-atlas"]
# user 2026-12-23 ("GitHub first"): the README names the LLM options (Claude, Ollama) of the page
# that make page serves; ticket 143 had left them out when the public page had none


def test_the_public_readme_says_what_the_atlas_is_and_where_it_comes_from() -> None:
    text = README.read_text()
    for fact in ("https://mrrnour.github.io/kaggle-atlas/", "Meta Kaggle", "Apache 2.0",
                 "Not affiliated with", "MIT", "LICENSE", "NOTICE", "Reza Nourzadeh",
                 "reza.nourzadeh@gmail.com", "make setup", "make db", "make insights-public", "make page",
                 "assets/ensembles.gif", "Live demo, no install",
                 "actions/workflows/tests.yml/badge.svg"):
        assert fact in text, fact


def test_the_public_readme_names_no_study_tool_secondary_source_or_company() -> None:
    text = README.read_text()
    assert [name for name in NEVER if name in text] == []

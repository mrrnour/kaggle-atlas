"""Ticket 142: the public repo's build, end to end, on the made-up Meta Kaggle
(tests/fixtures/madeup, written by make_madeup.py): the texts, the rules reading of every
write-up, the database and the public page, through the public CLI alone."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kaggle_atlas import cli, page_parts

MADEUP = Path(__file__).resolve().parent / "fixtures" / "madeup"
MK = MADEUP / "meta_kaggle"


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`make db` and `make insights-public` of the public repo, on the made-up data."""
    tmp = tmp_path_factory.mktemp("public")
    state, rules, build = tmp / "data", tmp / "rules", tmp / "build"
    manifest, reports = tmp / "texts_manifest.csv", tmp / "reports"
    stage = build / "stage.db"
    common = ["--meta-kaggle", str(MK), "--no-embeddings", "--reports", str(reports),
              "--state-dir", str(state), "--manifest", str(manifest)]
    cli.main(["build-db", "--out", str(stage), *common, "--no-gold"])
    cli.main(["texts", "--db", str(stage), "--meta-kaggle", str(MK), "--state-dir", str(state),
              "--manifest", str(manifest), "--reports", str(reports)])
    cli.main(["rules-read", "--texts", str(state), "--state-dir", str(rules), "--every",
              "--manifest", str(manifest)])
    # the public copy has no TaeyanG4: its build is build/recommender.db (here without the gold
    # layer too, for speed), and the one for the gold switch build/recommender.no-gold.db
    for name in ("recommender.db", "recommender.no-gold.db"):
        cli.main(["build-db", "--out", str(build / name), *common, "--texts", str(state),
                  "--rules-dir", str(rules), "--no-gold"])
    cli.main(["insights", "--public", "--db", str(build / "recommender.db"),
              "--out", str(build / "insights.public.html")])
    return build


def _data(page: Path) -> dict:
    return page_parts.read(page)  # ticket 141: with its part files' competitions


def test_the_texts_step_saves_every_made_up_write_up(built: Path) -> None:
    manifest = (built.parent / "texts_manifest.csv").read_text().splitlines()
    assert sum(",writeup," in line for line in manifest) == 9


def test_the_public_build_reads_the_made_up_write_ups_by_rules(built: Path) -> None:
    con = sqlite3.connect(built / "recommender.db")
    competitions = {slug for (slug,) in con.execute("SELECT slug FROM competition")}
    assert {"made-up-churn", "made-up-prices", "made-up-leaves"} <= competitions
    steps = con.execute("SELECT COUNT(*) FROM writeup_step").fetchone()[0]
    assert steps > 0


def test_the_public_page_shows_the_made_up_solutions_and_nothing_else(built: Path) -> None:
    page = built / "insights.public.html"
    data = _data(page)
    assert data["public"] is True and data["user"] == {}
    assert data["calibration"] == {}  # the calibration of your own runs: never public
    assert data["sources"][:2] == ["meta_kaggle", "atlas"]  # and the gold study's switch
    assert not {"kaggle_solutions", "taeyang4"} & set(data["sources"])
    churn = data["competitions"]["made-up-churn"]
    assert churn["title"] == "Made-up Churn: will a subscriber leave?"
    assert [s["team"] for s in churn["solutions"]][:1] == ["Alpha Team"]
    first = {st["name"] for st in churn["solutions"][0]["steps"]}  # LightGBM, target encoding,
    assert {"gradient boosting", "target encoding", "stratified validation",  # 5-fold stratified,
            "averaging models"} <= first  # averaged with XGBoost: as the made-up write-up says
    assert "STUDY.work = " not in page.read_text()  # the study defines it; the page only asks


def test_the_page_names_the_code_commit_and_the_meta_kaggle_date_it_was_built_from(
        built: Path) -> None:  # fmt: skip
    """Ticket 141: the footer of About says which code and which Meta Kaggle made the page."""
    import subprocess

    page = built / "insights.public.html"
    data = _data(page)
    head = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True,
                          text=True, cwd=Path(__file__).parent,
                          check=False).stdout.strip()  # fmt: skip
    assert data["built_from"]["commit"] == head
    assert data["built_from"]["meta_kaggle"] == data["meta_kaggle_as_of"]
    text = page.read_text()
    assert 'id="ab-built"' in text and "D.built_from" in text


def test_the_public_command_line_has_no_option_for_the_secondary_sources() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    cli.add_public(parser.add_subparsers(dest="command"))
    text = " ".join(a.format_help() for a in parser._subparsers._group_actions[0].choices.values())
    assert "--taeyang4" not in text and "--secondary" not in text and "--strategies" not in text


def test_the_public_page_loads_its_competitions_from_its_data_files(built: Path) -> None:
    """Ticket 141: the competitions are in build/insights.public.data/part-NN.js."""
    page = built / "insights.public.html"
    text = page.read_text()
    parts = sorted((built / "insights.public.data").glob("part-*.js"))
    assert parts and '<script src="insights.public.data/part-00.js?v=' in text
    assert "competitions" not in json.loads(page_parts.PAGE_DATA.search(text).group(1))
    assert {"made-up-churn", "made-up-prices", "made-up-leaves"} <= set(
        page_parts.read(page)["competitions"])

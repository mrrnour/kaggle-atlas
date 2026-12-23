"""User 2026-12-23 ("GitHub first"): `make page` gives a clone the published page in seconds, on
this computer, where the LLM options work with no setup: Ollama refuses a page opened from disk
(its Origin is "null") but answers one served from 127.0.0.1. The page and its data files are
copied from the repo's gh-pages branch, and a page built from older code than the clone says so."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

import pytest

from kaggle_atlas import local_page


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name)
    _git(repo, "add", name)
    _git(repo, "commit", "-qm", name)
    return _git(repo, "rev-parse", "--short=7", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str, str]:
    """A clone whose gh-pages holds a page built from its first commit; main has moved on since."""
    repo = tmp_path / "kaggle-atlas"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    first = _commit(repo, "a.txt")
    _git(repo, "checkout", "-q", "--orphan", "gh-pages")
    _git(repo, "rm", "-rqf", ".")
    data = {"title": "Kaggle Solution Atlas", "built_from": {"commit": first, "meta_kaggle": "2026-12-15"}}
    (repo / "index.html").write_text(
        '<!DOCTYPE html><script src="insights.public.data/part-00.js?v=1"></script>'
        f'<script id="data" type="application/json">{json.dumps(data)}</script>')  # fmt: skip
    (repo / "insights.public.data").mkdir()
    (repo / "insights.public.data" / "part-00.js").write_text('ATLAS_PARTS.push(["competitions", {}]);')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "the page")
    _git(repo, "checkout", "-q", "main")
    latest = _commit(repo, "b.txt")
    return repo, first, latest


def test_the_published_page_and_its_data_files_are_copied(repo, tmp_path: Path) -> None:
    clone, first, _ = repo
    out = tmp_path / "page"
    assert local_page.copy(clone, out, ref="gh-pages", fetch=False) == first
    assert (out / "index.html").read_text().startswith("<!DOCTYPE html>")
    assert (out / "insights.public.data" / "part-00.js").exists()
    assert not (clone / "index.html").exists()  # the clone's checkout is left as it is


def test_a_page_from_older_code_says_so(repo) -> None:
    clone, first, latest = repo
    said = local_page.age(clone, first)
    assert first in said and latest in said and "older" in said
    assert local_page.age(clone, latest) == ""  # the same code: nothing to say


def test_no_published_page_is_a_clear_error(tmp_path: Path) -> None:
    clone = tmp_path / "bare"
    clone.mkdir()
    _git(clone, "init", "-q", "-b", "main")
    with pytest.raises(SystemExit, match="gh-pages"):
        local_page.copy(clone, tmp_path / "page", ref="gh-pages", fetch=False)


def test_the_copy_is_served_on_127_0_0_1(repo, tmp_path: Path) -> None:
    clone, _, _ = repo
    out = tmp_path / "page"
    local_page.copy(clone, out, ref="gh-pages", fetch=False)
    server = local_page.serve(out, port=0)
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1"  # never on the network
        local_page.start(server)
        base = f"http://127.0.0.1:{port}/"
        with urllib.request.urlopen(base, timeout=5) as page:
            assert page.status == 200 and b"<!DOCTYPE html>" in page.read()
        with urllib.request.urlopen(base + "insights.public.data/part-00.js?v=1", timeout=5) as part:
            assert part.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_the_public_command_line_has_page() -> None:
    from kaggle_atlas import cli

    with pytest.raises(SystemExit) as done:
        cli.main(["page", "--help"])
    assert done.value.code == 0

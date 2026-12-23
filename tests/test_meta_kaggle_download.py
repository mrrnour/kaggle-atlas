"""Ticket 142: the public copy's `download`: Meta Kaggle's files by the official API."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from kaggle_atlas import meta_kaggle_download as mkd


class _Response(io.BytesIO):
    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _zipped(name: str, body: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(name, body)
    return out.getvalue()


def test_download_fetches_the_missing_files_by_the_api_and_keeps_the_rest(
        tmp_path: Path) -> None:  # fmt: skip
    asked: list[tuple[str, str]] = []
    bodies = {"Teams.csv": b'"Id"\n1\n', "Tags.csv": _zipped("Tags.csv", b'"Id"\n2\n')}

    def opener(request):  # type: ignore[no-untyped-def]
        asked.append((request.full_url, request.get_header("Authorization")))
        return _Response(bodies[request.full_url.rsplit("/", 1)[1]])

    (tmp_path / "Competitions.csv").write_text("kept")
    got = mkd.download(tmp_path, ("Competitions.csv", "Teams.csv", "Tags.csv"),
                       opener=opener, header="Bearer t")  # fmt: skip
    assert got == ["Teams.csv", "Tags.csv"]
    assert asked == [
        ("https://www.kaggle.com/api/v1/datasets/download/kaggle/meta-kaggle/Teams.csv",
         "Bearer t"),
        ("https://www.kaggle.com/api/v1/datasets/download/kaggle/meta-kaggle/Tags.csv",
         "Bearer t")]  # fmt: skip
    assert (tmp_path / "Teams.csv").read_bytes() == b'"Id"\n1\n'
    assert (tmp_path / "Tags.csv").read_bytes() == b'"Id"\n2\n'  # unzipped
    assert (tmp_path / "Competitions.csv").read_text() == "kept"
    assert not list(tmp_path.glob("*.part"))


def test_download_says_how_to_set_up_a_token_when_there_is_none(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Kaggle API token"):
        mkd.download(tmp_path / "mk", ("Teams.csv",), home=tmp_path, env={})


def test_the_public_command_line_downloads_into_the_folder_given(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    from kaggle_atlas import cli

    seen: list[Path] = []
    monkeypatch.setattr(mkd, "download", lambda folder: seen.append(folder) or [])
    cli.main(["download", "--meta-kaggle", str(tmp_path)])
    assert seen == [tmp_path]

"""Meta Kaggle's files, by Kaggle's official API (ticket 142: the public copy's `download`).

Each missing file of the dataset is fetched into its folder, streamed, and unzipped when Kaggle
sends it zipped; a present file is kept, and the old one stays until the new one is whole.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from kaggle_atlas.kaggle_api import NoCredentials, auth_header

API = "https://www.kaggle.com/api/v1"
DATASET = "kaggle/meta-kaggle"
FILES = ("Competitions.csv", "Teams.csv", "Submissions.csv", "ForumTopics.csv", "Forums.csv",
         "ForumMessages.csv", "Tags.csv", "CompetitionTags.csv",
         "TeamMemberships.csv", "Users.csv")  # fmt: skip  # who was on each team (ticket 144)
CHUNK = 1 << 20


def fetch(name: str, folder: Path, header: str, dataset: str = DATASET,
          opener: Callable[..., Any] = urllib.request.urlopen) -> None:  # fmt: skip
    """One file of ``dataset`` into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    part, whole = folder / f"{name}.download.part", folder / f"{name}.part"
    request = urllib.request.Request(f"{API}/datasets/download/{dataset}/{name}",
                                     headers={"Authorization": header})  # fmt: skip
    try:
        with opener(request) as response, part.open("wb") as out:
            while chunk := response.read(CHUNK):
                out.write(chunk)
        if zipfile.is_zipfile(part):
            with zipfile.ZipFile(part) as z:
                members = z.namelist()
                member = name if name in members else members[0]
                with z.open(member) as src, whole.open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
            part.unlink()
        else:
            part.replace(whole)
        whole.replace(folder / name)
    finally:
        part.unlink(missing_ok=True)
        whole.unlink(missing_ok=True)


def download(folder: Path, names: tuple[str, ...] = FILES, dataset: str = DATASET,
             opener: Callable[..., Any] = urllib.request.urlopen, header: str | None = None,
             home: Path | None = None, env: Mapping[str, str] | None = None
             ) -> list[str]:  # fmt: skip
    """Fetch the files of ``names`` missing from ``folder``; the names fetched."""
    missing = [name for name in names if not (folder / name).exists()]
    if missing and header is None:
        try:
            header = auth_header(home, env)
        except NoCredentials as error:
            raise SystemExit(f"{error}. A Kaggle API token is needed to download Meta Kaggle: "
                             "KAGGLE_API_TOKEN, or ~/.kaggle/kaggle.json") from error  # fmt: skip
    for name in missing:
        print(f"downloading {dataset}/{name}", flush=True)
        fetch(name, folder, str(header), dataset, opener)
    return missing

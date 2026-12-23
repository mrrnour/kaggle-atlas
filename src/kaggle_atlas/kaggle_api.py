"""The Kaggle API's credentials (ticket 138: split out of ``data_download``, so the code scan
the database build uses never imports the study's download)."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Mapping
from pathlib import Path


class NoCredentials(ValueError):
    pass


def auth_header(home: Path | None = None, env: Mapping[str, str] | None = None) -> str:
    """The Authorization header for the Kaggle API; NoCredentials when none is set up."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    token = env.get("KAGGLE_API_TOKEN", "").strip()
    if not token and (home / ".kaggle/access_token").is_file():
        token = (home / ".kaggle/access_token").read_text().strip()
    if token:
        return "Bearer " + token
    path = home / ".kaggle/kaggle.json"
    if path.is_file():
        text = path.read_text().strip()
        try:
            pair = json.loads(text)
        except json.JSONDecodeError:
            return "Bearer " + text  # a bare token in kaggle.json
        if pair.get("username") and pair.get("key"):
            raw = f"{pair['username']}:{pair['key']}".encode()
            return "Basic " + base64.b64encode(raw).decode()
    raise NoCredentials("no Kaggle credentials: put a token in ~/.kaggle/access_token "
                        "(kaggle.com → Settings → API → Create New Token)")  # fmt: skip

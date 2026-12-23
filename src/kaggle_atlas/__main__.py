"""Command line: ``python -m kaggle_atlas <command>`` (ticket 138): every command where the
local copy's ``cli_local`` is there, else the public copy's (``cli``)."""

from __future__ import annotations

import importlib.util

from kaggle_atlas import cli

LOCAL = "kaggle_atlas.cli_local"


def main(argv: list[str] | None = None) -> None:
    if importlib.util.find_spec(LOCAL) is not None:
        importlib.import_module(LOCAL).main(argv)
    else:
        cli.main(argv)


if __name__ == "__main__":
    main()

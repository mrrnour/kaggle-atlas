"""`make page` (user 2026-12-23, "GitHub first"): the published page on this computer in seconds,
without building anything. Its page and data files are copied from the repo's gh-pages branch
into build/page and served on 127.0.0.1, where the LLM options work with no setup: Ollama refuses
a page opened from disk (a browser sends its Origin as "null") but answers one from 127.0.0.1. A
page built from other code than the clone's says so: build your own with `make insights-public`."""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kaggle_atlas import page_parts

GH_PAGES = "origin/gh-pages"
OUT = Path("build/page")
PORT = 8765


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)


def copy(repo: Path, out: Path = OUT, ref: str = GH_PAGES, fetch: bool = True) -> str:
    """The page (index.html) and its data files of ``ref``, written to ``out`` (its old copy
    replaced; the checkout untouched); returns the commit of the code it was built from."""
    if fetch:  # offline: the copy last fetched
        _git(repo, "fetch", "-q", "origin", "gh-pages")
    listed = _git(repo, "ls-tree", "-r", "--name-only", ref)
    names = listed.stdout.decode().split() if listed.returncode == 0 else []
    if "index.html" not in names:
        raise SystemExit(f"no published page in {ref}: the repo's gh-pages branch holds it "
                         "(git fetch origin gh-pages), or build your own: make insights-public")  # fmt: skip
    if out.exists():
        shutil.rmtree(out)
    for name in names:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_git(repo, "show", f"{ref}:{name}").stdout)
    built = page_parts.PAGE_DATA.search((out / "index.html").read_text(encoding="utf-8"))
    if built is None:
        return ""
    return str(json.loads(built.group(1)).get("built_from", {}).get("commit", ""))


def age(repo: Path, commit: str) -> str:
    """What to say when the page was built from other code than the clone's; "" when the same."""
    head = _git(repo, "rev-parse", "--short=7", "HEAD").stdout.decode().strip()
    if not commit or not head or head.startswith(commit) or commit.startswith(head):
        return ""
    if _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode == 0:
        return (f"This page was built from older code ({commit}) than this clone ({head}): "
                "make insights-public builds it from yours.")  # fmt: skip
    if _git(repo, "merge-base", "--is-ancestor", "HEAD", commit).returncode == 0:
        return f"This page was built from newer code ({commit}) than this clone ({head}): git pull."
    return f"This page was built from code ({commit}) that this clone ({head}) does not hold."


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 (the stdlib's name)
        pass


def serve(folder: Path, port: int = PORT) -> ThreadingHTTPServer:
    """A server of ``folder`` on 127.0.0.1 (never the network); ``port`` busy: a free one."""
    handler = functools.partial(_Quiet, directory=str(folder))
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError:
        return ThreadingHTTPServer(("127.0.0.1", 0), handler)


def start(server: ThreadingHTTPServer) -> threading.Thread:
    """Serve in the background (the tests); `make page` serves in the foreground."""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def run(repo: Path, out: Path = OUT, port: int = PORT, open_browser: bool = True) -> None:
    """Copy the published page, say its age, serve it and open it, until Ctrl+C."""
    commit = copy(repo, out)
    said = age(repo, commit)
    if said:
        print(said)
    server = serve(out, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"The atlas: {url} (Ctrl+C stops it). Settings → Describe the problem: Claude with your "
          "API key, or Ollama on this computer.")  # fmt: skip
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

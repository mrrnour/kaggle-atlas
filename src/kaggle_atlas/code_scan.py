"""Check the code links of the write-ups, without downloading the code (tickets 51, 105).

For each GitHub repository or gist a write-up links to (``code_fetch.linked_code``: in its text or,
user 2026-12-17, on its Kaggle page), ask
GitHub whether it still exists and what files it holds: the repository's metadata (default
branch, size, last push) and its file tree (paths only), or a gist's file list. Nothing else
is downloaded. A rule says whether the repository holds solution code: at least one Python,
notebook or R file, and not shaped like a library (a package with ``setup.py`` or
``pyproject.toml`` and no notebook and no train, run, main, predict, inference or submission
script).

Requests go one at a time with a pause, through the GitHub API: with the token of the GitHub CLI
when ``gh auth status`` is fine (5,000 requests an hour), otherwise unauthenticated (60 an hour, so
slow) with backoff on the rate limit. Results go to ``code_repo`` (data/public.db; ticket 128); a
repository already scanned is not asked again unless ``refresh`` or its check is over
``RECHECK_DAYS`` old (ticket 106); errors are retried on the next run, and a re-check that fails
keeps the earlier answer. The build reads them into ``solution_code_link``.

Kaggle notebooks (ticket 105) are checked by Kaggle's API metadata only, never downloaded: the
owner's public notebook list (``kernels/list``, by language, so a notebook found says Python or R),
one owner's list asked once per run, with the Kaggle token of the update (``data_download``).
Requests are paused ``KERNEL_PAUSE`` seconds and a rate limit is waited out. Results go to
``kaggle_notebook``, a table of their own: a Kaggle notebook's owner/slug can be a GitHub
repository's owner/name too.

``plan`` is a dry run (``code-scan --dry-run``): the links due and the requests a run would make,
asking nothing.
"""

from __future__ import annotations

import http.client
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kaggle_atlas import state
from kaggle_atlas.code_fetch import TIMEOUT, USER_AGENT, Link

API = "https://api.github.com"
FIELDS = (
    "repo",
    "kind",
    "status",
    "has_solution_code",
    "py",
    "ipynb",
    "r",
    "has_readme",
    "size_kb",
    "commit",
    "branch",
    "last_push",
    "truncated",
    "reason",
    "checked_at",
)
DONE = ("ok", "not found", "empty")  # not asked again unless refresh or RECHECK_DAYS old
RECHECK_DAYS = 30  # ticket 106: a check older than this is made again at the next update
SCRIPT = re.compile(
    r"(^|/)(train|run|main|predict|inference|infer|submission|submit|solution|"
    r"pipeline|ensemble|blend|stack)[\w-]*\.(py|r|ipynb)$",
    re.I,
)
PAUSE = 0.3
KAGGLE_API = "https://www.kaggle.com/api/v1"
KERNEL_PAUSE = 1.0  # seconds between two requests to Kaggle's API
KERNEL_PAGES = 5  # an owner's notebooks asked per language: at most 5 pages of 100
KERNEL_FIELDS = ("repo", "status", "language", "title", "last_run", "reason", "checked_at")
LANGUAGES = (("python", "Python"), ("r", "R"))

Getter = Callable[[str], tuple[int, Any]]
Now = Callable[[], datetime]
Progress = Callable[[str, int, int], None]  # what it does now, done, in all
Opener = Callable[[urllib.request.Request], Any]


def due(row: dict[str, str] | None, now: datetime, refresh: bool = False) -> bool:
    """Whether a link is to be checked (again): never answered, an error, checked more than
    ``RECHECK_DAYS`` ago (ticket 106: a deleted repository loses its ✓), or ``refresh``."""
    if refresh or not row or row.get("status") not in DONE:
        return True
    try:
        when = datetime.fromisoformat(row.get("checked_at") or "")
    except ValueError:
        return True
    when = when if when.tzinfo else when.replace(tzinfo=UTC)
    return (now - when).days >= RECHECK_DAYS


def kept(before: dict[str, str] | None, found: dict[str, str]) -> dict[str, str]:
    """A re-check that failed (network, a server error) keeps the earlier answer; its old
    ``checked_at`` makes the next run try again."""
    if found.get("status") == "error" and before and before.get("status") in DONE:
        return before
    return found


def _now() -> datetime:
    return datetime.now(UTC)


def token() -> str | None:
    """The GitHub CLI's token, when ``gh`` is installed and logged in; None otherwise."""
    try:
        done = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


def getter(auth: str | None) -> Getter:
    """GET an API path: (HTTP status, parsed JSON or None). Waits out a rate limit."""

    def get(path: str) -> tuple[int, Any]:
        headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
        if auth:
            headers["Authorization"] = f"Bearer {auth}"
        for attempt in range(4):
            request = urllib.request.Request(API + path, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                    return response.status, json.loads(response.read() or b"null")
            except urllib.error.HTTPError as error:
                left = error.headers.get("x-ratelimit-remaining")
                if error.code in (403, 429) and left == "0":
                    reset = int(error.headers.get("x-ratelimit-reset") or 0)
                    time.sleep(max(5, min(reset - time.time() + 2, 3600)))
                    continue
                if error.code >= 500 and attempt < 3:
                    time.sleep(3 * 2**attempt)
                    continue
                return error.code, None
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
                ValueError,
            ):  # cut off, or not JSON
                if attempt == 3:
                    return 0, None
                time.sleep(3 * 2**attempt)
        return 0, None

    return get


def solution_shape(paths: list[str]) -> tuple[bool, str, dict[str, int]]:
    """(holds solution code, why, file counts) from a repository's file paths."""
    lower = [p.lower() for p in paths]
    counts = {
        "py": sum(p.endswith(".py") for p in lower),
        "ipynb": sum(p.endswith(".ipynb") for p in lower),
        "r": sum(p.endswith((".r", ".rmd")) for p in lower),
    }
    counts["has_readme"] = int(any(re.search(r"(^|/)readme(\.\w+)?$", p) for p in lower))
    if not counts["py"] + counts["ipynb"] + counts["r"]:
        return False, "no Python, notebook or R file", counts
    packaged = any(p in ("setup.py", "pyproject.toml", "setup.cfg") for p in lower)
    package_dirs = {
        p.split("/")[0] for p in lower if p.count("/") == 1 and p.endswith("/__init__.py")
    }
    scripts = any(SCRIPT.search(p) for p in lower)
    if packaged and package_dirs and not counts["ipynb"] and not scripts:
        return False, "shaped like a library: a package, no notebook or train script", counts
    return True, "code files" + (", a train or submission script" if scripts else ""), counts


def head_commit(repo: str) -> str | None:
    """The commit of a repository's HEAD by ``git ls-remote``; None when it has none, '' when
    git could not tell (the tree is then asked by branch name)."""
    try:
        done = subprocess.run(
            ["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            check=False,
            env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if done.returncode != 0:
        return ""
    line = done.stdout.split()
    return line[0] if line else None


def scan_github(repo: str, get: Getter) -> dict[str, str]:
    status, meta = get(f"/repos/{repo}")
    if status in (404, 451) or (status == 200 and meta is None):
        return {"status": "not found", "reason": f"GitHub answers {status}"}
    if status != 200:
        return {"status": "error", "reason": f"GitHub answers {status or 'nothing'}"}
    branch = meta.get("default_branch") or "HEAD"
    found = {
        "branch": branch,
        "size_kb": str(meta.get("size") or 0),
        "last_push": (meta.get("pushed_at") or "")[:10],
    }
    sha = head_commit(repo)  # git, not the API: no request counted against the rate limit
    if sha is None:
        return {**found, "status": "empty", "reason": "the repository has no commit"}
    status, tree = get(f"/repos/{repo}/git/trees/{sha or branch}?recursive=1")
    if status in (404, 409) and not sha:
        return {**found, "status": "empty", "reason": "the repository has no commit"}
    if status != 200 or not tree:
        return {**found, "commit": sha, "status": "error", "reason": f"no tree ({status})"}
    paths = [t["path"] for t in tree.get("tree", []) if t.get("type") == "blob"]
    has, why, counts = solution_shape(paths)
    return {
        **found,
        "commit": sha,
        "status": "ok" if paths else "empty",
        "has_solution_code": str(int(has)),
        "truncated": str(int(bool(tree.get("truncated")))),
        "reason": why,
        **{k: str(v) for k, v in counts.items()},
    }


def scan_gist(gist: str, get: Getter) -> dict[str, str]:
    status, meta = get(f"/gists/{gist}")
    if status == 404:
        return {"status": "not found", "reason": "GitHub answers 404"}
    if status != 200 or not meta:
        return {"status": "error", "reason": f"GitHub answers {status or 'nothing'}"}
    paths = list((meta.get("files") or {}).keys())
    has, why, counts = solution_shape(paths)
    history = meta.get("history") or [{}]
    return {
        "status": "ok" if paths else "empty",
        "has_solution_code": str(int(has)),
        "reason": why,
        "commit": history[0].get("version", ""),
        "last_push": (meta.get("updated_at") or "")[:10],
        **{k: str(v) for k, v in counts.items()},
    }


def read_scan(where: Path | None = None) -> dict[str, dict[str, str]]:
    """The repositories and gists checked, by repo (``FIELDS``): ``code_repo``'s check columns
    in data/public.db, the check time from data/private.db's ``read_log`` (ticket 128)."""
    if not state.exists(where):
        return {}
    con = state.connect(where)
    try:
        when = state.log_of(con, "repo check")
        return {r["repo"]: {**{k: r.get(k, "") for k in FIELDS}, "status": r["check_status"],
                            "commit": r["commit_id"],
                            "checked_at": when.get(r["repo"], {}).get("read_at", "")}
                for r in state.rows(con, "code_repo") if r["check_status"]}  # fmt: skip
    finally:
        con.close()


def write_scan(rows: dict[str, dict[str, str]], where: Path | None = None) -> None:
    """Save the checks (``read_scan``'s rows)."""
    con = state.connect(where)
    try:
        with con:
            state.write(con, "code_repo", ({
                **{k: r.get(k, "") for k in FIELDS if k not in ("status", "commit", "checked_at")},
                "repo": repo, "check_status": r.get("status", ""), "commit_id": r.get("commit", "")}
                for repo, r in sorted(rows.items())), delete=None)  # fmt: skip
            for repo, r in rows.items():
                state.log(con, "repo check", repo, read_at=r.get("checked_at", ""))
    finally:
        con.close()


def repos_due(links: list[Link], rows: dict[str, dict[str, str]], now: datetime,
              refresh: bool = False) -> list[tuple[str, str]]:  # fmt: skip
    """The GitHub repositories and gists (kind, repo) ``scan_all`` asks about, each once."""
    every = list(dict.fromkeys((link.kind, link.repo) for link in links if link.kind != "kernel"))
    return [(k, r) for k, r in every if due(rows.get(r), now, refresh)]


def kernels_due(links: list[Link], rows: dict[str, dict[str, str]], now: datetime,
                refresh: bool = False) -> list[str]:  # fmt: skip
    """The Kaggle notebooks (owner/slug) ``check_kernels`` asks about, each once."""
    every = list(dict.fromkeys(link.repo for link in links if link.kind == "kernel"))
    return [ref for ref in every if due(rows.get(ref), now, refresh)]


def plan(links: list[Link], where: Path | None = None, refresh: bool = False,
         now: Now = _now) -> dict[str, dict[str, int]]:  # fmt: skip
    """A dry run (user 2026-12-17): what ``scan_all`` and ``check_kernels`` would ask, asking
    nothing and writing nothing. How many links are due, how many of them only a write-up page
    links to (``code_fetch.FOUND_PAGE``), and about how many requests: two GitHub API calls a
    repository (its metadata, its file tree; the commit is asked by git), one a gist; for the
    notebooks, each owner's Python and R lists (one page each, more for an owner of over 100)
    and at most one search a notebook in neither."""
    from kaggle_atlas.code_fetch import FOUND_PAGE

    text = {link.repo.lower() for link in links if link.found != FOUND_PAGE}
    repos = repos_due(links, read_scan(where), now(), refresh)
    kernels = kernels_due(links, read_kernels(where), now(), refresh)
    owners = {ref.split("/", 1)[0].lower() for ref in kernels}
    gists = sum(kind == "gist" for kind, _ in repos)
    return {
        "github": {"due": len(repos), "page": sum(r.lower() not in text for _, r in repos),
                   "gists": gists},
        "kernels": {"due": len(kernels), "page": sum(r.lower() not in text for r in kernels),
                    "owners": len(owners)},
        "requests": {"github": 2 * (len(repos) - gists) + gists,
                     "kaggle": len(LANGUAGES) * len(owners), "kaggle_most": (
                         len(LANGUAGES) * KERNEL_PAGES * len(owners) + len(kernels))},
    }  # fmt: skip


def scan_all(
    links: list[Link],
    where: Path | None = None,
    refresh: bool = False,
    get: Getter | None = None,
    pause: float = PAUSE,
    log: bool = True,
    progress: Progress | None = None,
    now: Now = _now,
) -> dict[str, dict[str, str]]:
    """Scan every linked repository and gist not scanned already, or scanned over
    ``RECHECK_DAYS`` ago (all with ``refresh``; Kaggle notebooks are
    ``check_kernels``'); the file is written every 25 repositories and however the run ends (a
    Stop too), so a stopped run resumes."""
    get = get or getter(token())
    rows = read_scan(where)
    todo = repos_due(links, rows, now(), refresh)
    with _saved(lambda: write_scan(rows, where)):
        for n, (kind, repo) in enumerate(todo, 1):
            if progress:
                progress(f"checking code links: {n:,} of {len(todo):,} GitHub repositories and "
                         "gists", n - 1, len(todo))  # fmt: skip
            result = (
                scan_github(repo, get)
                if kind == "github"
                else scan_gist(repo.removeprefix("gist/"), get)
            )
            rows[repo] = kept(rows.get(repo), {
                "repo": repo,
                "kind": kind,
                **result,
                "checked_at": now().isoformat(timespec="seconds"),
            })  # fmt: skip
            if log:
                print(f"[{n}/{len(todo)}] {repo}: {result['status']}", flush=True)
            if n % 25 == 0:
                write_scan(rows, where)
            time.sleep(pause)
    return rows


# ticket 105: Kaggle notebooks, by Kaggle's metadata only


def kaggle_getter(header: str, opener: Opener | None = None) -> Getter:
    """GET a Kaggle API path (``/kernels/list?...``): (HTTP status, parsed JSON or None). Waits
    out a rate limit (429: its Retry-After, else a minute) and retries a server error."""
    opener = opener or (lambda request: urllib.request.urlopen(request, timeout=TIMEOUT))

    def get(path: str) -> tuple[int, Any]:
        request = urllib.request.Request(
            KAGGLE_API + path, headers={"Authorization": header, "User-Agent": USER_AGENT}
        )
        for attempt in range(4):
            try:
                with opener(request) as response:
                    return int(getattr(response, "status", 200)), json.loads(
                        response.read() or b"null"
                    )
            except urllib.error.HTTPError as error:
                if error.code == 429 and attempt < 3:
                    wait = (error.headers.get("Retry-After") if error.headers else None) or "60"
                    time.sleep(float(wait) if str(wait).isdigit() else 60.0)
                    continue
                if error.code >= 500 and attempt < 3:
                    time.sleep(3 * 2**attempt)
                    continue
                return error.code, None
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                    ValueError):  # fmt: skip
                if attempt == 3:
                    return 0, None
                time.sleep(3 * 2**attempt)
        return 0, None

    return get


def _owner_list(owner: str, language: str, get: Getter) -> tuple[int, dict[str, Any], bool]:
    """An owner's public notebooks in one language: (status, ref -> item, the whole list)."""
    found: dict[str, Any] = {}
    for page in range(1, KERNEL_PAGES + 1):
        status, items = get(f"/kernels/list?user={urllib.parse.quote(owner)}"
                            f"&language={language}&pageSize=100&page={page}")  # fmt: skip
        if status != 200 or not isinstance(items, list):
            return status or 0, found, False
        found.update({str(i.get("ref", "")).lower(): i for i in items if isinstance(i, dict)})
        if len(items) < 100:
            return 200, found, True
    return 200, found, False


def check_kernel(ref: str, get: Getter, lists: dict[tuple[str, str], Any]) -> dict[str, str]:
    """One notebook: public (and its language), not found, or an error. ``lists`` keeps each
    owner's lists for the run, so an owner is asked once for all their notebooks."""
    owner, slug = ref.split("/", 1)
    whole = True
    for language, said in LANGUAGES:
        key = (owner.lower(), language)
        if key not in lists:
            lists[key] = _owner_list(owner, language, get)
        status, found, complete = lists[key]
        if status != 200:
            return {"status": "error", "reason": f"Kaggle answers {status or 'nothing'}"}
        item = found.get(ref.lower())
        if item is not None:
            return _found(item, said)
        whole = whole and complete
    # in no list of Python or R: another language, or an owner with too many notebooks to list
    words = urllib.parse.quote(slug.replace("-", " "))
    status, items = get(f"/kernels/list?user={urllib.parse.quote(owner)}&search={words}"
                        "&pageSize=100")  # fmt: skip
    if status != 200 or not isinstance(items, list):
        return {"status": "error", "reason": f"Kaggle answers {status or 'nothing'}"}
    item = next((i for i in items if str(i.get("ref", "")).lower() == ref.lower()), None)
    if item is not None:
        return _found(item, "")
    looked = "" if whole else f" (the first {KERNEL_PAGES * 100} per language, and Kaggle's search)"
    return {"status": "not found", "reason": "not among the owner's public notebooks" + looked}


def _found(item: dict[str, Any], language: str) -> dict[str, str]:
    if item.get("isPrivate"):
        return {"status": "not found", "reason": "private"}
    return {"status": "ok", "language": language, "title": str(item.get("title") or ""),
            "last_run": str(item.get("lastRunTime") or "")[:10],
            "reason": f"public {language} notebook".replace("  ", " ")}  # fmt: skip


def read_kernels(where: Path | None = None) -> dict[str, dict[str, str]]:
    """The Kaggle notebooks checked, by owner/slug (``KERNEL_FIELDS``, the slug as ``repo``):
    ``kaggle_notebook`` in data/public.db, the check time from data/private.db's ``read_log``."""
    if not state.exists(where):
        return {}
    con = state.connect(where)
    try:
        when = state.log_of(con, "notebook check")
        return {r["notebook"]: {**{k: r.get(k, "") for k in KERNEL_FIELDS}, "repo": r["notebook"],
                                "checked_at": when.get(r["notebook"], {}).get("read_at", "")}
                for r in state.rows(con, "kaggle_notebook")}  # fmt: skip
    finally:
        con.close()


def write_kernels(rows: dict[str, dict[str, str]], where: Path | None = None) -> None:
    """Save the notebook checks (``read_kernels``'s rows)."""
    con = state.connect(where)
    try:
        with con:
            state.write(con, "kaggle_notebook", ({**r, "notebook": ref}
                                                 for ref, r in sorted(rows.items())))  # fmt: skip
            for ref, r in rows.items():
                state.log(con, "notebook check", ref, read_at=r.get("checked_at", ""))
    finally:
        con.close()


@contextmanager
def _saved(write: Callable[[], None]) -> Iterator[None]:
    """Write the results however the run ends (a Stop too), so the next run resumes."""
    try:
        yield
    finally:
        write()


def check_kernels(links: list[Link], where: Path | None = None, refresh: bool = False,
                  get: Getter | None = None, pause: float = KERNEL_PAUSE,
                  progress: Progress | None = None, log: bool = False, now: Now = _now
                  ) -> dict[str, dict[str, str]]:  # fmt: skip
    """Check every linked Kaggle notebook not checked already, or checked over ``RECHECK_DAYS``
    ago (all with ``refresh``); written every 25 and at the end (a Stop too), so a stopped run
    resumes."""
    if get is None:
        from kaggle_atlas.kaggle_api import auth_header

        get = kaggle_getter(auth_header())
    asked = get

    def paced(path: str) -> tuple[int, Any]:
        answer = asked(path)
        time.sleep(pause)
        return answer

    rows = read_kernels(where)
    todo = kernels_due(links, rows, now(), refresh)
    lists: dict[tuple[str, str], Any] = {}
    with _saved(lambda: write_kernels(rows, where)):
        for n, ref in enumerate(todo, 1):
            if progress:
                progress(f"checking code links: {n:,} of {len(todo):,} Kaggle notebooks", n - 1,
                         len(todo))  # fmt: skip
            result = check_kernel(ref, paced if pause else get, lists)
            stamp = now().isoformat(timespec="seconds")
            fresh = {**dict.fromkeys(KERNEL_FIELDS, ""), "repo": ref, **result, "checked_at": stamp}
            rows[ref] = kept(rows.get(ref), fresh)
            if log:
                print(f"[{n}/{len(todo)}] {ref}: {result['status']}", flush=True)
            if n % 25 == 0:
                write_kernels(rows, where)
    return rows


def checks(where: Path | None = None) -> dict[str, dict[str, str]]:
    """What the checks found, for the build: the repositories' checks by repository, and the
    notebooks' by ``scan_key`` in the same terms (a public notebook holds solution code)."""
    found = read_scan(where)
    for ref, row in read_kernels(where).items():
        found[scan_key("kernel", ref)] = {
            "repo": ref, "kind": "kernel", "status": row.get("status", ""),
            "has_solution_code": "1" if row.get("status") == "ok" else "",
            "last_push": row.get("last_run", ""), "reason": row.get("reason", ""),
            "checked_at": row.get("checked_at", "")}  # fmt: skip
    return found


def scan_key(kind: str, repo: str) -> str:
    """A link's key in ``checks``: a notebook's owner/slug may also be a GitHub owner/name."""
    return f"kernel:{repo}" if kind == "kernel" else repo

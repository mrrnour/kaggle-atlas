"""Find and fetch the code a write-up links to (ticket 51); no LLM.

Some write-ups are only a link to the team's code ("Our solution with the documentation is
uploaded here: https://github.com/diefimov/santander_2016"). ``linked_code`` finds the links in
the saved write-ups by fixed rules and keeps a team's own repository, not a library it used: a
repository linked from one competition only, not owned by a library's organisation, whose name
or the words before the link say it is code or a solution. A link into a folder of a
repository keeps that folder.

User 2026-12-17 ("count page links as code links"): the Kaggle notebooks, GitHub repositories and
gists the write-up's Kaggle page links to (ticket 124's ``writeup_link``) are code links too,
after the text's (a link in both is the text's), with the same library rules; each ``Link`` says
where it was found (``FOUND_TEXT``, ``FOUND_PAGE``). Datasets and models there stay on the card.

The build does not download code: ``kaggle_atlas.code_scan`` only checks each link. Code is
fetched on demand, one solution at a time (``python -m kaggle_atlas code <solution>``, or the
app's "Read its GitHub code"): ``fetch_github`` downloads GitHub's codeload tarball of the
default branch, ``fetch_gist`` clones a gist, and both keep only code and docs (.py, .ipynb,
.R, .md) under size caps, in ``data/code/<owner>__<repo>/`` (git-ignored, untrusted: links and
paths outside the folder are skipped). ``code_repo`` in data/public.db records each one's url,
status, commit and licence, data/private.db's ``read_log`` its fetch time. Only facts and short
quotes read from the code go into the database; the code stays in data/.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from kaggle_atlas import state
from kaggle_atlas.texts import saved_texts

KEEP = (".py", ".ipynb", ".r", ".md", ".rmd")
LICENCE_FILES = re.compile(r"^(licen[cs]e|copying)(\.\w+)?$", re.IGNORECASE)
FILE_CAP = 2 * 1024 * 1024  # one kept file
REPO_CAP = 50 * 1024 * 1024  # all kept files of a repository
DOWNLOAD_CAP = 200 * 1024 * 1024  # the tarball itself
USER_AGENT = "kaggle-atlas-code-fetch/1"
TIMEOUT = 60
TRIES = 3
FIELDS = ("repo", "url", "status", "commit", "fetched_at", "licence", "files", "bytes")

GITHUB = re.compile(r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w-]+(?:\.[\w-]+)*)", re.I)
GIST = re.compile(r"https?://gist\.github\.com/(?:[\w.-]+/)?([0-9a-f]{8,})", re.I)
KERNEL = re.compile(
    r"https?://(?:www\.)?kaggle\.com/(?:code/([\w-]+)/|([\w-]+)/kernels?/)"
    r"([\w-]+)",
    re.I,
)
NOT_A_REPO = {"topics", "orgs", "features", "marketplace", "settings", "sponsors", "about"}
# owners of libraries and frameworks: a link to them names a tool, not a team's solution
LIBRARY_OWNERS = {
    "pandas-dev",
    "numpy",
    "scipy",
    "scikit-learn",
    "pytorch",
    "tensorflow",
    "keras-team",
    "huggingface",
    "facebookresearch",
    "google-research",
    "google",
    "microsoft",
    "openai",
    "dmlc",
    "catboost",
    "lightning-ai",
    "pytorchlightning",
    "open-mmlab",
    "nvidia",
    "apache",
    "rapidsai",
    "optuna",
    "ultralytics",
    "albumentations-team",
    "albu",
    "rwightman",
    "qubvel",
    "allenai",
    "explosion",
    "deepmind",
    "google-deepmind",
    "meta-llama",
    "vllm-project",
    "unslothai",
    "kaggle",
    "lucidrains",
    "timm",
    "mlfoundations",
    "jax-ml",
}
CODE_WORDS = re.compile(
    r"\b(our|my|code|codes|solution|source|repo|repository|implementation|"
    r"uploaded|published|available|github|here)\b",
    re.I,
)
SOLUTION_NAME = re.compile(r"kaggle|solution|place|competition|challenge|\d{4}", re.I)
NOT_KERNEL_OWNERS = {"competitions", "c", "discussion", "datasets", "code"}
# where a code link was found: the write-up's text, or its Kaggle page's links (ticket 124)
FOUND_TEXT, FOUND_PAGE = "write-up", "write-up page"
BEFORE = 80  # characters before a link read for CODE_WORDS


@dataclass(frozen=True)
class Link:
    """A link from a team's write-up to code."""

    team_id: int
    competition: str
    rank: int | None
    kind: str  # github, gist or kernel
    repo: str  # owner/name (a gist: gist/<id>; a kernel: owner/slug)
    url: str
    subdir: str = ""  # the folder of the repository the link points into, if any
    found: str = FOUND_TEXT  # where: the write-up's text or its page's links (FOUND_PAGE)

    @property
    def folder(self) -> str:
        return self.repo.replace("/", "__")


def subfolder(text: str, repo: str) -> str:
    """The folder of ``repo`` a link in ``text`` points into (``/tree/<branch>/<folder>``;
    a link to a file: its folder), or '' for the whole repository."""
    pattern = rf"github\.com/{re.escape(repo)}/(tree|blob)/[^/\s]+/([^\s)\]>\"'#?]+)"
    for match in re.finditer(pattern, text, re.IGNORECASE):
        kind, path = match[1], str(match[2]).strip("/")
        if kind == "blob":
            path = path.rsplit("/", 1)[0] if "/" in path else ""
        if path and ".." not in path.split("/"):
            return path
    return ""


def _repo_name(owner: str, name: str) -> str:
    return f"{owner}/{re.sub(r'(?i)\.git$', '', name)}"


def own_code(text: str, competition: str) -> list[tuple[str, str]]:
    """The GitHub repositories (owner/name, url) a write-up links to whose name or the words
    before the link say they are the team's code; the caller drops libraries by how many
    competitions link them."""
    found: dict[str, str] = {}
    words = {w for w in competition.lower().split("-") if len(w) > 3}
    for match in GITHUB.finditer(text):
        if match[1].lower() in NOT_A_REPO or match[1].lower() in LIBRARY_OWNERS:
            continue
        repo = _repo_name(match[1], match[2])
        name = repo.split("/")[1].lower()
        before = text[max(0, match.start() - BEFORE) : match.start()]
        if SOLUTION_NAME.search(name) or any(w in name for w in words) or CODE_WORDS.search(before):
            found.setdefault(repo, f"https://github.com/{repo}")
    return list(found.items())


def page_code(url: str) -> tuple[str, str, str, str] | None:
    """A link on a write-up's Kaggle page as code (user 2026-12-17): (kind, repo, url, subdir)
    for a Kaggle notebook, a GitHub repository or a gist, the url as the text's links have it;
    None for a dataset, a model, another page, or a repository of a library's owner."""
    gist = GIST.match(url)
    if gist:
        return "gist", f"gist/{gist[1]}", f"https://gist.github.com/{gist[1]}", ""
    kernel = KERNEL.match(url)
    if kernel:
        owner = kernel[1] or kernel[2]
        if owner.lower() in NOT_KERNEL_OWNERS:
            return None
        slug = kernel[3]
        return "kernel", f"{owner}/{slug}", f"https://www.kaggle.com/code/{owner}/{slug}", ""
    github = GITHUB.match(url)
    if not github or github[1].lower() in NOT_A_REPO | LIBRARY_OWNERS:
        return None
    repo = _repo_name(github[1], github[2])
    return "github", repo, f"https://github.com/{repo}", subfolder(url, repo)


def page_links(where: Path | None = None) -> dict[int, list[tuple[str, str, str, str, str]]]:
    """Each team's code links on its write-up page (ticket 124's ``writeup_link`` in
    data/public.db): (kind, repo, url, subdir, title), in the page's order, each repo once."""
    found: dict[int, list[tuple[str, str, str, str, str]]] = defaultdict(list)
    if not state.exists(where):
        return found
    for row in state.read("writeup_link", where):
        team = row["solution_id"].removeprefix("meta-kaggle-team-")
        code = page_code(row["url"])
        if not team.isdigit() or code is None:
            continue
        if all(code[1].lower() != x[1].lower() for x in found[int(team)]):
            found[int(team)].append((*code, row.get("title") or ""))
    return found


def linked_code(texts: Path | None, manifest: Path) -> list[Link]:
    """Every link from a saved write-up to a team's own code, in manifest order, then the code
    links on the write-up pages (``page_links``; ``texts`` is the state folder of both)."""
    rows = [r for r in csv.DictReader(manifest.open(newline="")) if r["kind"] == "writeup"]
    competitions: dict[str, set[str]] = defaultdict(set)
    candidates: list[tuple[dict[str, str], str, str, str, str, str]] = []
    with saved_texts(texts) as read:
        found = [(row, read(row["path"])) for row in rows if row.get("team_id")]
    for row, text in found:
        if text is None:
            continue
        for match in GITHUB.finditer(text):
            competitions[_repo_name(match[1], match[2]).lower()].add(row["competition"])
        for repo, url in own_code(text, row["competition"]):
            candidates.append((row, "github", repo, url, subfolder(text, repo), FOUND_TEXT))
        for gist in dict.fromkeys(GIST.findall(text)):
            candidates.append((row, "gist", f"gist/{gist}", f"https://gist.github.com/{gist}", "",
                               FOUND_TEXT))  # fmt: skip
        for new, old, slug in dict.fromkeys(KERNEL.findall(text)):
            owner = new or old
            if owner.lower() not in NOT_KERNEL_OWNERS:
                candidates.append((row, "kernel", f"{owner}/{slug}",
                                   f"https://www.kaggle.com/code/{owner}/{slug}", "", FOUND_TEXT))
    first: dict[int, dict[str, str]] = {}  # a team's first write-up: its page's links are its
    for row, _ in found:
        first.setdefault(int(row["team_id"]), row)
    for team, on_page in page_links(texts).items():
        row = first.get(team)
        if row is None:
            continue
        for kind, repo, url, sub, _title in on_page:
            if kind == "github":
                competitions[repo.lower()].add(row["competition"])
            candidates.append((row, kind, repo, url, sub, FOUND_PAGE))
    links, seen = [], set()
    for row, kind, repo, url, sub, where in candidates:
        if kind == "github" and len(competitions[repo.lower()]) > 1:
            continue  # linked from several competitions: a library, not a team's solution
        key = (int(row["team_id"]), repo.lower())
        if key in seen:
            continue
        seen.add(key)
        rank = int(row["rank"]) if (row.get("rank") or "").isdigit() else None
        links.append(Link(int(row["team_id"]), row["competition"], rank, kind, repo, url, sub,
                          where))  # fmt: skip
    return links


def read_manifest(where: Path | None = None) -> dict[str, dict[str, str]]:
    """The repositories fetched, by repo (``FIELDS``): ``code_repo``'s fetch columns in
    data/public.db, the fetch time from data/private.db's ``read_log`` (ticket 128)."""
    if not state.exists(where):
        return {}
    con = state.connect(where)
    try:
        when = state.log_of(con, "repo fetch")
        return {r["repo"]: {"repo": r["repo"], "url": r["url"], "status": r["fetch_status"],
                            "commit": r["fetched_commit"],
                            "fetched_at": when.get(r["repo"], {}).get("read_at", ""),
                            "licence": r["licence"], "files": r["files"], "bytes": r["bytes"]}
                for r in state.rows(con, "code_repo") if r["fetch_status"]}  # fmt: skip
    finally:
        con.close()


def write_manifest(rows: dict[str, dict[str, str]], where: Path | None = None) -> None:
    """Save the repositories fetched (``read_manifest``'s rows)."""
    con = state.connect(where)
    try:
        with con:
            state.write(con, "code_repo", ({
                "repo": repo, "url": r.get("url", ""), "fetch_status": r.get("status", ""),
                "fetched_commit": r.get("commit", ""), "licence": r.get("licence", ""),
                "files": r.get("files", ""), "bytes": r.get("bytes", "")}
                for repo, r in sorted(rows.items())), delete=None)  # fmt: skip
            for repo, r in rows.items():
                state.log(con, "repo fetch", repo, read_at=r.get("fetched_at") or state.now())
    finally:
        con.close()


def licence_of(text: str) -> str:
    """The licence a LICENSE file names, by its first words; 'other' when none is recognised."""
    head = text[:2000]
    for name, pattern in (
        ("MIT", r"\bMIT License\b|Permission is hereby granted, free of charge"),
        ("Apache-2.0", r"Apache License"),
        (
            "GPL-3.0",
            r"GNU GENERAL PUBLIC"
            r" LICENSE\s+Version 3",
        ),
        ("GPL-2.0", r"GNU GENERAL PUBLIC LICENSE\s+Version 2"),
        ("BSD", r"\bBSD\b|Redistribution and use in source and binary"),
        ("CC", r"Creative Commons"),
        ("Unlicense", r"unlicense\.org"),
    ):
        if re.search(pattern, head, re.IGNORECASE):
            return name
    return "other"


def _safe(name: str) -> str | None:
    """A tar member's path inside its top folder, or None when it would leave the folder."""
    parts = Path(name).parts[1:]  # drop the archive's top folder (<repo>-<sha>)
    if not parts or any(p in ("..", "") or p.startswith("/") for p in parts):
        return None
    return "/".join(parts)


def extract(archive: bytes, target: Path) -> tuple[str, str, int, int]:
    """Keep the code and docs of a codeload tarball in ``target``: (commit, licence, files,
    bytes). Links, devices and paths outside the folder are skipped."""
    commit, licence, files, total = "", "none found", 0, 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        commit = str(tar.pax_headers.get("comment", ""))
        for member in tar:
            if not member.isfile():
                continue
            inside = _safe(member.name)
            if inside is None:
                continue
            base = inside.rsplit("/", 1)[-1]
            is_licence = LICENCE_FILES.match(base) is not None and "/" not in inside
            if not (is_licence or inside.lower().endswith(KEEP)):
                continue
            if member.size > FILE_CAP or total + member.size > REPO_CAP:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            data = handle.read()
            if is_licence:
                licence = licence_of(data.decode("utf-8", "replace"))
                continue
            out = target / inside
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            files, total = files + 1, total + len(data)
    return commit, licence, files, total


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        data: bytes = response.read(DOWNLOAD_CAP + 1)
    if len(data) > DOWNLOAD_CAP:
        raise ValueError("too big")
    return data


def fetch_github(repo: str, target: Path) -> dict[str, str]:
    url = f"https://codeload.github.com/{repo}/tar.gz/HEAD"
    for attempt in range(TRIES):
        try:
            data = _download(url)
            break
        except urllib.error.HTTPError as error:
            if error.code in (404, 451):
                return {"status": "not found"}
            if attempt == TRIES - 1:
                return {"status": f"http {error.code}"}
        except ValueError:
            return {"status": "too big"}
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            if attempt == TRIES - 1:
                return {"status": f"error: {type(error).__name__}"}
        time.sleep(2**attempt * 3)
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    commit, licence, files, total = extract(data, target)
    return {
        "status": "ok",
        "commit": commit,
        "licence": licence,
        "files": str(files),
        "bytes": str(total),
    }


def fetch_gist(gist: str, target: Path) -> dict[str, str]:
    shutil.rmtree(target, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "g"
        done = subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                f"https://gist.github.com/{gist}.git",
                str(clone),
            ],
            capture_output=True,
            timeout=TIMEOUT,
            check=False,
            env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin:/bin"},
        )
        if done.returncode != 0:
            return {"status": "not found"}
        commit = subprocess.run(
            ["git", "-C", str(clone), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        files = total = 0
        for path in clone.iterdir():
            if (
                path.is_file()
                and path.name.lower().endswith(KEEP)
                and path.stat().st_size <= FILE_CAP
            ):
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target / path.name)
                files, total = files + 1, total + path.stat().st_size
    return {
        "status": "ok",
        "commit": commit,
        "licence": "gist (none stated)",
        "files": str(files),
        "bytes": str(total),
    }

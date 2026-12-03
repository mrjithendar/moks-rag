"""Index GitHub repositories' documents into rag-api's `github_repos` collection.

    python -m rag_api.repo_index        (CronJob repo-index, deploy/k8s/repo-index/repo-index.yaml)

What it indexes (the JSON config in REPO_INDEX_CONFIG, ConfigMap repo-index; README "Indexing the
GitHub repositories"):
- every repository of each org in `orgs` that is not archived, plus `extra_repos` ("owner/name"),
  minus `exclude_repos`; a new repository is picked up by the next run without any change here;
- in each, the files of the default branch that match an `include` glob and no `exclude` glob. A
  glob applies to every repository, or to one when written "owner/name:glob". `**/` matches any
  number of directories (none included), `*` anything but "/".

How: one listing call to the GitHub API per org (per extra repository). Then, per repository, only
what changed (incremental, the default): the default branch's file list with each file's git blob id
(one API call: git/trees, recursive) against the blob_sha rag-api holds for each document (one call:
POST /documents/list with fields). A file whose blob id matches is not downloaded or sent; a
repository where nothing changed is not downloaded at all. Otherwise the default branch comes as one
tarball from codeload.github.com (not counted against the API's rate limit) and only the new and
changed files are sent. Every file is sent instead (the way it always was) with `"full": true` in
the config or REPO_INDEX_FULL=true, and by itself when rag-api cannot return the blob ids or GitHub
cut a very large repository's file list short. GITHUB_TOKEN, when set, is sent to the API only (60
calls an hour without it, shared by the cluster's address).

A file rag-api refuses (no text in it, empty) is never stored, so each run sends it again until it
changes or an `exclude` glob covers it: the log has a `repo_index_file_rejected` for each.

Each file is one rag-api document, sent one at a time and waited for (an ingest takes as long as
bge-m3 needs; rag-api makes a resend wait for the first one, so nothing is embedded twice):
- doc_id "owner/name/path"; title "name · path"; source and metadata `url` the file on GitHub
  (default branch); metadata `repo`, `path`, `branch`, `blob_sha` (git's id of the file's content);
- text files (`TEXT_EXTENSIONS`) go as JSON text; any other included file (PDF, DOCX, PPTX ...) as
  an upload, which rag-api converts with docling-serve. Nothing in a document changes unless the
  file does, so rag-api answers "unchanged" without embedding.

Documents indexed by hand in the Docling Playground (metadata `indexed_via: "playground"`, same
doc_id) keep their conversion while the file's blob is unchanged, whatever the globs and
max_file_bytes say. When the file changes it is converted again the usual way; one the globs do not
match stays marked, so later runs keep it fresh instead of deleting it.

Afterwards, documents the run no longer found are deleted: files removed or newly excluded in a
repository that was read completely, and every document of a repository that is gone (deleted,
archived, excluded). Nothing is deleted when listing a GitHub org failed, or when a repository's
tarball could not be read.

Exit status 1 when anything failed (the Job shows it), 0 otherwise; rag-api refusing one file (422:
no text, a chunk too long) is logged and counted as rejected, not failed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import mimetypes
import os
import re
import sys
import tarfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from rag_api.logs import emit

logger = logging.getLogger("rag_api.repo_index")

COLLECTION = "github_repos"
SERVICE = "repo-indexer"
# Metadata `indexed_via` of a document indexed by hand in the Docling Playground.
PLAYGROUND = "playground"
TEXT_EXTENSIONS = frozenset({".md", ".mdx", ".markdown", ".rst", ".txt", ".adoc"})
GITHUB_API = "https://api.github.com"
CODELOAD = "https://codeload.github.com"
GITHUB_CONNECT_RETRIES = 2
GITHUB_TIMEOUT = httpx.Timeout(60.0, connect=20.0)
GITHUB_ATTEMPTS = 3
GITHUB_RETRY_BACKOFF_S = 1.0
_RETRYABLE_GITHUB_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


# --- configuration --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    orgs: tuple[str, ...] = ()
    extra_repos: tuple[str, ...] = ()
    exclude_repos: frozenset[str] = frozenset()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_file_bytes: int | None = None
    full: bool = False  # send every file, as before incremental runs (README "Indexing ...")

    @classmethod
    def from_json(cls, raw: str) -> Config:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("the config must be a JSON object")
        max_bytes = data.get("max_file_bytes")
        if max_bytes is not None and (not isinstance(max_bytes, int) or max_bytes < 1):
            raise ValueError("max_file_bytes must be a positive integer or null (no limit)")
        full = data.get("full", False)
        if not isinstance(full, bool):
            raise ValueError("full must be true or false")
        cfg = cls(
            orgs=tuple(_strings(data, "orgs")),
            extra_repos=tuple(_strings(data, "extra_repos")),
            exclude_repos=frozenset(r.lower() for r in _strings(data, "exclude_repos")),
            include=tuple(_strings(data, "include")),
            exclude=tuple(_strings(data, "exclude")),
            max_file_bytes=max_bytes,
            full=full,
        )
        for repo in cfg.extra_repos:
            if repo.count("/") != 1:
                raise ValueError(f"extra_repos entry {repo!r} is not owner/name")
        if not cfg.orgs and not cfg.extra_repos:
            raise ValueError("the config names no orgs and no extra_repos: nothing to index")
        if not cfg.include:
            raise ValueError("the config has no include globs: nothing to index")
        return cfg


def _strings(data: dict[str, Any], key: str) -> list[str]:
    value = data.get(key) or []
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ValueError(f"{key} must be a list of non-empty strings")
    return [v.strip() for v in value]


def glob_regex(pattern: str) -> re.Pattern[str]:
    """A path glob as a regex: `**/` any number of directories (none included), `**` anything,
    `*` anything but "/", `?` one character but "/"."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE)


@dataclass
class Matcher:
    """Which files of one repository are indexed."""

    include: list[re.Pattern[str]]
    exclude: list[re.Pattern[str]]

    @classmethod
    def for_repo(cls, cfg: Config, repo: str) -> Matcher:
        def scoped(globs: Iterable[str]) -> list[re.Pattern[str]]:
            out: list[re.Pattern[str]] = []
            for g in globs:
                scope, sep, rest = g.partition(":")
                if sep and "/" in scope and not scope.startswith(("*", "/")):
                    if scope.lower() == repo.lower():
                        out.append(glob_regex(rest))
                else:
                    out.append(glob_regex(g))
            return out

        return cls(include=scoped(cfg.include), exclude=scoped(cfg.exclude))

    def wants(self, path: str) -> bool:
        return any(p.match(path) for p in self.include) and not any(
            p.match(path) for p in self.exclude
        )


# --- GitHub ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Repo:
    full_name: str  # owner/name
    branch: str
    private: bool = False
    description: str = ""

    @property
    def name(self) -> str:
        return self.full_name.split("/", 1)[1]


class GitHubError(Exception):
    def __init__(self, message: str, status: int | None = None, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.status = status  # GitHub's HTTP status; None when it did not answer
        self.rate_limited = rate_limited


class GitHub:
    def __init__(
        self,
        client: httpx.Client,
        token: str | None,
        *,
        attempts: int = GITHUB_ATTEMPTS,
        retry_backoff_s: float = GITHUB_RETRY_BACKOFF_S,
    ) -> None:
        self._client = client
        self._attempts = max(1, attempts)
        self._retry_backoff_s = retry_backoff_s
        self._api_headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        }

    def _sleep_before_retry(self, url: str, attempt: int, exc: Exception) -> None:
        delay = self._retry_backoff_s * attempt
        emit(
            logger,
            "repo_index_github_retry",
            level=logging.WARNING,
            url=url,
            attempt=attempt,
            max_attempts=self._attempts,
            delay_s=delay,
            error=f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__,
        )
        if delay > 0:
            time.sleep(delay)

    def _get_json(self, url: str) -> tuple[Any, httpx.Response]:
        for attempt in range(1, self._attempts + 1):
            try:
                resp = self._client.get(url, headers=self._api_headers)
                break
            except _RETRYABLE_GITHUB_ERRORS as exc:
                if attempt < self._attempts:
                    self._sleep_before_retry(url, attempt, exc)
                    continue
                raise GitHubError(f"{url}: {type(exc).__name__}") from exc
            except httpx.HTTPError as exc:
                raise GitHubError(f"{url}: {type(exc).__name__}") from exc
        if resp.status_code != 200:
            raise self._error(url, resp)
        return resp.json(), resp

    @staticmethod
    def _error(url: str, resp: httpx.Response) -> GitHubError:
        limited = resp.status_code in (403, 429) and (
            resp.headers.get("x-ratelimit-remaining") == "0" or "retry-after" in resp.headers
        )
        hint = " (API rate limit; set GITHUB_TOKEN)" if limited else ""
        return GitHubError(f"{url}: HTTP {resp.status_code}{hint}", resp.status_code, limited)

    def org_repos(self, org: str) -> list[dict[str, Any]]:
        url: str | None = f"{GITHUB_API}/orgs/{quote(org)}/repos?per_page=100&type=all"
        repos: list[dict[str, Any]] = []
        while url:
            page, resp = self._get_json(url)
            if not isinstance(page, list):
                raise GitHubError(f"{url}: not a list of repositories")
            repos.extend(page)
            url = resp.links.get("next", {}).get("url")
        return repos

    def repo(self, full_name: str) -> dict[str, Any]:
        data, _ = self._get_json(f"{GITHUB_API}/repos/{full_name}")
        if not isinstance(data, dict):
            raise GitHubError(f"{full_name}: not a repository")
        return data

    def tree(self, repo: Repo) -> dict[str, tuple[str, int]] | None:
        """path -> (git blob id, size) of every regular file of the default branch: one API call,
        nothing downloaded. None when GitHub cut the list short (`truncated`, very large
        repositories): their files are then read from the tarball."""
        branch = quote(repo.branch, safe="")
        data, _ = self._get_json(
            f"{GITHUB_API}/repos/{repo.full_name}/git/trees/{branch}?recursive=1"
        )
        if not isinstance(data, dict) or not isinstance(data.get("tree"), list):
            raise GitHubError(f"{repo.full_name}: not a git tree")
        if data.get("truncated"):
            return None
        return {
            str(e["path"]): (str(e["sha"]), int(e.get("size") or 0))
            for e in data["tree"]
            if e.get("type") == "blob" and e.get("mode") in ("100644", "100755")
        }

    def files(
        self,
        repo: Repo,
        wants: Matcher,
        max_bytes: int | None,
        always: frozenset[str] = frozenset(),
        only: frozenset[str] | None = None,
    ) -> Iterator[tuple[str, bytes]]:
        """(path, content) of each wanted regular file of the default branch, from one tarball
        streamed from codeload (nothing written to disk). Paths in `always` are yielded whatever
        the globs and max_bytes say; with `only`, nothing else is."""
        url = f"{CODELOAD}/{repo.full_name}/tar.gz/{quote(repo.branch, safe='')}"
        for attempt in range(1, self._attempts + 1):
            collected: list[tuple[str, bytes]] = []
            try:
                with self._client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        raise GitHubError(f"{url}: HTTP {resp.status_code}")
                    stream = io.BufferedReader(_ByteStream(resp.iter_bytes()))
                    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                        for member in tar:
                            if not member.isfile():
                                continue
                            _, _, path = member.name.partition("/")  # "<name>-<branch>/<path>"
                            if not path or not (path in always or wants.wants(path)):
                                continue
                            if only is not None and path not in only:
                                continue
                            if (
                                path not in always
                                and max_bytes is not None
                                and member.size > max_bytes
                            ):
                                emit(
                                    logger,
                                    "repo_index_file_skipped",
                                    repo=repo.full_name,
                                    path=path,
                                    reason="larger than max_file_bytes",
                                    bytes=member.size,
                                )
                                continue
                            handle = tar.extractfile(member)
                            if handle is not None:
                                collected.append((path, handle.read()))
                yield from collected
                return
            except _RETRYABLE_GITHUB_ERRORS as exc:
                if attempt < self._attempts:
                    self._sleep_before_retry(url, attempt, exc)
                    continue
                raise GitHubError(f"{url}: {type(exc).__name__}: {exc}") from exc
            except (httpx.HTTPError, tarfile.TarError, OSError, EOFError) as exc:
                raise GitHubError(f"{url}: {type(exc).__name__}: {exc}") from exc


class _ByteStream(io.RawIOBase):
    """A readable file over an iterator of byte chunks (tarfile's streaming mode needs read())."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buf = b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        while not self._buf:
            try:
                self._buf = next(self._chunks)
            except StopIteration:
                return 0
        n = min(len(buffer), len(self._buf))
        buffer[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def discover(github: GitHub, cfg: Config) -> list[Repo]:
    """The repositories to index. Raises GitHubError when any listing failed: deleting the documents
    of repositories that only look gone would be wrong."""
    found: dict[str, Repo] = {}
    for org in cfg.orgs:
        for data in github.org_repos(org):
            _add(found, data, cfg)
    for full_name in cfg.extra_repos:
        _add(found, github.repo(full_name), cfg)
    return sorted(found.values(), key=lambda r: r.full_name.lower())


def _add(found: dict[str, Repo], data: dict[str, Any], cfg: Config) -> None:
    full_name = str(data.get("full_name") or "")
    if not full_name or data.get("archived") or data.get("disabled"):
        return
    if full_name.lower() in cfg.exclude_repos:
        return
    found[full_name.lower()] = Repo(
        full_name=full_name,
        branch=str(data.get("default_branch") or "main"),
        private=bool(data.get("private")),
        description=str(data.get("description") or ""),
    )


# --- documents ------------------------------------------------------------------------------------


def blob_sha(content: bytes) -> str:
    """git's object id for a file with this content (what `git hash-object` prints)."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def doc_id(repo: Repo, path: str) -> str:
    return f"{repo.full_name}/{path}"


def file_url(repo: Repo, path: str) -> str:
    return f"https://github.com/{repo.full_name}/blob/{quote(repo.branch)}/{quote(path)}"


def document(repo: Repo, path: str, content: bytes) -> dict[str, Any]:
    url = file_url(repo, path)
    return {
        "collection": COLLECTION,
        "doc_id": doc_id(repo, path),
        "title": f"{repo.name} · {path}",
        "source": url,
        "metadata": {
            "repo": repo.full_name,
            "path": path,
            "branch": repo.branch,
            "url": url,
            "blob_sha": blob_sha(content),
        },
    }


def is_text(path: str) -> bool:
    return os.path.splitext(path.lower())[1] in TEXT_EXTENSIONS


# --- rag-api --------------------------------------------------------------------------------------


class RagError(Exception):
    def __init__(self, message: str, status: int | None) -> None:
        super().__init__(message)
        self.status = status


class RagApi:
    def __init__(self, client: httpx.Client, base_url: str, token: str) -> None:
        self._client = client
        self._base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}", "X-Service-Name": SERVICE}

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = self._client.request(
                method, f"{self._base}{path}", headers=self._headers, **kwargs
            )
        except httpx.HTTPError as exc:
            raise RagError(f"rag-api did not answer: {type(exc).__name__}", None) from exc
        if resp.status_code >= 400:
            detail = ""
            try:
                body = resp.json()
                detail = str(body.get("detail") or body.get("error") or "")[:200]
            except ValueError:
                pass
            raise RagError(f"rag-api answered HTTP {resp.status_code}: {detail}", resp.status_code)
        body = resp.json()
        return body if isinstance(body, dict) else {}

    def ingest_text(self, doc: dict[str, Any], text: str) -> dict[str, Any]:
        return self._call("POST", "/ingest", json={**doc, "text": text})

    def ingest_file(self, doc: dict[str, Any], filename: str, content: bytes) -> dict[str, Any]:
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        form = {
            "collection": doc["collection"],
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "source": doc["source"],
            "metadata": json.dumps(doc["metadata"]),
        }
        return self._call("POST", "/ingest", data=form, files={"file": (filename, content, mime)})

    def stored_blobs(self, repo: str) -> dict[str, str] | None:
        """doc_id -> blob_sha of every stored document of one repository, in one call. None from a
        rag-api that cannot return fields (before incremental runs): then every file is sent."""
        body = self._call(
            "POST",
            "/documents/list",
            json={"collection": COLLECTION, "filters": {"repo": repo}, "fields": ["blob_sha"]},
        )
        fields = body.get("fields")
        if not isinstance(fields, dict):
            return None
        return {str(d): str((f or {}).get("blob_sha") or "") for d, f in fields.items()}

    def list_doc_ids(self, filters: dict[str, str] | None = None) -> list[str]:
        body = self._call(
            "POST", "/documents/list", json={"collection": COLLECTION, "filters": filters}
        )
        return [str(d) for d in body.get("doc_ids") or []]

    def delete(self, doc_id_: str) -> None:
        self._call("DELETE", f"/documents/{quote(doc_id_)}", params={"collection": COLLECTION})


# --- the run --------------------------------------------------------------------------------------


@dataclass
class Totals:
    repos: int = 0
    files: int = 0
    indexed: int = 0
    unchanged: int = 0
    kept: int = 0  # playground conversions left as they are
    rejected: int = 0
    failed: int = 0
    deleted: int = 0
    errors: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.failed += 1
        self.errors.append(message)


def changes(
    github: GitHub, rag: RagApi, cfg: Config, repo: Repo, matcher: Matcher, pinned: frozenset[str]
) -> tuple[frozenset[str], set[str]] | None:
    """What an incremental run must send: the wanted paths whose blob id differs from the one
    rag-api holds (new or changed), and the doc_ids of those that match (nothing to do). None when
    the tree or the stored blob ids are not available: every file is sent then."""
    try:
        stored = rag.stored_blobs(repo.full_name)
        tree = github.tree(repo) if stored is not None else None
    except (RagError, GitHubError) as exc:
        emit(logger, "repo_index_incremental_unavailable", repo=repo.full_name, error=str(exc))
        return None
    if stored is None or tree is None:
        return None
    changed: set[str] = set()
    same: set[str] = set()
    for path, (sha, size) in tree.items():
        if path not in pinned:
            if not matcher.wants(path) or size == 0:  # an empty file is never kept
                continue
            if cfg.max_file_bytes is not None and size > cfg.max_file_bytes:
                continue
        did = doc_id(repo, path)
        if stored.get(did) == sha:
            same.add(did)
        else:
            changed.add(path)
    return frozenset(changed), same


def index_repo(github: GitHub, rag: RagApi, cfg: Config, repo: Repo, totals: Totals) -> None:
    matcher = Matcher.for_repo(cfg, repo.full_name)
    started = time.monotonic()
    counts = dict.fromkeys(
        ("files", "indexed", "unchanged", "kept", "rejected", "failed", "deleted"), 0
    )
    prefix = f"{repo.full_name}/"
    try:
        by_hand = {
            d
            for d in rag.list_doc_ids({"repo": repo.full_name, "indexed_via": PLAYGROUND})
            if d.startswith(prefix)
        }
    except RagError as exc:
        # Without the list, this run could overwrite or delete them: leave the repository alone.
        totals.fail(f"{repo.full_name}: listing playground documents: {exc}")
        return
    pinned = frozenset(d.removeprefix(prefix) for d in by_hand)
    seen: set[str] = set()
    plan = None if cfg.full else changes(github, rag, cfg, repo, matcher, pinned)
    if plan is not None:
        changed, same = plan
        seen |= same  # unchanged: neither downloaded nor sent
        counts["files"] += len(same)
        counts["kept"] += len(same & by_hand)
        counts["unchanged"] += len(same - by_hand)
    try:
        if plan is not None and not plan[0]:
            files = []  # nothing changed: the tarball is not downloaded
        else:
            only = plan[0] if plan is not None else None
            files = list(github.files(repo, matcher, cfg.max_file_bytes, pinned, only))
    except GitHubError as exc:
        totals.fail(f"{repo.full_name}: {exc}")
        emit(
            logger,
            "repo_index_repo_failed",
            level=logging.WARNING,
            repo=repo.full_name,
            error=str(exc),
        )
        return
    for path, content in files:
        doc = document(repo, path, content)
        counts["files"] += 1
        if path in pinned:
            try:
                same = doc["doc_id"] in rag.list_doc_ids(
                    {
                        "repo": repo.full_name,
                        "indexed_via": PLAYGROUND,
                        "blob_sha": doc["metadata"]["blob_sha"],
                    }
                )
            except RagError as exc:
                seen.add(doc["doc_id"])
                counts["failed"] += 1
                totals.errors.append(f"{doc['doc_id']}: {exc}")
                continue
            if same:
                seen.add(doc["doc_id"])
                counts["kept"] += 1
                continue
            if not matcher.wants(path):
                doc["metadata"]["indexed_via"] = PLAYGROUND
        text = content.decode("utf-8", errors="replace") if is_text(path) else None
        if text is not None and not text.strip():
            counts["rejected"] += 1  # empty: not kept, so a stored older version is deleted below
            continue
        # Kept from here on, even when this send fails: the stored version stays until one succeeds.
        seen.add(doc["doc_id"])
        try:
            if text is not None:
                result = rag.ingest_text(doc, text)
            else:
                result = rag.ingest_file(doc, os.path.basename(path), content)
        except RagError as exc:
            if (
                exc.status is not None
                and 400 <= exc.status < 500
                and exc.status not in (401, 403, 408, 429)
            ):
                counts["rejected"] += 1
                emit(
                    logger,
                    "repo_index_file_rejected",
                    repo=repo.full_name,
                    path=path,
                    error=str(exc),
                )
            else:
                counts["failed"] += 1  # added to totals with the other counts below
                totals.errors.append(f"{doc['doc_id']}: {exc}")
                emit(
                    logger,
                    "repo_index_file_failed",
                    level=logging.WARNING,
                    repo=repo.full_name,
                    path=path,
                    error=str(exc),
                )
            continue
        counts["unchanged" if result.get("unchanged") else "indexed"] += 1

    # Files gone from this repository, or no longer included: it was read completely.
    try:
        stored = rag.list_doc_ids({"repo": repo.full_name})
        for old in stored:
            if old not in seen:
                rag.delete(old)
                counts["deleted"] += 1
    except RagError as exc:
        totals.fail(f"{repo.full_name}: removing old documents: {exc}")

    for key, value in counts.items():
        setattr(totals, key, getattr(totals, key) + value)
    emit(
        logger,
        "repo_index_repo",
        repo=repo.full_name,
        branch=repo.branch,
        incremental=plan is not None,
        downloaded=plan is None or bool(plan[0]),
        duration_s=round(time.monotonic() - started, 1),
        **counts,
    )


def remove_gone_repos(rag: RagApi, repos: list[Repo], totals: Totals) -> None:
    """Delete the documents of repositories no longer indexed (deleted, archived, excluded)."""
    keep = {r.full_name.lower() for r in repos}
    try:
        for old in rag.list_doc_ids():
            owner, _, rest = old.partition("/")
            name = rest.partition("/")[0]
            if f"{owner}/{name}".lower() not in keep:
                rag.delete(old)
                totals.deleted += 1
    except RagError as exc:
        totals.fail(f"removing documents of repositories no longer indexed: {exc}")


def run(github: GitHub, rag: RagApi, cfg: Config) -> Totals:
    totals = Totals()
    started = time.monotonic()
    try:
        repos = discover(github, cfg)
    except GitHubError as exc:
        totals.fail(f"listing repositories: {exc}")
        emit(logger, "repo_index_done", level=logging.ERROR, **_summary(totals, started))
        return totals
    totals.repos = len(repos)
    for repo in repos:
        index_repo(github, rag, cfg, repo, totals)
    remove_gone_repos(rag, repos, totals)
    emit(logger, "repo_index_done", **_summary(totals, started))
    return totals


def _summary(totals: Totals, started: float) -> dict[str, Any]:
    return {
        "repos": totals.repos,
        "files": totals.files,
        "indexed": totals.indexed,
        "unchanged": totals.unchanged,
        "kept": totals.kept,
        "rejected": totals.rejected,
        "failed": totals.failed,
        "deleted": totals.deleted,
        "duration_s": round(time.monotonic() - started, 1),
        "errors": totals.errors[:20],
    }


def github_http() -> httpx.Client:
    """The HTTP client for GitHub: redirects followed, generous timeout, connection failures tried
    again."""
    return httpx.Client(
        follow_redirects=True,
        timeout=GITHUB_TIMEOUT,
        transport=httpx.HTTPTransport(retries=GITHUB_CONNECT_RETRIES),
    )


def main() -> int:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(message)s")
    config_path = os.environ.get("REPO_INDEX_CONFIG", "/etc/repo-index/config.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = Config.from_json(f.read())
        if os.environ.get("REPO_INDEX_FULL", "").strip().lower() in ("1", "true", "yes"):
            cfg = dataclasses.replace(cfg, full=True)
    except (OSError, ValueError) as exc:
        emit(
            logger,
            "repo_index_config_invalid",
            level=logging.ERROR,
            path=config_path,
            error=str(exc),
        )
        return 2
    token = os.environ.get("RAG_BEARER_TOKEN", "")
    if not token:
        emit(
            logger,
            "repo_index_config_invalid",
            level=logging.ERROR,
            error="RAG_BEARER_TOKEN is not set",
        )
        return 2
    rag_url = os.environ.get("RAG_URL", "http://rag-api.rag.svc.cluster.local:8000")
    # No read timeout towards rag-api: an ingest takes as long as bge-m3 needs, and giving up
    # early only makes the caller send it again (README "Limits and tuning"). GitHub gets a
    # generous connect/read timeout because httpx's 5s default trips on slow TLS handshakes to
    # codeload.github.com.
    with (
        github_http() as gh_client,
        httpx.Client(timeout=httpx.Timeout(None, connect=10.0)) as rag_client,
    ):
        github = GitHub(gh_client, os.environ.get("GITHUB_TOKEN") or None)
        totals = run(github, RagApi(rag_client, rag_url, token), cfg)
    return 1 if totals.failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""The connected repositories, browsed through the repository indexer's own GitHub client.

"Connected" is what the indexer's config (ConfigMap repo-index) says: every repository of `orgs`
that is not archived, plus `extra_repos`, minus `exclude_repos`, read with the same GITHUB_TOKEN.
Nothing is cloned or downloaded beyond what is asked for: a branch's file *listing* (paths, sizes,
blob ids) and the blobs of the files a user selects.

Caching: the repository list until "Refresh" or until the config file changes (each listing costs
an API call, 60 an hour without a token), so a repository taken out of the config is closed at
once; a file listing by commit id, which never changes; branches and branch heads are always asked
for, so the listing a user sees is the branch as it is now.
"""

from __future__ import annotations

import asyncio
import fnmatch
import re
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from rag_api.repo_index import (
    GITHUB_API,
    Config,
    GitHub,
    GitHubError,
    Repo,
    blob_sha,
    discover,
)

_BRANCH = re.compile(r"^(?!/)(?!.*(\.\.|//))[^\x00-\x20~^:?*\[\\]{1,255}(?<![/.])$")
_SHA = re.compile(r"^[0-9a-f]{40}$")
_LISTINGS_KEPT = 16
_SYMLINK = "120000"


class NotAllowed(Exception):
    """The repository is not connected, or this sign-in may not see it."""


class NotConfigured(Exception):
    """No repository config, or it cannot be read."""


class FileTooLarge(Exception):
    pass


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    sha: str
    type: str = "file"  # or "dir"


@dataclass(frozen=True)
class Listing:
    commit_sha: str
    entries: tuple[Entry, ...]
    truncated: bool  # GitHub would not list everything at once: browse folder by folder


def allowed_by(repo: str, globs: tuple[str, ...]) -> bool:
    """Whether a sign-in limited to these "owner/name" globs may see the repository."""
    return not globs or any(fnmatch.fnmatchcase(repo.lower(), g.lower()) for g in globs)


def check_branch(branch: str) -> str:
    if not _BRANCH.fullmatch(branch or ""):
        raise ValueError("not a branch name")
    return branch


def check_sha(sha: str) -> str:
    if not _SHA.fullmatch(sha or ""):
        raise ValueError("not a commit id")
    return sha


def _entries(tree: list[dict], prefix: str = "") -> list[Entry]:
    out: list[Entry] = []
    for item in tree:
        # Symlinks and submodules are not files of this repository.
        if item.get("mode") == _SYMLINK or item.get("type") == "commit":
            continue
        kind = "dir" if item.get("type") == "tree" else "file"
        out.append(
            Entry(
                path=prefix + str(item.get("path")),
                size=int(item.get("size") or 0),
                sha=str(item.get("sha")),
                type=kind,
            )
        )
    return out


class GitHubReader:
    """The API calls the indexer does not need, on its GitHub client (same token, same errors)."""

    def __init__(self, github: GitHub, client: httpx.Client) -> None:
        self._github = github
        self._client = client

    def _json(self, path: str) -> object:
        return self._github._get_json(f"{GITHUB_API}{path}")[0]

    def branches(self, repo: str) -> list[str]:
        url: str | None = f"{GITHUB_API}/repos/{repo}/branches?per_page=100"
        names: list[str] = []
        while url:
            page, resp = self._github._get_json(url)
            names.extend(str(b["name"]) for b in page)
            url = resp.links.get("next", {}).get("url")
        return names

    def head(self, repo: str, branch: str) -> str:
        data = self._json(f"/repos/{repo}/git/ref/heads/{quote(branch)}")
        # A prefix of several branch names answers with a list of them instead.
        if not isinstance(data, dict):
            raise GitHubError(f"no branch {branch!r} in {repo}", 404)
        return str(data["object"]["sha"])

    def tree(self, repo: str, sha: str, recursive: bool) -> tuple[list[dict], bool]:
        query = "?recursive=1" if recursive else ""
        data = self._json(f"/repos/{repo}/git/trees/{sha}{query}")
        return list(data.get("tree") or []), bool(data.get("truncated"))  # type: ignore[union-attr]

    def blob(self, repo: str, sha: str, max_bytes: int | None) -> bytes:
        url = f"{GITHUB_API}/repos/{repo}/git/blobs/{sha}"
        headers = {**self._github._api_headers, "Accept": "application/vnd.github.raw+json"}
        body = bytearray()
        try:
            with self._client.stream("GET", url, headers=headers) as resp:
                if resp.status_code != 200:
                    raise GitHub._error(url, resp)
                for chunk in resp.iter_bytes():
                    body += chunk
                    if max_bytes is not None and len(body) > max_bytes:
                        raise FileTooLarge(f"larger than the limit of {max_bytes} bytes")
        except httpx.HTTPError as exc:
            raise GitHubError(f"{url}: {type(exc).__name__}") from exc
        content = bytes(body)
        if blob_sha(content) != sha:
            raise GitHubError(f"{url}: the content does not match the file's blob id")
        return content


class RepoBrowser:
    def __init__(self, config_path: str, token: str | None, client: httpx.Client) -> None:
        self._config_path = config_path
        self.authenticated = bool(token)
        self._github = GitHub(client, token)
        self._reader = GitHubReader(self._github, client)
        self._repos: list[Repo] | None = None
        self._listed_for: Config | None = None
        self._repos_lock = asyncio.Lock()
        self._listings: OrderedDict[tuple[str, str], Listing] = OrderedDict()

    def config(self) -> Config:
        if not self._config_path:
            raise NotConfigured("REPO_INDEX_CONFIG is not set: no repositories are connected")
        try:
            with open(self._config_path, encoding="utf-8") as handle:
                return Config.from_json(handle.read())
        except (OSError, ValueError) as exc:
            raise NotConfigured(f"the repository config cannot be read: {exc}") from exc

    async def repos(self, refresh: bool = False) -> list[Repo]:
        async with self._repos_lock:
            cfg = self.config()
            if self._repos is None or refresh or cfg != self._listed_for:
                # Forgotten first: if GitHub fails now, the old config's list must not be served.
                self._repos = None
                self._repos = await asyncio.to_thread(discover, self._github, cfg)
                self._listed_for = cfg
            return self._repos

    async def repo(self, full_name: str, globs: tuple[str, ...]) -> Repo:
        """The connected repository of that name, if this sign-in may see it."""
        if allowed_by(full_name, globs):
            for repo in await self.repos():
                if repo.full_name.lower() == full_name.lower():
                    return repo
        # One answer for "does not exist", "not connected" and "not yours".
        raise NotAllowed(f"{full_name} is not a repository you can open here")

    async def branches(self, repo: Repo) -> list[str]:
        return await asyncio.to_thread(self._reader.branches, repo.full_name)

    async def head(self, repo: Repo, branch: str) -> str:
        return await asyncio.to_thread(self._reader.head, repo.full_name, check_branch(branch))

    async def listing(self, repo: Repo, commit_sha: str) -> Listing:
        """Every file and folder at a commit (as far as GitHub lists them in one answer)."""
        key = (repo.full_name, check_sha(commit_sha))
        if key not in self._listings:
            tree, truncated = await asyncio.to_thread(
                self._reader.tree, repo.full_name, commit_sha, True
            )
            self._listings[key] = Listing(commit_sha, tuple(_entries(tree)), truncated)
            while len(self._listings) > _LISTINGS_KEPT:
                self._listings.popitem(last=False)
        self._listings.move_to_end(key)
        return self._listings[key]

    async def directory(self, repo: Repo, commit_sha: str, path: str) -> list[Entry]:
        """One folder's files and folders, walking tree by tree (for very large repositories)."""
        sha = check_sha(commit_sha)
        prefix = ""
        for part in [p for p in path.split("/") if p]:
            tree, _ = await asyncio.to_thread(self._reader.tree, repo.full_name, sha, False)
            found = next(
                (t for t in tree if t.get("path") == part and t.get("type") == "tree"), None
            )
            if found is None:
                raise GitHubError(f"no folder {path!r} at this commit", 404)
            sha = str(found["sha"])
            prefix += f"{part}/"
        tree, _ = await asyncio.to_thread(self._reader.tree, repo.full_name, sha, False)
        return _entries(tree, prefix)

    async def resolve(self, repo: Repo, commit_sha: str, paths: list[str]) -> dict[str, Entry]:
        """The file entry of each path at that commit; paths that are not files are left out."""
        listing = await self.listing(repo, commit_sha)
        known = {e.path: e for e in listing.entries if e.type == "file"}
        found = {p: known[p] for p in paths if p in known}
        if listing.truncated:
            folders: dict[str, list[Entry]] = {}
            for path in (p for p in paths if p not in found):
                folder = path.rpartition("/")[0]
                if folder not in folders:
                    folders[folder] = await self.directory(repo, commit_sha, folder)
                for entry in folders[folder]:
                    if entry.path == path and entry.type == "file":
                        found[path] = entry
        return found

    async def blob(self, repo: Repo, sha: str, max_bytes: int | None) -> bytes:
        return await asyncio.to_thread(self._reader.blob, repo.full_name, sha, max_bytes)

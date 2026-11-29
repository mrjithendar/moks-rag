"""A GitHub that behaves like the API calls the playground makes (repositories, branches, refs,
trees, raw blobs), a docling-serve stand-in, and the app wired to both. Shared by the backend,
browser and live-Docling tests.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx

from rag_api.repo_index import blob_sha
from tests.conftest import POLICY, TOKENS, make_settings

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENTS = FIXTURES / "documents"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

PLAYGROUND_TOKENS = {
    **TOKENS,
    "rag-playground": "play-token-0123456789abcdef",
    "scoped": "scoped-token-0123456789abcd",
    "viewer": "viewer-token-0123456789abcd",
}
PLAYGROUND_POLICY = {
    **POLICY,
    "rag-playground": {"read": ["github_repos"], "write": ["github_repos"], "playground": True},
    "scoped": {"write": ["github_repos"], "playground": True, "repos": ["acme/hand*"]},
    "viewer": {"read": ["github_repos"], "playground": True},
}

CONFIG = {
    "orgs": ["acme"],
    "exclude_repos": ["acme/secret-stuff"],
    "include": ["**/*.md", "**/*.pdf"],
}


def documents() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(DOCUMENTS.iterdir())}


def default_repos() -> dict[str, dict[str, Any]]:
    docs = documents()
    handbook = {
        "README.md": b"# Handbook\n\nHow the team works.\n",
        "docs/text.pdf": docs["text.pdf"],
        "docs/scanned.pdf": docs["scanned.pdf"],
        "docs/complex-tables.pdf": docs["complex-tables.pdf"],
        "docs/office/headings-and-tables.docx": docs["headings-and-tables.docx"],
        "docs/office/slides.pptx": docs["slides.pptx"],
        "docs/office/spreadsheet.xlsx": docs["spreadsheet.xlsx"],
        "web/page.html": docs["page.html"],
        "web/sign.png": docs["sign.png"],
        "web/sign.jpg": docs["sign.jpg"],
        "src/app.py": b"print('code is not a document')\n",
        "broken.pdf": b"this only says it is a PDF\n",
        "large.pdf": (
            b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 99999999\n"
        ),
    }
    return {
        "acme/handbook": {
            "default": "main",
            "private": False,
            "description": "Team handbook",
            "branches": {
                "main": handbook,
                "feature/new-docs": {**handbook, "docs/draft.md": b"# Draft\n\nNot merged.\n"},
            },
        },
        "acme/website": {
            "default": "master",
            "private": True,
            "description": "The public site",
            "branches": {"master": {"index.html": b"<h1>Site</h1>\n"}},
        },
        "acme/secret-stuff": {
            "default": "main",
            "private": True,
            "branches": {"main": {"a.md": b"# hidden\n"}},
        },
        "acme/old": {"default": "main", "archived": True, "branches": {"main": {}}},
    }


def _sha(*parts: str) -> str:
    return hashlib.sha1("\0".join(parts).encode()).hexdigest()


class FakeGitHub:
    def __init__(self, repos: dict[str, dict[str, Any]] | None = None) -> None:
        self.repos = repos if repos is not None else default_repos()
        self.requests: list[str] = []
        self.authorizations: list[str] = []
        self.rate_limited = False
        self.truncate = False

    def commit_of(self, repo: str, branch: str) -> str:
        files = self.repos[repo]["branches"][branch]
        return _sha(repo, branch, *(f"{p}:{blob_sha(c)}" for p, c in sorted(files.items())))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def _files_at(self, repo: str, commit: str) -> dict[str, bytes] | None:
        for branch, files in self.repos[repo]["branches"].items():
            if self.commit_of(repo, branch) == commit:
                return files
        return None

    def _tree(self, repo: str, commit: str, folder: str, recursive: bool) -> list[dict[str, Any]]:
        files = self._files_at(repo, commit) or {}
        prefix = f"{folder}/" if folder else ""
        out: dict[str, dict[str, Any]] = {}
        for path, content in sorted(files.items()):
            if not path.startswith(prefix):
                continue
            parts = path[len(prefix) :].split("/")
            for depth in range(1, len(parts)):
                name = "/".join(parts[:depth])
                if recursive or depth == 1:
                    out[name] = {
                        "path": name,
                        "type": "tree",
                        "mode": "040000",
                        "sha": _sha("tree", repo, commit, prefix + name),
                    }
            if recursive or len(parts) == 1:
                name = "/".join(parts)
                out[name] = {
                    "path": name,
                    "type": "blob",
                    "mode": "100644",
                    "sha": blob_sha(content),
                    "size": len(content),
                }
        if recursive or not folder:
            out["link"] = {"path": "link", "type": "blob", "mode": "120000", "sha": "0" * 40}
            out["module"] = {"path": "module", "type": "commit", "mode": "160000", "sha": "1" * 40}
        return list(out.values())

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = unquote(request.url.path)
        self.requests.append(path)
        self.authorizations.append(request.headers.get("authorization", ""))
        if self.rate_limited:
            return httpx.Response(403, headers={"x-ratelimit-remaining": "0"})
        if path == "/orgs/acme/repos":
            return httpx.Response(
                200,
                json=[
                    {
                        "full_name": name,
                        "default_branch": r["default"],
                        "archived": r.get("archived", False),
                        "private": r.get("private", False),
                        "description": r.get("description"),
                    }
                    for name, r in self.repos.items()
                ],
            )
        parts = path.strip("/").split("/")
        repo = "/".join(parts[1:3])
        if parts[0] != "repos" or repo not in self.repos:
            return httpx.Response(404, json={"message": "Not Found"})
        rest = "/".join(parts[3:])
        branches = self.repos[repo]["branches"]
        if rest == "branches":
            return httpx.Response(200, json=[{"name": b} for b in branches])
        if rest.startswith("git/ref/heads/"):
            branch = rest.removeprefix("git/ref/heads/")
            if branch not in branches:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(200, json={"object": {"sha": self.commit_of(repo, branch)}})
        if rest.startswith("git/trees/"):
            sha = rest.removeprefix("git/trees/")
            recursive = request.url.params.get("recursive") == "1"
            for branch in branches:
                commit = self.commit_of(repo, branch)
                if sha == commit:
                    tree = self._tree(repo, commit, "", recursive)
                    truncated = self.truncate and recursive
                    return httpx.Response(
                        200, json={"tree": tree[:1] if truncated else tree, "truncated": truncated}
                    )
                for item in self._tree(repo, commit, "", True):
                    if item["type"] == "tree" and item["sha"] == sha:
                        tree = self._tree(repo, commit, item["path"], recursive)
                        return httpx.Response(200, json={"tree": tree, "truncated": False})
            return httpx.Response(404, json={"message": "Not Found"})
        if rest.startswith("git/blobs/"):
            sha = rest.removeprefix("git/blobs/")
            assert request.headers["accept"] == "application/vnd.github.raw+json"
            for files in branches.values():
                for content in files.values():
                    if blob_sha(content) == sha:
                        return httpx.Response(200, content=content)
        return httpx.Response(404, json={"message": "Not Found"})


def result(
    markdown: str = "",
    structure: dict[str, Any] | None = None,
    status: str = "success",
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A /v1/result body as docling-serve 1.39 sends it."""
    document: dict[str, Any] = {"filename": "x", "md_content": markdown or None}
    if structure is not None:
        document["json_content"] = structure
    return {
        "document": document,
        "status": status,
        "errors": errors or [],
        "processing_time": 0.25,
        "confidence": {"mean_grade": "good"},
    }


def recorded(name: str) -> dict[str, Any]:
    """A response recorded from the real docling-serve (tests/fixtures/docling)."""
    return json.loads((FIXTURES / "docling" / f"{name}.result.json").read_text("utf-8"))


class FakeDocling:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.results: dict[str, dict[str, Any] | Exception] = {}
        self.delay: float = 0.0

    async def version(self) -> dict[str, str]:
        return {"docling-serve": "1.39.0", "docling": "2.152.0"}

    async def convert(
        self,
        filename: str,
        content: bytes,
        content_type: str | None,
        options: dict[str, Any],
        *,
        timeout: float | None,
        on_status: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {"filename": filename, "size": len(content), "options": options, "timeout": timeout}
        )
        if on_status:
            on_status("pending", 1)
        if self.delay:
            await asyncio.sleep(self.delay)
        if on_status:
            on_status("success", None)
        chosen = self.results.get(filename)
        if isinstance(chosen, Exception):
            raise chosen
        if chosen is not None:
            return chosen
        digest = hashlib.sha1(content).hexdigest()[:8]
        return result(
            f"# {filename}\n\nConverted body {digest}.\n",
            {"texts": [{"label": "section_header", "level": 1, "text": filename, "prov": []}]},
        )


def write_config(tmp_path: Path, config: dict[str, Any] | None = None) -> str:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config or CONFIG))
    return str(path)


def playground_settings(tmp_path: Path, **overrides: Any) -> Any:
    base = {
        "playground_dir": str(tmp_path / "playground"),
        "repo_index_config": write_config(tmp_path),
        "rag_service_tokens": PLAYGROUND_TOKENS,
        "rag_access_policy": PLAYGROUND_POLICY,
        "root_path": "",
    }
    base.update(overrides)
    return make_settings(**base)

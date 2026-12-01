"""The playground's HTTP surface: the page, sign-in, browsing, jobs and their results.

Everything under /playground answers `Cache-Control: no-store, no-transform`: Cloudflare caches by
URL alone, so anything it kept would be served to whoever asked next, signed in or not. Extracted
documents are untrusted: they are sent as text, JSON or a checked picture, never as HTML.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_api.auth import Principal, TokenRegistry, log_event, request_id_of
from rag_api.config import Settings
from rag_api.errors import UpstreamError
from rag_api.playground import formats, inspection
from rag_api.playground import session as sessions
from rag_api.playground.jobs import Job, JobManager
from rag_api.playground.options import ConversionOptions
from rag_api.playground.repos import (
    Entry,
    NotAllowed,
    NotConfigured,
    RepoBrowser,
    allowed_by,
    check_branch,
    check_sha,
)
from rag_api.repo_index import COLLECTION, PLAYGROUND, GitHubError, Repo, doc_id

logger = logging.getLogger("rag_api.playground")

PREFIX = "/playground"
STATIC = Path(__file__).parent / "static"
ASSETS = {
    "app.css": "text/css",
    "app.js": "text/javascript",
    "api.js": "text/javascript",
    "dom.js": "text/javascript",
    "markdown.js": "text/javascript",
    "model.js": "text/javascript",
    "results.js": "text/javascript",
}
_CSP = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)
_HEADERS = (
    (b"cache-control", b"no-store, no-transform"),
    (b"content-security-policy", _CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
)


class PlaygroundHeaders:
    """Adds the headers above to every answer under /playground, errors included."""

    def __init__(self, app: ASGIApp, root_path: str) -> None:
        self.app = app
        self.root_path = root_path.rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if self.root_path and path.startswith(f"{self.root_path}/"):
            path = path.removeprefix(self.root_path)
        if scope["type"] != "http" or not (path == PREFIX or path.startswith(f"{PREFIX}/")):
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                ours = {name for name, _ in _HEADERS}
                kept = [h for h in message.get("headers", []) if h[0].lower() not in ours]
                message["headers"] = [*kept, *_HEADERS]
            await send(message)

        await self.app(scope, receive, with_headers)


class SignIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=512)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str
    branch: str
    commit_sha: str
    paths: list[str] = Field(min_length=1)
    options: ConversionOptions = Field(default_factory=ConversionOptions)
    action: Literal["test", "index"]


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _browser(request: Request) -> RepoBrowser:
    return request.app.state.playground_browser


def _jobs(request: Request) -> JobManager:
    manager = request.app.state.playground_jobs
    if manager is None:
        raise HTTPException(503, "The playground could not start: its directory is not writable")
    return manager


Signed = Depends(sessions.require_playground)

router = APIRouter(prefix=PREFIX, include_in_schema=False)


# --- the page ---------------------------------------------------------------------------------


def _asset(name: str, media_type: str) -> Response:
    return Response((STATIC / name).read_bytes(), media_type=media_type)


@router.get("")
async def page_without_slash() -> RedirectResponse:
    # Relative: the gateway's /rag prefix and https stay as the browser has them.
    return RedirectResponse(url="playground/", status_code=308)


@router.get("/")
async def page() -> Response:
    return _asset("index.html", "text/html")


@router.get("/static/{name}")
async def static(name: str) -> Response:
    if name not in ASSETS:
        raise HTTPException(404, "Not found")
    return _asset(name, ASSETS[name])


# --- signing in -------------------------------------------------------------------------------


def _who(principal: Principal, request: Request) -> dict[str, Any]:
    return {
        "service": principal.service,
        "can_index": principal.can_write(COLLECTION),
        "repos": list(principal.repos),
    }


@router.post("/api/session")
async def sign_in(body: SignIn, request: Request, response: Response) -> dict[str, Any]:
    registry: TokenRegistry = request.app.state.tokens
    principal = registry.resolve(body.token.strip(), "unknown", request_id_of(request))
    if principal is None:
        log_event("playground_sign_in_refused", reason="unknown token")
        raise HTTPException(401, "That token is not accepted")
    if not principal.can_playground:
        log_event("playground_sign_in_refused", service=principal.service, reason="not allowed")
        raise HTTPException(403, f"Service '{principal.service}' may not use the playground")
    cfg = _settings(request)
    hours = cfg.playground_session_hours
    response.set_cookie(
        sessions.COOKIE,
        sessions.issue(registry, principal.service, hours),
        max_age=int(hours * 3600) if hours else None,
        path=f"{cfg.root_path.rstrip('/')}{PREFIX}",
        secure=True,
        httponly=True,
        samesite="strict",
    )
    log_event("playground_sign_in", service=principal.service)
    return _who(principal, request)


@router.get("/api/session")
async def signed_in(request: Request, principal: Principal = Signed) -> dict[str, Any]:
    return _who(principal, request)


@router.delete("/api/session")
async def sign_out(request: Request, response: Response) -> dict[str, bool]:
    cfg = _settings(request)
    response.delete_cookie(
        sessions.COOKIE,
        path=f"{cfg.root_path.rstrip('/')}{PREFIX}",
        secure=True,
        httponly=True,
        samesite="strict",
    )
    return {"signed_out": True}


@router.get("/api/config")
async def config(request: Request, principal: Principal = Signed) -> dict[str, Any]:
    cfg = _settings(request)
    manager = _jobs(request)
    docling: dict[str, Any] = {"ok": True, "version": "", "error": ""}
    try:
        docling["version"] = await manager.docling_version()
    except UpstreamError as exc:
        docling = {"ok": False, "version": "", "error": f"{exc.dependency} {exc.message}"}
    return {
        **_who(principal, request),
        "collection": COLLECTION,
        "formats": formats.describe(),
        "max_file_bytes": cfg.playground_max_file_bytes,
        "conversion_timeout_seconds": manager.timeout,
        "retention_hours": cfg.playground_retention_hours,
        "github_authenticated": _browser(request).authenticated,
        "docling": docling,
    }


# --- repositories -----------------------------------------------------------------------------


def _page(items: list[Any], page: int, per_page: int) -> dict[str, Any]:
    pages = max(1, -(-len(items) // per_page))
    page = min(page, pages)
    return {
        "items": items[(page - 1) * per_page : page * per_page],
        "total": len(items),
        "page": page,
        "pages": pages,
    }


@router.get("/api/repos")
async def repositories(
    request: Request,
    q: str = Query(default="", max_length=200),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    refresh: bool = False,
    principal: Principal = Signed,
) -> dict[str, Any]:
    needle = q.strip().lower()
    found = [
        {
            "name": r.full_name,
            "default_branch": r.branch,
            "private": r.private,
            "description": r.description,
        }
        for r in await _browser(request).repos(refresh)
        if allowed_by(r.full_name, principal.repos)
        and (needle in r.full_name.lower() or needle in r.description.lower())
    ]
    return _page(found, page, per_page)


async def _repo(request: Request, principal: Principal, owner: str, name: str) -> Repo:
    return await _browser(request).repo(f"{owner}/{name}", principal.repos)


@router.get("/api/repos/{owner}/{name}/branches")
async def branches(
    owner: str,
    name: str,
    request: Request,
    q: str = Query(default="", max_length=200),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=50, ge=1, le=100),
    principal: Principal = Signed,
) -> dict[str, Any]:
    repo = await _repo(request, principal, owner, name)
    needle = q.strip().lower()
    names = [b for b in await _browser(request).branches(repo) if needle in b.lower()]
    names.sort(key=lambda b: (b != repo.branch, b.lower()))
    return {**_page(names, page, per_page), "default_branch": repo.branch}


async def _index_status(request: Request, repo: Repo) -> dict[str, dict[str, Any]] | None:
    try:
        return await request.app.state.qdrant.document_fields(
            COLLECTION, {"repo": repo.full_name}, ("blob_sha", "indexed_via")
        )
    except Exception as exc:  # noqa: BLE001 - browsing works without the index
        log_event("playground_index_status_failed", error=type(exc).__name__)
        return None


def _describe(
    repo: Repo, entry: Entry, stored: dict[str, dict[str, Any]] | None, limit: int | None
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "path": entry.path,
        "name": entry.path.rsplit("/", 1)[-1],
        "type": entry.type,
        "size": entry.size,
        "blob_sha": entry.sha,
    }
    if entry.type != "file":
        return item
    fmt = formats.format_of(entry.path)
    reason = ""
    if fmt is None:
        reason = "not a format the playground converts"
    elif limit is not None and entry.size > limit:
        reason = "larger than the file size limit"
    elif entry.size == 0:
        reason = "empty file"
    held = (stored or {}).get(doc_id(repo, entry.path))
    if stored is None:
        index = "unknown"
    elif held is None:
        index = "not_indexed"
    else:
        index = "indexed" if held.get("blob_sha") == entry.sha else "changed"
    item.update(
        extension=formats.extension(entry.path),
        format=fmt.label if fmt else "",
        supported=not reason,
        reason=reason,
        index=index,
        indexed_by=("playground" if held.get("indexed_via") == PLAYGROUND else "repo-index")
        if held
        else "",
    )
    return item


@router.get("/api/repos/{owner}/{name}/files")
async def files(
    owner: str,
    name: str,
    request: Request,
    branch: str = Query(default="", max_length=255),
    commit: str = Query(default="", max_length=40),
    path: str = Query(default="", max_length=1024),
    recursive: bool = False,
    principal: Principal = Signed,
) -> dict[str, Any]:
    repo = await _repo(request, principal, owner, name)
    browser = _browser(request)
    try:
        branch = check_branch(branch or repo.branch)
        commit = check_sha(commit) if commit else await browser.head(repo, branch)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    folder = path.strip("/")
    listing = await browser.listing(repo, commit)
    if listing.truncated:
        recursive = False
        entries = await browser.directory(repo, commit, folder)
    else:
        prefix = f"{folder}/" if folder else ""
        if folder and not any(e.path == folder and e.type == "dir" for e in listing.entries):
            raise HTTPException(404, f"No folder {folder!r} on this branch")
        entries = [
            e
            for e in listing.entries
            if e.path.startswith(prefix)
            and (e.type == "file" if recursive else "/" not in e.path[len(prefix) :])
        ]
    stored = await _index_status(request, repo)
    limit = _settings(request).playground_max_file_bytes
    entries = sorted(entries, key=lambda e: (e.type != "dir", e.path.lower()))
    return {
        "repo": repo.full_name,
        "branch": branch,
        "default_branch": repo.branch,
        "commit_sha": commit,
        "path": folder,
        "recursive": recursive,
        "truncated": listing.truncated,
        "entries": [_describe(repo, e, stored, limit) for e in entries],
    }


# --- jobs -------------------------------------------------------------------------------------


@router.post("/api/jobs", status_code=202)
async def create_job(
    body: JobRequest, request: Request, principal: Principal = Signed
) -> dict[str, Any]:
    browser = _browser(request)
    repo = await browser.repo(body.repo, principal.repos)
    try:
        branch, commit = check_branch(body.branch), check_sha(body.commit_sha)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    options = body.options
    if body.action == "index":
        principal.require_write(COLLECTION)
        if branch != repo.branch:
            raise HTTPException(
                422,
                f"Only the default branch ({repo.branch}) can be indexed: the index holds one "
                "entry per file. Use Test conversion for other branches.",
            )
        if options.page_range:
            raise HTTPException(
                422,
                "A page range cannot be indexed: those pages would replace the whole file in the "
                "index. Remove the range, or use Test conversion.",
            )
        if await browser.head(repo, branch) != commit:
            raise HTTPException(409, f"{branch} has new commits: reload the file list first")
        options = options.model_copy(update={"markdown": True})
    paths = list(dict.fromkeys(body.paths))
    found = await browser.resolve(repo, commit, paths)
    missing = [p for p in paths if p not in found]
    if missing:
        raise HTTPException(422, f"Not files at this commit: {', '.join(missing[:5])}")
    job = await _jobs(request).submit(
        principal, repo, branch, commit, [found[p] for p in paths], options, body.action
    )
    return job.view()


@router.get("/api/jobs")
async def list_jobs(request: Request, principal: Principal = Signed) -> dict[str, Any]:
    return {
        "jobs": [
            j.view(with_log=False)
            for j in _jobs(request).jobs()
            if allowed_by(j.repo, principal.repos)
        ]
    }


def _job(request: Request, principal: Principal, job_id: str) -> Job:
    job = _jobs(request).get(job_id)
    if job is None or not allowed_by(job.repo, principal.repos):
        raise HTTPException(404, "No such job (results may have expired)")
    return job


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str, request: Request, principal: Principal = Signed) -> dict[str, Any]:
    return _job(request, principal, job_id).view()


@router.post("/api/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str, request: Request, principal: Principal = Signed
) -> dict[str, Any]:
    job = _job(request, principal, job_id)
    _jobs(request).cancel(job)
    return job.view()


@router.delete("/api/jobs/{job_id}")
async def delete_job(
    job_id: str, request: Request, principal: Principal = Signed
) -> dict[str, bool]:
    await _jobs(request).delete(_job(request, principal, job_id))
    return {"deleted": True}


def _output(
    request: Request, principal: Principal, job_id: str, index: int, name: str
) -> tuple[Job, bytes]:
    job = _job(request, principal, job_id)
    if not 0 <= index < len(job.files):
        raise HTTPException(404, "No such file in this job")
    data = _jobs(request).store.read(job.id, index, name)
    if data is None:
        raise HTTPException(404, "This output does not exist")
    return job, data


def _attachment(job: Job, index: int, suffix: str) -> dict[str, str]:
    stem = job.files[index].path.rsplit("/", 1)[-1]
    safe = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in stem)
    return {"Content-Disposition": f'attachment; filename="{safe}{suffix}"'}


@router.get("/api/jobs/{job_id}/files/{index}/markdown")
async def markdown(
    job_id: str,
    index: int,
    request: Request,
    download: bool = False,
    principal: Principal = Signed,
) -> Response:
    job, data = _output(request, principal, job_id, index, "document.md")
    headers = _attachment(job, index, ".md") if download else {}
    return Response(data, media_type="text/plain; charset=utf-8", headers=headers)


@router.get("/api/jobs/{job_id}/files/{index}/json")
async def document_json(
    job_id: str,
    index: int,
    request: Request,
    download: bool = False,
    principal: Principal = Signed,
) -> Response:
    job, data = _output(request, principal, job_id, index, "document.json")
    if download:
        return Response(
            data, media_type="application/json", headers=_attachment(job, index, ".json")
        )
    return await asyncio.to_thread(
        lambda: JSONResponse(inspection.redact_data_uris(json.loads(data)))
    )


@router.get("/api/jobs/{job_id}/files/{index}/inspection")
async def inspected(
    job_id: str, index: int, request: Request, principal: Principal = Signed
) -> Response:
    _, data = _output(request, principal, job_id, index, "inspection.json")
    return Response(data, media_type="application/json")


@router.get("/api/jobs/{job_id}/files/{index}/images/{name}")
async def image(
    job_id: str, index: int, name: str, request: Request, principal: Principal = Signed
) -> Response:
    job = _job(request, principal, job_id)
    if not 0 <= index < len(job.files) or name not in job.files[index].images:
        raise HTTPException(404, "No such picture")
    _, data = _output(request, principal, job_id, index, name)
    return Response(data, media_type=inspection.IMAGE_TYPES[name.rpartition(".")[2]])


def install(app: FastAPI, settings: Settings) -> None:
    """Mount the playground on rag-api (app.state gets the browser and jobs at start-up)."""
    app.include_router(router)
    app.add_middleware(PlaygroundHeaders, root_path=settings.root_path)

    @app.exception_handler(NotAllowed)
    async def not_allowed(request: Request, exc: NotAllowed) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(NotConfigured)
    async def not_configured(request: Request, exc: NotConfigured) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(GitHubError)
    async def github_error(request: Request, exc: GitHubError) -> JSONResponse:
        log_event("playground_github_error", status=exc.status, detail=str(exc)[:300])
        if exc.rate_limited:
            code, detail = (
                429,
                (
                    "GitHub's API rate limit is used up. Without a GitHub token it is 60 calls an "
                    "hour: give rag-api one in Secret repo-index-github."
                ),
            )
        elif exc.status == 404:
            code, detail = (
                404,
                "GitHub has no such branch, folder or file (or the token cannot see it)",
            )
        elif exc.status == 409:
            code, detail = 409, "This repository is empty"
        elif exc.status == 401:
            code, detail = 502, "GitHub refused rag-api's token"
        else:
            code, detail = 502, f"GitHub did not answer as expected ({exc.status or 'no answer'})"
        return JSONResponse(status_code=code, content={"detail": detail})

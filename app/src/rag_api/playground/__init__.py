"""The Docling Playground (https://jithendar.com/rag/playground/): pick files from the connected
GitHub repositories, convert them with docling-serve, inspect the result, and optionally index it.

On when PLAYGROUND_DIR is set. It reuses what rag-api already has: the repository indexer's config
and GitHub token (rag_api.repo_index), the docling-serve client (rag_api.docling), the ingest
pipeline (rag_api.indexer) and the per-service tokens and access policy (rag_api.auth).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI

from rag_api.config import Settings
from rag_api.logs import emit
from rag_api.playground.jobs import JobManager
from rag_api.playground.repos import RepoBrowser
from rag_api.playground.routes import install

__all__ = ["install", "running"]

logger = logging.getLogger("rag_api.playground")


@contextlib.asynccontextmanager
async def running(
    app: FastAPI, settings: Settings, github_client: httpx.Client | None = None
) -> AsyncIterator[None]:
    """The playground's GitHub client and conversion workers, for the life of the app."""
    client = github_client or httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(settings.http_timeout_seconds, connect=10.0),
    )
    app.state.playground_browser = RepoBrowser(
        settings.repo_index_config, settings.github_token or None, client
    )
    manager = JobManager(
        settings,
        app.state.playground_browser,
        app.state.docling,
        app.state.indexer,
        app.state.qdrant,
    )
    try:
        await manager.start()
    except OSError as exc:
        # rag-api serves chat and ingests too: it runs on, and the playground says what is wrong.
        emit(logger, "playground_unavailable", level=logging.ERROR, error=str(exc))
        app.state.playground_jobs = None
    else:
        app.state.playground_jobs = manager
    try:
        yield
    finally:
        await manager.stop()
        if github_client is None:
            client.close()

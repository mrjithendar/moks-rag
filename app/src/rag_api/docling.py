"""Converts binary/rich documents (PDF, DOCX, HTML, ...) to Markdown via docling-serve's async API.

rag-api submits the file (/v1/convert/file/async), long-polls the task
(/v1/status/poll/{id}?wait=...) and then fetches the result (/v1/result/{id}). No single HTTP
request waits for a whole conversion, so a large PDF is not cut off by rag-api's HTTP timeout.
DOCLING_TIMEOUT_SECONDS bounds the whole conversion (empty = no limit).

A task can end "success" while the conversion did not: the result has its own status, and
"partial_success" (a page docling could not parse, a document timeout) still carries the text of
the other pages. /ingest (parse_file) uses only a result that is itself "success", so a part of a
file is never indexed as the whole of it. The playground chooses the options and reads the whole
result (convert), status included, to show what happened.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from rag_api import metrics
from rag_api.config import Settings
from rag_api.errors import DocumentConversionFailed, UpstreamError, upstream

DEPENDENCY = "docling-serve"
# Seconds one status request waits for the task to finish (server-side long poll); not a limit on
# the task.
_POLL_WAIT_SECONDS = 5.0

_PLAIN_TEXT_EXTENSIONS = frozenset(
    {".txt", ".md", ".mdx", ".rst", ".csv", ".json", ".yaml", ".yml"}
)
_PLAIN_TEXT_MIMES = frozenset(
    {"text/plain", "text/markdown", "text/x-markdown", "application/json"}
)
_DONE = frozenset({"success", "partial_success"})
_FAILED = frozenset({"failure", "skipped"})
# docling names a document by its content hash; the hash tells a reader nothing.
_DOCUMENT_HASH = re.compile(r"(document|key=)\s*[0-9a-f]{64}")
# How many of docling's errors an answer repeats.
_ERRORS_SHOWN = 3


def _extract_markdown(payload: dict[str, Any]) -> str | None:
    document = payload.get("document")
    if isinstance(document, dict):
        for key in ("md_content", "text_content"):
            value = document.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    documents = payload.get("documents")
    if isinstance(documents, list) and documents and isinstance(documents[0], dict):
        for key in ("md_content", "text_content"):
            value = documents[0].get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def result_errors(payload: dict[str, Any]) -> list[str]:
    """What a /v1/result body says went wrong, one line per error."""
    messages: list[str] = []
    for item in payload.get("errors") or []:
        if not isinstance(item, dict):
            continue
        text = _DOCUMENT_HASH.sub(r"\1", str(item.get("error_message") or ""))
        page = item.get("page_no")
        messages.append(f"page {page}: {text}" if page else text)
    return messages


def _check_result(payload: dict[str, Any]) -> None:
    """Refuse a result that is not a complete conversion."""
    status = payload.get("status")
    if status in (None, "success"):
        return
    errors = result_errors(payload)
    reason = "; ".join(errors[:_ERRORS_SHOWN]) or str(status)
    if len(errors) > _ERRORS_SHOWN:
        reason += f" (and {len(errors) - _ERRORS_SHOWN} more)"
    what = "converted only part of" if status == "partial_success" else "could not convert"
    raise DocumentConversionFailed(f"docling-serve {what} the file: {reason}")


class DoclingClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self._base_url = settings.docling_url.rstrip("/")
        self._timeout = settings.docling_timeout_seconds
        self._client = client

    @staticmethod
    def needs_docling(filename: str | None, content_type: str | None) -> bool:
        ext = os.path.splitext((filename or "").lower())[1]
        mime = (content_type or "").split(";")[0].strip().lower()
        return not (ext in _PLAIN_TEXT_EXTENSIONS or mime in _PLAIN_TEXT_MIMES)

    async def parse_file(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> str:
        """Convert one file to Markdown text."""
        payload = await self.convert(
            filename, content, content_type, {"to_formats": "md"}, timeout=self._timeout
        )
        _check_result(payload)
        markdown = _extract_markdown(payload)
        if not markdown:
            raise DocumentConversionFailed("docling-serve returned no text for the file")
        return markdown

    async def version(self) -> dict[str, str]:
        """docling-serve's own component versions."""
        with upstream(DEPENDENCY):
            resp = await self._client.get(f"{self._base_url}/version")
            resp.raise_for_status()
            body = resp.json()
        return {str(k): str(v) for k, v in body.items()} if isinstance(body, dict) else {}

    async def convert(
        self,
        filename: str,
        content: bytes,
        content_type: str | None,
        options: dict[str, Any],
        *,
        timeout: float | None,
        on_status: Callable[[str, int | None], None] | None = None,
    ) -> dict[str, Any]:
        """Convert one file with these form fields and return the body of /v1/result."""
        started = time.monotonic()
        files = {
            "files": (filename or "document", content, content_type or "application/octet-stream")
        }
        with metrics.stage("docling"), upstream(DEPENDENCY):
            resp = await self._client.post(
                f"{self._base_url}/v1/convert/file/async",
                files=files,
                data=options,
            )
            resp.raise_for_status()
            task_id = resp.json().get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise UpstreamError(DEPENDENCY, "accepted the file but returned no task_id")

            while True:
                if timeout is not None and time.monotonic() - started > timeout:
                    raise UpstreamError(
                        DEPENDENCY,
                        f"conversion did not finish within {timeout:g} s",
                        kind="timeout",
                    )
                poll = await self._client.get(
                    f"{self._base_url}/v1/status/poll/{task_id}",
                    params={"wait": _POLL_WAIT_SECONDS},
                )
                poll.raise_for_status()
                status = poll.json()
                task_status = str(status.get("task_status") or "")
                if on_status is not None:
                    position = status.get("task_position")
                    on_status(task_status, position if isinstance(position, int) else None)
                if task_status in _DONE:
                    break
                if task_status in _FAILED:
                    reason = status.get("error_message") or task_status
                    raise DocumentConversionFailed(
                        f"docling-serve could not convert the file: {reason}"
                    )

            result = await self._client.get(f"{self._base_url}/v1/result/{task_id}")
            result.raise_for_status()
            # A large document's result is megabytes of JSON: parsed off the event loop.
            payload = await asyncio.to_thread(result.json)

        return payload if isinstance(payload, dict) else {}

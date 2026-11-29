"""Conversion jobs: what was asked for, where each file is, and the worker that converts them.

A job is a set of files of one repository at one commit, converted with one set of options, either
to look at (action "test": nothing is indexed) or to index too (action "index"). Files wait in one
queue and are converted PLAYGROUND_CONCURRENCY at a time (empty = one), so a large selection cannot
pile up in docling-serve's memory.

Results live under PLAYGROUND_DIR/<job>/ (job.json, and per file <n>/file.json with its state beside
its outputs, so progress rewrites one small file however many were selected) and are removed after
PLAYGROUND_RETENTION_HOURS. A source file is only held in memory while it is converted; it is
never written there. rag-api runs as one replica: a job belongs to the process that runs it, and
one cut off by a restart is shown as "interrupted".
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_api import metrics
from rag_api.auth import Principal
from rag_api.config import Settings
from rag_api.docling import result_errors
from rag_api.errors import EmbeddingInputTooLong, UpstreamError
from rag_api.indexer import Indexer, IngestDoc, NoIndexableText, record_ingest
from rag_api.logs import emit
from rag_api.playground import formats, inspection
from rag_api.playground.options import ConversionOptions
from rag_api.playground.repos import Entry, FileTooLarge, RepoBrowser
from rag_api.repo_index import COLLECTION, PLAYGROUND, Repo, doc_id, document, file_url
from rag_api.store import QdrantStore

logger = logging.getLogger("rag_api.playground")

JOB_ID = re.compile(r"^[0-9a-f]{16}$")
_SWEEP_SECONDS = 300.0
_STORED_FIELDS = ("blob_sha", "indexed_via", "conversion_id", "commit_sha")
FINAL = frozenset({"done", "failed", "cancelled", "interrupted"})

Action = Literal["test", "index"]


class LogLine(BaseModel):
    at: float
    level: Literal["info", "warning", "error"] = "info"
    message: str


class IndexState(BaseModel):
    state: Literal["not_requested", "pending", "indexed", "unchanged", "skipped", "failed"]
    chunks: int | None = None
    detail: str = ""


class JobFile(BaseModel):
    path: str
    size: int
    blob_sha: str
    extension: str
    format: str
    mime: str
    url: str
    status: Literal[
        "queued",
        "downloading",
        "converting",
        "indexing",
        "done",
        "failed",
        "cancelled",
        "interrupted",
    ] = "queued"
    detail: str = ""
    error: str = ""
    warnings: list[str] = Field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None
    conversion_status: str = ""
    processing_seconds: float | None = None
    confidence: str = ""
    stats: dict[str, int | None] = Field(default_factory=dict)
    outputs: list[str] = Field(default_factory=list)  # "markdown", "json", "inspection"
    images: list[str] = Field(default_factory=list)
    index: IndexState
    log: list[LogLine] = Field(default_factory=list)

    def say(self, message: str, level: Literal["info", "warning", "error"] = "info") -> None:
        self.log.append(LogLine(at=time.time(), level=level, message=message))


class Job(BaseModel):
    id: str
    created_at: float
    created_by: str
    repo: str
    branch: str
    default_branch: str
    commit_sha: str
    action: Action
    options: ConversionOptions
    docling_version: str = ""
    cancel_requested: bool = False
    files: list[JobFile]

    @property
    def finished_at(self) -> float | None:
        if any(f.status not in FINAL for f in self.files):
            return None
        return max((f.finished_at or self.created_at for f in self.files), default=self.created_at)

    @property
    def status(self) -> str:
        states = {f.status for f in self.files}
        if states - FINAL:
            return "queued" if states == {"queued"} else "running"
        if "interrupted" in states:
            return "interrupted"
        if self.cancel_requested and "cancelled" in states:
            return "cancelled"
        failed = [f for f in self.files if f.status == "failed" or f.index.state == "failed"]
        if not failed:
            return "done"
        return "failed" if all(f.status == "failed" for f in self.files) else "done_with_errors"

    def view(self, with_log: bool = True) -> dict[str, Any]:
        data = self.model_dump()
        if not with_log:
            for item in data["files"]:
                item.pop("log")
        data["status"] = self.status
        data["finished_at"] = self.finished_at
        data["progress"] = {
            "total": len(self.files),
            "finished": sum(f.status in FINAL for f in self.files),
            "failed": sum(f.status == "failed" for f in self.files),
        }
        return data


class JobStore:
    """Jobs and their outputs as files."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def directory(self, job_id: str) -> Path:
        if not JOB_ID.fullmatch(job_id):
            raise KeyError(job_id)
        return self.root / job_id

    def file_directory(self, job_id: str, index: int) -> Path:
        return self.directory(job_id) / str(int(index))

    @staticmethod
    def _replace(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)

    def save(self, job: Job) -> None:
        """The whole job: when it is created, cancelled or found interrupted."""
        for index in range(len(job.files)):
            self.save_file(job, index)
        header = job.model_dump(exclude={"files"})
        header["file_count"] = len(job.files)
        self._replace(self.directory(job.id) / "job.json", json.dumps(header))

    def save_file(self, job: Job, index: int) -> None:
        path = self.file_directory(job.id, index) / "file.json"
        self._replace(path, job.files[index].model_dump_json())

    def _load(self, directory: Path) -> Job:
        header = json.loads((directory / "job.json").read_text("utf-8"))
        files = [
            JobFile.model_validate_json((directory / str(i) / "file.json").read_text("utf-8"))
            for i in range(int(header.pop("file_count")))
        ]
        return Job.model_validate({**header, "files": files})

    def write(self, job_id: str, index: int, name: str, data: bytes | str) -> None:
        directory = self.file_directory(job_id, index)
        directory.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            data = data.encode("utf-8")
        (directory / name).write_bytes(data)

    def read(self, job_id: str, index: int, name: str) -> bytes | None:
        try:
            return (self.file_directory(job_id, index) / name).read_bytes()
        except (FileNotFoundError, KeyError):
            return None

    def load_all(self) -> list[Job]:
        jobs: list[Job] = []
        if not self.root.is_dir():
            return jobs
        for directory in self.root.iterdir():
            if not JOB_ID.fullmatch(directory.name):
                continue
            try:
                jobs.append(self._load(directory))
            except (OSError, ValueError, KeyError) as exc:
                emit(
                    logger,
                    "playground_job_unreadable",
                    level=logging.WARNING,
                    job=directory.name,
                    error=type(exc).__name__,
                )
                shutil.rmtree(directory, ignore_errors=True)
        return jobs

    def remove(self, job_id: str) -> None:
        shutil.rmtree(self.directory(job_id), ignore_errors=True)


def _message(exc: BaseException) -> str:
    if isinstance(exc, UpstreamError):
        return f"{exc.dependency} {exc.message}"
    return str(exc) or type(exc).__name__


class JobManager:
    def __init__(
        self,
        settings: Settings,
        browser: RepoBrowser,
        docling: Any,
        indexer: Indexer,
        qdrant: QdrantStore,
    ) -> None:
        self._settings = settings
        self._browser = browser
        self._docling = docling
        self._indexer = indexer
        self._qdrant = qdrant
        self.store = JobStore(settings.playground_dir)
        self._jobs: dict[str, Job] = {}
        self._queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self._running: dict[tuple[str, int], asyncio.Task[None]] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self._docling_version = ""

    @property
    def timeout(self) -> float | None:
        cfg = self._settings
        return cfg.playground_conversion_timeout_seconds or cfg.docling_timeout_seconds

    async def docling_version(self) -> str:
        if not self._docling_version:
            versions = await self._docling.version()
            self._docling_version = " ".join(
                f"{name} {versions[name]}"
                for name in ("docling-serve", "docling")
                if name in versions
            )
        return self._docling_version

    # --- lifecycle --------------------------------------------------------------------------------

    async def start(self) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        for job in self.store.load_all():
            self._interrupt(job)
            self._jobs[job.id] = job
        self.sweep()
        workers = self._settings.playground_concurrency or 1
        self._tasks = [asyncio.create_task(self._worker()) for _ in range(workers)]
        self._tasks.append(asyncio.create_task(self._sweeper()))

    async def stop(self) -> None:
        for task in [*self._tasks, *self._running.values()]:
            task.cancel()
        await asyncio.gather(*self._tasks, *self._running.values(), return_exceptions=True)
        self._tasks = []
        for job in self._jobs.values():
            self._interrupt(job)

    def _interrupt(self, job: Job) -> None:
        cut = [f for f in job.files if f.status not in FINAL]
        for item in cut:
            item.status = "interrupted"
            item.finished_at = time.time()
            item.error = "rag-api restarted before this file was finished: run it again"
            item.say(item.error, "error")
        if cut:
            self.store.save(job)

    def sweep(self, now: float | None = None) -> list[str]:
        """Remove finished jobs older than the retention, if one is set."""
        hours = self._settings.playground_retention_hours
        if hours is None:
            return []
        limit = (now or time.time()) - hours * 3600
        old = [j.id for j in self._jobs.values() if (f := j.finished_at) is not None and f <= limit]
        for job_id in old:
            del self._jobs[job_id]
            self.store.remove(job_id)
        if old:
            emit(logger, "playground_jobs_expired", jobs=len(old))
        return old

    async def _sweeper(self) -> None:
        while True:
            await asyncio.sleep(_SWEEP_SECONDS)
            try:
                self.sweep()
            except OSError as exc:
                emit(logger, "playground_sweep_failed", level=logging.WARNING, error=str(exc))

    # --- jobs -------------------------------------------------------------------------------------

    def jobs(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    async def submit(
        self,
        principal: Principal,
        repo: Repo,
        branch: str,
        commit_sha: str,
        entries: list[Entry],
        options: ConversionOptions,
        action: Action,
    ) -> Job:
        files: list[JobFile] = []
        limit = self._settings.playground_max_file_bytes
        for entry in entries:
            fmt = formats.format_of(entry.path)
            item = JobFile(
                path=entry.path,
                size=entry.size,
                blob_sha=entry.sha,
                extension=formats.extension(entry.path),
                format=fmt.label if fmt else "",
                mime=fmt.mime if fmt else "",
                url=file_url(Repo(repo.full_name, commit_sha), entry.path),
                index=IndexState(state="pending" if action == "index" else "not_requested"),
            )
            problem = ""
            if fmt is None:
                problem = "not a format the playground converts"
            elif limit is not None and entry.size > limit:
                problem = f"{entry.size} bytes is larger than the limit of {limit} bytes"
            if problem:
                self._fail(item, problem)
            files.append(item)
        try:
            version = await self.docling_version()
        except UpstreamError:
            version = ""  # each file reports docling-serve's problem itself
        job = Job(
            id=secrets.token_hex(8),
            created_at=time.time(),
            created_by=principal.service,
            repo=repo.full_name,
            branch=branch,
            default_branch=repo.branch,
            commit_sha=commit_sha,
            action=action,
            options=options,
            docling_version=version,
            files=files,
        )
        self.store.save(job)
        self._jobs[job.id] = job
        for index, item in enumerate(files):
            if item.status == "queued":
                self._queue.put_nowait((job.id, index))
        emit(
            logger,
            "playground_job",
            job=job.id,
            service=principal.service_name,
            repo=job.repo,
            branch=branch,
            commit=commit_sha[:12],
            action=action,
            files=len(files),
        )
        return job

    def cancel(self, job: Job) -> None:
        job.cancel_requested = True
        for index, item in enumerate(job.files):
            if item.status == "queued":
                self._cancelled(item)
            # A file being indexed is left to finish: stopped between writing the new version
            # and removing the old one, both would be searchable.
            elif item.status != "indexing" and (task := self._running.get((job.id, index))):
                task.cancel()
        self.store.save(job)

    async def delete(self, job: Job) -> None:
        self.cancel(job)
        tasks = [t for (job_id, _), t in self._running.items() if job_id == job.id]
        await asyncio.gather(*tasks, return_exceptions=True)
        self._jobs.pop(job.id, None)
        self.store.remove(job.id)

    @staticmethod
    def _fail(item: JobFile, message: str) -> None:
        item.status = "failed"
        item.error = message
        item.detail = ""
        item.finished_at = time.time()
        if item.index.state == "pending":
            item.index = IndexState(state="skipped", detail="not converted")
        item.say(message, "error")

    @staticmethod
    def _cancelled(item: JobFile) -> None:
        item.status = "cancelled"
        item.detail = ""
        item.finished_at = time.time()
        if item.index.state == "pending":
            item.index = IndexState(state="skipped", detail="cancelled")
        item.say("cancelled", "warning")

    # --- the worker -------------------------------------------------------------------------------

    async def _worker(self) -> None:
        while True:
            job_id, index = await self._queue.get()
            job = self._jobs.get(job_id)
            if job is None or job.files[index].status != "queued":
                continue
            task = asyncio.create_task(self._run(job, index))
            self._running[(job_id, index)] = task
            try:
                # wait(), not await: cancelling one file must not cancel the worker.
                await asyncio.wait([task])
            finally:
                self._running.pop((job_id, index), None)
            # Cancelled before its first step: the task never got to say so itself.
            if job.cancel_requested and job.files[index].status not in FINAL:
                self._cancelled(job.files[index])
                if job_id in self._jobs:
                    self.store.save_file(job, index)

    async def _run(self, job: Job, index: int) -> None:
        item = job.files[index]
        item.started_at = time.time()
        try:
            await self._convert(job, index, item)
        except asyncio.CancelledError:
            if job.cancel_requested:
                self._cancelled(item)
            raise
        except (formats.InvalidFile, FileTooLarge) as exc:
            self._fail(item, str(exc))
        except Exception as exc:  # noqa: BLE001 - one file's failure must not stop the queue
            if not isinstance(exc, UpstreamError):
                logger.exception("playground conversion failed")
            self._fail(item, _message(exc))
        finally:
            if job.id in self._jobs:
                self.store.save_file(job, index)

    def _stage(self, job: Job, index: int, status: str, detail: str = "") -> None:
        job.files[index].status = status  # type: ignore[assignment]
        job.files[index].detail = detail
        self.store.save_file(job, index)

    async def _convert(self, job: Job, index: int, item: JobFile) -> None:
        repo = await self._browser.repo(job.repo, ())
        self._stage(job, index, "downloading")
        content = await self._browser.blob(
            repo, item.blob_sha, self._settings.playground_max_file_bytes
        )
        item.say(f"fetched {len(content)} bytes from GitHub (blob {item.blob_sha[:12]})")
        fmt = formats.validate(item.path, content)

        form = job.options.form(fmt, self.timeout)
        if job.options.page_range and fmt.key != "pdf":
            item.warnings.append("the page range applies to PDF only: the whole file was converted")
        sent = " ".join(f"{k}={','.join(v) if isinstance(v, list) else v}" for k, v in form.items())
        item.say(f"sent to docling-serve: {sent}")
        self._stage(job, index, "converting", "waiting for docling-serve")

        seen = ""

        def on_status(status: str, position: int | None) -> None:
            nonlocal seen
            detail = f"docling-serve: {status}"
            if status == "pending" and position is not None:
                detail += f" (queue position {position})"
            if detail != seen:
                seen = detail
                item.say(detail)
                self._stage(job, index, "converting", detail)

        result = await self._docling.convert(
            item.path.rsplit("/", 1)[-1],
            content,
            fmt.mime,
            form,
            timeout=self.timeout,
            on_status=on_status,
        )
        del content
        await self._keep_outputs(job, index, item, result)
        if item.status == "failed":
            return
        if job.action == "index":
            self._stage(job, index, "indexing", "chunking and embedding")
            await self._index(job, index, item)
        item.status = "done"
        item.detail = ""
        item.finished_at = time.time()
        item.say(f"finished in {item.finished_at - (item.started_at or 0):.1f} s")

    def _write_outputs(
        self, job_id: str, index: int, markdown: str, structure: Any, keep_markdown: bool
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        """Derive the inspector's data and write every output. Runs in a thread: a large result
        must not hold up the queries rag-api is serving. (inspector data, outputs, pictures)
        """
        data, images = inspection.inspect(markdown, structure)
        outputs: list[str] = []
        if keep_markdown:
            self.store.write(job_id, index, "document.md", markdown)
            outputs.append("markdown")
        if structure is not None:
            self.store.write(job_id, index, "document.json", json.dumps(structure))
            outputs.append("json")
        self.store.write(job_id, index, "inspection.json", json.dumps(data))
        outputs.append("inspection")
        for name, body in images:
            self.store.write(job_id, index, name, body)
        return data, outputs, [name for name, _ in images]

    async def _keep_outputs(
        self, job: Job, index: int, item: JobFile, result: dict[str, Any]
    ) -> None:
        item.conversion_status = str(result.get("status") or "")
        seconds = result.get("processing_time")
        item.processing_seconds = round(float(seconds), 3) if seconds is not None else None
        confidence = result.get("confidence") or {}
        item.confidence = str(confidence.get("mean_grade") or "").replace("unspecified", "")
        errors = result_errors(result)
        for message in errors:
            item.say(message, "warning" if item.conversion_status != "failure" else "error")

        exported = result.get("document") or {}
        markdown = exported.get("md_content") or ""
        structure = exported.get("json_content")
        if item.conversion_status in ("failure", "skipped") or (
            item.conversion_status == "partial_success" and not markdown and not structure
        ):
            self._fail(
                item, "; ".join(errors) or f"docling-serve answered {item.conversion_status}"
            )
            return
        if item.conversion_status == "partial_success":
            item.warnings.append("partly converted: see the log")

        data, item.outputs, item.images = await asyncio.to_thread(
            self._write_outputs, job.id, index, markdown, structure, job.options.markdown
        )
        item.stats = data["stats"]
        if job.options.markdown and not data["stats"]["chars"]:
            hint = " (OCR is off: a scanned page has no text without it)"
            item.warnings.append(
                "no text was extracted" + (hint if job.options.ocr == "off" else "")
            )
        for warning in item.warnings:
            item.say(warning, "warning")
        item.say(
            f"docling-serve: {item.conversion_status} in {item.processing_seconds} s, "
            f"{data['stats']['chars']} characters"
        )

    async def _index(self, job: Job, index: int, item: JobFile) -> None:
        """Send the converted text through the ingest pipeline, as the indexer would name it."""
        if item.conversion_status != "success":
            item.index = IndexState(state="skipped", detail="the conversion was not complete")
            return
        markdown = self.store.read(job.id, index, "document.md")
        text = inspection.strip_images((markdown or b"").decode("utf-8")).strip()
        if not text.replace("<!-- image -->", "").strip():
            item.index = IndexState(state="skipped", detail="there is no text to index")
            return

        labels = {"service": job.created_by, "collection": COLLECTION}
        try:
            await self._ingest(job, index, item, text)
        except (NoIndexableText, EmbeddingInputTooLong) as exc:
            metrics.INGESTS.labels(**labels, outcome="rejected").inc()
            item.index = IndexState(state="failed", detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - the conversion is still worth showing
            metrics.INGESTS.labels(**labels, outcome="error").inc()
            logger.exception("playground indexing failed")
            item.index = IndexState(state="failed", detail=_message(exc))
        level = "error" if item.index.state == "failed" else "info"
        chunks = f", {item.index.chunks} chunks" if item.index.chunks is not None else ""
        item.say(f"index: {item.index.state}{chunks} {item.index.detail}".strip(), level)

    async def _ingest(self, job: Job, index: int, item: JobFile, text: str) -> None:
        repo = Repo(job.repo, job.default_branch)
        identity = doc_id(repo, item.path)
        fingerprint = job.options.fingerprint(job.docling_version)
        stored = (
            await self._qdrant.document_fields(
                COLLECTION, {"repo": job.repo, "doc_id": identity}, _STORED_FIELDS
            )
        ).get(identity)
        if (
            stored
            and stored.get("indexed_via") == PLAYGROUND
            and stored.get("blob_sha") == item.blob_sha
            and stored.get("conversion_id") == fingerprint
        ):
            item.index = IndexState(
                state="unchanged",
                detail="this version of the file is already indexed with these options",
            )
            return

        principal_name = job.created_by
        # The same name, title, source and base metadata as the nightly indexer, so this replaces
        # its entry instead of adding a second one; indexed_via makes it leave this one alone until
        # the file changes.
        base = document(repo, item.path, b"")
        doc = IngestDoc(
            collection=COLLECTION,
            doc_id=identity,
            text=text,
            title=base["title"],
            source=base["source"],
            metadata={
                **base["metadata"],
                "blob_sha": item.blob_sha,
                "indexed_via": PLAYGROUND,
                "commit_sha": job.commit_sha,
                "filename": item.path.rsplit("/", 1)[-1],
                "mime": item.mime,
                "size_bytes": item.size,
                "pages": item.stats.get("pages") or 0,
                "converter": job.docling_version,
                "conversion_id": fingerprint,
                "conversion_ocr": job.options.ocr,
                "conversion_tables": job.options.tables,
                "title": base["title"],
                "source": base["source"],
                "ingested_by": principal_name,
            },
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            ingested_by=principal_name,
        )
        async with (
            self._indexer.document_turn(COLLECTION, identity) as waited,
            self._indexer.slot(),
        ):
            outcome = await self._indexer.ingest(doc)
        record_ingest(
            service=principal_name,
            metrics_service=principal_name,
            request_id=f"playground-{job.id}-{index}",
            collection=COLLECTION,
            doc_id=identity,
            outcome=outcome,
            parsed_via_docling=True,
            waited_s=waited,
        )
        item.index = IndexState(
            state="unchanged" if outcome.unchanged else "indexed", chunks=outcome.chunks
        )

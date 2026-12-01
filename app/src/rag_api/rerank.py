"""Optional cross-encoder reranker over the fused candidates. OFF by default (RERANKER_ENABLED).

The model and the gate come from moks-seo-agent (app/reranker.py, PR #31):
cross-encoder/ms-marco-MiniLM-L6-v2 at revision 233902d, its int8 ONNX export, baked into the image
at RERANKER_DIR with a pinned sha256 (Dockerfile). CPU only, ONNX Runtime. seo-agent measured +2.4
to +4.7 Recall@3 on its blog eval set; p95 on GitHub's Linux ARM runners was 2.9 s at 1 thread for
~10-20 candidates, so measure here before switching it on: rag_api.eval --compare-rerank (CronJob
rag-eval) reports both, and rag_api.rerank_check checks the int8 file against the fp32 model on the
CPU it runs on (README "Retrieval evaluation").

Search never fails because of the reranker: off, model missing, at its concurrency limit, past its
deadline or failing, the search keeps the fused order and says why (QueryResponse.reranker).

The deployment's switch (RERANKER_ENABLED) decides for every search; a service with "eval" in its
access rule may force it on or off for one search (POST /query `rerank`), which is how the
evaluation compares both on the same pod and index.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from rag_api import metrics
from rag_api.config import Settings
from rag_api.logs import emit
from rag_api.models import RetrievedChunk

logger = logging.getLogger("rag_api.rerank")

PASSAGE_CHARS = 2000


def passage_text(chunk: RetrievedChunk) -> str:
    title = chunk.metadata.get("title") or chunk.doc_id
    heading = chunk.metadata.get("heading_path") or ""
    return f"{title} › {heading}\n{chunk.text[:PASSAGE_CHARS]}"


class CrossEncoderReranker:
    MAX_TOKENS = 512

    def __init__(self, model_dir: str, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        self.name = f"onnx:{d.name}"
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.MAX_TOKENS)
        pad = self.tok.token_to_id("[PAD]") or self.tok.token_to_id("<pad>") or 0
        self.tok.enable_padding(pad_id=pad)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or 0  # 0 = ONNX Runtime's default
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            str(d / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def scores(self, query: str, passages: list[str]) -> list[float]:
        """One ONNX run per passage, never a batch. A batch pads every passage to the longest (up to
        MAX_TOKENS) and its activations grow with it: 20 passages in one run took this process from
        ~127 MiB to ~760 MiB, one at a time to ~220 MiB, in the same time (measured 2026-12-01 on
        an M-series Mac with the int8 model). With rag-api's 768Mi limit, one batch of 20 got the
        pod OOM-killed; now its memory is bounded by a single passage, whatever the candidates."""
        import numpy as np

        out: list[float] = []
        for passage in passages:
            e = self.tok.encode(query, passage)
            feed = {
                "input_ids": np.array([e.ids], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask], dtype=np.int64),
            }
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids], dtype=np.int64)
            logits = np.asarray(self.session.run(None, feed)[0]).reshape(-1)
            out.append(float(logits[0]))
        return out


@dataclass(frozen=True)
class Reranked:
    """One search's reranking: the chunks it returns, what happened, and, when the model ran, how
    many fused results it read and how long the search waited for it (from the start of the
    computation; loading the model on first use is not counted)."""

    chunks: list[RetrievedChunk]
    outcome: str  # applied | off | unavailable | busy | timeout | error
    seconds: float | None = None
    candidates: int = 0


class RerankGate:
    """Applies the reranker to one search, or says why it did not. The model loads on first use; a
    failed load is remembered until restart. A rerank's slot is freed when its computation ends, not
    when the search stops waiting (a native ONNX call cannot be interrupted).
    """

    def __init__(
        self,
        settings: Settings,
        factory: Callable[[str, int | None], Any] = CrossEncoderReranker,
    ) -> None:
        self._settings = settings
        self._factory = factory
        self._model: Any = None
        self.load_error: str | None = None
        self._loading = asyncio.Lock()
        self.running = 0

    @property
    def available(self) -> bool:
        """The image has a model to load (RERANKER_DIR)."""
        return bool(self._settings.reranker_dir)

    @property
    def enabled(self) -> bool:
        """The deployment's switch: every search is reranked."""
        return self._settings.reranker_enabled and self.available

    def wanted(self, force: bool | None = None) -> bool:
        """Whether a search should be reranked: the deployment's switch, or `force` (one search's
        POST /query `rerank`: True = on, False = off) when given."""
        return self.enabled if force is None else (force and self.available)

    def candidates(
        self, top_k: int, *, force: bool | None = None, candidates: int | None = None
    ) -> int:
        """How many fused results a search should fetch for the reranker to read: `candidates` (one
        search's), else RERANKER_CANDIDATES, else top_k (it only reorders them)."""
        if not self.wanted(force):
            return top_k
        return max(top_k, candidates or self._settings.reranker_candidates or top_k)

    @property
    def model_name(self) -> str | None:
        if self._model is not None:
            return str(self._model.name)
        return f"onnx:{Path(self._settings.reranker_dir).name}" if self.available else None

    def status(self) -> dict[str, Any]:
        """The switch, the model and its limits as configured (GET /admin/reranker)."""
        s = self._settings
        return {
            "enabled": self.enabled,
            "available": self.available,
            "model": self.model_name,
            "loaded": self._model is not None,
            "load_error": self.load_error,
            "running": self.running,
            "candidates": s.reranker_candidates,
            "timeout_ms": s.reranker_timeout_ms,
            "max_concurrent": s.reranker_max_concurrent,
            "threads": s.reranker_threads,
        }

    async def _load(self) -> Any:
        if self._model is not None or self.load_error is not None:
            return self._model
        async with self._loading:
            if self._model is None and self.load_error is None:
                try:
                    self._model = await asyncio.to_thread(
                        self._factory, self._settings.reranker_dir, self._settings.reranker_threads
                    )
                    emit(logger, "reranker_loaded", model=self._model.name)
                except Exception as exc:  # noqa: BLE001 - missing files, a broken model: search goes on
                    self.load_error = type(exc).__name__
                    emit(
                        logger, "reranker_load_failed", level=logging.WARNING, error=self.load_error
                    )
        return self._model

    def _done(self, task: asyncio.Future[Any], started: float) -> None:
        self.running -= 1
        metrics.STAGE_DURATION.labels(stage="rerank").observe(time.perf_counter() - started)
        if not task.cancelled() and task.exception() is not None:
            emit(
                logger,
                "reranker_failed",
                level=logging.WARNING,
                error=type(task.exception()).__name__,
            )

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
        *,
        force: bool | None = None,
    ) -> Reranked:
        result = await self._rerank(query, chunks, top_k, force)
        metrics.RERANKS.labels(outcome=result.outcome).inc()
        return result

    async def _rerank(
        self, query: str, chunks: list[RetrievedChunk], top_k: int, force: bool | None
    ) -> Reranked:
        if force and not self.available:
            return Reranked(chunks[:top_k], "unavailable")
        if not self.wanted(force):
            return Reranked(chunks[:top_k], "off")
        if not chunks:
            return Reranked([], "applied")
        model = await self._load()
        if model is None:
            return Reranked(chunks[:top_k], "unavailable")
        limit = self._settings.reranker_max_concurrent
        if limit is not None and self.running >= limit:
            return Reranked(chunks[:top_k], "busy")
        self.running += 1
        started = time.perf_counter()
        task = asyncio.ensure_future(
            asyncio.to_thread(model.scores, query, [passage_text(c) for c in chunks])
        )
        task.add_done_callback(lambda t: self._done(t, started))
        timeout_ms = self._settings.reranker_timeout_ms
        try:
            scores = await asyncio.wait_for(
                asyncio.shield(task), timeout_ms / 1000 if timeout_ms else None
            )
        except TimeoutError:
            return Reranked(chunks[:top_k], "timeout", time.perf_counter() - started, len(chunks))
        except Exception:  # noqa: BLE001
            return Reranked(chunks[:top_k], "error", time.perf_counter() - started, len(chunks))
        waited = time.perf_counter() - started
        if len(scores) != len(chunks):
            return Reranked(chunks[:top_k], "error", waited, len(chunks))
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])
        ranked = [
            chunks[i].model_copy(update={"rerank_score": round(scores[i], 6)})
            for i in order[:top_k]
        ]
        return Reranked(ranked, "applied", waited, len(chunks))


# --- where it runs -------------------------------------------------------------------------------

# CPU features that decide how fast int8 matrix products run: x86 VNNI/AMX (without them ONNX
# Runtime falls back to slower AVX2 int8 kernels), Arm dot-product and int8 matrix multiply.
INT8_FEATURES = frozenset(
    {
        "avx2",
        "avx512f",
        "avx512_vnni",
        "avx_vnni",
        "amx_int8",
        "asimddp",
        "i8mm",
        "sve",
    }
)


def _cpu_features(cpuinfo: str) -> list[str] | None:
    for line in cpuinfo.splitlines():
        name, _, value = line.partition(":")
        if name.strip().lower() in ("flags", "features"):
            return sorted(INT8_FEATURES & set(value.split()))
    return None


def _cgroup_cpu_limit(root: Path) -> float | None:
    """The container's CPU limit in CPUs (cgroup v2 cpu.max, else v1 CFS quota); None = no limit."""
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        return None if quota == "max" else round(int(quota) / int(period), 3)
    except (OSError, ValueError):
        pass
    try:
        quota_us = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period_us = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        return None if quota_us <= 0 else round(quota_us / period_us, 3)
    except (OSError, ValueError):
        return None


def host_info(
    cpuinfo_path: Path = Path("/proc/cpuinfo"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> dict[str, Any]:
    """What decides the reranker's speed where this process runs, read from the kernel (nothing is
    measured): CPU architecture, its int8 features, the container's CPU limit, and the CPUs the node
    has. With RERANKER_THREADS empty, ONNX Runtime picks its thread count from the CPUs it detects
    on the node, which can be more than the container's limit."""
    try:
        features = _cpu_features(cpuinfo_path.read_text(errors="replace"))
    except OSError:
        features = None
    try:
        ort_version: str | None = metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        ort_version = None
    return {
        "arch": platform.machine(),
        "node_cpus": os.cpu_count(),
        "cpu_limit": _cgroup_cpu_limit(cgroup_root),
        "int8_cpu_features": features,
        "onnxruntime": ort_version,
    }

"""FastAPI application entrypoint for moks-rag."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from pydantic import ValidationError

from rag_api import __version__, drafting, labeling, metrics, playground
from rag_api.auth import (
    AccessLogMiddleware,
    AuthDep,
    Principal,
    TokenRegistry,
    configure_logging,
    log_event,
)
from rag_api.chunking import InvalidChunkSettings
from rag_api.config import COLLECTIONS, VIRTUAL_MODELS, CollectionName, Settings, get_settings
from rag_api.db import FEEDBACK_GRADES, EvalMetricsCollector, Records, registered
from rag_api.docling import DoclingClient
from rag_api.embeddings import EmbeddingClient
from rag_api.errors import (
    DocumentConversionFailed,
    EmbeddingInputTooLong,
    UpstreamError,
    from_httpx,
)
from rag_api.indexer import Indexer, IngestDoc, NoIndexableText, record_ingest
from rag_api.llm import COST_KEY, DONE, LiteLLMClient, LLMStream
from rag_api.ml import models as _model_kinds  # noqa: F401 - registers the model kinds
from rag_api.ml import runs as ml_runs
from rag_api.ml.kinds import GLOBAL, KINDS
from rag_api.ml.registry import MlMetricsCollector, MlStore, ModelRegistry
from rag_api.models import (
    ChatCompletionChoice,
    ChatCompletionMessageOut,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    ChatMessage,
    CollectionsStatusResponse,
    CollectionStatus,
    DeleteDocumentResponse,
    EvalDraftRequest,
    EvalDraftResponse,
    EvalEmbedRequest,
    EvalEmbedResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestJSONRequest,
    IngestResponse,
    ListDocumentsRequest,
    ListDocumentsResponse,
    MlModelsResponse,
    MlOverrideRequest,
    MlRunRequest,
    MlRunResponse,
    ModelCard,
    ModelListResponse,
    QueryRequest,
    QueryResponse,
    RerankerStatusResponse,
    RetrievedChunk,
    RouteLabelsRequest,
    RouteLabelsResponse,
)
from rag_api.prompts import (
    DEFAULT_QUERY_PROMPT,
    condense_request,
    grounded_user_message,
    is_open_webui_task,
    system_prompt,
)
from rag_api.rerank import Reranked, RerankGate, host_info
from rag_api.store import HIDDEN_KEYS, Hybrid, QdrantStore
from rag_api.verification.contract import (
    MAX_CLAIMS,
    MAX_DEADLINE_SECONDS,
    VerifyClaimsRequest,
    VerifyClaimsResponse,
    summarize,
    text_sha256,
)
from rag_api.verification.graph import LangGraphVerifier
from rag_api.verification.service import ClaimVerifier, VerificationContext

logger = logging.getLogger("rag_api.main")

_FILTER_KEY = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
FUSION = "fusion_weights"  # the model kind that weighs dense against sparse in rank fusion
ROUTER = "router"  # the model kind that picks the collection of an "auto" search
RANKER = "ranker"  # the model kind that orders a search's results, learned from feedback


def weights_list(weights: tuple[float, float] | None) -> list[float] | None:
    return list(weights) if weights is not None else None


@dataclass
class Retrieval:
    """One search's chunks and how they were found."""

    chunks: list[RetrievedChunk]
    reranked: Reranked
    timings: dict[str, float]
    decisions: dict[str, Any]  # its model-backed steps, as the query log stores them
    hybrid: Hybrid | None = None  # one collection's search
    fusion_from: str = "rule"  # what decided its fusion weights: QueryResponse.ml["fusion_weights"]
    collections: list[str] | None = None  # "auto": the collections searched
    route: dict[str, Any] | None = None  # "auto": the router's choice
    searched: list[dict[str, Any]] | None = None  # "auto": per collection searched
    router_from: str | None = None  # "auto": QueryResponse.ml["router"]
    ranker_from: str | None = None  # QueryResponse.ml["ranker"] (one collection)
    positions: list[int] | None = None  # each chunk's place before the ranker (1 = first)


def _extract_answer_and_usage(
    llm_response: dict[str, Any],
) -> tuple[str, str | None, ChatCompletionUsage]:
    choices = llm_response.get("choices") or []
    content = ""
    finish_reason: str | None = "stop"
    if choices:
        first = choices[0]
        message = first.get("message") or {}
        content = str(message.get("content") or "")
        finish_reason = first.get("finish_reason", "stop")

    usage_raw = llm_response.get("usage") or {}
    usage = ChatCompletionUsage(
        prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
        completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        total_tokens=int(usage_raw.get("total_tokens") or 0),
    )
    return content, finish_reason, usage


# Payload fields a filter may not name: the chunk text and the stored source document are large, and
# the first filter on a key makes Qdrant index it.
_UNFILTERABLE = ("text", *HIDDEN_KEYS)


def _check_filters(filters: dict[str, Any] | None) -> None:
    for key in filters or {}:
        root = key.split(".", 1)[0]
        if not _FILTER_KEY.match(key) or root in _UNFILTERABLE:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"filter key {key!r} is not a filterable payload field",
            )


def _validation_detail(exc: ValidationError) -> Any:
    return jsonable_encoder(exc.errors(include_url=False, include_context=False))


def _upstream_response(request: Request, exc: UpstreamError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    log_event(
        "upstream_error",
        request_id=request_id,
        dependency=exc.dependency,
        kind=exc.kind,
        upstream_status=exc.status,
        detail=exc.message[:300],
    )
    headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
    return JSONResponse(
        status_code=exc.http_status,
        content={
            "detail": f"{exc.dependency} {exc.message}",
            "dependency": exc.dependency,
            "kind": exc.kind,
            "request_id": request_id,
        },
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    *,
    docling_client: Any = None,
    embedding_client: Any = None,
    qdrant_store: Any = None,
    litellm_client: Any = None,
    reranker: Any = None,
    github_client: httpx.Client | None = None,
    records: Any = None,
    model_registry: Any = None,
    claim_verifier: ClaimVerifier | None | Literal["default"] = "default",
) -> FastAPI:
    """Build and wire the FastAPI application (supports dependency injection for tests)."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    tokens = TokenRegistry(cfg)
    for problem in tokens.problems:
        logger.warning(json.dumps({"event": "access_config_problem", "detail": problem}))

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.http_timeout_seconds, connect=10.0)
        )
        application.state.http_client = http_client
        application.state.docling = docling_client or DoclingClient(cfg, http_client)
        application.state.embeddings = embedding_client or EmbeddingClient(cfg, http_client)
        application.state.qdrant = qdrant_store or QdrantStore(cfg)
        application.state.litellm = litellm_client or LiteLLMClient(cfg, http_client)
        application.state.reranker = reranker or RerankGate(cfg)
        application.state.indexer = Indexer(
            cfg, application.state.qdrant, application.state.embeddings
        )
        # The database (db.py): started in the background, never waited for.
        application.state.records = records
        if records is None and cfg.database_url:
            application.state.records = Records(cfg)
            await application.state.records.start()
        # The models (ml/registry.py): read from the database, reloaded when they change.
        if model_registry is not None:
            application.state.models = model_registry
        else:
            store = application.state.records
            application.state.models = ModelRegistry(
                MlStore(store.pool) if store is not None and hasattr(store, "pool") else None
            )
        store = application.state.records
        migrated = (lambda: bool(store.migrated)) if hasattr(store, "migrated") else None
        refresher = asyncio.create_task(
            application.state.models.run(cfg.ml_refresh_seconds, ready=migrated)
        )
        if cfg.metrics_port:
            metrics.start_metrics_server(cfg.metrics_port)
        exported = contextlib.ExitStack()
        if cfg.metrics_port:
            exported.enter_context(registered(MlMetricsCollector(application.state.models)))
            if cfg.database_url:
                exported.enter_context(registered(EvalMetricsCollector(cfg)))

        if cfg.ensure_collections_on_startup:
            try:
                await application.state.qdrant.ensure_collections()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    json.dumps({"event": "qdrant_bootstrap_deferred", "error": type(exc).__name__})
                )

        with exported:
            if cfg.playground_dir:
                async with playground.running(application, cfg, github_client):
                    yield
            else:
                yield

        refresher.cancel()
        if records is None and application.state.records is not None:
            await application.state.records.close()
        await http_client.aclose()
        if qdrant_store is None:
            await application.state.qdrant.close()

    app = FastAPI(
        title="moks-rag API",
        version=__version__,
        root_path=cfg.root_path,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.tokens = tokens
    # The claim-verification backend (verification/service.py): the LangGraph workflow by default
    # (verification/graph.py, KAN-237). None: the route answers 503 kind "disabled" even when
    # CLAIM_VERIFICATION_ENABLED is true.
    app.state.claim_verifier = (
        LangGraphVerifier() if isinstance(claim_verifier, str) else claim_verifier
    )
    app.add_middleware(AccessLogMiddleware)
    if cfg.playground_dir:
        playground.install(app, cfg)

    # --- Error mapping ---

    @app.exception_handler(UpstreamError)
    async def upstream_error_handler(request: Request, exc: UpstreamError) -> JSONResponse:
        return _upstream_response(request, exc)

    @app.exception_handler(httpx.HTTPError)
    async def httpx_error_handler(request: Request, exc: httpx.HTTPError) -> JSONResponse:
        return _upstream_response(request, from_httpx("dependency", exc))

    try:
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        @app.exception_handler(UnexpectedResponse)
        async def qdrant_status_handler(request: Request, exc: UnexpectedResponse) -> JSONResponse:
            code = exc.status_code or 500
            kind = "unavailable" if code in (502, 503, 504) else "error"
            return _upstream_response(
                request, UpstreamError("qdrant", f"answered HTTP {code}", kind=kind, status=code)
            )

        @app.exception_handler(ResponseHandlingException)
        async def qdrant_transport_handler(
            request: Request, exc: ResponseHandlingException
        ) -> JSONResponse:
            source = getattr(exc, "source", None)
            kind = "timeout" if isinstance(source, httpx.TimeoutException) else "unavailable"
            return _upstream_response(request, UpstreamError("qdrant", "unreachable", kind=kind))
    except ImportError:  # pragma: no cover
        pass

    @app.exception_handler(EmbeddingInputTooLong)
    async def too_long_handler(request: Request, exc: EmbeddingInputTooLong) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(DocumentConversionFailed)
    async def conversion_handler(request: Request, exc: DocumentConversionFailed) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(NoIndexableText)
    async def no_text_handler(request: Request, exc: NoIndexableText) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # --- Helpers ---

    async def search_one(
        request: Request,
        principal: Principal,
        collection: str,
        dense: list[float],
        sparse: Any,
        *,
        top_k: int,
        filters: dict[str, Any] | None,
        min_dense_score: float | None,
        fusion_weights: tuple[float, float] | None,
        fusion_lists: bool = False,
    ) -> tuple[Hybrid, str]:
        """One collection's hybrid search, fused with the request's weights, else the
        fusion_weights model's or plain RRF (its rule). Weights Qdrant refuses fall back to plain
        RRF, said and counted. Returns the search and what decided its fusion."""
        weights, fusion_from = ml_choice(request, FUSION, collection, fusion_weights, rule=None)
        hybrid = await request.app.state.qdrant.hybrid_search(
            collection=collection,
            dense_vector=dense,
            sparse_vector=sparse,
            top_k=top_k,
            filters=filters,
            min_dense_score=min_dense_score,
            fusion_weights=weights,
            with_lists=fusion_lists,
        )
        if hybrid.fallback is not None:
            metrics.ML_FALLBACKS.labels(kind=FUSION, collection=collection).inc()
            log_event(
                "ml_fallback",
                request_id=principal.request_id,
                kind=FUSION,
                collection=collection,
                decided_by=fusion_from,
                reason=hybrid.fallback,
            )
            failed = "request" if fusion_from == "request" else "model"
            fusion_from = f"rule ({failed} failed)"
        return hybrid, fusion_from

    async def retrieve(
        request: Request,
        principal: Principal,
        *,
        collection: str,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        min_dense_score: float | None,
        endpoint: str,
        rerank: bool | None = None,
        rerank_candidates: int | None = None,
        fusion_weights: tuple[float, float] | None = None,
        fusion_lists: bool = False,
    ) -> Retrieval:
        """Embed, hybrid search, rerank. `rerank` forces the reranker on/off for this search (None =
        the deployment's switch); `fusion_weights` the request's own RRF weights (None = the
        fusion_weights model or its rule, plain RRF). Also returns each step's server-side time in
        milliseconds."""
        _check_filters(filters)
        state = request.app.state
        timings: dict[str, float] = {}
        started = time.perf_counter()
        dense, sparse = await state.embeddings.embed_query(query)
        timings["embed_query"] = round((time.perf_counter() - started) * 1000, 2)
        gate: RerankGate = state.reranker
        started = time.perf_counter()
        hybrid, fusion_from = await search_one(
            request,
            principal,
            collection,
            dense,
            sparse,
            top_k=gate.candidates(top_k, force=rerank, candidates=rerank_candidates),
            filters=filters,
            min_dense_score=min_dense_score,
            fusion_weights=fusion_weights,
            fusion_lists=fusion_lists,
        )
        timings["search"] = round((time.perf_counter() - started) * 1000, 2)
        reranked = await gate.rerank(query, hybrid.chunks, top_k, force=rerank)
        if reranked.seconds is not None:
            timings["rerank"] = round(reranked.seconds * 1000, 2)
        chunks, positions, ranker_from = order_results(
            request, principal, collection, query, reranked.chunks, timings
        )
        metrics.RETRIEVALS.labels(
            service=principal.metrics_service, collection=collection, endpoint=endpoint
        ).inc()
        if not chunks:
            metrics.ZERO_HITS.labels(service=principal.metrics_service, collection=collection).inc()
        decisions = {
            FUSION: fusion_from,
            "fusion_weights_used": weights_list(hybrid.weights),
            RANKER: ranker_from,
        }
        return Retrieval(
            chunks,
            reranked,
            timings,
            decisions,
            hybrid=hybrid,
            fusion_from=fusion_from,
            ranker_from=ranker_from,
            positions=positions,
        )

    def order_results(
        request: Request,
        principal: Principal,
        collection: str,
        query: str,
        chunks: list[RetrievedChunk],
        timings: dict[str, float],
    ) -> tuple[list[RetrievedChunk], list[int], str]:
        """The ranker model's order of a search's results, else theirs (the rule). Returns the
        chunks, each one's place before (1 = first) and what decided. A ranker that fails is the
        rule, said and counted."""
        positions = list(range(1, len(chunks) + 1))
        ranker, ranker_from = ml_choice(request, RANKER, collection, None, rule=None)
        if ranker is None or len(chunks) < 2:
            return chunks, positions, ranker_from
        started = time.perf_counter()
        results = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.metadata.get("chunk_index"),
                "score": c.score,
                "dense_score": c.dense_score,
                "rerank_score": c.rerank_score,
            }
            for c in chunks
        ]
        try:
            order, scores = ranker.order(query, results)
        except Exception as exc:  # noqa: BLE001 - a model never fails a search
            metrics.ML_FALLBACKS.labels(kind=RANKER, collection=collection).inc()
            log_event(
                "ml_fallback",
                request_id=principal.request_id,
                kind=RANKER,
                collection=collection,
                decided_by=ranker_from,
                reason=f"{type(exc).__name__}: {exc}"[:300],
            )
            return chunks, positions, "rule (model failed)"
        timings["ranker"] = round((time.perf_counter() - started) * 1000, 2)
        ranked = [chunks[i].model_copy(update={"ranker_score": round(scores[i], 6)}) for i in order]
        return ranked, [i + 1 for i in order], ranker_from

    def route_query(
        request: Request, principal: Principal, readable: list[str], dense: list[float], route: str
    ) -> tuple[list[str], str, dict[str, Any]]:
        """The collections an "auto" search reads, what decided it, and the router's choice. The
        rule: every collection the caller may read. The router's model: only its likeliest
        collection, when its probability reaches the threshold it was trained with (and the
        caller may read it); otherwise the rule. A router that fails is the rule, said and
        counted."""
        if route != "default":  # the request's own route (eval): "all", or one collection
            metrics.ML_DECISIONS.labels(kind=ROUTER, collection=GLOBAL, mode="request").inc()
            if route == "all":
                return readable, "request", {"to": None}
            if route not in readable:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Service '{principal.service}' may not read collection '{route}'",
                )
            return [route], "request", {"to": route}
        decision = request.app.state.models.decide(ROUTER, GLOBAL)
        metrics.ML_DECISIONS.labels(kind=ROUTER, collection=GLOBAL, mode=decision.mode).inc()
        if decision.mode != "model":
            return readable, decision.label, {"to": None}
        router = decision.model
        try:
            best, probability = router.route(dense)
        except Exception as exc:  # noqa: BLE001 - a model never fails a search
            metrics.ML_FALLBACKS.labels(kind=ROUTER, collection=GLOBAL).inc()
            log_event(
                "ml_fallback",
                request_id=principal.request_id,
                kind=ROUTER,
                collection=GLOBAL,
                decided_by=decision.label,
                reason=f"{type(exc).__name__}: {exc}"[:300],
            )
            return readable, "rule (model failed)", {"to": None}
        choice: dict[str, Any] = {
            "to": None,
            "best": best,
            "probability": round(probability, 4),
            "threshold": router.threshold,
        }
        if best in readable and probability >= router.threshold:
            choice["to"] = best
            return [best], decision.label, choice
        return readable, decision.label, choice

    async def retrieve_auto(
        request: Request,
        principal: Principal,
        *,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
        min_dense_score: float | None,
        endpoint: str,
        rerank: bool | None = None,
        rerank_candidates: int | None = None,
        route: str = "default",
    ) -> Retrieval:
        """An "auto" search: the query is embedded once, the router picks the collections
        (route_query), each is searched with its own floor and fusion (a request's floor wins),
        and the hits are merged by dense score (a fused score only orders one collection's), then
        reranked."""
        _check_filters(filters)
        readable = [c for c in COLLECTIONS if principal.can_read(c)]
        if not readable:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Service '{principal.service}' may not read any collection",
            )
        state = request.app.state
        timings: dict[str, float] = {}
        started = time.perf_counter()
        dense, sparse = await state.embeddings.embed_query(query)
        timings["embed_query"] = round((time.perf_counter() - started) * 1000, 2)
        targets, router_from, choice = route_query(request, principal, readable, dense, route)
        gate: RerankGate = state.reranker
        candidates = gate.candidates(top_k, force=rerank, candidates=rerank_candidates)
        searched: list[dict[str, Any]] = []
        merged: list[RetrievedChunk] = []
        started = time.perf_counter()
        for collection in targets:
            floor, floor_from = ml_choice(
                request, "min_dense_score", collection, min_dense_score, rule=None
            )
            hybrid, fusion_from = await search_one(
                request,
                principal,
                collection,
                dense,
                sparse,
                top_k=candidates,
                filters=filters,
                min_dense_score=floor,
                fusion_weights=None,
            )
            merged.extend(hybrid.chunks)
            searched.append(
                {
                    "collection": collection,
                    "hits": len(hybrid.chunks),
                    "min_dense_score": floor,
                    "min_dense_score_from": floor_from,
                    "fusion_weights": weights_list(hybrid.weights),
                    "fusion_weights_from": fusion_from,
                }
            )
        timings["search"] = round((time.perf_counter() - started) * 1000, 2)
        if len(targets) > 1:  # one collection keeps its own (fused) order: a plain search of it
            merged.sort(key=lambda c: 2.0 if c.dense_score is None else -c.dense_score)
        reranked = await gate.rerank(query, merged[:candidates], top_k, force=rerank)
        if reranked.seconds is not None:
            timings["rerank"] = round(reranked.seconds * 1000, 2)
        metrics.RETRIEVALS.labels(
            service=principal.metrics_service, collection="auto", endpoint=endpoint
        ).inc()
        if not reranked.chunks:
            metrics.ZERO_HITS.labels(service=principal.metrics_service, collection="auto").inc()
        return Retrieval(
            reranked.chunks,
            reranked,
            timings,
            {ROUTER: router_from, "route": choice, "searched": searched},
            collections=targets,
            route=choice,
            searched=searched,
            router_from=router_from,
        )

    def ml_choice(
        request: Request, kind: str, collection: str, requested: Any, rule: Any
    ) -> tuple[Any, str]:
        """One model-backed value of a search and what decided it: the request's own value, else
        the kind's model when the registry says model (its loaded value), else `rule`."""
        if requested is not None:
            metrics.ML_DECISIONS.labels(kind=kind, collection=collection, mode="request").inc()
            return requested, "request"
        decision = request.app.state.models.decide(kind, collection)
        metrics.ML_DECISIONS.labels(kind=kind, collection=collection, mode=decision.mode).inc()
        if decision.mode == "model":
            return decision.model, decision.label
        return rule, decision.label

    def record_search(
        request: Request,
        principal: Principal,
        *,
        endpoint: str,
        collection: str,
        query: str,
        top_k: int,
        min_dense_score: float | None,
        filters: dict[str, Any] | None,
        found: Retrieval,
        rerank_mode: str,
        floor_source: str = "request",
    ) -> None:
        """Queue one search for rag_query_log (QUERY_LOG_ENABLED; never the excluded services). The
        scores are the ones this search saw: training uses them as they were, never recomputed."""
        store: Records | None = request.app.state.records
        service = principal.metrics_service  # the token's owner, never a claimed name
        if store is None or not cfg.query_log_enabled or service in cfg.query_log_exclude_services:
            return
        store.log_query(
            {
                "request_id": principal.request_id,
                "service": service,
                "endpoint": endpoint,
                "collection": collection,
                "query": query,
                "top_k": top_k,
                "min_dense_score": min_dense_score,
                "filters": filters,
                "decisions": {
                    "reranker": found.reranked.outcome,
                    "rerank": rerank_mode,
                    "rerank_candidates": found.reranked.candidates,
                    "min_dense_score": floor_source,
                    **found.decisions,
                },
                "results": [
                    {
                        "rank": rank,
                        "doc_id": c.doc_id,
                        "chunk_id": c.id,
                        "chunk_index": c.metadata.get("chunk_index"),
                        "score": c.score,
                        "dense_score": c.dense_score,
                        "rerank_score": c.rerank_score,
                        "ranker_score": c.ranker_score,
                        # its place before the ranker: what the ranker's features read
                        "position": found.positions[rank - 1] if found.positions else rank,
                        "collection": c.collection,
                    }
                    for rank, c in enumerate(found.chunks, start=1)
                ],
                "timings": found.timings,
            }
        )

    async def complete(
        request: Request,
        principal: Principal,
        *,
        model: str,
        purpose: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        labels = {"service": principal.metrics_service, "model": model, "purpose": purpose}
        try:
            with metrics.stage("llm"):
                resp = await request.app.state.litellm.chat_completions(
                    model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
                )
        except Exception:
            metrics.LLM_REQUESTS.labels(**labels, outcome="error").inc()
            raise
        metrics.LLM_REQUESTS.labels(**labels, outcome="ok").inc()
        metrics.record_usage(principal.metrics_service, model, purpose, resp.get("usage"))
        metrics.record_cost(principal.metrics_service, model, purpose, resp.get(COST_KEY))
        return resp

    def stream_response(
        principal: Principal,
        stream: LLMStream,
        *,
        model: str,
        virtual_model: str,
        purpose: str,
        log_fields: dict[str, Any],
    ) -> StreamingResponse:
        started = time.perf_counter()

        async def body() -> AsyncIterator[str]:
            outcome = "ok"
            try:
                async for event in stream.events():
                    if event == DONE:
                        yield "data: [DONE]\n\n"
                        continue
                    assert isinstance(event, dict)
                    event["model"] = virtual_model
                    yield f"data: {json.dumps(event)}\n\n"
            except UpstreamError as exc:
                outcome = "error"
                error = {
                    "message": f"{exc.dependency} {exc.message}",
                    "type": "upstream_error",
                    "code": exc.kind,
                }
                yield f"data: {json.dumps({'error': error})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                await stream.aclose()
                metrics.LLM_REQUESTS.labels(
                    service=principal.metrics_service, model=model, purpose=purpose, outcome=outcome
                ).inc()
                metrics.record_usage(principal.metrics_service, model, purpose, stream.usage)
                metrics.STAGE_DURATION.labels(stage="llm").observe(time.perf_counter() - started)
                log_event(
                    "openai_stream_finished",
                    **log_fields,
                    outcome=outcome,
                    finish_reason=stream.finish_reason,
                    usage=stream.usage,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def require_collection(name: str) -> CollectionName:
        if name not in COLLECTIONS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"collection must be one of {list(COLLECTIONS)}",
            )
        return name  # type: ignore[return-value]

    # --- Landing: https://jithendar.com/rag has nothing to show, so send browsers to the docs ---

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url=f"{cfg.root_path}/docs")

    # --- Health & readiness probes (unauthenticated for kubelet) ---

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": cfg.app_name, "version": __version__}

    @app.get("/ready", tags=["ops"])
    async def ready(request: Request) -> dict[str, Any]:
        try:
            await request.app.state.qdrant.healthcheck()
        except Exception as exc:  # noqa: BLE001
            log_event(
                "readiness_failed",
                request_id=getattr(request.state, "request_id", None),
                error=type(exc).__name__,
                detail=str(exc)[:300],
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Qdrant unavailable"
            ) from exc
        return {"status": "ready", "collections": list(COLLECTIONS)}

    # --- Ingestion endpoint (JSON text or multipart file upload via docling-serve) ---

    @app.post("/ingest", response_model=IngestResponse, tags=["rag"])
    async def ingest(request: Request, principal: Principal = AuthDep) -> IngestResponse:
        if cfg.max_upload_bytes is not None:
            length = request.headers.get("content-length")
            if length is None:
                raise HTTPException(
                    status_code=status.HTTP_411_LENGTH_REQUIRED,
                    detail="Content-Length is required (MAX_UPLOAD_BYTES is set)",
                )
            if not length.isdigit() or int(length) > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Request body is larger than {cfg.max_upload_bytes} bytes",
                )

        content_type = (request.headers.get("content-type") or "").lower()
        parsed_via_docling = False
        upload: Any = None
        multipart = "multipart/form-data" in content_type

        if multipart:
            form = await request.form()
            metadata: Any = {}
            metadata_raw = form.get("metadata")
            if isinstance(metadata_raw, str) and metadata_raw.strip():
                try:
                    metadata = json.loads(metadata_raw)
                except json.JSONDecodeError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=f"Invalid metadata JSON: {exc}",
                    ) from exc
            upload = form.get("file")
            has_file = upload is not None and hasattr(upload, "read")
            text_field = str(form.get("text") or "").strip()
            if not has_file and not text_field:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Multipart ingest requires either 'file' or 'text'",
                )
            fields = {
                "collection": str(form.get("collection") or "").strip(),
                "doc_id": str(form.get("doc_id") or "").strip(),
                "title": str(form.get("title") or "").strip() or None,
                "source": str(form.get("source") or "").strip() or None,
                "metadata": metadata,
                "chunk_size": str(form.get("chunk_size") or "").strip() or None,
                "chunk_overlap": str(form.get("chunk_overlap") or "").strip() or None,
                "text": text_field or "(file)",
            }
            if not has_file:
                upload = None
        else:
            try:
                fields = await request.json()
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid JSON ingest payload: {exc}",
                ) from exc

        try:
            payload = IngestJSONRequest.model_validate(fields)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=_validation_detail(exc)
            ) from exc

        collection = payload.collection
        principal.require_write(collection)
        metadata_out = dict(payload.metadata)
        title, source = payload.title, payload.source
        indexer: Indexer = request.app.state.indexer
        labels = {"service": principal.metrics_service, "collection": collection}
        waited_s = 0.0

        try:
            # One ingest of this document at a time (a resend waits for the first and then finds it
            # unchanged); the slot is taken only once it is this request's turn.
            async with (
                indexer.document_turn(collection, payload.doc_id) as waited_s,
                indexer.slot(),
            ):
                text = payload.text
                if upload is not None:
                    raw_bytes = await upload.read()
                    if not raw_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty"
                        )
                    filename = getattr(upload, "filename", None) or "upload"
                    upload_ct = getattr(upload, "content_type", None)
                    title = title or filename
                    metadata_out.setdefault("filename", filename)
                    if DoclingClient.needs_docling(filename, upload_ct):
                        text = await request.app.state.docling.parse_file(
                            filename=filename, content=raw_bytes, content_type=upload_ct
                        )
                        parsed_via_docling = True
                    else:
                        text = raw_bytes.decode("utf-8", errors="replace")

                if title:
                    metadata_out.setdefault("title", title)
                if source:
                    metadata_out.setdefault("source", source)
                metadata_out["ingested_by"] = principal.service_name

                doc = IngestDoc(
                    collection=collection,
                    doc_id=payload.doc_id,
                    text=text,
                    title=title,
                    source=source,
                    metadata=metadata_out,
                    chunk_size=payload.chunk_size or cfg.chunk_size,
                    chunk_overlap=(
                        payload.chunk_overlap
                        if payload.chunk_overlap is not None
                        else cfg.chunk_overlap
                    ),
                    ingested_by=principal.service_name,
                )
                try:
                    outcome = await indexer.ingest(doc)
                except InvalidChunkSettings as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
                    ) from exc
        except HTTPException:
            metrics.INGESTS.labels(**labels, outcome="rejected").inc()
            raise
        except (NoIndexableText, EmbeddingInputTooLong, DocumentConversionFailed):
            metrics.INGESTS.labels(**labels, outcome="rejected").inc()
            raise
        except Exception:
            metrics.INGESTS.labels(**labels, outcome="error").inc()
            raise

        record_ingest(
            service=principal.service_name,
            metrics_service=principal.metrics_service,
            request_id=principal.request_id,
            collection=collection,
            doc_id=payload.doc_id,
            outcome=outcome,
            parsed_via_docling=parsed_via_docling,
            waited_s=waited_s,
        )
        return IngestResponse(
            doc_id=payload.doc_id,
            collection=collection,
            chunks_ingested=outcome.chunks,
            parsed_via_docling=parsed_via_docling,
            service=principal.service_name,
            unchanged=outcome.unchanged,
            index_version=cfg.index_version,
        )

    # --- Document deletion (doc_id in the path, slashes allowed, or as ?doc_id=) ---

    async def delete_doc(
        request: Request, principal: Principal, doc_id: str, collection: str
    ) -> DeleteDocumentResponse:
        if not doc_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="doc_id is required"
            )
        if collection == "all":
            # "all" = every collection this caller may write (README "API contract").
            targets: list[str] = [c for c in COLLECTIONS if principal.can_write(c)]
            if not targets:
                principal.require_write(COLLECTIONS[0])  # 403: it may write none
        else:
            targets = [collection]
            principal.require_write(collection)
        for target in targets:
            await request.app.state.qdrant.delete_document(target, doc_id)
        log_event(
            "rag_delete_document",
            request_id=principal.request_id,
            service=principal.service_name,
            doc_id=doc_id,
            collections=targets,
        )
        return DeleteDocumentResponse(
            doc_id=doc_id, collections=targets, deleted=True, service=principal.service_name
        )

    collection_param = Query(
        description="Target collection, or 'all' to remove it from every collection you may write",
    )

    @app.delete("/documents", response_model=DeleteDocumentResponse, tags=["rag"])
    async def delete_document_by_query(
        request: Request,
        doc_id: str = Query(min_length=1),
        collection: CollectionName | Literal["all"] = collection_param,
        principal: Principal = AuthDep,
    ) -> DeleteDocumentResponse:
        return await delete_doc(request, principal, doc_id, collection)

    @app.delete("/documents/{doc_id:path}", response_model=DeleteDocumentResponse, tags=["rag"])
    async def delete_document(
        doc_id: str,
        request: Request,
        collection: CollectionName | Literal["all"] = collection_param,
        principal: Principal = AuthDep,
    ) -> DeleteDocumentResponse:
        return await delete_doc(request, principal, doc_id, collection)

    # --- Listing stored documents (a syncing caller finds what it no longer has) ---

    @app.post("/documents/list", response_model=ListDocumentsResponse, tags=["rag"])
    async def list_documents(
        payload: ListDocumentsRequest, request: Request, principal: Principal = AuthDep
    ) -> ListDocumentsResponse:
        principal.require_read(payload.collection)
        store: QdrantStore = request.app.state.qdrant
        doc_ids = await store.list_doc_ids(payload.collection, payload.filters)
        if not payload.fields:
            return ListDocumentsResponse(collection=payload.collection, doc_ids=doc_ids)
        for name in payload.fields:  # metadata only: never the text or the stored source
            if name in _UNFILTERABLE or not _FILTER_KEY.match(name):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"fields: {name!r} is not a metadata field",
                )
        found = await store.document_fields(
            payload.collection, payload.filters or {}, tuple(payload.fields)
        )
        return ListDocumentsResponse(
            collection=payload.collection,
            doc_ids=doc_ids,
            fields={d: found[d] for d in doc_ids if d in found},
        )

    # --- Hybrid RAG query endpoint ---

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    async def query_rag(
        payload: QueryRequest, request: Request, principal: Principal = AuthDep
    ) -> QueryResponse:
        auto = payload.collection == "auto"
        if not auto:
            principal.require_read(payload.collection)
        elif payload.fusion_weights is not None or payload.include_fusion_lists:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail='fusion_weights and include_fusion_lists need one collection, not "auto"',
            )
        if payload.model is not None and payload.model not in cfg.allowed_llm_models():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"model must be one of {sorted(cfg.allowed_llm_models())}",
            )
        # Skipping the reranker only saves work; forcing it on, or reading more candidates, spends
        # CPU the deployment did not switch on: that is for the evaluation job.
        if payload.rerank == "on":
            principal.require_evaluate('force the reranker on ("rerank": "on")')
        if payload.rerank_candidates is not None:
            principal.require_evaluate("set rerank_candidates")
        if payload.fusion_weights is not None:
            principal.require_evaluate("set fusion_weights")
        if payload.include_fusion_lists:
            principal.require_evaluate("read the fusion lists (include_fusion_lists)")
        if payload.route != "default":
            principal.require_evaluate(f'choose the route ("route": "{payload.route}")')
        force = {"on": True, "off": False}.get(payload.rerank)
        if auto:
            # Each collection searched decides its own floor (searched[].min_dense_score_from).
            floor = payload.min_dense_score
            floor_source = "request" if floor is not None else "per collection"
            found = await retrieve_auto(
                request,
                principal,
                query=payload.query,
                top_k=payload.top_k,
                filters=payload.filters,
                min_dense_score=floor,
                endpoint="query",
                rerank=force,
                rerank_candidates=payload.rerank_candidates,
                route=payload.route,
            )
            ml = {ROUTER: found.router_from or "rule"}
        else:
            floor, floor_source = ml_choice(
                request, "min_dense_score", payload.collection, payload.min_dense_score, rule=None
            )
            found = await retrieve(
                request,
                principal,
                collection=payload.collection,
                query=payload.query,
                top_k=payload.top_k,
                filters=payload.filters,
                min_dense_score=floor,
                endpoint="query",
                rerank=force,
                rerank_candidates=payload.rerank_candidates,
                fusion_weights=payload.fusion_weights,
                fusion_lists=payload.include_fusion_lists,
            )
            ml = {
                "min_dense_score": floor_source,
                FUSION: found.fusion_from,
                RANKER: found.ranker_from or "rule",
            }
        sources, reranked, timings = found.chunks, found.reranked, found.timings
        hybrid = found.hybrid

        llm_model = payload.model or cfg.default_llm_model
        answer: str | None = None
        if payload.include_answer:
            messages = [
                {
                    "role": "system",
                    "content": system_prompt(payload.system_prompt or DEFAULT_QUERY_PROMPT),
                },
                {"role": "user", "content": grounded_user_message(sources, payload.query)},
            ]
            llm_resp = await complete(
                request,
                principal,
                model=llm_model,
                purpose="answer",
                messages=messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            )
            answer, _, _ = _extract_answer_and_usage(llm_resp)

        log_event(
            "rag_query",
            request_id=principal.request_id,
            service=principal.service_name,
            collection=payload.collection,
            model=llm_model,
            hits=len(sources),
            include_answer=payload.include_answer,
            reranker=reranked.outcome,
            rerank=payload.rerank,
            rerank_candidates=reranked.candidates,
            timings_ms=timings,
            min_dense_score=floor,
            min_dense_score_from=floor_source,
            ml=ml,
            collections=found.collections,
            fusion_weights=weights_list(hybrid.weights) if hybrid else None,
        )
        record_search(
            request,
            principal,
            endpoint="query",
            collection=payload.collection,
            query=payload.query,
            top_k=payload.top_k,
            min_dense_score=floor,
            filters=payload.filters,
            found=found,
            rerank_mode=payload.rerank,
            floor_source=floor_source,
        )
        return QueryResponse(
            query=payload.query,
            collection=payload.collection,
            model=llm_model,
            answer=answer,
            sources=sources,
            service=principal.service_name,
            reranker=reranked.outcome,
            rerank_candidates=reranked.candidates,
            timings_ms=timings,
            request_id=principal.request_id,
            min_dense_score=floor,
            fusion_weights=weights_list(hybrid.weights) if hybrid else None,
            fusion_lists=hybrid.lists if hybrid else None,
            collections=found.collections,
            route=found.route,
            searched=found.searched,
            ml=ml,
        )

    # --- Relevance feedback (db.py, docs/ML.md "Data") ---

    @app.post("/feedback", response_model=FeedbackResponse, tags=["rag"])
    async def feedback(
        payload: FeedbackRequest, request: Request, principal: Principal = AuthDep
    ) -> FeedbackResponse:
        """Judge one document a search returned. Training uses it only together with that search's
        rag_query_log row (same request_id, service and collection), so judge your own searches."""
        principal.require_read(payload.collection)
        store: Records | None = request.app.state.records
        if store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Feedback is not stored: rag-api has no database (DATABASE_URL)",
            )
        service = principal.metrics_service
        row_id = await store.add_feedback(
            {
                "request_id": payload.request_id,
                "service": service,
                "collection": payload.collection,
                "doc_id": payload.doc_id,
                "chunk_id": payload.chunk_id,
                "grade": FEEDBACK_GRADES[payload.label],
                "source": payload.source,
                "note": payload.note,
            }
        )
        log_event(
            "rag_feedback",
            request_id=principal.request_id,
            service=service,
            judged_request_id=payload.request_id,
            collection=payload.collection,
            label=payload.label,
            source=payload.source,
        )
        return FeedbackResponse(
            id=row_id,
            request_id=payload.request_id,
            doc_id=payload.doc_id,
            label=payload.label,
            service=service,
        )

    # --- OpenAI-compatible endpoints for Open WebUI ---

    @app.get("/v1/models", response_model=ModelListResponse, tags=["openai"])
    async def list_models(principal: Principal = AuthDep) -> ModelListResponse:
        log_event(
            "openai_list_models", request_id=principal.request_id, service=principal.service_name
        )
        cards = [
            ModelCard(id=model_id, description=meta["description"], collection=meta["collection"])
            for model_id, meta in VIRTUAL_MODELS.items()
            if principal.can_read(meta["collection"])
        ]
        return ModelListResponse(data=cards)

    def forwardable(msg: ChatMessage) -> dict[str, Any] | None:
        text = msg.text_content()
        if not text.strip():
            return None
        if msg.role == "tool":
            return {"role": "user", "content": f"[tool result]\n{text}"}
        if msg.role == "developer":
            return {"role": "system", "content": text}
        return {"role": msg.role, "content": text}

    async def condense(
        request: Request, principal: Principal, history: list[ChatMessage], latest: str
    ) -> str:
        turns = [(m.role, m.text_content()) for m in history if m.role in ("user", "assistant")]
        try:
            with metrics.stage("condense"):
                resp = await complete(
                    request,
                    principal,
                    model=cfg.fast_llm_model,
                    purpose="condense",
                    messages=condense_request(turns, latest),
                    temperature=0.0,
                    max_tokens=None,
                )
        except Exception as exc:  # noqa: BLE001 - fall back to the raw message
            log_event("condense_failed", request_id=principal.request_id, error=type(exc).__name__)
            return latest
        rewritten, _, _ = _extract_answer_and_usage(resp)
        return rewritten.strip() or latest

    @app.post("/v1/chat/completions", response_model=None, tags=["openai"])
    async def chat_completions(
        payload: ChatCompletionRequest, request: Request, principal: Principal = AuthDep
    ) -> ChatCompletionResponse | StreamingResponse:
        virtual_cfg = VIRTUAL_MODELS.get(payload.model)
        if virtual_cfg is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Unknown model '{payload.model}'. "
                    f"Available models: {list(VIRTUAL_MODELS.keys())}"
                ),
            )
        collection: str = virtual_cfg["collection"]
        principal.require_read(collection)

        last_user = next(
            (
                i
                for i in range(len(payload.messages) - 1, -1, -1)
                if payload.messages[i].role == "user" and payload.messages[i].text_content().strip()
            ),
            None,
        )
        if last_user is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="At least one non-empty user message is required",
            )
        latest = payload.messages[last_user].text_content().strip()
        log_fields: dict[str, Any] = {
            "request_id": principal.request_id,
            "service": principal.service_name,
            "virtual_model": payload.model,
            "collection": collection,
            "stream": payload.stream,
        }

        if is_open_webui_task(latest):
            # Title/tags/follow-up generation: no retrieval, the fast model, messages as sent.
            llm_model, purpose = cfg.fast_llm_model, "task"
            forwarded = [m for m in (forwardable(msg) for msg in payload.messages) if m]
            log_event("openai_task_request", **log_fields, llm_model=llm_model)
        else:
            llm_model, purpose = virtual_cfg.get("llm_model") or cfg.default_llm_model, "chat"
            history = [
                m for m in payload.messages[:last_user] if m.role not in ("system", "developer")
            ]
            if cfg.max_history_messages is not None:
                history = history[-cfg.max_history_messages :]
            search_query = latest
            if cfg.condense_followups and any(m.role == "assistant" for m in history):
                search_query = await condense(request, principal, history, latest)

            min_dense, floor_source = ml_choice(
                request,
                "min_dense_score",
                collection,
                payload.min_dense_score,
                rule=cfg.default_min_dense_score,
            )
            chat_top_k = payload.top_k or cfg.default_top_k
            found = await retrieve(
                request,
                principal,
                collection=collection,
                query=search_query,
                top_k=chat_top_k,
                filters=payload.filters,
                min_dense_score=min_dense,
                endpoint="chat",
            )
            sources, reranked = found.chunks, found.reranked
            record_search(
                request,
                principal,
                endpoint="chat",
                collection=collection,
                query=search_query,
                top_k=chat_top_k,
                min_dense_score=min_dense,
                filters=payload.filters,
                found=found,
                rerank_mode="default",
                floor_source=floor_source,
            )
            system_text = system_prompt(f"{virtual_cfg['system_prompt']}\nCollection: {collection}")
            forwarded = [{"role": "system", "content": system_text}]
            forwarded += [
                m
                for m in (forwardable(msg) for msg in payload.messages[:last_user])
                if m and m["role"] == "system"
            ]
            forwarded += [m for m in (forwardable(msg) for msg in history) if m]
            forwarded.append({"role": "user", "content": grounded_user_message(sources, latest)})
            log_event(
                "openai_chat_completions",
                **log_fields,
                llm_model=llm_model,
                hits=len(sources),
                condensed=search_query != latest,
                reranker=reranked.outcome,
            )

        if payload.stream:
            try:
                stream = await request.app.state.litellm.open_stream(
                    model=llm_model,
                    messages=forwarded,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                )
            except Exception:
                metrics.LLM_REQUESTS.labels(
                    service=principal.metrics_service,
                    model=llm_model,
                    purpose=purpose,
                    outcome="error",
                ).inc()
                raise
            return stream_response(
                principal,
                stream,
                model=llm_model,
                virtual_model=payload.model,
                purpose=purpose,
                log_fields=log_fields,
            )

        llm_resp = await complete(
            request,
            principal,
            model=llm_model,
            purpose=purpose,
            messages=forwarded,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        answer, finish_reason, usage = _extract_answer_and_usage(llm_resp)
        return ChatCompletionResponse(
            id=str(llm_resp.get("id") or f"chatcmpl-{uuid.uuid4().hex}"),
            created=int(llm_resp.get("created") or int(time.time())),
            model=payload.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionMessageOut(content=answer),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )

    # --- Admin: index versions (store.py, README "Index versions") ---

    @app.get("/admin/collections", response_model=CollectionsStatusResponse, tags=["admin"])
    async def collections_status(
        request: Request, principal: Principal = AuthDep
    ) -> CollectionsStatusResponse:
        principal.require_admin()
        store: QdrantStore = request.app.state.qdrant
        indexer: Indexer = request.app.state.indexer
        out: list[CollectionStatus] = []
        for logical in COLLECTIONS:
            state = await store.state(logical)
            out.append(
                CollectionStatus(
                    collection=logical,
                    mode=state.mode,
                    serving=state.serving,
                    target=state.target,
                    points_serving=await store.count(state.serving),
                    points_target=await store.count(state.target),
                    documents_without_source=await store.count_without_source(state.serving),
                    rebuild=indexer.rebuild_status(logical),
                )
            )
        return CollectionsStatusResponse(
            index_version=cfg.index_version,
            collections=out,
            physical_collections=await store.physical_collections(),
        )

    @app.post("/admin/collections/{collection}/rebuild", status_code=202, tags=["admin"])
    async def rebuild_collection(
        collection: str,
        request: Request,
        promote: bool = Query(default=False, description="Promote when every document was copied"),
        principal: Principal = AuthDep,
    ) -> dict[str, Any]:
        principal.require_admin()
        logical = require_collection(collection)
        status_ = request.app.state.indexer.start_rebuild(logical, promote=promote)
        log_event("rebuild_started", request_id=principal.request_id, collection=logical)
        return {"collection": logical, "rebuild": status_}

    @app.post("/admin/collections/{collection}/promote", tags=["admin"])
    async def promote_collection(
        collection: str,
        request: Request,
        drop_legacy: bool = Query(default=False),
        principal: Principal = AuthDep,
    ) -> dict[str, Any]:
        principal.require_admin()
        logical = require_collection(collection)
        try:
            state = await request.app.state.qdrant.promote(logical, drop_legacy=drop_legacy)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        log_event("collection_promoted", request_id=principal.request_id, collection=logical)
        return {"collection": logical, "serving": state.serving, "mode": state.mode}

    # --- Models (ml/, docs/ML.md "Models") ---

    async def latest_runs(request: Request) -> list[dict[str, Any]]:
        """The latest training runs, or none when the database does not answer (the registry,
        held in memory, still does)."""
        records: Records | None = request.app.state.records
        if records is None:
            return []
        try:
            async with records.pool.connection() as conn:
                return await ml_runs.recent(conn)
        except Exception:  # noqa: BLE001 - runs are extra information
            return []

    @app.get("/ml/models", response_model=MlModelsResponse, tags=["ml"])
    async def ml_models(request: Request, principal: Principal = AuthDep) -> MlModelsResponse:
        principal.require_ml()
        overview = request.app.state.models.overview()
        return MlModelsResponse(**overview, runs=await latest_runs(request))

    @app.post("/ml/run", response_model=MlRunResponse, status_code=202, tags=["ml"])
    async def ml_run(
        payload: MlRunRequest, request: Request, principal: Principal = AuthDep
    ) -> MlRunResponse:
        """Ask for a training run now: recorded in rag_ml_runs, run by CronJob rag-ml-requests
        within a minute (docs/ML.md "Run now"). rag-api itself never trains or starts a Job."""
        principal.require_ml()
        unknown = sorted(set(payload.kinds) - set(KINDS))
        if unknown:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"unknown model kinds {unknown} (known: {sorted(KINDS)})",
            )
        records: Records | None = request.app.state.records
        if records is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Runs are asked for through the database, and rag-api has none "
                "(DATABASE_URL)",
            )
        try:
            async with records.pool.connection() as conn:
                run, queued = await ml_runs.request(
                    conn, principal.service_name, sorted(set(payload.kinds))
                )
        except Exception as exc:
            raise UpstreamError(
                "postgres", f"could not queue the run ({type(exc).__name__})", kind="unavailable"
            ) from exc
        log_event(
            "ml_run_requested",
            request_id=principal.request_id,
            service=principal.service_name,
            kinds=run["kinds"],
            run_id=run["id"],
            queued=queued,
        )
        return MlRunResponse(run=run, queued=queued)

    @app.put("/ml/models/{kind}", response_model=MlModelsResponse, tags=["ml"])
    async def ml_override(
        kind: str, payload: MlOverrideRequest, request: Request, principal: Principal = AuthDep
    ) -> MlModelsResponse:
        """Set what a model kind uses, live: auto (the activation rule), rule, or model."""
        principal.require_ml()
        spec = KINDS.get(kind)
        if spec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"unknown model kind {kind!r} (known: {sorted(KINDS)})",
            )
        if payload.collection != GLOBAL and payload.collection not in spec.collections:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"{kind} is trained for {list(spec.collections)}: not {payload.collection}",
            )
        registry: ModelRegistry = request.app.state.models
        if request.app.state.records is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Overrides are stored in the database, and rag-api has none (DATABASE_URL)",
            )
        before, _ = registry.override(kind, payload.collection)
        try:
            await registry.set_override(
                kind, payload.collection, payload.override, principal.service_name
            )
        except Exception as exc:
            raise UpstreamError(
                "postgres",
                f"could not store the override ({type(exc).__name__})",
                kind="unavailable",
            ) from exc
        log_event(
            "ml_override_set",
            request_id=principal.request_id,
            service=principal.service_name,
            kind=kind,
            collection=payload.collection,
            before=before,
            after=payload.override,
        )
        return MlModelsResponse(**registry.overview(), runs=await latest_runs(request))

    # --- Eval-set drafts (drafting.py, docs/ML.md "Eval sets") ---

    @app.post("/eval/draft", response_model=EvalDraftResponse, tags=["eval"])
    async def eval_draft(
        payload: EvalDraftRequest, request: Request, principal: Principal = AuthDep
    ) -> EvalDraftResponse:
        """Questions for a collection's eval set, drafted by FAST_LLM_MODEL from what the
        collection holds. Drafts only: the owner reviews them before any model trains on them."""
        principal.require_read(payload.collection)
        principal.require_evaluate("draft eval questions (POST /eval/draft)")
        store: QdrantStore = request.app.state.qdrant
        model = cfg.fast_llm_model
        extra: dict[str, Any] = {}
        if payload.kind == "answerable":
            if payload.doc_id is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="doc_id is required for answerable questions",
                )
            passage = await store.passage(payload.collection, payload.doc_id, payload.pick)
            if passage is None or not passage.text.strip():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"no document '{payload.doc_id}' in {payload.collection}",
                )
            messages = drafting.answerable_messages(
                payload.collection,
                passage.doc_id,
                passage.heading_path,
                passage.text,
                payload.count,
            )
            extra = {
                "doc_id": passage.doc_id,
                "chunk_index": passage.chunk_index,
                "chunk_count": passage.chunk_count,
            }
        else:
            doc_ids = await store.list_doc_ids(payload.collection)
            if not doc_ids:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"{payload.collection} holds no documents",
                )
            messages = drafting.no_answer_messages(payload.collection, doc_ids, payload.count)
            extra = {"documents": len(doc_ids)}
        resp = await complete(
            request,
            principal,
            model=model,
            purpose="eval_draft",
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
        )
        content, _, _ = _extract_answer_and_usage(resp)
        try:
            questions = drafting.parse(content, payload.kind, payload.count)
        except ValueError as exc:
            raise UpstreamError(
                "litellm", f"returned no usable questions: {exc}", kind="rejected"
            ) from exc
        log_event(
            "eval_draft",
            request_id=principal.request_id,
            service=principal.service_name,
            collection=payload.collection,
            kind=payload.kind,
            model=model,
            drafted=len(questions),
            **extra,
        )
        return EvalDraftResponse(
            collection=payload.collection,
            kind=payload.kind,
            model=model,
            questions=questions,
            **extra,
        )

    # --- The router's training data (ml/models/router.py, docs/ML.md "Models") ---

    @app.post("/eval/embed", response_model=EvalEmbedResponse, tags=["eval"])
    async def eval_embed(
        payload: EvalEmbedRequest, request: Request, principal: Principal = AuthDep
    ) -> EvalEmbedResponse:
        """Dense query vectors, each computed exactly as a search embeds its query."""
        principal.require_evaluate("embed texts (POST /eval/embed)")
        embeddings = request.app.state.embeddings
        vectors = [(await embeddings.embed_query(text))[0] for text in payload.texts]
        return EvalEmbedResponse(model=embeddings.model, dimension=len(vectors[0]), vectors=vectors)

    @app.post("/eval/route-labels", response_model=RouteLabelsResponse, tags=["eval"])
    async def eval_route_labels(
        payload: RouteLabelsRequest, request: Request, principal: Principal = AuthDep
    ) -> RouteLabelsResponse:
        """FAST_LLM_MODEL's label for each query: the collection that answers it, or "none" (the
        router's teacher; labeling.py)."""
        principal.require_evaluate("label queries (POST /eval/route-labels)")
        model = cfg.fast_llm_model
        resp = await complete(
            request,
            principal,
            model=model,
            purpose="route_labels",
            messages=labeling.route_messages(payload.queries),
            temperature=0.0,
            max_tokens=1024,
        )
        content, _, _ = _extract_answer_and_usage(resp)
        try:
            labels = labeling.parse(content, len(payload.queries))
        except ValueError as exc:
            raise UpstreamError(
                "litellm", f"returned no usable labels: {exc}", kind="rejected"
            ) from exc
        return RouteLabelsResponse(model=model, labels=labels)

    # --- Claim verification (verification/, KAN-235): internal, never routed by the public edge ---

    def verification_refused(
        principal: Principal, outcome: str, http_status: int, kind: str, detail: str
    ) -> JSONResponse:
        metrics.CLAIM_VERIFICATIONS.labels(service=principal.metrics_service, outcome=outcome).inc()
        return JSONResponse(
            status_code=http_status,
            content={
                "detail": detail,
                "dependency": "claim_verifier",
                "kind": kind,
                "request_id": principal.request_id,
            },
        )

    @app.post(
        "/internal/v1/claims/verify",
        response_model=VerifyClaimsResponse,
        tags=["internal"],
        responses={
            503: {
                "description": "Verification is disabled (kind disabled) or a dependency is down"
            },
            502: {"description": "A dependency failed or the verifier returned an invalid result"},
            504: {"description": "The deadline passed (dependency claim_verifier, kind timeout)"},
        },
    )
    async def verify_claims(
        payload: VerifyClaimsRequest, request: Request, principal: Principal = AuthDep
    ) -> Any:
        """Verdicts for one draft revision's claims, each with the evidence it rests on.
        insufficient_evidence (HTTP 200) is an evidence gap; a dependency that failed is an error
        (502/503/504 with `dependency` and `kind`), never a verdict."""
        principal.require_read(payload.collection)
        principal.require_verify()
        verifier: ClaimVerifier | None = request.app.state.claim_verifier
        if not cfg.claim_verification_enabled or verifier is None:
            reason = (
                "claim verification is disabled (CLAIM_VERIFICATION_ENABLED)"
                if not cfg.claim_verification_enabled
                else "no claim verification backend is wired"
            )
            log_event(
                "claim_verification_unavailable",
                request_id=principal.request_id,
                service=principal.service_name,
                draft_id=payload.draft_id,
                revision=payload.revision,
                reason=reason,
            )
            return verification_refused(principal, "disabled", 503, "disabled", reason)
        max_claims = min(
            payload.max_claims or MAX_CLAIMS, cfg.claim_verification_max_claims or MAX_CLAIMS
        )
        if payload.claims and len(payload.claims) > max_claims:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"at most {max_claims} claims per request",
            )
        budget = min(
            payload.deadline_seconds or MAX_DEADLINE_SECONDS,
            cfg.claim_verification_deadline_seconds or MAX_DEADLINE_SECONDS,
        )
        started = time.monotonic()
        model = cfg.claim_verification_model or cfg.default_llm_model
        top_k = cfg.claim_verification_top_k or cfg.default_top_k
        collection = payload.collection

        async def retrieve_evidence(query: str, k: int) -> list[RetrievedChunk]:
            # The existing hybrid search with the caller's access rules. Never written to the query
            # log: claim texts are not searches people made, so they must not become training data.
            floor, _ = ml_choice(request, "min_dense_score", collection, None, rule=None)
            found = await retrieve(
                request,
                principal,
                collection=collection,
                query=query,
                top_k=k,
                filters=None,
                min_dense_score=floor,
                endpoint="verify",
            )
            return found.chunks

        async def complete_for(
            purpose: str, messages: list[dict[str, Any]], max_tokens: int
        ) -> dict[str, Any]:
            return await complete(
                request,
                principal,
                model=model,
                purpose=purpose,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )

        context = VerificationContext(
            request_id=principal.request_id,
            service=principal.metrics_service,
            collection=collection,
            deadline=started + budget,
            retrieve=retrieve_evidence,
            complete=complete_for,
            model=model,
            top_k=top_k,
            max_claims=max_claims,
        )
        service = principal.metrics_service
        try:
            outcome = await asyncio.wait_for(verifier.verify(payload, context), timeout=budget)
        except TimeoutError as exc:
            metrics.CLAIM_VERIFICATIONS.labels(service=service, outcome="timeout").inc()
            raise UpstreamError(
                "claim_verifier", f"did not finish within {budget:g} s", kind="timeout"
            ) from exc
        except UpstreamError:
            metrics.CLAIM_VERIFICATIONS.labels(service=service, outcome="dependency_error").inc()
            raise
        if payload.claims is not None:
            # Results are matched back to the caller's claims by id: a result for a claim the
            # caller never sent, or a full result that leaves one out, is not this request's.
            asked = {claim.id for claim in payload.claims}
            got = [claim.claim_id for claim in outcome.claims]
            if (
                len(got) != len(set(got))
                or not set(got) <= asked
                or (not outcome.partial and set(got) != asked)
            ):
                metrics.CLAIM_VERIFICATIONS.labels(service=service, outcome="invalid_result").inc()
                raise UpstreamError(
                    "claim_verifier", "returned results that do not match the request's claim ids"
                )
        try:
            response = VerifyClaimsResponse(
                draft_id=payload.draft_id,
                revision=payload.revision,
                text_sha256=text_sha256(payload.text) if payload.text is not None else None,
                collection=collection,
                request_id=principal.request_id,
                verifier=verifier.name,
                model=outcome.model,
                claims=outcome.claims,
                summary=summarize(outcome.claims),
                partial=outcome.partial,
                coverage=outcome.coverage,
                stages=outcome.stages,
                usage=outcome.usage,
            )
        except ValidationError as exc:
            metrics.CLAIM_VERIFICATIONS.labels(service=service, outcome="invalid_result").inc()
            raise UpstreamError(
                "claim_verifier", f"returned an invalid result: {exc.errors()[0]['msg']}"
            ) from exc
        metrics.CLAIM_VERIFICATIONS.labels(
            service=service, outcome="partial" if response.partial else "ok"
        ).inc()
        for claim in response.claims:
            metrics.CLAIM_VERDICTS.labels(
                service=service, verdict=claim.verdict, reason=claim.reason or ""
            ).inc()
        log_event(
            "claim_verification",
            request_id=principal.request_id,
            service=principal.service_name,
            draft_id=payload.draft_id,
            revision=payload.revision,
            collection=collection,
            verifier=verifier.name,
            model=response.model,
            claims=len(response.claims),
            summary=response.summary,
            partial=response.partial,
            coverage=response.coverage.model_dump() if response.coverage else None,
            stages=[{"name": st.name, "ms": st.ms} for st in response.stages],
            duration_ms=round((time.monotonic() - started) * 1000, 2),
        )
        return response

    # --- Admin: the reranker (rerank.py, README "Retrieval evaluation") ---

    @app.get("/admin/reranker", response_model=RerankerStatusResponse, tags=["admin"])
    async def reranker_status(
        request: Request, principal: Principal = AuthDep
    ) -> RerankerStatusResponse:
        principal.require_evaluate("read the reranker's status")
        gate: RerankGate = request.app.state.reranker
        return RerankerStatusResponse(reranker=gate.status(), host=host_info())

    @app.delete("/admin/physical/{physical}", tags=["admin"])
    async def drop_physical(
        physical: str, request: Request, principal: Principal = AuthDep
    ) -> dict[str, Any]:
        principal.require_admin()
        try:
            await request.app.state.qdrant.drop_physical(physical)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        log_event("physical_collection_dropped", request_id=principal.request_id, physical=physical)
        return {"deleted": physical}

    return app


app = create_app()

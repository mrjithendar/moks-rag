"""Pydantic request and response models for rag-api."""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from rag_api.config import CollectionName

# One RRF weight (Qdrant's Rrf weights): positive and finite.
FusionWeight = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class IngestJSONRequest(BaseModel):
    """JSON payload for text ingestion."""

    collection: CollectionName
    text: str = Field(min_length=1, description="Raw or markdown text to chunk and index")
    doc_id: str = Field(
        min_length=1,
        description=(
            "Stable document identifier: sending the same doc_id again replaces the document, "
            "and DELETE /documents uses it"
        ),
    )
    title: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int | None = Field(default=None, ge=100, le=16000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=4000)


class IngestResponse(BaseModel):
    """Response returned after chunking, embedding, and upserting a document."""

    doc_id: str
    collection: CollectionName
    chunks_ingested: int
    parsed_via_docling: bool
    service: str
    unchanged: bool = Field(
        default=False,
        description="True when the stored version was identical: nothing was embedded or written",
    )
    index_version: str = ""


class DeleteDocumentResponse(BaseModel):
    """Response returned after deleting chunks by doc_id."""

    doc_id: str
    collections: list[str]
    deleted: bool
    service: str


class ListDocumentsRequest(BaseModel):
    """Which stored documents to list: every doc_id in a collection, or those whose metadata
    matches every filter exactly."""

    collection: CollectionName
    filters: dict[str, str | int | float | bool] | None = Field(
        default=None, description="Exact-match payload metadata filters"
    )
    fields: list[str] | None = Field(
        default=None,
        max_length=10,
        description=(
            "Also return these metadata fields of each document (its newest version), e.g. "
            '["blob_sha"]: never the text or the stored source document'
        ),
    )


class ListDocumentsResponse(BaseModel):
    collection: str
    doc_ids: list[str]
    fields: dict[str, dict[str, Any]] | None = Field(
        default=None, description="With `fields` asked: doc_id -> those fields"
    )


class QueryRequest(BaseModel):
    """Hybrid search + grounded LLM generation request."""

    collection: CollectionName | Literal["auto"] = Field(
        description=(
            'A collection, or "auto": the query router picks one when it is confident, otherwise '
            "every collection you may read is searched, merged by dense score"
        )
    )
    query: str = Field(min_length=1)
    top_k: int = Field(default=6, ge=1, le=50)
    min_dense_score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description=(
            "Drop chunks whose dense cosine similarity to the query is below this (empty = no "
            "floor). "
            "`score` is a rank-fusion score and cannot be compared with a fixed number; "
            "`dense_score` can."
        ),
    )
    model: str | None = Field(
        default=None,
        description="LiteLLM model override (e.g. claude-sonnet-5-5 or claude-haiku-5-5)",
    )
    filters: dict[str, str | int | float | bool] | None = Field(
        default=None,
        description="Exact-match payload metadata filters",
    )
    system_prompt: str | None = None
    include_answer: bool = Field(
        default=True,
        description="Set false to return hybrid-ranked chunks without calling LiteLLM",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    rerank: Literal["default", "on", "off"] = Field(
        default="default",
        description=(
            "default = the deployment's switch (RERANKER_ENABLED). off skips the reranker for this "
            "search (any reader). on reranks it even while the switch is off: only services with "
            '"eval" in their access rule (the evaluation job), since it spends CPU.'
        ),
    )
    rerank_candidates: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description=(
            "Fused results the reranker reads for this search, instead of RERANKER_CANDIDATES "
            '(needs "eval")'
        ),
    )
    fusion_weights: tuple[FusionWeight, FusionWeight] | None = Field(
        default=None,
        description=(
            "Weighted RRF for this search, [dense, sparse] (Qdrant's Rrf weights; [1, 1] is plain "
            'RRF), instead of the fusion_weights model or its rule (needs "eval")'
        ),
    )
    include_fusion_lists: bool = Field(
        default=False,
        description=(
            'Also return the dense and sparse candidate lists that were fused (needs "eval")'
        ),
    )
    route: Literal["default", "all"] | CollectionName = Field(
        default="default",
        description=(
            '"auto" only: default = the router or its rule; all = every readable collection (the '
            'rule) or one collection, whatever the router says (needs "eval")'
        ),
    )


class RetrievedChunk(BaseModel):
    """Single retrieved chunk returned from Qdrant hybrid RRF fusion."""

    id: str
    doc_id: str
    score: float = Field(
        description="Reciprocal Rank Fusion score: orders one answer's chunks only"
    )
    dense_score: float | None = Field(
        default=None, description="Cosine similarity of the chunk's dense vector to the query"
    )
    rerank_score: float | None = Field(
        default=None, description="Cross-encoder relevance logit, when the reranker ran"
    )
    ranker_score: float | None = Field(
        default=None, description="The ranker model's score, when it ordered the results"
    )
    collection: str | None = Field(default=None, description="The collection it came from")
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class FusionCandidate(BaseModel):
    """One candidate of a prefetch list, before rank fusion."""

    id: str
    doc_id: str
    score: float = Field(description="Cosine (dense) or sparse dot product")


class QueryResponse(BaseModel):
    """Grounded RAG response with ranked source citations."""

    query: str
    collection: CollectionName | Literal["auto"]
    model: str
    answer: str | None
    sources: list[RetrievedChunk]
    service: str
    reranker: str = Field(
        default="off", description="applied, off, unavailable, busy, timeout or error"
    )
    rerank_candidates: int = Field(
        default=0, description="Fused results the reranker read (0 when it did not run)"
    )
    timings_ms: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Server-side time per retrieval step: embed_query, search, and rerank when the model "
            "ran (how long the search waited for it; loading the model is not counted)"
        ),
    )
    request_id: str | None = Field(
        default=None,
        description="This search's id (also the X-Request-ID header): POST /feedback refers to it",
    )
    min_dense_score: float | None = Field(
        default=None, description="The cosine floor this search applied (None = no floor)"
    )
    fusion_weights: list[float] | None = Field(
        default=None,
        description="The [dense, sparse] weights of this search's rank fusion (None = plain RRF)",
    )
    collections: list[str] | None = Field(
        default=None, description='"auto": the collections searched, in the order searched'
    )
    route: dict[str, Any] | None = Field(
        default=None,
        description=(
            '"auto": the router\'s choice: `to` (the one collection searched, or null), `best` and '
            "`probability` (its likeliest collection), `threshold` (its confidence for routing)"
        ),
    )
    searched: list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            '"auto": per collection searched, its hits, floor and fusion, and what decided them'
        ),
    )
    fusion_lists: dict[str, list[FusionCandidate]] | None = Field(
        default=None,
        description=(
            "include_fusion_lists: what the dense and sparse prefetches returned, best first"
        ),
    )
    ml: dict[str, str] = Field(
        default_factory=dict,
        description=(
            'What decided each model-backed step: "model v3", "rule", "rule (stale model)", ... or '
            '"request" (the request\'s own value); docs/ML.md "Models"'
        ),
    )


class FeedbackRequest(BaseModel):
    """A judgement of one returned document for one search (POST /feedback)."""

    request_id: str = Field(
        pattern=r"^[A-Za-z0-9._:\-]{1,128}$",
        description="The search's request_id (QueryResponse.request_id)",
    )
    collection: CollectionName
    doc_id: str = Field(min_length=1, max_length=512)
    chunk_id: str | None = Field(default=None, max_length=128, description="Optional: the chunk")
    label: Literal["relevant", "partly_relevant", "not_relevant"]
    source: str = Field(
        default="caller",
        pattern=r"^[a-z0-9_.\-]{1,40}$",
        description="Who judged: a user's click, a crew citing it, the owner (one judgement each)",
    )
    note: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: int
    request_id: str
    doc_id: str
    label: str
    service: str


class MlOverrideRequest(BaseModel):
    """PUT /ml/models/{kind}: what a kind uses from now on, for one collection or all ("*")."""

    override: Literal["auto", "rule", "model"] = Field(
        description="auto = the activation rule; rule = never the model; model = its newest version"
    )
    collection: str = Field(default="*", description='A collection, or "*" for every collection')


class MlModelsResponse(BaseModel):
    models: list[dict[str, Any]] = Field(
        description="Per kind and collection: the decision (model or rule, and why), the "
        "override, the newest version and the history"
    )
    unknown_kinds: list[str] = Field(
        default_factory=list, description="Kinds in the database this rag-api does not know"
    )
    database: bool
    refreshed_at: str | None = None
    error: str | None = None
    stale_after_days: int
    runs: list[dict[str, Any]] = Field(
        default_factory=list,
        description="The latest training runs, newest first: the weekly ones and those asked for "
        'with POST /ml/run (docs/ML.md "Run now")',
    )


class MlRunRequest(BaseModel):
    """Ask for a training run now (POST /ml/run)."""

    kinds: list[str] = Field(
        default_factory=list, description="The model kinds to train; empty = every kind"
    )


class MlRunResponse(BaseModel):
    run: dict[str, Any] = Field(description="The rag_ml_runs row: status requested until it starts")
    queued: bool = Field(
        description="False when a request was already waiting: that one is returned, unchanged"
    )


# --- OpenAI-compatible schemas for Open WebUI ---


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "moks-rag"
    description: str | None = None
    collection: str | None = None


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None

    def text_content(self) -> str:
        """Flatten string or OpenAI multi-part content into plain text."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=1024, ge=1, le=8192)
    stream: bool = False
    top_k: int | None = Field(default=None, ge=1, le=50)
    filters: dict[str, str | int | float | bool] | None = None
    min_dense_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class ChatCompletionMessageOut(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessageOut
    finish_reason: str | None = "stop"


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage = Field(default_factory=ChatCompletionUsage)


# --- Admin ---


class CollectionStatus(BaseModel):
    collection: str
    mode: Literal["alias", "legacy"]
    serving: str = Field(description="Physical collection searches read")
    target: str = Field(description="Physical collection of this rag-api's INDEX_VERSION")
    points_serving: int
    points_target: int
    documents_without_source: int = Field(
        description="0.1.0 documents in the served collection that a rebuild cannot copy"
    )
    rebuild: dict[str, Any] | None = None


class CollectionsStatusResponse(BaseModel):
    index_version: str
    collections: list[CollectionStatus]
    physical_collections: list[str]


class EvalDraftRequest(BaseModel):
    """Draft eval-set questions with the fast model (POST /eval/draft, docs/ML.md "Eval sets")."""

    collection: CollectionName
    kind: Literal["answerable", "no-answer"]
    doc_id: str | None = Field(
        default=None, min_length=1, description="answerable: the document to draft from"
    )
    pick: int = Field(
        default=0,
        ge=0,
        description=(
            "answerable: which chunk of it: the chunks in order from sha256(doc_id) modulo their "
            "count, `pick` further on"
        ),
    )
    count: int = Field(default=1, ge=1, le=20, description="How many questions to draft")


class EvalEmbedRequest(BaseModel):
    """Texts to embed as queries (POST /eval/embed): the router's trainer."""

    texts: list[str] = Field(min_length=1, max_length=64)


class EvalEmbedResponse(BaseModel):
    model: str
    dimension: int
    vectors: list[list[float]] = Field(
        description="Dense bge-m3 vectors, as searches embed their queries"
    )


class RouteLabelsRequest(BaseModel):
    """Queries for the fast model to label with the collection that answers them."""

    queries: list[str] = Field(min_length=1, max_length=50)


class RouteLabelsResponse(BaseModel):
    model: str
    labels: list[str] = Field(description='One per query, in order: a collection or "none"')


class DraftedQuestion(BaseModel):
    question: str
    type: str = Field(description="concept, how-to, exact-term, troubleshooting or no-answer")


class EvalDraftResponse(BaseModel):
    collection: CollectionName
    kind: str
    model: str = Field(description="The model that drafted them (FAST_LLM_MODEL)")
    questions: list[DraftedQuestion]
    doc_id: str | None = None
    chunk_index: int | None = Field(default=None, description="answerable: the chunk drafted from")
    chunk_count: int | None = None
    documents: int | None = Field(
        default=None, description="no-answer: how many doc_ids the model was shown"
    )


class RerankerStatusResponse(BaseModel):
    reranker: dict[str, Any] = Field(
        description="The switch, the model (loaded or not, load error) and its configured limits"
    )
    host: dict[str, Any] = Field(
        description=(
            "Where rag-api runs: CPU architecture, int8 CPU features, the container's CPU limit "
            "and the node's CPUs (read from the kernel, nothing measured)"
        )
    )

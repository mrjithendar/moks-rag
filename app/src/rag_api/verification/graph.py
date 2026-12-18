"""The claim-verification workflow (KAN-237): a typed LangGraph subworkflow run inside rag-api.

    extract -> retrieve -> assess --(unresolved claims, one retry, time left)--> widen -> retrieve
                                  \\-> assemble -> END

- extract: the draft revision's claims (KAN-236's extract_claims): the caller's, or the article's.
- retrieve: the existing hybrid search for each pending claim, through the route's retriever.
- assess: KAN-236's assess_claim for each pending claim.
- widen: at most once per request, claims left insufficient_evidence with reason no_evidence or
  not_decided go back to retrieval with twice the passages (capped at MAX_RETRY_TOP_K). The retry
  happens only when the time left could fit another pass as long as the first one.
- assemble: results in claim order. Claims the time budget did not reach are insufficient_evidence
  with reason time_budget and the answer is marked partial, so unsupported and unchecked claims stay
  visible for editorial review instead of disappearing.

The graph finishes ahead of the route's deadline (a safety margin is kept for the answer), so a slow
model gives a partial answer, not a 504. A dependency that fails (LiteLLM, Qdrant, bge-m3) raises
UpstreamError and fails the request: it is never turned into a verdict. Each node is timed in
rag_api_stage_duration_seconds (stage verify_<node>) and reported in the answer's `stages`; CrewAI
in moks-cms stays the coordinator of the CMS workflow and calls this through the API.
"""

from __future__ import annotations

import asyncio
import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from rag_api import metrics
from rag_api.models import RetrievedChunk
from rag_api.verification.components import (
    Usage,
    assess_claim,
    extract_claims,
    retrieve_evidence,
)
from rag_api.verification.contract import (
    ClaimInput,
    ClaimResult,
    Coverage,
    Stage,
    VerifyClaimsRequest,
)
from rag_api.verification.service import VerificationContext, VerificationOutcome

NAME = "langgraph-v1"
MAX_RETRIEVAL_ATTEMPTS = 2  # the first retrieval and one retry
MAX_RETRY_TOP_K = 20
RETRY_REASONS = frozenset({"no_evidence", "not_decided"})
CONCURRENCY = 4  # claims retrieved or assessed at once
MAX_MARGIN_SECONDS = 2.0  # kept back from the deadline to assemble and send the answer


class BudgetExhausted(Exception):
    """The soft deadline passed: what is left is reported as time_budget."""


@dataclass
class Budget:
    """The request's deadline, less a margin so the graph answers before the route gives up."""

    context: VerificationContext
    soft_deadline: float

    @classmethod
    def of(cls, context: VerificationContext) -> Budget:
        margin = min(MAX_MARGIN_SECONDS, max(context.remaining(), 0.0) * 0.1)
        return cls(context=context, soft_deadline=context.deadline - margin)

    def left(self) -> float:
        return self.soft_deadline - time.monotonic()

    async def run(self, awaitable: Any) -> Any:
        left = self.left()
        if left <= 0:
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            raise BudgetExhausted
        try:
            return await asyncio.wait_for(awaitable, timeout=left)
        except TimeoutError as exc:
            raise BudgetExhausted from exc


class VerifyState(TypedDict, total=False):
    request: VerifyClaimsRequest
    claims: list[ClaimInput]
    pending: list[str]  # claim ids to retrieve and assess next
    evidence: dict[str, list[RetrievedChunk]]
    attempts: dict[str, int]
    top_k: dict[str, int]
    results: dict[str, ClaimResult]
    retried: bool
    exhausted: bool
    usage: Usage
    extraction: dict[
        str, Any
    ]  # coverage facts from extract: source, limit, cap_reached, over_cap, duplicates
    stages: Annotated[list[Stage], operator.add]


@dataclass
class GraphContext:
    verification: VerificationContext
    budget: Budget


def _stage(name: str, started: float, **detail: Any) -> Stage:
    elapsed = time.monotonic() - started
    metrics.STAGE_DURATION.labels(stage=f"verify_{name}").observe(elapsed)
    return Stage(name=name, ms=round(elapsed * 1000, 2), detail=detail)


async def _bounded(items: list[Any], work: Any) -> list[Any]:
    """Run work(item) for each item, CONCURRENCY at a time, in order. An UpstreamError or
    BudgetExhausted from any of them propagates after the others settle."""
    gate = asyncio.Semaphore(CONCURRENCY)

    async def one(item: Any) -> Any:
        async with gate:
            return await work(item)

    outcomes = await asyncio.gather(*(one(i) for i in items), return_exceptions=True)
    errors = [o for o in outcomes if isinstance(o, BaseException)]
    real = [e for e in errors if not isinstance(e, BudgetExhausted)]
    if real:
        raise real[0]
    return outcomes


async def extract_node(state: VerifyState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    started = time.monotonic()
    ctx = runtime.context
    request = state["request"]
    extraction = await ctx.budget.run(
        extract_claims(request, ctx.verification, ctx.verification.max_claims)
    )
    usage = Usage()
    usage.merge(extraction.usage)
    ids = [c.id for c in extraction.claims]
    return {
        "claims": extraction.claims,
        "pending": ids,
        "evidence": {},
        "attempts": dict.fromkeys(ids, 0),
        "top_k": dict.fromkeys(ids, ctx.verification.top_k),
        "results": {},
        "retried": False,
        "exhausted": False,
        "usage": usage,
        "extraction": {
            "source": extraction.source,
            "limit": extraction.limit or ctx.verification.max_claims,
            "cap_reached": extraction.cap_reached,
            "over_cap": extraction.over_cap,
            "duplicates": extraction.duplicates,
        },
        "stages": [
            _stage(
                "extract",
                started,
                source=extraction.source,
                claims=len(ids),
                dropped=extraction.dropped,
                offered=extraction.offered,
                duplicates=extraction.duplicates,
                over_cap=extraction.over_cap,
                limit=extraction.limit,
                cap_reached=extraction.cap_reached,
            )
        ],
    }


async def retrieve_node(state: VerifyState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    started = time.monotonic()
    ctx = runtime.context
    claims = {c.id: c for c in state["claims"]}
    evidence = dict(state["evidence"])
    attempts = dict(state["attempts"])
    top_k = state["top_k"]
    done: list[str] = []

    async def fetch(claim_id: str) -> None:
        claim = claims[claim_id]
        chunks = await ctx.budget.run(retrieve_evidence(claim, ctx.verification, top_k[claim_id]))
        evidence[claim_id] = chunks
        attempts[claim_id] += 1
        done.append(claim_id)

    await _bounded(state["pending"], fetch)
    exhausted = len(done) < len(state["pending"])
    pending = [cid for cid in state["pending"] if cid in done]
    return {
        "evidence": evidence,
        "attempts": attempts,
        "pending": pending,
        "exhausted": state["exhausted"] or exhausted,
        "stages": [
            _stage(
                "retrieve" if not state["retried"] else "retrieve_retry",
                started,
                claims=len(pending),
                passages=sum(len(evidence[cid]) for cid in pending),
                budget_exhausted=exhausted,
            )
        ],
    }


async def assess_node(state: VerifyState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    started = time.monotonic()
    ctx = runtime.context
    claims = {c.id: c for c in state["claims"]}
    results = dict(state["results"])
    usage = Usage()
    usage.merge(state["usage"])
    assessed: list[str] = []
    invalid = 0

    async def judge(claim_id: str) -> None:
        nonlocal invalid
        work = assess_claim(
            claims[claim_id],
            state["evidence"][claim_id],
            ctx.verification,
            attempts=state["attempts"][claim_id],
        )
        # A claim with no passages needs no model call: decide it even when the budget is spent.
        out = await (work if not state["evidence"][claim_id] else ctx.budget.run(work))
        results[claim_id] = out.result
        usage.merge(out.usage)
        invalid += out.invalid_citations
        assessed.append(claim_id)

    await _bounded(state["pending"], judge)
    exhausted = len(assessed) < len(state["pending"])
    verdicts = [results[cid].verdict for cid in assessed]
    return {
        "results": results,
        "usage": usage,
        "pending": [],
        "exhausted": state["exhausted"] or exhausted,
        "stages": [
            _stage(
                "assess" if not state["retried"] else "assess_retry",
                started,
                claims=len(assessed),
                supported=verdicts.count("supported"),
                contradicted=verdicts.count("contradicted"),
                insufficient_evidence=verdicts.count("insufficient_evidence"),
                invalid_citations=invalid,
                budget_exhausted=exhausted,
            )
        ],
    }


def unresolved(state: VerifyState) -> list[str]:
    return [
        c.id
        for c in state["claims"]
        if (result := state["results"].get(c.id)) is not None
        and result.verdict == "insufficient_evidence"
        and result.reason in RETRY_REASONS
        and state["attempts"][c.id] < MAX_RETRIEVAL_ATTEMPTS
    ]


def after_assess(state: VerifyState, runtime: Runtime[GraphContext]) -> str:
    """Retry once, and only when the budget left could fit another pass like the first one."""
    if state["retried"] or state["exhausted"] or not unresolved(state):
        return "assemble"
    first_pass = sum(s.ms for s in state["stages"] if s.name in ("retrieve", "assess")) / 1000
    return "widen" if runtime.context.budget.left() > first_pass else "assemble"


async def widen_node(state: VerifyState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    started = time.monotonic()
    retry = unresolved(state)
    base = runtime.context.verification.top_k
    top_k = dict(state["top_k"])
    for cid in retry:
        top_k[cid] = min(max(base * 2, base + 1), MAX_RETRY_TOP_K)
    return {
        "pending": retry,
        "top_k": top_k,
        "retried": True,
        "stages": [_stage("retry", started, claims=len(retry))],
    }


async def assemble_node(state: VerifyState, runtime: Runtime[GraphContext]) -> dict[str, Any]:
    started = time.monotonic()
    results = dict(state["results"])
    unchecked = 0
    for claim in state["claims"]:
        if claim.id in results:
            continue
        unchecked += 1
        results[claim.id] = ClaimResult(
            claim_id=claim.id,
            text=claim.text,
            span=claim.span,
            verdict="insufficient_evidence",
            reason="time_budget",
            rationale="The time budget ran out before this claim was checked.",
            retrieval_attempts=state["attempts"].get(claim.id, 0),
        )
    return {
        "results": results,
        "exhausted": state["exhausted"] or unchecked > 0,
        "stages": [_stage("assemble", started, unchecked=unchecked)],
    }


def coverage_of(claims: list[ClaimResult], extraction: dict[str, Any]) -> Coverage:
    """KAN-251: how many selected claims were checked, and whether extraction hit its limit."""
    unchecked = sum(1 for c in claims if c.reason == "time_budget")
    return Coverage(
        source=extraction["source"],
        selected=len(claims),
        checked=len(claims) - unchecked,
        unchecked=unchecked,
        limit=max(extraction["limit"], len(claims), 1),
        cap_reached=bool(extraction["cap_reached"]),
        over_cap=int(extraction["over_cap"]),
        duplicates=int(extraction["duplicates"]),
    )


def build_graph() -> Any:
    graph = StateGraph(VerifyState, context_schema=GraphContext)
    graph.add_node("extract", extract_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("assess", assess_node)
    graph.add_node("widen", widen_node)
    graph.add_node("assemble", assemble_node)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "retrieve")
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges("assess", after_assess, {"widen": "widen", "assemble": "assemble"})
    graph.add_edge("widen", "retrieve")
    graph.add_edge("assemble", END)
    return graph.compile()


GRAPH = build_graph()


class LangGraphVerifier:
    """The default claim-verification backend: GRAPH, run inside rag-api."""

    name = NAME

    def __init__(self, graph: Any = None) -> None:
        self.graph = graph or GRAPH

    async def verify(
        self, request: VerifyClaimsRequest, context: VerificationContext
    ) -> VerificationOutcome:
        budget = Budget.of(context)
        try:
            state: VerifyState = await self.graph.ainvoke(
                {"request": request, "stages": []},
                context=GraphContext(verification=context, budget=budget),
                config={"recursion_limit": 12},
            )
        except BudgetExhausted as exc:
            # Nothing to report yet (the claims were not even extracted): the route's 504.
            raise TimeoutError("claim extraction did not finish within the time budget") from exc
        claims = [state["results"][c.id] for c in state["claims"]]
        return VerificationOutcome(
            claims=claims,
            partial=any(c.reason == "time_budget" for c in claims),
            coverage=coverage_of(claims, state["extraction"]),
            stages=state["stages"],
            model=context.model if state["usage"].calls else None,
            usage=state["usage"].as_dict(),
        )

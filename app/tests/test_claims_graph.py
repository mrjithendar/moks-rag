"""KAN-237: the LangGraph claim-verification workflow. Deterministic tests for mixed verdicts, the
one bounded retrieval retry and its cap, the claim cap, the time budget and partial results,
upstream failures, traced stages, and the route running the graph."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from rag_api.errors import UpstreamError
from rag_api.llm import COST_KEY
from rag_api.models import RetrievedChunk
from rag_api.verification.contract import VerifyClaimsRequest
from rag_api.verification.graph import (
    MAX_RETRY_TOP_K,
    NAME,
    LangGraphVerifier,
)
from rag_api.verification.service import VerificationContext
from tests.conftest import POLICY, build_client, ingest, make_settings, svc

EVIDENCE = json.loads((Path(__file__).parent / "fixtures/claims/evidence_v1.json").read_text())
CASES = EVIDENCE["cases"]


def _chunk(item: dict[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        id=item["id"],
        doc_id=item["doc_id"],
        score=0.5,
        text=item["text"],
        metadata=item["metadata"],
    )


def _answer(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        COST_KEY: 0.001,
    }


def _insufficient(reason: str = "not_decided") -> str:
    return json.dumps({"verdict": "insufficient_evidence", "reason": reason, "citations": []})


class World:
    """Retrieval and LiteLLM stand-ins keyed by claim text: concurrent nodes stay deterministic."""

    def __init__(
        self,
        passages: dict[str, list[list[dict[str, Any]]]],
        answers: dict[str, list[str | Exception]],
        *,
        extraction: str | None = None,
        llm_delay: float = 0.0,
        retrieve_error: Exception | None = None,
    ) -> None:
        self.passages = {k: list(v) for k, v in passages.items()}
        self.answers = {k: list(v) for k, v in answers.items()}
        self.extraction = extraction
        self.llm_delay = llm_delay
        self.retrieve_error = retrieve_error
        self.retrievals: list[tuple[str, int]] = []
        self.llm_calls: list[str] = []

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.retrievals.append((query, top_k))
        if self.retrieve_error:
            raise self.retrieve_error
        rounds = self.passages.get(query, [[]])
        items = rounds.pop(0) if len(rounds) > 1 else rounds[0]
        return [_chunk(i) for i in items]

    async def complete(
        self, purpose: str, messages: list[dict[str, Any]], max_tokens: int
    ) -> dict[str, Any]:
        self.llm_calls.append(purpose)
        if self.llm_delay:
            await asyncio.sleep(self.llm_delay)
        if purpose == "claim_extract":
            assert self.extraction is not None
            return _answer(self.extraction)
        user = messages[-1]["content"]
        for claim, queue in self.answers.items():
            if f"<claim>\n{claim}\n</claim>" in user:
                item = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(item, Exception):
                    raise item
                return _answer(item)
        raise AssertionError(f"no answer for {user[:80]}")

    def context(self, *, seconds: float = 30.0, max_claims: int = 25) -> VerificationContext:
        return VerificationContext(
            request_id="req-graph",
            service="moks-cms",
            collection="cms_content",
            deadline=time.monotonic() + seconds,
            retrieve=self.retrieve,
            complete=self.complete,
            model="claims-model",
            top_k=6,
            max_claims=max_claims,
        )


def _request(claims: list[str] | None = None, text: str | None = None) -> VerifyClaimsRequest:
    return VerifyClaimsRequest(
        draft_id="posts:graph",
        revision="rev-9",
        claims=[{"id": f"k{i}", "text": t} for i, t in enumerate(claims or [], 1)] or None,
        text=text,
    )


def _run(world: World, request: VerifyClaimsRequest, **ctx: Any):
    return asyncio.run(LangGraphVerifier().verify(request, world.context(**ctx)))


SUP, CON, MISS = CASES["supporting"], CASES["contradicting"], CASES["missing"]


def test_mixed_verdicts_come_back_in_claim_order_with_their_evidence() -> None:
    world = World(
        passages={
            SUP["claim"]: [SUP["passages"]],
            CON["claim"]: [CON["passages"]],
            MISS["claim"]: [[]],
        },
        answers={SUP["claim"]: [SUP["answer"]], CON["claim"]: [CON["answer"]]},
    )
    out = _run(world, _request([SUP["claim"], CON["claim"], MISS["claim"]]))
    assert [c.claim_id for c in out.claims] == ["k1", "k2", "k3"]
    assert [c.verdict for c in out.claims] == [
        "supported",
        "contradicted",
        "insufficient_evidence",
    ]
    assert out.claims[0].citations[0].doc_id == "istio-503"
    assert out.claims[0].citations[0].source_url == "https://jithendar.com/posts/istio-503"
    # the unsupported claim stays visible, after its one retry
    assert out.claims[2].reason == "no_evidence" and out.claims[2].retrieval_attempts == 2
    assert out.partial is False
    assert out.model == "claims-model"
    assert out.usage["llm_calls"] == 2 and out.usage["cost_usd"] == pytest.approx(0.002)


def test_an_unresolved_claim_is_retried_once_with_more_passages() -> None:
    world = World(
        passages={SUP["claim"]: [[], SUP["passages"]]},
        answers={SUP["claim"]: [SUP["answer"]]},
    )
    out = _run(world, _request([SUP["claim"]]))
    assert world.retrievals == [(SUP["claim"], 6), (SUP["claim"], 12)]
    assert out.claims[0].verdict == "supported"
    assert out.claims[0].retrieval_attempts == 2
    names = [s.name for s in out.stages]
    assert names == [
        "extract",
        "retrieve",
        "assess",
        "retry",
        "retrieve_retry",
        "assess_retry",
        "assemble",
    ]


def test_the_retry_is_capped_at_one() -> None:
    world = World(
        passages={SUP["claim"]: [SUP["passages"]]},
        answers={SUP["claim"]: [_insufficient("not_decided")]},
    )
    out = _run(world, _request([SUP["claim"]]))
    assert len(world.retrievals) == 2
    assert world.llm_calls == ["claim_assess", "claim_assess"]
    assert (out.claims[0].verdict, out.claims[0].reason) == ("insufficient_evidence", "not_decided")
    assert out.claims[0].retrieval_attempts == 2
    assert [s.name for s in out.stages].count("retry") == 1


def test_resolved_and_conflicting_claims_are_not_retried() -> None:
    conflict = CASES["conflicting"]
    world = World(
        passages={SUP["claim"]: [SUP["passages"]], conflict["claim"]: [conflict["passages"]]},
        answers={SUP["claim"]: [SUP["answer"]], conflict["claim"]: [conflict["answer"]]},
    )
    out = _run(world, _request([SUP["claim"], conflict["claim"]]))
    assert len(world.retrievals) == 2
    assert out.claims[1].reason == "conflicting_evidence"
    assert "retry" not in [s.name for s in out.stages]


def test_the_retry_top_k_is_capped() -> None:
    world = World(passages={SUP["claim"]: [[]]}, answers={})
    ctx = world.context()
    ctx.top_k = 15
    asyncio.run(LangGraphVerifier().verify(_request([SUP["claim"]]), ctx))
    assert world.retrievals[-1][1] == MAX_RETRY_TOP_K


def test_extracted_claims_respect_the_claim_cap() -> None:
    article = EVIDENCE["article"]
    world = World(
        passages={},
        answers={},
        extraction=article["answer"],
    )
    out = _run(world, _request(text=article["text"]), max_claims=2)
    assert [c.claim_id for c in out.claims] == ["c1", "c2"]
    assert out.claims[0].span is not None
    assert out.stages[0].detail["source"] == "model"
    assert out.stages[0].detail["claims"] == 2


def test_a_slow_model_gives_a_partial_answer_before_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rag_api.verification.graph.CONCURRENCY", 1)
    claims = [SUP["claim"], CON["claim"], MISS["claim"], CASES["irrelevant"]["claim"]]
    world = World(
        passages={
            SUP["claim"]: [SUP["passages"]],
            CON["claim"]: [CON["passages"]],
            MISS["claim"]: [[]],
            CASES["irrelevant"]["claim"]: [CASES["irrelevant"]["passages"]],
        },
        answers={
            SUP["claim"]: [SUP["answer"]],
            CON["claim"]: [CON["answer"]],
            CASES["irrelevant"]["claim"]: [CASES["irrelevant"]["answer"]],
        },
        llm_delay=1.2,
    )
    started = time.monotonic()
    out = _run(world, _request(claims), seconds=2.0)
    assert time.monotonic() - started < 2.0
    assert out.partial is True
    budget_left = [c for c in out.claims if c.reason == "time_budget"]
    assert budget_left and all(c.verdict == "insufficient_evidence" for c in budget_left)
    # the missing-evidence claim needs no model call, so it is decided in time
    assert out.claims[2].reason == "no_evidence"
    assert out.stages[-1].name == "assemble"
    assert out.stages[-1].detail["unchecked"] == len(budget_left)


def test_no_retry_once_the_budget_is_spent() -> None:
    world = World(
        passages={SUP["claim"]: [SUP["passages"]]},
        answers={SUP["claim"]: [_insufficient()]},
        llm_delay=0.95,
    )
    out = _run(world, _request([SUP["claim"]]), seconds=2.0)
    assert len(world.retrievals) == 1
    assert out.claims[0].retrieval_attempts == 1


def test_extraction_past_the_budget_is_a_timeout() -> None:
    world = World(passages={}, answers={}, extraction='{"claims": []}', llm_delay=1.0)
    with pytest.raises(TimeoutError):
        _run(world, _request(text="Istio is a service mesh."), seconds=0.5)


@pytest.mark.parametrize("where", ["assess", "retrieve"])
def test_an_upstream_failure_fails_the_request(where: str) -> None:
    boom = UpstreamError("litellm" if where == "assess" else "qdrant", "down", kind="unavailable")
    world = World(
        passages={SUP["claim"]: [SUP["passages"]], CON["claim"]: [CON["passages"]]},
        answers={SUP["claim"]: [SUP["answer"]], CON["claim"]: [boom]},
        retrieve_error=boom if where == "retrieve" else None,
    )
    with pytest.raises(UpstreamError) as err:
        _run(world, _request([SUP["claim"], CON["claim"]]))
    assert err.value is boom


def test_stages_are_traced_in_metrics() -> None:
    from rag_api import metrics

    sample = metrics.STAGE_DURATION.labels(stage="verify_assess")
    before = sample._sum.get()  # noqa: SLF001
    world = World(
        passages={SUP["claim"]: [SUP["passages"]]}, answers={SUP["claim"]: [SUP["answer"]]}
    )
    out = _run(world, _request([SUP["claim"]]))
    assert sample._sum.get() >= before  # noqa: SLF001
    assess = next(s for s in out.stages if s.name == "assess")
    assert assess.detail["supported"] == 1 and assess.detail["claims"] == 1


# --- The route runs the graph --------------------------------------------------------------------


def test_the_route_runs_the_langgraph_workflow_by_default(fakes: dict[str, Any]) -> None:
    policy = {**POLICY, "moks-cms": {**POLICY["moks-cms"], "verify": True}}
    cfg = make_settings(rag_access_policy=policy, claim_verification_enabled=True)
    text = "When Envoy cannot connect to the upstream it returns HTTP 503 with the flag UF."
    with build_client(cfg, fakes) as client:
        ingest(client, "cms_content", "istio-503", text, metadata={"title": "Istio 503"})
        fakes["litellm"].answers = [
            json.dumps(
                {
                    "verdict": "supported",
                    "rationale": "The passage says so.",
                    "citations": [{"passage_id": "P1", "excerpt": text, "stance": "supports"}],
                }
            )
        ]
        resp = client.post(
            "/internal/v1/claims/verify",
            headers={**svc("moks-cms"), "X-Request-ID": "req-e2e"},
            json={
                "draft_id": "posts:istio-503",
                "revision": "rev-3",
                "claims": [{"id": "c1", "text": "Istio returns 503 UF on connect failure."}],
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["verifier"] == NAME
    assert (body["draft_id"], body["revision"], body["request_id"]) == (
        "posts:istio-503",
        "rev-3",
        "req-e2e",
    )
    claim = body["claims"][0]
    assert claim["verdict"] == "supported"
    assert claim["citations"][0]["doc_id"] == "istio-503"
    assert body["summary"]["supported"] == 1
    assert [s["name"] for s in body["stages"]][:3] == ["extract", "retrieve", "assess"]

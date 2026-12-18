"""Contract tests for POST /internal/v1/claims/verify (KAN-235): input bounds, authentication, the
disabled path, timeouts, dependency errors and the response's validation, with a fixture backend."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_api.errors import UpstreamError
from rag_api.verification.contract import ClaimResult, VerifyClaimsRequest, text_sha256
from rag_api.verification.service import VerificationContext, VerificationOutcome
from tests.conftest import POLICY, auth, build_client, ingest, make_settings, svc

ROUTE = "/internal/v1/claims/verify"
FIXTURE = json.loads((Path(__file__).parent / "fixtures/claims/contract_v1.json").read_text())
VERIFY_POLICY = {**POLICY, "moks-cms": {**POLICY["moks-cms"], "verify": True}}


class FixtureVerifier:
    """Answers the fixture's verdicts; records what the route gave it."""

    name = "fixture"

    def __init__(self, claims: list[dict[str, Any]] | None = None, **behaviour: Any) -> None:
        self.claims = FIXTURE["claims"] if claims is None else claims
        self.behaviour = behaviour
        self.contexts: list[VerificationContext] = []
        self.requests: list[VerifyClaimsRequest] = []

    def _result(self, claim: dict[str, Any]) -> ClaimResult:
        # raw: skip validation, as a broken backend would
        return (
            ClaimResult.model_construct(**claim)
            if self.behaviour.get("raw")
            else ClaimResult(**claim)
        )

    async def verify(
        self, request: VerifyClaimsRequest, context: VerificationContext
    ) -> VerificationOutcome:
        self.requests.append(request)
        self.contexts.append(context)
        if "sleep" in self.behaviour:
            await asyncio.sleep(self.behaviour["sleep"])
        if "raise" in self.behaviour:
            raise self.behaviour["raise"]
        if self.behaviour.get("retrieve"):
            await context.retrieve(request.claims[0].text, 2)
        return VerificationOutcome(
            claims=[self._result(c) for c in self.claims],
            model="fixture-model",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )


def verify_client(fakes: dict[str, Any], verifier: Any = None, **settings: Any) -> TestClient:
    cfg = make_settings(
        rag_access_policy=VERIFY_POLICY,
        claim_verification_enabled=settings.pop("enabled", True),
        **settings,
    )
    return build_client(cfg, fakes, claim_verifier=verifier)


def test_disabled_by_default_answers_503_disabled(client: TestClient) -> None:
    resp = client.post(ROUTE, headers=auth(), json=FIXTURE["request"])
    assert resp.status_code == 503
    body = resp.json()
    assert body["kind"] == "disabled"
    assert body["dependency"] == "claim_verifier"
    assert "CLAIM_VERIFICATION_ENABLED" in body["detail"]


def test_enabled_without_a_backend_stays_unavailable(fakes: dict[str, Any]) -> None:
    with verify_client(fakes, verifier=None) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 503
    assert resp.json()["kind"] == "disabled"
    assert "backend" in resp.json()["detail"]


def test_disabled_flag_wins_over_a_wired_backend(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier()
    with verify_client(fakes, verifier, enabled=False) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 503
    assert verifier.requests == []


def test_valid_request_answers_validated_verdicts(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier()
    with verify_client(fakes, verifier) as c:
        resp = c.post(
            ROUTE,
            headers={**svc("moks-cms"), "X-Request-ID": "trace-abc-123"},
            json=FIXTURE["request"],
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["contract_version"] == "v1"
    assert (body["draft_id"], body["revision"]) == ("posts:istio-503", "rev-7")
    assert body["request_id"] == "trace-abc-123"
    assert resp.headers["x-request-id"] == "trace-abc-123"
    assert body["summary"] == {"supported": 1, "contradicted": 1, "insufficient_evidence": 1}
    assert [c["verdict"] for c in body["claims"]] == [
        "supported",
        "insufficient_evidence",
        "contradicted",
    ]
    cited = body["claims"][0]["citations"][0]
    assert cited["source_url"] == "https://jithendar.com/blog/istio-503"
    assert cited["excerpt"]
    assert body["verifier"] == "fixture"
    context = verifier.contexts[0]
    assert context.request_id == "trace-abc-123"
    assert context.collection == "cms_content"
    assert 0 < context.remaining() <= 120


@pytest.mark.parametrize(
    "change",
    [
        {"text": None, "claims": None},  # nothing to verify
        {"revision": ""},  # the revision is required
        {"revision": "rev 7/../x"},  # ids are plain
        {"claims": [{"id": "c1", "text": "a"}, {"id": "c1", "text": "b"}]},  # duplicate ids
        {"claims": [{"id": "c1", "text": "a", "span": {"start": 5, "end": 500}}]},  # outside text
        {"claims": [{"id": "c1", "text": "a", "span": {"start": 5, "end": 5}}]},  # empty span
        {"claims": [{"id": "c1", "text": "a", "span": {"start": 0, "end": 5}}]},  # not its text
        {"text_sha256": "0" * 64},  # a hash of another revision's text
        {"claims": [{"id": f"c{i}", "text": "a"} for i in range(26)]},  # over the contract's cap
        {"text": "x" * 60_001},  # over the text cap
        {"deadline_seconds": 121},
        {"max_claims": 0},
        {"unknown": True},  # the contract is closed
        {"collection": "nope"},
    ],
)
def test_invalid_input_is_refused(fakes: dict[str, Any], change: dict[str, Any]) -> None:
    payload = {**FIXTURE["request"], **change}
    payload = {k: v for k, v in payload.items() if v is not None}
    verifier = FixtureVerifier()
    with verify_client(fakes, verifier) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=payload)
    assert resp.status_code == 422, resp.text
    assert verifier.requests == []


def test_deployment_claim_limit_is_applied(fakes: dict[str, Any]) -> None:
    with verify_client(fakes, FixtureVerifier(), claim_verification_max_claims=2) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 422
    assert "at most 2 claims" in resp.json()["detail"]


def test_authentication_and_access(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier()
    with verify_client(fakes, verifier) as c:
        assert c.post(ROUTE, json=FIXTURE["request"]).status_code == 401
        bad = {"Authorization": "Bearer not-a-real-token-at-all"}
        assert c.post(ROUTE, headers=bad, json=FIXTURE["request"]).status_code == 401
        # reads cms_content but has no "verify"
        seo = c.post(ROUTE, headers=svc("moks-seo-agent"), json=FIXTURE["request"])
        assert seo.status_code == 403
        assert '"verify"' in seo.json()["detail"]
        # may not read the collection at all
        sre = c.post(ROUTE, headers=svc("moks-sre-agent"), json=FIXTURE["request"])
        assert sre.status_code == 403
        assert "may not read collection" in sre.json()["detail"]
        # admin implies verify
        admin = c.post(ROUTE, headers=svc("rag-admin"), json=FIXTURE["request"])
        assert admin.status_code == 200
    assert len(verifier.requests) == 1


def test_deadline_ends_the_request_with_a_timeout(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier(sleep=1.0)
    with verify_client(fakes, verifier) as c:
        resp = c.post(
            ROUTE, headers=svc("moks-cms"), json={**FIXTURE["request"], "deadline_seconds": 0.05}
        )
    assert resp.status_code == 504
    body = resp.json()
    assert (body["dependency"], body["kind"]) == ("claim_verifier", "timeout")


def test_deployment_deadline_wins_when_shorter(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier(sleep=1.0)
    with verify_client(fakes, verifier, claim_verification_deadline_seconds=0.05) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 504


def test_dependency_error_is_not_an_evidence_gap(fakes: dict[str, Any]) -> None:
    down = UpstreamError("litellm", "answered HTTP 503", kind="unavailable", status=503)
    with verify_client(fakes, FixtureVerifier(**{"raise": down})) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 503
    body = resp.json()
    assert (body["dependency"], body["kind"]) == ("litellm", "unavailable")
    assert "claims" not in body


def test_unattributed_verdict_from_a_backend_is_refused(fakes: dict[str, Any]) -> None:
    claims = [{**FIXTURE["claims"][0], "citations": []}]  # supported without evidence
    with verify_client(fakes, FixtureVerifier(claims, raw=True)) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 502
    assert resp.json()["dependency"] == "claim_verifier"


def test_the_text_hash_is_checked_and_echoed(fakes: dict[str, Any]) -> None:
    digest = text_sha256(FIXTURE["request"]["text"])
    with verify_client(fakes, FixtureVerifier()) as c:
        resp = c.post(
            ROUTE, headers=svc("moks-cms"), json={**FIXTURE["request"], "text_sha256": digest}
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["text_sha256"] == digest


def test_spans_count_code_points_not_utf16_units() -> None:
    text = "🚀 Istio answers 503. Envoy logs UF."
    claim = {"id": "c1", "text": "Istio answers 503.", "span": {"start": 2, "end": 20}}
    VerifyClaimsRequest(draft_id="posts:x", revision="r1", text=text, claims=[claim])
    utf16 = {**claim, "span": {"start": 3, "end": 21}}  # what a JavaScript string index gives
    with pytest.raises(ValueError, match="not the claim's text"):
        VerifyClaimsRequest(draft_id="posts:x", revision="r1", text=text, claims=[utf16])


@pytest.mark.parametrize(
    "claims",
    [
        lambda fx: [*fx, {**fx[0], "claim_id": "c99"}],  # a claim nobody asked about
        lambda fx: fx[:2],  # a full result that leaves one out
        lambda fx: [fx[0], *fx[:2]],  # one claim answered twice
    ],
)
def test_results_must_answer_the_requests_claim_ids(fakes: dict[str, Any], claims: Any) -> None:
    with verify_client(fakes, FixtureVerifier(claims(FIXTURE["claims"]))) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 502, resp.text
    assert resp.json()["dependency"] == "claim_verifier"


def test_context_retrieves_through_the_existing_search(fakes: dict[str, Any]) -> None:
    verifier = FixtureVerifier(retrieve=True)
    with verify_client(fakes, verifier, query_log_enabled=True) as c:
        ingest(c, "cms_content", "runbook-istio-503", "Clients see 503 UF upstream connect errors.")
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 200, resp.text
    assert fakes["embeddings"].query_calls[-1] == FIXTURE["request"]["claims"][0]["text"]


def test_claim_result_rules() -> None:
    base = FIXTURE["claims"][0]
    with pytest.raises(ValueError, match="needs a citation"):
        ClaimResult(**{**base, "citations": []})
    with pytest.raises(ValueError, match="needs a reason"):
        ClaimResult(**{**FIXTURE["claims"][1], "reason": None})
    wrong_stance = {**base["citations"][0], "stance": "contradicts"}
    with pytest.raises(ValueError, match="no citation supports"):
        ClaimResult(**{**base, "citations": [wrong_stance]})

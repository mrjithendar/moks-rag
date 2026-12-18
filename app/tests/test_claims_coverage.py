"""KAN-251: the verify answer says how many of the selected claims were checked, and whether
extraction reached its limit. Deterministic tests for complete, capped, empty, partial and
caller-sent claims, the coverage rules in the contract, and the route answering with coverage (or
without it, for a backend that gives none)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from rag_api.verification.contract import ClaimResult, Coverage, VerifyClaimsResponse
from rag_api.verification.service import VerificationOutcome
from tests.conftest import svc
from tests.test_claims_contract import FIXTURE, ROUTE, FixtureVerifier, verify_client
from tests.test_claims_graph import CASES, CON, EVIDENCE, MISS, SUP, World, _request, _run

ARTICLE = EVIDENCE["article"]  # the model offers 4 claims: 3 distinct, 1 repeated


def test_a_complete_run_checks_every_selected_claim() -> None:
    world = World(
        passages={SUP["claim"]: [SUP["passages"]], CON["claim"]: [CON["passages"]]},
        answers={SUP["claim"]: [SUP["answer"]], CON["claim"]: [CON["answer"]]},
    )
    out = _run(world, _request([SUP["claim"], CON["claim"]]))
    cov = out.coverage
    assert cov is not None
    assert (cov.source, cov.selected, cov.checked, cov.unchecked) == ("request", 2, 2, 0)
    # the caller chose the claims, so nothing was left out by the extraction limit
    assert cov.cap_reached is False and cov.over_cap == 0
    assert out.partial is False


def test_extraction_that_reaches_its_limit_says_so() -> None:
    world = World(passages={}, answers={}, extraction=ARTICLE["answer"])
    out = _run(world, _request(text=ARTICLE["text"]), max_claims=2)
    cov = out.coverage
    assert cov is not None
    assert (cov.source, cov.selected, cov.checked, cov.limit) == ("model", 2, 2, 2)
    assert cov.cap_reached is True
    assert cov.over_cap == 1 and cov.duplicates == 1
    extract = out.stages[0].detail
    assert extract["cap_reached"] is True and extract["over_cap"] == 1 and extract["offered"] == 4
    assert extract["dropped"] == 2  # unchanged meaning: duplicates + over the cap


def test_extraction_under_its_limit_is_not_capped() -> None:
    world = World(passages={}, answers={}, extraction=ARTICLE["answer"])
    out = _run(world, _request(text=ARTICLE["text"]), max_claims=25)
    cov = out.coverage
    assert cov is not None
    assert (cov.selected, cov.checked, cov.limit, cov.cap_reached) == (3, 3, 25, False)
    assert cov.duplicates == 1 and cov.over_cap == 0


def test_an_empty_extraction_is_zero_selected_claims_not_a_failure() -> None:
    world = World(passages={}, answers={}, extraction='{"claims": []}')
    out = _run(world, _request(text="Opinions only: we like Istio."))
    cov = out.coverage
    assert cov is not None
    assert (cov.selected, cov.checked, cov.unchecked, cov.cap_reached) == (0, 0, 0, False)
    assert out.claims == [] and out.partial is False


def test_a_partial_run_counts_the_claims_the_budget_did_not_reach(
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
    out = _run(world, _request(claims), seconds=2.0)
    cov = out.coverage
    assert cov is not None and out.partial is True
    unchecked = sum(1 for c in out.claims if c.reason == "time_budget")
    assert unchecked > 0
    assert (cov.selected, cov.checked, cov.unchecked) == (4, 4 - unchecked, unchecked)


@pytest.mark.parametrize(
    "fields",
    [
        {"selected": 2, "checked": 2, "unchecked": 1},  # counts do not add up
        {"selected": 3, "checked": 3, "unchecked": 0, "limit": 2},  # over the limit
        {"over_cap": 1, "cap_reached": False},  # left out by the cap, yet not capped
    ],
)
def test_inconsistent_coverage_is_refused(fields: dict[str, Any]) -> None:
    base = {"source": "model", "selected": 2, "checked": 2, "unchecked": 0, "limit": 5}
    with pytest.raises(ValidationError):
        Coverage(**{"cap_reached": False, **base, **fields})


def _response(coverage: dict[str, Any] | None, partial: bool = False) -> VerifyClaimsResponse:
    claims = [ClaimResult(**c) for c in FIXTURE["claims"]]
    return VerifyClaimsResponse(
        draft_id="d",
        revision="r",
        collection="cms_content",
        request_id="q",
        verifier="fixture",
        claims=claims,
        summary={},
        partial=partial,
        coverage=coverage,
    )


def test_coverage_must_match_the_claims_answered() -> None:
    n = len(FIXTURE["claims"])
    good = {
        "source": "request",
        "selected": n,
        "checked": n,
        "unchecked": 0,
        "limit": 25,
        "cap_reached": False,
    }
    assert _response(good).coverage is not None
    assert _response(None).coverage is None  # optional in contract v1
    with pytest.raises(ValidationError):
        _response({**good, "selected": n + 1, "checked": n + 1})


def test_the_route_answers_coverage_and_accepts_a_backend_without_it(fakes: dict[str, Any]) -> None:
    n = len(FIXTURE["claims"])

    class Covered(FixtureVerifier):
        async def verify(self, request: Any, context: Any) -> VerificationOutcome:
            out = await super().verify(request, context)
            out.coverage = Coverage(
                source="request",
                selected=n,
                checked=n,
                unchecked=0,
                limit=context.max_claims,
                cap_reached=False,
            )
            return out

    with verify_client(fakes, Covered()) as c:
        body = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"]).json()
    assert body["contract_version"] == "v1"
    assert body["coverage"] == {
        "source": "request",
        "selected": n,
        "checked": n,
        "unchecked": 0,
        "limit": 25,
        "cap_reached": False,
        "over_cap": 0,
        "duplicates": 0,
    }
    with verify_client(fakes, FixtureVerifier()) as c:
        body = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"]).json()
    assert body["coverage"] is None


def test_a_backend_with_coverage_that_contradicts_its_claims_is_refused(
    fakes: dict[str, Any],
) -> None:
    class Wrong(FixtureVerifier):
        async def verify(self, request: Any, context: Any) -> VerificationOutcome:
            out = await super().verify(request, context)
            out.coverage = Coverage(
                source="request", selected=9, checked=9, unchecked=0, limit=25, cap_reached=False
            )
            return out

    with verify_client(fakes, Wrong()) as c:
        resp = c.post(ROUTE, headers=svc("moks-cms"), json=FIXTURE["request"])
    assert resp.status_code == 502
    assert json.loads(resp.text)["dependency"] == "claim_verifier"

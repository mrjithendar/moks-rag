"""The claim-verification contract (KAN-235): what POST /internal/v1/claims/verify takes, answers.

A caller (moks-cms's verification step) sends one exact draft revision: either the article text,
from which the verifier extracts atomic claims, or the claims themselves. The answer gives every
claim one verdict from a closed set and the evidence it rests on.

- `supported` and `contradicted` always carry at least one citation: a retrieved passage, with its
  source URL and the excerpt that supports or contradicts the claim. A verdict without evidence is
  refused by the model below, so it can never reach a caller.
- `insufficient_evidence` is an evidence gap: the knowledge base had nothing that decides the claim
  (`reason` says why). It is an answer, HTTP 200.
- A dependency that failed (LiteLLM, Qdrant, bge-m3) is not a verdict: the request fails with the
  usual dependency error body (errors.py: 502/503/504, `dependency` and `kind`), so a caller never
  mistakes an outage for missing evidence.

Bounds are part of the contract: a request is at most MAX_TEXT_CHARS of text and MAX_CLAIMS claims,
and it runs for at most MAX_DEADLINE_SECONDS (the deployment and the request may ask for less).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_api.config import CollectionName

CONTRACT_VERSION = "v1"

Verdict = Literal["supported", "contradicted", "insufficient_evidence"]
VERDICTS: tuple[Verdict, ...] = ("supported", "contradicted", "insufficient_evidence")

# Why a claim ended as insufficient_evidence (or how it was decided).
Reason = Literal[
    "no_evidence",  # retrieval found nothing that bears on the claim
    "not_decided",  # evidence was found, but it neither supports nor contradicts the claim
    "invalid_citations",  # the model's citations did not match the retrieved passages
    "conflicting_evidence",  # passages both support and contradict the claim
    "time_budget",  # the request's deadline ran out before the claim was assessed
]

MAX_TEXT_CHARS = 60_000  # a long article is ~30k characters
MAX_CLAIMS = 25
MAX_CLAIM_CHARS = 1_000
MAX_EXCERPT_CHARS = 1_000
MAX_DEADLINE_SECONDS = 120.0

_ID = r"^[A-Za-z0-9._:\-]{1,128}$"
ClaimId = Annotated[str, Field(pattern=r"^[A-Za-z0-9._:\-]{1,64}$")]


class Span(BaseModel):
    """Where a claim sits in the request's text: character offsets, end exclusive."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> Span:
        if self.end <= self.start:
            raise ValueError("span end must be after its start")
        return self


class ClaimInput(BaseModel):
    """A claim the caller already extracted."""

    model_config = ConfigDict(extra="forbid")

    id: ClaimId
    text: str = Field(min_length=1, max_length=MAX_CLAIM_CHARS)
    span: Span | None = None


class VerifyClaimsRequest(BaseModel):
    """One draft revision to verify. Send `text` (claims are extracted from it), `claims`, or both
    (the claims are verified as given; spans refer to `text`)."""

    model_config = ConfigDict(extra="forbid")

    draft_id: str = Field(pattern=_ID, description="The caller's id of the draft")
    revision: str = Field(
        pattern=_ID, description="The exact draft revision; echoed so results bind to it"
    )
    collection: CollectionName = Field(default="cms_content", description="Where evidence is read")
    text: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT_CHARS)
    claims: list[ClaimInput] | None = Field(default=None, min_length=1, max_length=MAX_CLAIMS)
    max_claims: int | None = Field(
        default=None, ge=1, le=MAX_CLAIMS, description="Extract at most this many claims"
    )
    deadline_seconds: float | None = Field(
        default=None,
        gt=0,
        le=MAX_DEADLINE_SECONDS,
        description="Answer within this (the deployment's limit wins when it is shorter)",
    )

    @model_validator(mode="after")
    def _consistent(self) -> VerifyClaimsRequest:
        if self.text is None and self.claims is None:
            raise ValueError("send text, claims, or both")
        if self.claims:
            ids = [c.id for c in self.claims]
            if len(set(ids)) != len(ids):
                raise ValueError("claim ids must be unique")
            for claim in self.claims:
                if claim.span is None:
                    continue
                if self.text is None:
                    raise ValueError(f"claim {claim.id}: a span needs text")
                if claim.span.end > len(self.text):
                    raise ValueError(f"claim {claim.id}: span is outside text")
        return self


class Citation(BaseModel):
    """One retrieved passage a verdict rests on."""

    citation_id: str = Field(description="Unique within the response, e.g. c1-1")
    doc_id: str
    chunk_id: str
    collection: str
    title: str | None = None
    source_url: str | None = Field(default=None, description="The source's https URL, when known")
    excerpt: str = Field(
        min_length=1,
        max_length=MAX_EXCERPT_CHARS,
        description="Text copied from the passage that supports or contradicts the claim",
    )
    stance: Literal["supports", "contradicts"]


class ClaimResult(BaseModel):
    claim_id: ClaimId
    text: str
    span: Span | None = None
    verdict: Verdict
    reason: Reason | None = None
    rationale: str | None = Field(default=None, max_length=2_000)
    citations: list[Citation] = Field(default_factory=list)
    retrieval_attempts: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _attributable(self) -> ClaimResult:
        if self.verdict != "insufficient_evidence" and not self.citations:
            raise ValueError(f"claim {self.claim_id}: a {self.verdict} verdict needs a citation")
        if self.verdict == "insufficient_evidence" and self.reason is None:
            raise ValueError(f"claim {self.claim_id}: insufficient_evidence needs a reason")
        wanted = {"supported": "supports", "contradicted": "contradicts"}.get(self.verdict)
        if wanted and not any(c.stance == wanted for c in self.citations):
            raise ValueError(f"claim {self.claim_id}: no citation {wanted} the claim")
        return self


class Stage(BaseModel):
    """One traced step of the verification."""

    name: str
    ms: float
    detail: dict[str, int | float | str | bool | None] = Field(default_factory=dict)


class VerifyClaimsResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    draft_id: str
    revision: str
    collection: str
    request_id: str
    verifier: str = Field(description="The backend that decided the verdicts")
    model: str | None = Field(default=None, description="The LiteLLM model it used")
    claims: list[ClaimResult]
    summary: dict[str, int] = Field(description="Claims per verdict")
    partial: bool = Field(
        default=False, description="True when the deadline ended the work before every claim"
    )
    stages: list[Stage] = Field(default_factory=list)
    usage: dict[str, float] = Field(
        default_factory=dict, description="LLM tokens (prompt, completion) and cost_usd when known"
    )

    @model_validator(mode="after")
    def _unique_citations(self) -> VerifyClaimsResponse:
        ids = [c.citation_id for claim in self.claims for c in claim.citations]
        if len(set(ids)) != len(ids):
            raise ValueError("citation ids must be unique")
        claim_ids = [c.claim_id for c in self.claims]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("claim ids must be unique")
        return self


def summarize(claims: list[ClaimResult]) -> dict[str, int]:
    return {verdict: sum(1 for c in claims if c.verdict == verdict) for verdict in VERDICTS}

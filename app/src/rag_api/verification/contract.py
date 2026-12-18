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

import hashlib
import re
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


def text_sha256(text: str) -> str:
    """The hex SHA-256 of the text's UTF-8 bytes, which ties a revision's results to its text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_SPACE = re.compile(r"\s+")


def same_words(a: str, b: str) -> bool:
    """Equal once runs of whitespace are one space and the ends are trimmed."""
    return _SPACE.sub(" ", a).strip() == _SPACE.sub(" ", b).strip()


class Span(BaseModel):
    """Where a claim sits in the request's text, end exclusive. Offsets count Unicode code points
    (Python `str` indices), not UTF-16 units: a JavaScript caller converts."""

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
    text_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="The hex SHA-256 of `text` (UTF-8) for this revision; refused when it differs",
    )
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
        if self.text_sha256 is not None:
            if self.text is None:
                raise ValueError("text_sha256 needs text")
            if text_sha256(self.text) != self.text_sha256:
                raise ValueError("text_sha256 does not match text: revision and text differ")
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
                # The verdict binds to the claim's text, so its span must cover exactly that text.
                if not same_words(self.text[claim.span.start : claim.span.end], claim.text):
                    raise ValueError(
                        f"claim {claim.id}: the span's text is not the claim's text "
                        "(offsets are Unicode code points)"
                    )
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
        description="The passage's own text that supports or contradicts the claim, as stored",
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


class Coverage(BaseModel):
    """Which of the revision's claims were checked (KAN-251).

    Coverage is about the claims the verifier selected, never every claim in the article:
    extraction keeps at most `limit` claims. Added to contract v1 as an optional field: a backend or
    an older answer without it stays valid, and a caller that sees none knows only the claims
    listed."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["request", "model"] = Field(
        description="request: the caller's own claims; model: extracted from the text"
    )
    selected: int = Field(ge=0, description="Claims selected for checking (the answer lists each)")
    checked: int = Field(ge=0, description="Selected claims assessed before the deadline")
    unchecked: int = Field(ge=0, description="Selected claims the time budget did not reach")
    limit: int = Field(ge=1, le=MAX_CLAIMS, description="The most claims this request could select")
    cap_reached: bool = Field(
        description="Extraction stopped at `limit`: the text may hold claims that were not selected"
    )
    over_cap: int = Field(
        default=0, ge=0, description="Claims the extractor offered beyond `limit`, left unselected"
    )
    duplicates: int = Field(default=0, ge=0, description="Repeated claims the extractor dropped")

    @model_validator(mode="after")
    def _counts(self) -> Coverage:
        if self.checked + self.unchecked != self.selected:
            raise ValueError("coverage: checked + unchecked must equal selected")
        if self.selected > self.limit:
            raise ValueError("coverage: more claims selected than the limit")
        if self.over_cap and not self.cap_reached:
            raise ValueError("coverage: claims beyond the limit mean the cap was reached")
        return self


class VerifyClaimsResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    draft_id: str
    revision: str
    text_sha256: str | None = Field(
        default=None, description="The hex SHA-256 of the request's text (UTF-8), when it sent one"
    )
    collection: str
    request_id: str
    verifier: str = Field(description="The backend that decided the verdicts")
    model: str | None = Field(default=None, description="The LiteLLM model it used")
    claims: list[ClaimResult]
    summary: dict[str, int] = Field(description="Claims per verdict")
    partial: bool = Field(
        default=False, description="True when the deadline ended the work before every claim"
    )
    coverage: Coverage | None = Field(
        default=None, description="How many selected claims were checked (KAN-251; optional in v1)"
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
        if self.coverage is not None:
            unchecked = sum(1 for c in self.claims if c.reason == "time_budget")
            if self.coverage.selected != len(self.claims) or self.coverage.unchecked != unchecked:
                raise ValueError("coverage does not match the claims answered")
            if self.coverage.unchecked and not self.partial:
                raise ValueError("coverage: unchecked claims make the answer partial")
        return self


def summarize(claims: list[ClaimResult]) -> dict[str, int]:
    return {verdict: sum(1 for c in claims if c.verdict == verdict) for verdict in VERDICTS}

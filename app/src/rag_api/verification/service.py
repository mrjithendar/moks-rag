"""The verification interface POST /internal/v1/claims/verify calls (KAN-235).

The route owns authentication, bounds, the deadline and the answer's shape; a backend (a
ClaimVerifier) only decides verdicts. It reads evidence and calls models only through the
VerificationContext the route gives it, so the caller's access rules, the existing hybrid retrieval
and LiteLLM's configuration (models, keys, cost) always apply.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag_api.models import RetrievedChunk
from rag_api.verification.contract import ClaimResult, Coverage, Stage, VerifyClaimsRequest

# (query, top_k) -> the passages the caller may read, from the existing hybrid search.
Retriever = Callable[[str, int], Awaitable[list[RetrievedChunk]]]
# (purpose, messages, max_tokens) -> LiteLLM's OpenAI-style answer, counted like every other call.
Completer = Callable[[str, list[dict[str, Any]], int], Awaitable[dict[str, Any]]]


@dataclass
class VerificationContext:
    request_id: str
    service: str
    collection: str
    deadline: float  # time.monotonic() by which the answer must be complete
    retrieve: Retriever
    complete: Completer
    model: str
    top_k: int
    max_claims: int

    def remaining(self) -> float:
        return self.deadline - time.monotonic()


@dataclass
class VerificationOutcome:
    claims: list[ClaimResult]
    partial: bool = False
    stages: list[Stage] = field(default_factory=list)
    model: str | None = None
    usage: dict[str, float] = field(default_factory=dict)
    coverage: Coverage | None = None


class ClaimVerifier(Protocol):
    """A verification backend. Raise errors.UpstreamError for a dependency that failed: never turn
    an outage into insufficient_evidence."""

    name: str

    async def verify(
        self, request: VerifyClaimsRequest, context: VerificationContext
    ) -> VerificationOutcome: ...

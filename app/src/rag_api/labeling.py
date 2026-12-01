"""What POST /eval/route-labels asks the fast model (FAST_LLM_MODEL): the teacher labels of the
query router (rag_api/ml/models/router.py). For each query, the one collection most likely to hold
its answer, or "none". The router learns to give the same answer from the query's embedding alone,
with no LLM call per search.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag_api.config import COLLECTIONS
from rag_api.drafting import describe

NONE = "none"
LABELS = (*COLLECTIONS, NONE)

_SYSTEM = (
    "You decide which document collection answers a search query. Reply with JSON only, no prose "
    'and no code fence: {"labels": [...]}.'
)


def route_messages(queries: list[str]) -> list[dict[str, str]]:
    collections = "\n".join(f"- {c}: {describe(c)}" for c in COLLECTIONS)
    numbered = "\n".join(
        f"{i}. {json.dumps(q, ensure_ascii=False)}" for i, q in enumerate(queries, start=1)
    )
    user = (
        f"Collections:\n{collections}\n\n"
        "For each numbered query, give the one collection most likely to hold its answer, or "
        f'"{NONE}" if none of them would.\n'
        f"Queries:\n{numbered}\n\n"
        f'JSON: {{"labels": [one of {", ".join(LABELS)}, ...]}}: one label per query, in order.'
    )
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def parse(content: str, n: int) -> list[str]:
    """One label per query, in order; ValueError when the reply is not the JSON asked for."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    try:
        data: Any = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    labels = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(labels, list) or len(labels) != n:
        raise ValueError(f"expected {n} labels, got {labels!r:.120}")
    out = [str(label).strip() for label in labels]
    unknown = sorted({label for label in out if label not in LABELS})
    if unknown:
        raise ValueError(f"unknown labels {unknown}: not one of {', '.join(LABELS)}")
    return out

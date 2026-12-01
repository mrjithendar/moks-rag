"""The rag-ml job's side: register() applies the activation rule in one place (like moks-cms's
seo-agent app/seo_ml/train.py), so every trainer gets the same rules:

- a version is ACTIVE only if it beat its rule on held-out data (`beats`), has an artifact, and the
  collection has its own eval set (no model for a collection is activated without one);
- a run that does not activate switches the previous active version off at once: searches fall back
  to the rule (status fallback_to_rule, which alerts in a later phase), they never keep a version
  the latest evidence no longer supports;
- every run is a new version vN per kind and collection, with its metrics and the rule's on the same
  held-out rows, kept for the history.

Statuses (rag_ml_models.status): activated, rule_kept (did not beat the rule), fallback_to_rule (and
a previous version was switched off), collecting_data (too little data to train; the trainer says
how much in `notes`), no_eval_set (it beat the rule but the collection has no eval set).
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag_api.ml.artifacts import sha256
from rag_api.ml.kinds import KINDS


def next_version(latest: str | None) -> str:
    m = re.fullmatch(r"v(\d+)", latest or "")
    return f"v{int(m.group(1)) + 1}" if m else "v1"


async def register(
    conn: Any,
    kind: str,
    collection: str,
    *,
    n_samples: int,
    metrics: dict[str, Any],
    rule_metrics: dict[str, Any],
    beats: bool,
    artifact: bytes | None,
    eval_set: str | None,
    eval_set_sha256: str | None = None,
    collecting_data: bool = False,
    notes: str | None = None,
    image: str | None = None,
) -> dict[str, Any]:
    """Store one trained version (an autocommit psycopg AsyncConnection) and apply the rule."""
    spec = KINDS.get(kind)
    if spec is None:
        raise ValueError(f"unknown model kind {kind!r}")
    if collection not in spec.collections:
        raise ValueError(f"model kind {kind!r} is not trained for collection {collection!r}")
    async with conn.transaction():
        # One registration per kind and collection at a time (the job runs alone anyway).
        await conn.execute(
            "select pg_advisory_xact_lock(hashtext('rag_ml_models'), hashtext(%s))",
            (f"{kind}/{collection}",),
        )
        cur = await conn.execute(
            "select version, active from rag_ml_models where kind = %s and collection = %s "
            "order by trained_at desc, id desc",
            (kind, collection),
        )
        rows = await cur.fetchall()
        latest = rows[0][0] if rows else None
        had_active = any(active for _, active in rows)
        activate = beats and artifact is not None and eval_set is not None and not collecting_data
        if activate:
            status = "activated"
        elif had_active:
            status = "fallback_to_rule"
        elif collecting_data:
            status = "collecting_data"
        elif beats and eval_set is None:
            status = "no_eval_set"
        else:
            status = "rule_kept"
        if had_active:
            await conn.execute(
                "update rag_ml_models set active = false where kind = %s and collection = %s "
                "and active",
                (kind, collection),
            )
        version = next_version(latest)
        await conn.execute(
            "insert into rag_ml_models (kind, collection, version, n_samples, metrics, "
            "rule_metrics, beats_rule, active, status, eval_set, eval_set_sha256, image, "
            "artifact, artifact_sha256, notes) values (%s, %s, %s, %s, %s::jsonb, %s::jsonb, "
            "%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                kind,
                collection,
                version,
                n_samples,
                json.dumps(metrics, default=str),
                json.dumps(rule_metrics, default=str),
                beats,
                activate,
                status,
                eval_set,
                eval_set_sha256,
                image,
                artifact,
                sha256(artifact) if artifact is not None else None,
                notes,
            ),
        )
    return {
        "kind": kind,
        "collection": collection,
        "version": version,
        "active": activate,
        "status": status,
    }

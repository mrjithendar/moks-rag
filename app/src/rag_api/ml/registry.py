"""rag-api's side of the models: which version of a model a search may use, or the rule, and why.

The decision is the same as moks-cms's (src/lib/seo-intel/ml.ts mlDecision), per model kind and
collection:

    override rule   -> rule
    override model  -> the newest version with an artifact, if fresh; else rule ("forced, stale")
    override auto   -> the active version (it beat the rule on held-out data), if fresh; else rule
    fresh           =  trained within STALE_AFTER (14 days: two weekly runs of the rag-ml job)

The override of one collection wins over the kind's "*" row; no row means auto. A version whose
artifact does not load (checksum, format, the kind's own checks) is never used: the rule, saying so.
Without a database, or before the first successful read, every decision is the rule.

rag-api reads the registry at start-up and then every ML_REFRESH_SECONDS, but reloads only when the
rows changed (a cheap signature query), and loads the versions it may use (active, and the newest
for "model" overrides) then, never during a search. PUT /ml/models/{kind} reloads at once.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from rag_api.logs import emit
from rag_api.ml.artifacts import sha256, unpack
from rag_api.ml.kinds import GLOBAL, KINDS, Kind

logger = logging.getLogger("rag_api.ml.registry")

STALE_AFTER = timedelta(days=14)
HISTORY = 8  # versions per kind and collection shown by GET /ml/models
OVERRIDES = ("auto", "rule", "model")
# rag_ml_models.status: what happened when the version was registered (train.register).
STATUS_WORDS = {
    "activated": "was activated",
    "rule_kept": "did not beat the rule",
    "fallback_to_rule": "no longer beat the rule (the previous version was switched off)",
    "collecting_data": "is collecting data",
    "no_eval_set": "beat the rule, but this collection has no eval set of its own",
}


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Version:
    id: int
    kind: str
    collection: str
    version: str
    trained_at: datetime
    n_samples: int
    metrics: dict[str, Any]
    rule_metrics: dict[str, Any]
    beats_rule: bool
    active: bool
    status: str
    eval_set: str | None
    notes: str | None
    reviewed_by: str | None
    reviewed_at: datetime | None
    artifact_sha256: str | None

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "trained_at": self.trained_at.isoformat(),
            "n_samples": self.n_samples,
            "metrics": self.metrics,
            "rule_metrics": self.rule_metrics,
            "beats_rule": self.beats_rule,
            "active": self.active,
            "status": self.status,
            "eval_set": self.eval_set,
            "notes": self.notes,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
        }


@dataclass(frozen=True)
class Override:
    mode: str
    updated_by: str
    updated_at: datetime


@dataclass
class Snapshot:
    """What the database held at the last read: newest versions first."""

    versions: dict[tuple[str, str], list[Version]] = field(default_factory=dict)
    overrides: dict[tuple[str, str], Override] = field(default_factory=dict)
    artifacts: dict[int, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    kind: str
    collection: str
    mode: str  # "model" | "rule"
    label: str  # "model v3", "rule", "rule (stale model)", "rule (model failed to load)"
    version: str | None
    reason: str
    override: str
    model: Any = None  # the loaded model when mode == "model"

    def public(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "label": self.label,
            "version": self.version,
            "reason": self.reason,
            "override": self.override,
        }


class MlStore:
    """The registry's SQL, on rag-api's connection pool (db.Records.pool)."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def signature(self) -> str:
        """Changes whenever a version, an activation, a review or an override changes."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "select coalesce((select md5(string_agg(id::text || ':' || active::text || ':' "
                "|| coalesce(reviewed_at::text, ''), ',' order by id)) from rag_ml_models), '') "
                "|| '|' || coalesce((select md5(string_agg(kind || ':' || collection || ':' "
                "|| mode || ':' || updated_at::text, ',' order by kind, collection)) "
                "from rag_ml_overrides), '')"
            )
            row = await cur.fetchone()
        return str(row[0])

    async def read(self) -> Snapshot:
        snap = Snapshot()
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "select * from (select id, kind, collection, version, trained_at, n_samples, "
                "metrics, rule_metrics, beats_rule, active, status, eval_set, notes, reviewed_by, "
                "reviewed_at, artifact_sha256, row_number() over (partition by kind, collection "
                "order by trained_at desc, id desc) as rn from rag_ml_models) v "
                "where rn <= %s or active order by kind, collection, trained_at desc, id desc",
                (HISTORY,),
            )
            for r in await cur.fetchall():
                v = Version(*r[:16])
                snap.versions.setdefault((v.kind, v.collection), []).append(v)
            wanted = [
                v.id
                for versions in snap.versions.values()
                for i, v in enumerate(versions)
                if (v.active or i == 0) and v.artifact_sha256
            ]
            if wanted:
                cur = await conn.execute(
                    "select id, artifact from rag_ml_models where id = any(%s)", (wanted,)
                )
                snap.artifacts = {int(i): bytes(a) for i, a in await cur.fetchall() if a}
            cur = await conn.execute(
                "select kind, collection, mode, updated_by, updated_at from rag_ml_overrides"
            )
            for kind, collection, mode, by, at in await cur.fetchall():
                snap.overrides[(kind, collection)] = Override(mode, by, at)
        return snap

    async def set_override(self, kind: str, collection: str, mode: str, by: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "insert into rag_ml_overrides (kind, collection, mode, updated_by) "
                "values (%s, %s, %s, %s) on conflict (kind, collection) do update set "
                "mode = excluded.mode, updated_by = excluded.updated_by, updated_at = now()",
                (kind, collection, mode, by),
            )


class ModelRegistry:
    """The current snapshot, its loaded models, and the decision. One per rag-api process."""

    def __init__(
        self,
        store: MlStore | None,
        kinds: dict[str, Kind] = KINDS,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._store = store
        self._kinds = kinds
        self._clock = clock
        self._snapshot: Snapshot | None = None
        self._signature: str | None = None
        self._loaded: dict[tuple[int, str], Any] = {}
        self._load_errors: dict[tuple[int, str], str] = {}
        self.refreshed_at: datetime | None = None
        self.error: str | None = None

    # --- reading the database ------------------------------------------------------------------

    async def refresh(self, *, force: bool = False) -> bool:
        """Read the registry if it changed (or `force`); returns whether a new snapshot was read.
        Raises when the database fails (the loop logs it and keeps the last snapshot)."""
        if self._store is None:
            return False
        signature = await self._store.signature()
        if not force and signature == self._signature and self._snapshot is not None:
            self.refreshed_at = self._clock()
            return False
        snap = await self._store.read()
        await asyncio.to_thread(self._load_all, snap)
        self._snapshot, self._signature = snap, signature
        self.refreshed_at, self.error = self._clock(), None
        emit(
            logger,
            "ml_registry_loaded",
            versions=sum(len(v) for v in snap.versions.values()),
            loaded=len(self._loaded),
            failed=len(self._load_errors),
        )
        return True

    def _load_all(self, snap: Snapshot) -> None:
        loaded: dict[tuple[int, str], Any] = {}
        errors: dict[tuple[int, str], str] = {}
        for (kind_name, _), versions in snap.versions.items():
            kind = self._kinds.get(kind_name)
            for i, v in enumerate(versions):
                if kind is None or not v.artifact_sha256 or not (v.active or i == 0):
                    continue
                key = (v.id, v.artifact_sha256)
                if key in self._loaded:
                    loaded[key] = self._loaded[key]
                    continue
                try:
                    data = snap.artifacts.get(v.id)
                    if data is None:
                        raise ValueError("artifact missing")
                    if sha256(data) != v.artifact_sha256:
                        raise ValueError("artifact checksum mismatch")
                    loaded[key] = kind.load(unpack(data), v.metrics)
                except Exception as exc:  # noqa: BLE001 - that version is never used
                    errors[key] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    emit(
                        logger,
                        "ml_model_load_failed",
                        level=logging.WARNING,
                        kind=v.kind,
                        collection=v.collection,
                        version=v.version,
                        error=errors[key],
                    )
        snap.artifacts = {}  # the bytes are no longer needed once loaded
        self._loaded, self._load_errors = loaded, errors

    async def run(self, interval_s: float, ready: Callable[[], bool] | None = None) -> None:
        """Refresh forever; a failed read keeps the last snapshot (staleness still applies).
        `ready`: wait for it first (rag-api's migrations, applied in the background at start-up)."""
        while ready is not None and not ready():
            self.error = "waiting for the database: its migrations have not run yet"
            await asyncio.sleep(1)
        while True:
            try:
                await self.refresh()
            except Exception as exc:  # noqa: BLE001 - the database may come back
                message = f"{type(exc).__name__}: {str(exc)[:200]}"
                if message != self.error:
                    emit(logger, "ml_registry_refresh_failed", level=logging.WARNING, error=message)
                self.error = message
            await asyncio.sleep(interval_s)

    async def set_override(self, kind: str, collection: str, mode: str, by: str) -> None:
        if self._store is None:
            raise RuntimeError("no database")
        await self._store.set_override(kind, collection, mode, by)
        await self.refresh(force=True)

    # --- deciding --------------------------------------------------------------------------------

    def override(self, kind: str, collection: str) -> tuple[str, Override | None]:
        snap = self._snapshot or Snapshot()
        row = snap.overrides.get((kind, collection)) or snap.overrides.get((kind, GLOBAL))
        return (row.mode if row else "auto"), row

    def decide(self, kind: str, collection: str) -> Decision:
        override, _ = self.override(kind, collection)

        def rule(reason: str, label: str = "rule") -> Decision:
            return Decision(kind, collection, "rule", label, None, reason, override)

        if self._store is None:
            return rule("rag-api has no database (DATABASE_URL)")
        if self._snapshot is None:
            return rule(f"the model registry has not been read yet ({self.error or 'starting'})")
        if override == "rule":
            return rule("forced to the rule")
        versions = self._snapshot.versions.get((kind, collection), [])
        if override == "model":
            chosen = next((v for v in versions if v.artifact_sha256), None)
            if chosen is None:
                return rule("forced to the model, but no version has been trained")
            why = "forced to the model"
        else:
            chosen = next((v for v in versions if v.active), None)
            if chosen is None:
                latest = versions[0] if versions else None
                if latest is None:
                    return rule("no version trained yet")
                words = STATUS_WORDS.get(latest.status, latest.status)
                notes = f" ({latest.notes})" if latest.notes else ""
                return rule(f"no active version: {latest.version} {words}{notes}")
            why = "active: beat the rule on held-out data"
        if self._clock() - chosen.trained_at > STALE_AFTER:
            days = STALE_AFTER.days
            return rule(
                f"{chosen.version} is older than {days} days ({why})", label="rule (stale model)"
            )
        key = (chosen.id, chosen.artifact_sha256 or "")
        if key in self._load_errors or key not in self._loaded:
            error = self._load_errors.get(key, "not loaded")
            return rule(
                f"{chosen.version} could not be loaded: {error}",
                label="rule (model failed to load)",
            )
        return Decision(
            kind,
            collection,
            "model",
            f"model {chosen.version}",
            chosen.version,
            why,
            override,
            self._loaded[key],
        )

    def overview(self) -> dict[str, Any]:
        """GET /ml/models: every kind and collection, what it uses and why, and its versions."""
        snap = self._snapshot or Snapshot()
        models = []
        for name in sorted(self._kinds):
            kind = self._kinds[name]
            for collection in kind.collections:
                _, row = self.override(name, collection)
                versions = snap.versions.get((name, collection), [])
                models.append(
                    {
                        "kind": name,
                        "title": kind.title,
                        "rule": kind.rule,
                        "collection": collection,
                        "decision": self.decide(name, collection).public(),
                        "override_by": row.updated_by if row else None,
                        "override_at": row.updated_at.isoformat() if row else None,
                        "latest": versions[0].summary() if versions else None,
                        "history": [v.summary() for v in versions],
                    }
                )
        return {
            "models": models,
            "unknown_kinds": sorted({k for k, _ in snap.versions} - set(self._kinds)),
            "database": self._store is not None,
            "refreshed_at": self.refreshed_at.isoformat() if self.refreshed_at else None,
            "error": self.error,
            "stale_after_days": STALE_AFTER.days,
        }


# What rag_ml_fallback{reason} says: a model that should be used is not.
FALLBACKS = {
    "rule (stale model)": "stale",  # older than STALE_AFTER: the weekly run did not refresh it
    "rule (model failed to load)": "load_failed",  # its artifact does not load
}


def _numbers(prefix: str, values: Any) -> Iterator[tuple[str, float]]:
    """The numeric leaves of a metrics dict, one level of nesting deep, as (name, value)."""
    if not isinstance(values, dict):
        return
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            yield f"{prefix}{key}", float(value)
        elif isinstance(value, dict):
            for inner, number in value.items():
                if isinstance(number, int | float) and not isinstance(number, bool):
                    yield f"{prefix}{key}_{inner}", float(number)


class MlMetricsCollector:
    """Exports the model registry on every Prometheus scrape of rag-api, from the snapshot it holds
    in memory (no database query; docs/ML.md "Metrics and alerts"):

    - rag_ml_metric{model,collection,metric}: the held-out metrics of the version a search uses
      (or, under the rule, the newest), `held_out_<name>`, and the rule's, `rule_held_out_<name>`
    - rag_ml_model_in_use{model,collection}: 1 when searches use the model, 0 when the rule
    - rag_ml_fallback{model,collection,reason}: 1 when a model that should be used is not: stale
      (older than 14 days), load_failed, or no_longer_beats_rule (a run switched it off). Absent
      otherwise, and when the owner chose the rule (override rule)
    - rag_ml_version_age_seconds{model,collection}: age of that version
    """

    def __init__(self, registry: ModelRegistry, clock: Callable[[], datetime] = utcnow) -> None:
        self._registry = registry
        self._clock = clock

    def describe(self) -> Iterator[Any]:
        from prometheus_client.core import GaugeMetricFamily

        yield GaugeMetricFamily("rag_ml_metric", "", labels=["model", "collection", "metric"])
        yield GaugeMetricFamily("rag_ml_model_in_use", "", labels=["model", "collection"])
        yield GaugeMetricFamily("rag_ml_fallback", "", labels=["model", "collection", "reason"])
        yield GaugeMetricFamily("rag_ml_version_age_seconds", "", labels=["model", "collection"])

    def collect(self) -> Iterator[Any]:
        from prometheus_client.core import GaugeMetricFamily

        metric = GaugeMetricFamily(
            "rag_ml_metric",
            "Held-out metrics of the version in use (or the newest) and of its rule",
            labels=["model", "collection", "metric"],
        )
        in_use = GaugeMetricFamily(
            "rag_ml_model_in_use",
            "1 when searches use the model, 0 when they use its rule",
            labels=["model", "collection"],
        )
        fallback = GaugeMetricFamily(
            "rag_ml_fallback",
            "1 when a model that should be used is not (stale, load_failed, no_longer_beats_rule)",
            labels=["model", "collection", "reason"],
        )
        age = GaugeMetricFamily(
            "rag_ml_version_age_seconds",
            "Age of the version in use (or the newest)",
            labels=["model", "collection"],
        )
        now = self._clock()
        for row in self._registry.overview()["models"]:
            labels = [row["kind"], row["collection"]]
            decision = row["decision"]
            in_use.add_metric(labels, 1.0 if decision["mode"] == "model" else 0.0)
            history = row["history"]
            version = next((v for v in history if v["version"] == decision["version"]), None)
            version = version or next((v for v in history if v["active"]), None) or row["latest"]
            if version is not None:
                for name, value in _numbers("held_out_", version["metrics"].get("held_out")):
                    metric.add_metric([*labels, name], value)
                rule = (version.get("rule_metrics") or {}).get("held_out")
                for name, value in _numbers("rule_held_out_", rule):
                    metric.add_metric([*labels, name], value)
                trained = datetime.fromisoformat(version["trained_at"])
                age.add_metric(labels, (now - trained).total_seconds())
            reason = FALLBACKS.get(decision["label"])
            latest = row["latest"]
            if (
                reason is None
                and decision["mode"] == "rule"
                and decision["override"] != "rule"
                and latest is not None
                and latest["status"] == "fallback_to_rule"
            ):
                reason = "no_longer_beats_rule"
            if reason is not None:
                fallback.add_metric([*labels, reason], 1.0)
        yield metric
        yield in_use
        yield fallback
        yield age

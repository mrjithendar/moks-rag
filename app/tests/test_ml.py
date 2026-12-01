"""The model registry, artifacts, the job runner and /ml (rag_api/ml), without a database: a fake
store stands in for MlStore, and a demo kind for the models of later phases."""

from __future__ import annotations

import io
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from rag_api.ml import job, kinds
from rag_api.ml.artifacts import ArtifactError, pack, sha256, unpack
from rag_api.ml.registry import ModelRegistry, Override, Snapshot, Version
from rag_api.ml.train import next_version
from tests.conftest import POLICY, TOKENS, auth, build_client, make_settings, svc

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
ML_TOKEN = "ml-token-0123456789abcdef"


def load_demo(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> float:
    weights = arrays["w"]
    if weights.shape != (2,) or not np.isfinite(weights).all():
        raise ValueError("w must be two finite numbers")
    return float(weights.sum())


DEMO = kinds.Kind(
    name="demo",
    title="Demo threshold",
    rule="no threshold",
    load=load_demo,
    collections=("cms_content", "seo_intel"),
)


@pytest.fixture()
def demo_kind(monkeypatch: pytest.MonkeyPatch) -> kinds.Kind:
    monkeypatch.setitem(kinds.KINDS, "demo", DEMO)
    return DEMO


def version(
    vid: int,
    name: str,
    *,
    active: bool = False,
    status: str = "rule_kept",
    age_days: float = 1,
    artifact: bytes | None = None,
    collection: str = "cms_content",
    notes: str | None = None,
) -> Version:
    return Version(
        id=vid,
        kind="demo",
        collection=collection,
        version=name,
        trained_at=NOW - timedelta(days=age_days),
        n_samples=10,
        metrics={"score": 0.9},
        rule_metrics={"score": 0.8},
        beats_rule=active,
        active=active,
        status=status,
        eval_set="cms_content",
        notes=notes,
        reviewed_by=None,
        reviewed_at=None,
        artifact_sha256=sha256(artifact) if artifact else None,
    )


class FakeStore:
    """MlStore without a database: a snapshot the test edits, and counters."""

    def __init__(self) -> None:
        self.snapshot = Snapshot()
        self.blobs: dict[int, bytes] = {}
        self.sig = "1"
        self.reads = 0

    def add(self, v: Version, artifact: bytes | None = None) -> None:
        self.snapshot.versions.setdefault((v.kind, v.collection), []).insert(0, v)
        if artifact is not None:
            self.blobs[v.id] = artifact
        self.sig = str(int(self.sig) + 1)

    async def signature(self) -> str:
        return self.sig

    async def read(self) -> Snapshot:
        self.reads += 1
        return Snapshot(
            versions={k: list(v) for k, v in self.snapshot.versions.items()},
            overrides=dict(self.snapshot.overrides),
            artifacts=dict(self.blobs),
        )

    async def set_override(self, kind: str, collection: str, mode: str, by: str) -> None:
        self.snapshot.overrides[(kind, collection)] = Override(mode, by, NOW)
        self.sig = str(int(self.sig) + 1)


def good(weights: tuple[float, float] = (1.0, 2.0)) -> bytes:
    return pack({"w": np.asarray(weights)})


# --- artifacts ------------------------------------------------------------------------------------


def test_artifacts_are_numpy_without_pickle() -> None:
    data = pack({"w": np.asarray([1.5, 2.5]), "classes": np.asarray(["a", "b"])})
    arrays = unpack(data)
    assert arrays["w"].tolist() == [1.5, 2.5] and arrays["classes"].tolist() == ["a", "b"]
    assert sha256(data) == sha256(bytes(data)) and len(sha256(data)) == 64
    with pytest.raises(ArtifactError, match="pickle"):
        pack({"o": np.asarray([{"x": 1}], dtype=object)})
    pickled = io.BytesIO()
    np.savez(pickled, o=np.asarray([{"x": 1}], dtype=object))  # what an attacker would store
    with pytest.raises(ArtifactError):
        unpack(pickled.getvalue())
    with pytest.raises(ArtifactError):
        unpack(b"not an npz")


def test_kinds_are_registered_once_with_known_collections(demo_kind: kinds.Kind) -> None:
    with pytest.raises(ValueError, match="twice"):
        kinds.register_kind(kinds.Kind("demo", "other", "r", load_demo))
    with pytest.raises(ValueError, match="unknown collection"):
        kinds.register_kind(kinds.Kind("bad", "b", "r", load_demo, collections=("nope",)))
    assert next_version(None) == "v1" and next_version("v9") == "v10"


# --- the decision ---------------------------------------------------------------------------------


async def test_model_or_rule(demo_kind: kinds.Kind) -> None:
    assert ModelRegistry(None).decide("demo", "cms_content").reason.startswith("rag-api has no")
    store = FakeStore()
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    assert "not been read" in registry.decide("demo", "cms_content").reason

    await registry.refresh()
    assert registry.decide("demo", "cms_content").reason == "no version trained yet"

    store.add(version(1, "v1", status="rule_kept", notes="F1 0.70 vs rule 0.72"), good())
    await registry.refresh()
    d = registry.decide("demo", "cms_content")
    assert d.mode == "rule" and d.override == "auto"
    assert d.reason == "no active version: v1 did not beat the rule (F1 0.70 vs rule 0.72)"

    store.add(version(2, "v2", active=True, status="activated", artifact=good()), good())
    await registry.refresh()
    d = registry.decide("demo", "cms_content")
    assert (d.mode, d.label, d.version, d.model) == ("model", "model v2", "v2", 3.0)
    assert d.reason == "active: beat the rule on held-out data"
    assert registry.decide("demo", "seo_intel").reason == "no version trained yet"  # per collection

    # The owner's override, live: "*" for every collection, one collection's row wins.
    await registry.set_override("demo", "*", "rule", "rag-admin")
    assert registry.decide("demo", "cms_content").reason == "forced to the rule"
    await registry.set_override("demo", "cms_content", "auto", "rag-admin")
    assert registry.decide("demo", "cms_content").mode == "model"
    assert registry.decide("demo", "seo_intel").override == "rule"

    # "model" takes the newest version even if it never beat the rule.
    store.add(version(3, "v3", status="rule_kept", artifact=good((5.0, 5.0))), good((5.0, 5.0)))
    await registry.set_override("demo", "cms_content", "model", "rag-admin")
    d = registry.decide("demo", "cms_content")
    assert (d.mode, d.version, d.model, d.reason) == ("model", "v3", 10.0, "forced to the model")

    # Stale output means the rule.
    later = ModelRegistry(store, clock=lambda: NOW + timedelta(days=14))  # type: ignore[arg-type]
    await later.refresh()
    stale = later.decide("demo", "cms_content")
    assert stale.mode == "rule" and stale.label == "rule (stale model)"
    assert stale.reason == "v3 is older than 14 days (forced to the model)"


async def test_versions_that_do_not_load_are_never_used(demo_kind: kinds.Kind) -> None:
    store = FakeStore()
    broken = good((float("nan"), 1.0))
    store.add(version(1, "v1", active=True, status="activated", artifact=broken), broken)
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    await registry.refresh()
    d = registry.decide("demo", "cms_content")
    assert d.mode == "rule" and d.label == "rule (model failed to load)"
    assert "w must be two finite numbers" in d.reason

    tampered = version(2, "v2", active=True, status="activated", artifact=good())
    store.snapshot.versions[("demo", "cms_content")] = [tampered]
    store.blobs[2] = good((9.0, 9.0))  # not the bytes the checksum names
    store.sig = "changed"
    await registry.refresh()
    assert "checksum mismatch" in registry.decide("demo", "cms_content").reason


async def test_refresh_reads_only_when_something_changed(demo_kind: kinds.Kind) -> None:
    store = FakeStore()
    calls: list[int] = []

    def counting(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> float:
        calls.append(1)
        return load_demo(arrays, metrics)

    counted = kinds.Kind("demo", "Demo", "no threshold", counting, ("cms_content",))
    registry = ModelRegistry(store, kinds={"demo": counted}, clock=lambda: NOW)  # type: ignore[arg-type]
    store.add(version(1, "v1", active=True, status="activated", artifact=good()), good())
    assert await registry.refresh() is True
    assert await registry.refresh() is False and store.reads == 1  # signature unchanged
    store.add(version(2, "v2", status="rule_kept"))
    assert await registry.refresh() is True and store.reads == 2
    assert len(calls) == 1  # v1 was already loaded: not parsed again
    view = registry.overview()
    (row,) = view["models"]
    assert row["decision"]["label"] == "model v1"
    assert [h["version"] for h in row["history"]] == ["v2", "v1"]
    assert view["stale_after_days"] == 14 and view["database"] is True


async def test_unknown_kinds_are_listed_not_used(demo_kind: kinds.Kind) -> None:
    store = FakeStore()
    stray = Version(**{**version(1, "v1").__dict__, "kind": "retired"})
    store.add(stray)
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    await registry.refresh()
    view = registry.overview()
    assert view["unknown_kinds"] == ["retired"]
    assert {(m["kind"], m["collection"]) for m in view["models"] if m["kind"] == "demo"} == {
        ("demo", "cms_content"),
        ("demo", "seo_intel"),
    }


# --- the job --------------------------------------------------------------------------------------


async def test_job_runs_every_trainer_and_reports_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(job, "TRAINERS", {})
    ctx = job.JobContext(conn=None, settings=make_settings(), rag=None)
    empty = await job.run_trainers(ctx)
    assert empty["note"].startswith("no model kind is implemented yet") and empty["failed"] == []

    async def ok(_: job.JobContext) -> list[dict[str, Any]]:
        return [{"collection": "cms_content", "version": "v1", "status": "activated"}]

    async def broken(_: job.JobContext) -> list[dict[str, Any]]:
        raise RuntimeError("no eval set")

    job.register_trainer("broken", broken)
    job.register_trainer("ok", ok)
    report = await job.run_trainers(ctx)
    assert (
        report["failed"] == ["broken"] and report["trainers"]["ok"]["results"][0]["version"] == "v1"
    )
    assert job.summary(report) == [
        "broken: FAILED: RuntimeError: no eval set",
        "ok cms_content: v1 activated",
    ]
    only = await job.run_trainers(ctx, ["ok"])
    assert list(only["trainers"]) == ["ok"]
    with pytest.raises(SystemExit, match="no trainer"):
        await job.run_trainers(ctx, ["nope"])
    with pytest.raises(ValueError, match="twice"):
        job.register_trainer("ok", broken)


def test_job_needs_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert job.main([]) == 2


# --- /ml ------------------------------------------------------------------------------------------


def test_ml_endpoints(fakes: dict[str, Any], demo_kind: kinds.Kind) -> None:
    settings = make_settings(
        rag_service_tokens={**TOKENS, "moks-cms-ml": ML_TOKEN},
        rag_access_policy={**POLICY, "moks-cms-ml": {"ml": True}},
    )
    store = FakeStore()
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]

    class HasDatabase:  # rag-api with a database (records), as far as /ml is concerned
        pool = None

    with build_client(settings, fakes, model_registry=registry, records=HasDatabase()) as client:
        assert client.get("/ml/models", headers=svc("moks-cms")).status_code == 403
        ml = auth(ML_TOKEN, "moks-cms-ml")
        view = client.get("/ml/models", headers=ml)
        assert view.status_code == 200, view.text
        demo = [m for m in view.json()["models"] if m["kind"] == "demo"]
        assert {m["collection"] for m in demo} == {"cms_content", "seo_intel"}
        assert client.get("/ml/models", headers=svc("rag-admin")).status_code == 200

        put = client.put("/ml/models/demo", headers=ml, json={"override": "rule"})
        assert put.status_code == 200, put.text
        rows = {m["collection"]: m for m in put.json()["models"] if m["kind"] == "demo"}
        assert rows["cms_content"]["decision"]["reason"] == "forced to the rule"
        assert rows["cms_content"]["override_by"] == "moks-cms-ml"
        one = {"override": "model", "collection": "seo_intel"}
        assert client.put("/ml/models/demo", headers=ml, json=one).status_code == 200
        assert store.snapshot.overrides[("demo", "seo_intel")].mode == "model"

        assert (
            client.put("/ml/models/nope", headers=ml, json={"override": "rule"}).status_code == 404
        )
        bad = {"override": "rule", "collection": "github_repos"}
        assert client.put("/ml/models/demo", headers=ml, json=bad).status_code == 422
        assert (
            client.put("/ml/models/demo", headers=ml, json={"override": "maybe"}).status_code == 422
        )
        assert (
            client.put(
                "/ml/models/demo", headers=svc("moks-cms"), json={"override": "rule"}
            ).status_code
            == 403
        )

    with build_client(settings, fakes) as client:  # no database: every decision is the rule
        ml = auth(ML_TOKEN, "moks-cms-ml")
        view = client.get("/ml/models", headers=ml).json()
        assert view["database"] is False
        assert all(m["decision"]["mode"] == "rule" for m in view["models"])
        assert (
            client.put("/ml/models/demo", headers=ml, json={"override": "rule"}).status_code == 503
        )
        no_db = client.post("/ml/run", headers=ml, json={})
        assert no_db.status_code == 503 and "DATABASE_URL" in no_db.json()["detail"]
        assert client.post("/ml/run", headers=svc("moks-cms"), json={}).status_code == 403


async def test_ml_metrics_collector(demo_kind: kinds.Kind) -> None:
    """rag_ml_* from the registry's snapshot: what each model scored held out and its rule, whether
    searches use it, how old it is, and when a model that should be used is not."""
    from dataclasses import replace

    from prometheus_client import CollectorRegistry

    from rag_api.ml.registry import MlMetricsCollector

    blob = good()
    held_out = {"recall@3": 0.8, "mcnemar": {"p": 0.01, "model_only": 5}, "gained_ids": ["a"]}
    store = FakeStore()
    store.add(
        replace(
            version(1, "v1", active=True, status="activated", artifact=blob),
            metrics={"held_out": held_out},
            rule_metrics={"held_out": {"recall@3": 0.7}},
        ),
        blob,
    )
    stale = version(2, "v1", active=True, status="activated", artifact=blob, age_days=20)
    store.add(replace(stale, collection="seo_intel"), blob)
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    await registry.refresh()
    scraped = CollectorRegistry()
    scraped.register(MlMetricsCollector(registry, clock=lambda: NOW))

    def value(name: str, collection: str, **labels: str) -> float | None:
        return scraped.get_sample_value(name, {"model": "demo", "collection": collection, **labels})

    assert value("rag_ml_model_in_use", "cms_content") == 1
    assert value("rag_ml_metric", "cms_content", metric="held_out_recall@3") == 0.8
    assert value("rag_ml_metric", "cms_content", metric="held_out_mcnemar_p") == 0.01
    assert value("rag_ml_metric", "cms_content", metric="rule_held_out_recall@3") == 0.7
    assert value("rag_ml_version_age_seconds", "cms_content") == 86400
    assert value("rag_ml_fallback", "cms_content", reason="stale") is None
    # Older than 14 days: searches use the rule, and say so.
    assert value("rag_ml_model_in_use", "seo_intel") == 0
    assert value("rag_ml_fallback", "seo_intel", reason="stale") == 1

    # A run switched the active version off (it no longer beat the rule): a fallback, unless the
    # owner chose the rule.
    store = FakeStore()
    store.add(version(1, "v1", status="activated", artifact=blob), blob)  # no longer active
    store.add(version(2, "v2", status="fallback_to_rule"))
    store.add(
        replace(
            version(3, "v1", active=True, status="activated", collection="seo_intel"),
            artifact_sha256="0" * 64,
        ),
        b"not an npz",
    )  # fails to load
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    await registry.refresh()
    scraped = CollectorRegistry()
    scraped.register(MlMetricsCollector(registry, clock=lambda: NOW))
    assert value("rag_ml_fallback", "cms_content", reason="no_longer_beats_rule") == 1
    assert value("rag_ml_fallback", "seo_intel", reason="load_failed") == 1
    await registry.set_override("demo", "cms_content", "rule", "owner")
    await registry.refresh()
    assert value("rag_ml_fallback", "cms_content", reason="no_longer_beats_rule") is None

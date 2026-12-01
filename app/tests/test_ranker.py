"""Model kind ranker (rag_api/ml/models/ranker.py): its features, LightGBM's trees in numpy, NDCG
and the sign test, and searches ordered by it (docs/ML.md "Models"). The trainer against a database
is in test_db.py."""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import pytest
from prometheus_client import REGISTRY

from rag_api.ml import judge
from rag_api.ml.artifacts import pack, unpack
from rag_api.ml.kinds import KINDS
from rag_api.ml.models import ranker as rk
from rag_api.ml.registry import ModelRegistry
from tests.conftest import auth, build_client, ingest, make_settings, require_ml, svc
from tests.test_api import FakeRecords
from tests.test_ml import NOW, FakeStore, version

RESULTS = [
    {"doc_id": "a", "chunk_index": 0, "score": 0.5, "dense_score": 0.7, "rerank_score": None},
    {"doc_id": "b", "chunk_index": 3, "score": 0.33, "dense_score": 0.9, "rerank_score": None},
    {"doc_id": "a", "chunk_index": 1, "score": 0.25, "dense_score": None, "rerank_score": None},
]


def test_features() -> None:
    x = rk.features("how do I roll back", RESULTS)
    assert x.shape == (3, len(rk.FEATURES))
    col = {name: x[:, i] for i, name in enumerate(rk.FEATURES)}
    assert col["position"].tolist() == [1, 2, 3]
    assert col["dense_gap"][:2] == pytest.approx([-0.2, 0.0]) and math.isnan(col["dense_gap"][2])
    assert col["doc_chunks"].tolist() == [2, 1, 2] and col["doc_first"].tolist() == [1, 1, 0]
    assert col["chunk_index"].tolist() == [0, 3, 1] and col["query_words"].tolist() == [5, 5, 5]
    assert np.isnan(col["rerank_score"]).all()
    # The log's own order: `position` (before any ranker), else `rank` for older rows.
    logged = [{"rank": 1, "position": 2}, {"rank": 2, "position": 1}, {"rank": 3}]
    assert [r["rank"] for r in rk.own_order(logged)] == [2, 1, 3]


def test_ndcg_and_the_sign_test() -> None:
    search = rk.Search(1, date(2026, 12, 1), "q", [dict(r) for r in RESULTS], {"a": 0, "b": 2})
    assert rk.ndcg(search, [0, 1, 2]) == pytest.approx(3 / math.log2(3) / 3)  # b second
    assert rk.ndcg(search, [1, 0, 2]) == 1.0
    unjudged = rk.Search(2, date(2026, 12, 1), "q", [dict(r) for r in RESULTS], {"a": 0})
    assert rk.ndcg(unjudged, [0, 1, 2]) is None  # nothing relevant to put first

    assert judge.sign_test([1.0] * 5, [0.5] * 5) == (
        True,
        {"better": 5, "worse": 0, "p": 0.03125},
    )
    assert not judge.sign_test([1.0] * 4, [0.5] * 4)[0]  # four could be chance
    assert not judge.sign_test([0.9] * 5 + [0.0] * 3, [0.8] * 5 + [1.0] * 3)[0]  # mean lower
    assert judge.sign_test([0.7, 0.7], [0.7, 0.7])[1] == {"better": 0, "worse": 0, "p": 1.0}


def forest_on_position() -> rk.Forest:
    """One tree: position <= 1.5 scores 0, later positions 1 (the search's order reversed, with
    the first result last)."""
    return rk.Forest(
        feature=np.asarray([0, -1, -1], dtype=np.int32),
        threshold=np.asarray([1.5, 0.0, 0.0]),
        default_left=np.asarray([True, False, False]),
        missing=np.asarray([0, 0, 0], dtype=np.uint8),
        left=np.asarray([1, -1, -1], dtype=np.int32),
        right=np.asarray([2, -1, -1], dtype=np.int32),
        value=np.asarray([0.0, 0.0, 1.0]),
        roots=np.asarray([0], dtype=np.int32),
    )


def test_load_checks_the_arrays() -> None:
    good = forest_on_position().arrays()
    ranker = rk.load(unpack(pack(good)), {})
    order, scores = ranker.order("q", RESULTS)
    assert order == [1, 2, 0] and scores == [0.0, 1.0, 1.0]  # equal scores keep their order
    assert KINDS["ranker"] is rk.KIND
    for bad in (
        {"features": np.asarray(["position", "score"])},
        {"feature": np.asarray([42, -1, -1], dtype=np.int32)},
        {"left": np.asarray([7, -1, -1], dtype=np.int32)},
        {"missing": np.asarray([5, 0, 0], dtype=np.uint8)},
        {"roots": np.asarray([9], dtype=np.int32)},
        {"value": np.asarray([0.0, np.inf, 1.0])},
        {"threshold": np.asarray([1.5, 0.0])},
    ):
        with pytest.raises(ValueError):
            rk.load({**good, **bad}, {})


def test_numpy_trees_score_as_lightgbm() -> None:
    lgb = require_ml("lightgbm")
    rng = np.random.default_rng(1)
    k = len(rk.FEATURES)
    x = rng.normal(size=(600, k))
    x[rng.random(x.shape) < 0.25] = np.nan
    x[rng.random(x.shape) < 0.05] = 0.0
    y = (np.nan_to_num(x[:, 1]) > 0).astype(int) + (np.nan_to_num(x[:, 3], nan=-1) > 0.3)
    model = lgb.LGBMRanker(
        objective="lambdarank", deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1
    ).fit(x, y, group=[10] * 60)
    forest = rk.from_lightgbm(model.booster_.dump_model())
    assert set(forest.missing.tolist()) == {0, 2}  # splits with and without NaN handling
    test = rng.normal(size=(2000, k))
    test[rng.random(test.shape) < 0.3] = np.nan
    test[rng.random(test.shape) < 0.05] = 0.0
    assert np.abs(forest.score(test) - model.predict(test)).max() < rk.PARITY
    loaded = rk.load(unpack(pack(forest.arrays())), {})
    assert np.abs(loaded.forest.score(test) - model.predict(test)).max() < rk.PARITY

    with pytest.raises(ValueError, match="numerical"):
        rk.from_lightgbm(
            {"tree_info": [{"tree_structure": {"split_feature": 0, "decision_type": "=="}}]}
        )
    with pytest.raises(ValueError, match="plain"):
        rk.from_lightgbm({"average_output": True, "tree_info": []})


# --- searches ------------------------------------------------------------------------------------


def ranker_registry() -> ModelRegistry:
    blob = pack(forest_on_position().arrays())
    active = replace(
        version(1, "v1", active=True, status="activated", artifact=blob), kind="ranker"
    )
    store = FakeStore()
    store.add(active, blob)
    return ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]


def fill(client: Any) -> None:
    ingest(client, "cms_content", "blog:helm", "Helm renders Kubernetes templates")
    ingest(client, "cms_content", "blog:kustomize", "Kustomize patches Kubernetes manifests")
    ingest(client, "cms_content", "blog:argo", "Argo CD syncs Kubernetes manifests")


def query(client: Any) -> Any:
    body = {"collection": "cms_content", "query": "Kubernetes manifests", "include_answer": False}
    return client.post("/query", headers=svc("moks-cms"), json=body).json()


def test_searches_use_the_ranker(fakes: dict[str, Any]) -> None:
    log = FakeRecords()
    with build_client(make_settings(query_log_enabled=True), fakes, records=log) as client:
        fill(client)
        plain = query(client)
        assert plain["ml"]["ranker"] == "rule" and plain["sources"][0]["ranker_score"] is None
        assert [r["position"] for r in log.queries[-1]["results"]] == [1, 2, 3]
    searched = [s["id"] for s in plain["sources"]]

    registry = ranker_registry()
    settings = make_settings(query_log_enabled=True)
    with build_client(settings, fakes, model_registry=registry, records=log) as client:
        asyncio.run(registry.refresh())
        ranked = query(client)
        assert ranked["ml"]["ranker"] == "model v1"
        assert [s["id"] for s in ranked["sources"]] == [*searched[1:], searched[0]]
        assert [s["ranker_score"] for s in ranked["sources"]] == [1.0, 1.0, 0.0]
        row = log.queries[-1]
        assert row["decisions"]["ranker"] == "model v1" and "ranker" in row["timings"]
        # The log keeps each chunk's place before the ranker: the next training's features.
        assert [r["position"] for r in row["results"]] == [2, 3, 1]
        assert [r["rank"] for r in row["results"]] == [1, 2, 3]

        chat = {"model": "moks-cms", "messages": [{"role": "user", "content": "Kubernetes"}]}
        assert client.post("/v1/chat/completions", headers=auth(), json=chat).status_code == 200
        assert log.queries[-1]["decisions"]["ranker"] == "model v1"  # chat too

        asyncio.run(registry.set_override("ranker", "*", "rule", "rag-admin"))
        rule = query(client)
        assert rule["ml"]["ranker"] == "rule" and [s["id"] for s in rule["sources"]] == searched


def test_a_ranker_that_fails_is_the_rule(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: Any, query: str, results: Any) -> Any:
        raise ValueError("no")

    monkeypatch.setattr(rk.Ranker, "order", broken)
    labels = {"kind": "ranker", "collection": "cms_content"}
    before = REGISTRY.get_sample_value("rag_api_ml_fallbacks_total", labels) or 0.0
    registry = ranker_registry()
    with build_client(make_settings(), fakes, model_registry=registry) as client:
        fill(client)
        asyncio.run(registry.refresh())
        body = query(client)
        assert body["ml"]["ranker"] == "rule (model failed)" and len(body["sources"]) == 3
    assert REGISTRY.get_sample_value("rag_api_ml_fallbacks_total", labels) == before + 1

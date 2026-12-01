"""Model kind fusion_weights (rag_api/ml/models/fusion_weights.py): the replay of Qdrant's fusion,
the weight search and its held-out test, the trainer against a fake rag-api, and how searches use
the weights (requests, the model, a Qdrant that refuses them)."""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from prometheus_client import REGISTRY
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

from rag_api.eval import Question
from rag_api.ml import job, judge
from rag_api.ml.artifacts import pack, unpack
from rag_api.ml.kinds import KINDS
from rag_api.ml.models import fusion_weights as fw
from rag_api.ml.registry import ModelRegistry
from rag_api.sparse import SparseVectorData
from rag_api.store import QdrantStore
from tests.conftest import (
    POLICY,
    TOKENS,
    auth,
    bag_vector,
    build_client,
    ingest,
    make_settings,
    svc,
)
from tests.test_api import EVAL_TOKEN, FakeRecords
from tests.test_min_dense_score import eval_set
from tests.test_ml import NOW, FakeStore, version

# --- Qdrant's formula ----------------------------------------------------------------------------


def scored(ids: list[str]) -> list[models.ScoredPoint]:
    return [models.ScoredPoint(id=i, version=0, score=0.0) for i in ids]


def qdrant_fuse(lists: list[list[str]], weights: list[float] | None, k: int | None = None) -> Any:
    """qdrant-client's local-mode fusion: the client's copy of the server's code."""
    fused = reciprocal_rank_fusion(
        [scored(ids) for ids in lists], limit=1000, ranking_constant_k=k, weights=weights
    )
    return {str(p.id): p.score for p in fused}


def test_fuse_is_qdrants_formula() -> None:
    rng = random.Random(7)
    pool = [f"c{i}" for i in range(40)]
    for _ in range(50):
        lists = [rng.sample(pool, rng.randint(0, 25)), rng.sample(pool, rng.randint(0, 25))]
        weights = [rng.choice(fw.GRID), rng.choice(fw.GRID)]
        ours = fw.fuse(lists, weights)
        assert dict(ours) == pytest.approx(qdrant_fuse(lists, weights))
        assert [s for _, s in ours] == sorted((s for _, s in ours), reverse=True)
        # Weights 1 and 1 are Qdrant's plain RRF (no weights at all).
        assert dict(fw.fuse(lists, fw.PLAIN)) == pytest.approx(qdrant_fuse(lists, None))
    # Equal scores: the better rank in the first (dense) list first, then the second.
    assert [c for c, _ in fw.fuse([["a", "x"], ["b", "y"]], fw.PLAIN)] == ["a", "b", "x", "y"]


def test_load_validates_the_weights() -> None:
    assert fw.load({"weights": np.asarray([0.125, 8.0])}, {}) == (0.125, 8.0)
    for bad in ([1.0], [0.0, 1.0], [-1.0, 1.0], [float("inf"), 1.0], [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError):
            fw.load({"weights": np.asarray(bad)}, {})
    assert KINDS["fusion_weights"] is fw.KIND


# --- choosing and judging -------------------------------------------------------------------------


def question(i: int, knows: str) -> fw.Asked:
    """Three distractor chunks lead both lists; the expected document's chunk is second in one list
    (`knows`: dense or sparse) and absent from the other. Plain RRF ranks it 4th."""
    top, knowing = ["a", "b", "c"], ["a", "e", "b", "c"]
    dense, sparse = (knowing, top) if knows == "dense" else (top, knowing)
    docs = {"a": "x1", "b": "x2", "c": "x3", "e": f"doc{i}"}
    return fw.Asked(f"{knows}{i}", [f"doc{i}"], dense, sparse, docs, served=[], weights=None)


def test_mcnemar_and_the_activation_rule() -> None:
    assert judge.mcnemar([True] * 5, [False] * 5) == {"model_only": 5, "rule_only": 0, "p": 0.03125}
    assert judge.mcnemar([True] * 3 + [False] * 3, [False] * 3 + [True] * 3)["p"] == 0.65625
    same = judge.mcnemar([True, False], [True, False])
    assert same == {"model_only": 0, "rule_only": 0, "p": 1.0}

    assert judge.beats([2] * 5, [4] * 5)[0]  # five questions into the top 3: p 0.031
    assert not judge.beats([2] * 4, [4] * 4)[0]  # four could be chance: p 0.0625
    # Significant at 3, but the rule's MRR is higher (it puts the other questions first): no.
    assert not judge.beats([2] * 5 + [5] * 10, [4] * 5 + [1] * 10)[0]


def test_the_search_and_its_held_out_test() -> None:
    sparse_knows = [question(i, "sparse") for i in range(12)]
    assert all(q.doc_rank(fw.PLAIN) == 4 for q in sparse_knows)
    table = fw.Table.of(sparse_knows)
    # Down-weighting dense lets the sparse list's second chunk past the distractors; (1/8, 1) is the
    # pair that does so closest to plain RRF.
    assert table.best() == (0.125, 1.0)
    assert sparse_knows[0].doc_rank(table.best()) == 2
    held_out = fw.leave_one_out(table, sparse_knows)
    assert held_out["beats"] and held_out["metrics"]["recall@3"] == 1.0
    assert held_out["metrics"]["mcnemar"] == {"model_only": 12, "rule_only": 0, "p": 0.000244}
    assert held_out["metrics"]["chosen"] == {"0.125:1": 12}

    # Half the questions need dense, half sparse. On the whole set a pair finds half of them, but
    # every pair chosen without a question fits the other half: held out it finds none.
    mixed = [question(i, "sparse") for i in range(10)] + [question(i, "dense") for i in range(10)]
    table = fw.Table.of(mixed)
    assert fw.summary(table.ranks[table.best()])["recall@3"] == 0.5
    held_out = fw.leave_one_out(table, mixed)
    assert not held_out["beats"] and held_out["metrics"]["recall@3"] == 0.0
    assert len(fw.grid(table)) == 49


# --- the trainer ----------------------------------------------------------------------------------


def fake_rag(
    calls: list[dict[str, Any]],
    *,
    k: int | None = None,
    ignore_weights: bool = False,
    indexed: bool = True,
) -> httpx.AsyncClient:
    """rag-api as the trainer sees it: question qN is question(N, "sparse"), fused by
    qdrant-client's own code (k = Qdrant's, unless given); no-answer questions find distractors."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        query: str = body["query"]
        if not indexed:
            dense, sparse, docs = [], [], {}
        elif query.startswith("none"):
            dense, sparse, docs = ["a", "b"], ["a"], {"a": "x1", "b": "x2"}
        else:
            q = question(int(query[1:]), "sparse")
            dense, sparse, docs = q.dense, q.sparse, q.doc_of
        weights = body.get("fusion_weights")
        weighted = weights is not None and weights != [1.0, 1.0] and bool(sparse)
        fused = reciprocal_rank_fusion(
            [scored(dense), scored(sparse)],
            limit=body["top_k"],
            ranking_constant_k=k,
            weights=weights if weighted and not ignore_weights else None,
        )
        return httpx.Response(
            200,
            json={
                "sources": [
                    {"id": p.id, "doc_id": docs[p.id], "score": round(p.score, 6)} for p in fused
                ],
                "fusion_weights": weights if weighted else None,
                "fusion_lists": {
                    name: [{"id": c, "doc_id": docs[c], "score": 0.5} for c in ids]
                    for name, ids in (("dense", dense), ("sparse", sparse))
                },
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag")


async def test_trainer_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[dict[str, Any]] = []

    async def fake_register(conn: Any, kind: str, collection: str, **kw: Any) -> dict[str, Any]:
        registered.append({"kind": kind, "collection": collection, **kw})
        return {"collection": collection, "version": "v1", "status": "?"}

    monkeypatch.setattr(fw, "register", fake_register)
    calls: list[dict[str, Any]] = []
    ctx = job.JobContext(conn=None, settings=make_settings(), rag=fake_rag(calls))
    path = eval_set(tmp_path / "cms_content.yaml", answerable=40, no_answer=6)

    await fw.train(ctx, sets_dir=tmp_path)
    by = {r["collection"]: r for r in registered}
    assert by["seo_intel"]["collecting_data"] and "no eval set" in by["seo_intel"]["notes"]
    cms = by["cms_content"]
    assert cms["beats"] is True and cms["n_samples"] == 40 and cms["eval_set"] == "cms_content"
    assert cms["metrics"]["weights"] == {"dense": 0.125, "sparse": 1.0}
    assert fw.load(unpack(cms["artifact"]), {}) == (0.125, 1.0)
    assert cms["metrics"]["held_out"]["recall@3"] == 1.0
    assert cms["rule_metrics"]["held_out"]["recall@3"] == 0.0
    assert "40 questions gained, 0 lost" in cms["notes"]
    # 40 answerable questions with plain RRF, then the chosen weights once more; none no-answer.
    assert [c["fusion_weights"] for c in calls] == [[1.0, 1.0]] * 40 + [[0.125, 1.0]] * 40
    assert all(c["query"].startswith("q") and c["include_fusion_lists"] for c in calls)
    assert all(c["min_dense_score"] == -1.0 and c["rerank"] == "off" for c in calls)
    assert all(c["include_answer"] is False and c["top_k"] == 20 for c in calls)

    # rag-api's fusion is not the replayed formula (another k): stop, register nothing.
    registered.clear()
    other_k = job.JobContext(conn=None, settings=make_settings(), rag=fake_rag([], k=60))
    with pytest.raises(RuntimeError, match="replaying plain RRF does not give Qdrant's scores"):
        await fw.train_collection(other_k, "cms_content", path)
    # Qdrant ignores the weights it is given: the chosen weights do not verify.
    ignoring = job.JobContext(
        conn=None, settings=make_settings(), rag=fake_rag([], ignore_weights=True)
    )
    with pytest.raises(RuntimeError, match=r"did not fuse with weights \[0.125, 1.0\]"):
        await fw.train_collection(ignoring, "cms_content", path)
    assert registered == []

    empty = job.JobContext(conn=None, settings=make_settings(), rag=fake_rag([], indexed=False))
    await fw.train_collection(empty, "cms_content", path)
    assert registered[-1]["collecting_data"] and "indexed" in registered[-1]["notes"]
    small = eval_set(tmp_path / "small.yaml", answerable=30, no_answer=6)
    await fw.train_collection(ctx, "cms_content", small)
    assert registered[-1]["collecting_data"] and "needs 40 and 6" in registered[-1]["notes"]
    draft = eval_set(tmp_path / "draft.yaml", answerable=40, no_answer=6, status="draft")
    await fw.train_collection(ctx, "cms_content", draft)
    assert registered[-1]["collecting_data"] and "set status: confirmed" in registered[-1]["notes"]
    with pytest.raises(RuntimeError, match="RAG_ML_TOKEN"):
        await fw.train_collection(job.JobContext(None, make_settings(), None), "cms_content", path)


# --- searches -------------------------------------------------------------------------------------

DOCS = {
    "blog:helm": "Helm renders Kubernetes templates into manifests",
    "blog:kustomize": "Kustomize patches Kubernetes manifests without templates",
    "blog:argo": "Argo CD syncs Kubernetes manifests from Git",
    "blog:kafka": "Kafka partitions and consumer groups",
}
QUERY = "Kubernetes templates manifests"
EVAL_SETTINGS = {
    "rag_service_tokens": {**TOKENS, "rag-eval": EVAL_TOKEN},
    "rag_access_policy": {**POLICY, "rag-eval": {"read": ["*"], "eval": True}},
}


def search(client: Any, headers: dict[str, str], **extra: Any) -> Any:
    body = {"collection": "cms_content", "query": QUERY, "include_answer": False, **extra}
    return client.post("/query", headers=headers, json=body)


def asked(body: dict[str, Any]) -> fw.Asked:
    return fw.asked_from(Question("q", QUERY, []), body)


def test_request_weights_and_lists(fakes: dict[str, Any]) -> None:
    evaluator = auth(EVAL_TOKEN, "rag-eval")
    with build_client(make_settings(**EVAL_SETTINGS), fakes) as client:
        for doc_id, text in DOCS.items():
            ingest(client, "cms_content", doc_id, text)

        # Setting weights or reading the lists is for the evaluation and training jobs.
        for extra in ({"fusion_weights": [2, 1]}, {"include_fusion_lists": True}):
            denied = search(client, svc("moks-cms"), **extra)
            assert denied.status_code == 403 and '"eval"' in denied.json()["detail"]
        for bad in ([0, 1], [1], [1, 2, 3], [-1, 1]):
            assert search(client, evaluator, fusion_weights=bad).status_code == 422

        default = search(client, svc("moks-cms")).json()
        assert default["fusion_weights"] is None and default["fusion_lists"] is None
        assert default["ml"]["fusion_weights"] == "rule"  # no database: the rule, plain RRF

        plain = search(client, evaluator, fusion_weights=[1, 1], include_fusion_lists=True).json()
        assert plain["fusion_weights"] is None and plain["ml"]["fusion_weights"] == "request"
        assert plain["fusion_lists"]["dense"] and plain["fusion_lists"]["sparse"]
        assert plain["fusion_lists"]["dense"][0]["doc_id"] in DOCS
        assert asked(plain).replays(fw.PLAIN)  # in-memory Qdrant fuses as the trainer replays

        weights = [0.125, 8.0]
        heavy = search(client, evaluator, fusion_weights=weights, include_fusion_lists=True).json()
        assert heavy["fusion_weights"] == weights and heavy["ml"]["fusion_weights"] == "request"
        assert asked(heavy).replays(weights) and not asked(heavy).replays(fw.PLAIN)


def fusion_registry(weights: list[float]) -> ModelRegistry:
    blob = pack({"weights": np.asarray(weights)})
    active = replace(
        version(1, "v1", active=True, status="activated", artifact=blob), kind="fusion_weights"
    )
    store = FakeStore()
    store.add(active, blob)
    return ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]


def test_searches_use_the_model(fakes: dict[str, Any]) -> None:
    registry = fusion_registry([0.125, 8.0])
    log = FakeRecords()
    settings = make_settings(query_log_enabled=True, **EVAL_SETTINGS)
    with build_client(settings, fakes, model_registry=registry, records=log) as client:
        for doc_id, text in DOCS.items():
            ingest(client, "cms_content", doc_id, text)
        asyncio.run(registry.refresh())

        used = search(client, svc("moks-cms")).json()
        assert used["fusion_weights"] == [0.125, 8.0] and used["ml"]["fusion_weights"] == "model v1"
        decisions = log.queries[-1]["decisions"]
        assert decisions["fusion_weights"] == "model v1"
        assert decisions["fusion_weights_used"] == [0.125, 8.0]
        chat = {"model": "moks-cms", "messages": [{"role": "user", "content": QUERY}]}
        assert client.post("/v1/chat/completions", headers=auth(), json=chat).status_code == 200
        assert log.queries[-1]["decisions"]["fusion_weights_used"] == [0.125, 8.0]  # chat too

        # The request's own weights win; the trainer's [1, 1] is plain RRF whatever is active.
        own = search(client, auth(EVAL_TOKEN, "rag-eval"), fusion_weights=[1, 1]).json()
        assert own["fusion_weights"] is None and own["ml"]["fusion_weights"] == "request"

        asyncio.run(registry.set_override("fusion_weights", "*", "rule", "rag-admin"))
        rule = search(client, svc("moks-cms")).json()
        assert rule["fusion_weights"] is None and rule["ml"]["fusion_weights"] == "rule"


def fallbacks() -> float:
    labels = {"kind": "fusion_weights", "collection": "cms_content"}
    return REGISTRY.get_sample_value("rag_api_ml_fallbacks_total", labels) or 0.0


def test_weights_qdrant_refuses_fall_back_to_plain_rrf(
    fakes: dict[str, Any], qdrant: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = qdrant.query_points

    async def refusing(*args: Any, **kwargs: Any) -> Any:
        if isinstance(kwargs.get("query"), models.RrfQuery):
            raise UnexpectedResponse(400, "Bad Request", b'{"status":"bad"}', httpx.Headers())
        return await original(*args, **kwargs)

    monkeypatch.setattr(qdrant, "query_points", refusing)
    registry = fusion_registry([0.125, 8.0])
    log = FakeRecords()
    settings = make_settings(query_log_enabled=True, **EVAL_SETTINGS)
    with build_client(settings, fakes, model_registry=registry, records=log) as client:
        for doc_id, text in DOCS.items():
            ingest(client, "cms_content", doc_id, text)
        asyncio.run(registry.refresh())
        before = fallbacks()

        resp = search(client, svc("moks-cms"))
        assert resp.status_code == 200 and resp.json()["sources"]  # the search still answers
        body = resp.json()
        assert body["fusion_weights"] is None
        assert body["ml"]["fusion_weights"] == "rule (model failed)"
        assert log.queries[-1]["decisions"]["fusion_weights"] == "rule (model failed)"
        own = search(client, auth(EVAL_TOKEN, "rag-eval"), fusion_weights=[2, 1]).json()
        assert own["ml"]["fusion_weights"] == "rule (request failed)"
        assert fallbacks() == before + 2


async def test_one_list_has_nothing_to_weigh(qdrant: AsyncQdrantClient) -> None:
    store = QdrantStore(make_settings(), client=qdrant)
    await store.ensure_collections()
    from rag_api.indexer import Indexer
    from tests.conftest import FakeEmbeddingClient
    from tests.test_store import doc

    indexer = Indexer(make_settings(), store, FakeEmbeddingClient())
    for doc_id, text in DOCS.items():
        await indexer.ingest(doc(doc_id, text, collection="cms_content"))
    no_terms = SparseVectorData(indices=[], values=[])
    found = await store.hybrid_search(
        "cms_content", bag_vector(QUERY), no_terms, fusion_weights=(0.125, 8.0), with_lists=True
    )
    assert found.chunks and found.weights is None and found.fallback is None
    assert found.lists is not None and found.lists["sparse"] == [] and found.lists["dense"]

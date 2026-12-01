"""Model kind router (rag_api/ml/models/router.py): the student and its numpy softmax, the
threshold held out, the teacher's labels (labeling.py), and "auto" searches with and without a
router (README "ML models"). The trainer against a database is in test_db.py."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from prometheus_client import REGISTRY

from rag_api import labeling
from rag_api.ml.artifacts import pack, unpack
from rag_api.ml.kinds import KINDS
from rag_api.ml.models import router as rt
from rag_api.ml.registry import ModelRegistry
from tests.conftest import DIM, POLICY, TOKENS, auth, build_client, ingest, make_settings, svc
from tests.test_api import EVAL_TOKEN, FakeRecords
from tests.test_ml import NOW, FakeStore, version

sklearn = pytest.importorskip("sklearn", reason="the rag-ml image's scikit-learn (extra ml)")

# --- the student ---------------------------------------------------------------------------------


def clusters(classes: list[str], per_class: int, dim: int = 16) -> tuple[np.ndarray, list[str]]:
    """Points around one axis per class, deterministic."""
    rng = np.random.default_rng(3)
    x, y = [], []
    for i, label in enumerate(classes):
        centre = np.zeros(dim)
        centre[i] = 1.0
        x.append(centre + rng.normal(0, 0.3, size=(per_class, dim)))
        y += [label] * per_class
    return np.vstack(x), y


@pytest.mark.parametrize("classes", [["cms_content", "seo_intel"], list(rt.COLLECTIONS[:3])])
def test_the_student_reproduces_scikit_learn(classes: list[str]) -> None:
    x, y = clusters(classes, 40)
    router, student = rt.fit(x, y)  # raises unless numpy's softmax equals predict_proba
    assert router.classes == tuple(sorted(classes)) and router.weights.shape == (len(classes), 16)
    assert student["teacher_agreement_cv"] > 0.9 and student["C"] in rt.CS
    best, p = router.route(list(x[0]))
    assert best == y[0] and 0.5 < p <= 1.0
    with pytest.raises(ValueError, match="query vector"):
        router.route([0.0] * 3)

    # Stored as plain arrays, loaded back the same.
    blob = pack(
        {
            "weights": router.weights,
            "bias": router.bias,
            "classes": np.asarray(router.classes),
            "threshold": np.asarray([0.7]),
        }
    )
    loaded = rt.load(unpack(blob), {})
    assert loaded.classes == router.classes and loaded.threshold == 0.7
    assert loaded.route(list(x[0])) == router.route(list(x[0]))
    assert KINDS["router"] is rt.KIND and rt.KIND.collections == ("*",)


def test_load_refuses_bad_arrays() -> None:
    good = {
        "weights": np.ones((2, 4)),
        "bias": np.zeros(2),
        "classes": np.asarray(["cms_content", "seo_intel"]),
        "threshold": np.asarray([0.5]),
    }
    assert rt.load(good, {}).threshold == 0.5
    for bad in (
        {"weights": np.ones(4)},
        {"bias": np.zeros(3)},
        {"classes": np.asarray(["cms_content", "cms_content"])},
        {"classes": np.asarray(["cms_content", "wiki"])},
        {"weights": np.full((2, 4), np.nan)},
        {"threshold": np.asarray([3.0])},
        {"weights": np.ones((1, 4)), "bias": np.zeros(1), "classes": np.asarray(["cms_content"])},
    ):
        with pytest.raises(ValueError):
            rt.load({**good, **bad}, {})


# --- the threshold -------------------------------------------------------------------------------


def test_the_threshold_is_chosen_held_out() -> None:
    # Confident and right: searching one collection finds what searching all buries (rank 4).
    probability = [0.9 + i / 1000 for i in range(8)]
    right = rt.Outcomes(probability=probability, routed=[1] * 8, rule=[4] * 8)
    assert rt.choose(right) == 0.0  # route every question
    held_out = rt.leave_one_out(right, [f"q{i}" for i in range(8)])
    assert held_out["beats"] and held_out["metrics"]["routed_share"] == 1.0
    assert held_out["metrics"]["mcnemar"]["model_only"] == 8

    # Confident and wrong: routing loses what the rule finds, so the threshold is NEVER (the rule).
    wrong = rt.Outcomes(probability=[0.95] * 6, routed=[None] * 6, rule=[1] * 6)
    assert rt.choose(wrong) == rt.NEVER
    held_out = rt.leave_one_out(wrong, [f"q{i}" for i in range(6)])
    assert not held_out["beats"] and held_out["metrics"]["routed_share"] == 0.0

    # Right when sure, wrong when unsure: the boundary halfway between the two groups.
    mixed = rt.Outcomes(
        probability=[0.95, 0.96, 0.97, 0.6, 0.62],
        routed=[1, 1, 1, None, None],
        rule=[4, 4, 4, 1, 1],
    )
    assert rt.choose(mixed) == pytest.approx(0.785)
    assert rt.candidates([0.6, 0.6, 0.8]) == [0.0, pytest.approx(0.7), rt.NEVER]
    # Equal outcomes: the highest threshold, the closest to the rule.
    same = rt.Outcomes(probability=[0.7, 0.8], routed=[1, 1], rule=[1, 1])
    assert rt.choose(same) == rt.NEVER


# --- the teacher ---------------------------------------------------------------------------------


def test_route_labels_prompt_and_parse() -> None:
    user = labeling.route_messages(["how to roll back helm", 'say "hi"'])[-1]["content"]
    assert "- cms_content: MOKS CMS Content Knowledge Base" in user
    assert '1. "how to roll back helm"' in user and '2. "say \\"hi\\""' in user
    assert labeling.parse('{"labels": ["cms_content", "none"]}', 2) == ["cms_content", "none"]
    for bad in ('{"labels": ["cms_content"]}', '{"labels": ["cms", "none"]}', "no json"):
        with pytest.raises(ValueError):
            labeling.parse(bad, 2)


# --- searches ------------------------------------------------------------------------------------

EVAL = {
    "rag_service_tokens": {**TOKENS, "rag-eval": EVAL_TOKEN},
    "rag_access_policy": {**POLICY, "rag-eval": {"read": ["*"], "eval": True}},
}
EVALUATOR = auth(EVAL_TOKEN, "rag-eval")


def search(client: Any, headers: dict[str, str], **extra: Any) -> Any:
    body = {"collection": "auto", "query": "helm templates", "include_answer": False, **extra}
    return client.post("/query", headers=headers, json=body)


def fill(client: Any) -> None:
    ingest(client, "cms_content", "blog:helm", "Helm renders templates into manifests")
    ingest(client, "seo_intel", "seo:helm", "Keyword helm templates: search volume and SERP")
    ingest(client, "sre_knowledge", "runbook:kafka", "Kafka consumer lag runbook")


def router_registry(threshold: float, dimension: int = DIM) -> ModelRegistry:
    """A router sure of cms_content whatever the query (its bias), routing at `threshold`."""
    blob = pack(
        {
            "weights": np.zeros((2, dimension)),
            "bias": np.asarray([8.0, 0.0]),
            "classes": np.asarray(["cms_content", "seo_intel"]),
            "threshold": np.asarray([threshold]),
        }
    )
    active = version(1, "v1", active=True, status="activated", artifact=blob, collection="*")
    store = FakeStore()
    store.add(replace(active, kind="router"), blob)
    return ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]


def test_auto_searches_without_a_router(fakes: dict[str, Any]) -> None:
    log = FakeRecords()
    settings = make_settings(query_log_enabled=True, **EVAL)
    with build_client(settings, fakes, records=log) as client:
        fill(client)
        # The rule: every collection the caller may read, merged by dense score.
        seo = search(client, svc("moks-seo-agent")).json()
        assert seo["collection"] == "auto" and seo["ml"] == {"router": "rule"}
        assert seo["collections"] == ["cms_content", "seo_intel"]  # what moks-seo-agent may read
        assert {s["collection"] for s in seo["sources"]} == {"cms_content", "seo_intel"}
        dense = [s["dense_score"] for s in seo["sources"]]
        assert dense == sorted(dense, reverse=True)
        assert [c["collection"] for c in seo["searched"]] == ["cms_content", "seo_intel"]
        assert seo["searched"][0]["min_dense_score_from"] == "rule"
        row = log.queries[-1]
        assert row["collection"] == "auto" and row["decisions"]["router"] == "rule"
        assert row["results"][0]["collection"] in {"cms_content", "seo_intel"}

        everything = search(client, svc("open-webui")).json()
        assert everything["collections"] == list(rt.COLLECTIONS)

        # Choosing the route is for the evaluation and training jobs.
        denied = search(client, svc("open-webui"), route="all")
        assert denied.status_code == 403 and '"eval"' in denied.json()["detail"]
        one = search(client, EVALUATOR, route="seo_intel").json()
        assert one["collections"] == ["seo_intel"] and one["ml"] == {"router": "request"}
        plain = client.post(
            "/query",
            headers=EVALUATOR,
            json={"collection": "seo_intel", "query": "helm templates", "include_answer": False},
        ).json()
        # Routed to one collection, a search is that collection's own search.
        assert [s["id"] for s in one["sources"]] == [s["id"] for s in plain["sources"]]

        refused = search(client, EVALUATOR, fusion_weights=[2, 1])
        assert refused.status_code == 422 and "one collection" in refused.json()["detail"]
        none = client.post(
            "/query",
            headers=auth(TOKENS["no-policy"], "no-policy"),
            json={"collection": "auto", "query": "x", "include_answer": False},
        )
        assert none.status_code == 403


def test_auto_searches_with_a_router(fakes: dict[str, Any]) -> None:
    sure = router_registry(threshold=0.5)
    with build_client(make_settings(**EVAL), fakes, model_registry=sure) as client:
        fill(client)
        asyncio.run(sure.refresh())
        routed = search(client, svc("open-webui")).json()
        assert routed["collections"] == ["cms_content"] and routed["ml"] == {"router": "model v1"}
        assert routed["route"]["to"] == "cms_content" and routed["route"]["probability"] > 0.99
        assert {s["collection"] for s in routed["sources"]} == {"cms_content"}
        # A caller that may not read the router's choice gets the rule.
        sre = search(client, svc("moks-sre-agent")).json()
        assert sre["collections"] == ["sre_knowledge"] and sre["route"]["to"] is None
        assert sre["route"]["best"] == "cms_content"

        asyncio.run(sure.set_override("router", "*", "rule", "rag-admin"))
        rule = search(client, svc("open-webui")).json()
        assert rule["collections"] == list(rt.COLLECTIONS) and rule["ml"] == {"router": "rule"}

    unsure = router_registry(threshold=rt.NEVER)
    with build_client(make_settings(**EVAL), fakes, model_registry=unsure) as client:
        fill(client)
        asyncio.run(unsure.refresh())
        body = search(client, svc("open-webui")).json()
        assert body["collections"] == list(rt.COLLECTIONS) and body["route"]["to"] is None
        assert body["ml"] == {"router": "model v1"}  # the model decided: not sure enough


def test_a_router_that_fails_is_the_rule(fakes: dict[str, Any]) -> None:
    broken = router_registry(threshold=0.5, dimension=DIM + 1)  # vectors of another size
    labels = {"kind": "router", "collection": "*"}
    before = REGISTRY.get_sample_value("rag_api_ml_fallbacks_total", labels) or 0.0
    with build_client(make_settings(), fakes, model_registry=broken) as client:
        fill(client)
        asyncio.run(broken.refresh())
        resp = search(client, svc("open-webui"))
        assert resp.status_code == 200 and resp.json()["ml"] == {"router": "rule (model failed)"}
        assert resp.json()["collections"] == list(rt.COLLECTIONS)
    assert REGISTRY.get_sample_value("rag_api_ml_fallbacks_total", labels) == before + 1


def test_training_endpoints(fakes: dict[str, Any]) -> None:
    llm = fakes["litellm"]
    with build_client(make_settings(**EVAL), fakes) as client:
        texts = {"texts": ["helm templates", "kafka lag"]}
        assert client.post("/eval/embed", headers=svc("open-webui"), json=texts).status_code == 403
        embedded = client.post("/eval/embed", headers=EVALUATOR, json=texts).json()
        assert embedded["dimension"] == DIM and len(embedded["vectors"]) == 2
        direct, _ = asyncio.run(fakes["embeddings"].embed_query("helm templates"))
        assert embedded["vectors"][0] == pytest.approx(direct)  # as a search embeds it

        queries = {"queries": ["helm templates", "kafka lag"]}
        llm.answers = [json.dumps({"labels": ["cms_content", "sre_knowledge"]})]
        labelled = client.post("/eval/route-labels", headers=EVALUATOR, json=queries).json()
        assert labelled == {"model": "claude-haiku-5-5", "labels": ["cms_content", "sre_knowledge"]}
        assert llm.calls[-1]["model"] == "claude-haiku-5-5"
        llm.answers = [json.dumps({"labels": ["cms_content"]})]  # one label for two queries
        short = client.post("/eval/route-labels", headers=EVALUATOR, json=queries)
        assert short.status_code == 502 and "no usable labels" in short.json()["detail"]
        denied = client.post("/eval/route-labels", headers=svc("open-webui"), json=queries)
        assert denied.status_code == 403

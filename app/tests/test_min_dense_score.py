"""Model kind min_dense_score (rag_api/ml/models/min_dense_score.py): calibration, held-out
evaluation, the trainer against a fake rag-api, and how searches use the floor."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from rag_api.ml import job
from rag_api.ml.artifacts import pack, unpack
from rag_api.ml.kinds import KINDS
from rag_api.ml.models import min_dense_score as mds
from rag_api.ml.registry import ModelRegistry
from tests.conftest import auth, build_client, ingest, make_settings, svc
from tests.test_api import FakeRecords
from tests.test_ml import NOW, FakeStore, version


def scores(answers: list[float | None], no_answer: list[float | None]) -> mds.Scores:
    return mds.Scores(
        [(f"a{i}", d) for i, d in enumerate(answers)],
        [(f"n{i}", d) for i, d in enumerate(no_answer)],
    )


def test_load_validates_the_floor() -> None:
    assert mds.load({"floor": np.asarray([0.61])}, {}) == pytest.approx(0.61)
    for bad in ([1.5], [float("nan")], [0.5, 0.6]):
        with pytest.raises(ValueError):
            mds.load({"floor": np.asarray(bad)}, {})
    assert KINDS["min_dense_score"] is mds.KIND


def test_calibration_and_held_out_evaluation() -> None:
    assert mds.calibrate([0.70, 0.75, 0.90]) == 0.65  # 0.70 minus the 0.05 gap to 0.75
    assert mds.calibrate([0.90]) is None

    good = scores([0.80, 0.82, 0.85, 0.90, None], [0.60, 0.78, None])
    held_out = mds.leave_one_out(good)
    assert held_out["answers_found"] == 4 and held_out["answers_lost"] == 0
    # The floor (0.78) rejects n0 (0.60) and n2 (nothing came back); n1 at 0.78 still passes.
    assert held_out["no_answer_rejected_ids"] == ["n0", "n2"]
    rule = mds.outcome(None, good)
    assert rule == {"answers_found": 4, "answers_lost": 0, "no_answer": 3, "no_answer_rejected": 1}
    assert mds.beats(held_out, rule)

    # A lone hard answer: held out, the others' floor (0.78) loses it, so the model does not win.
    hard = scores([0.50, 0.80, 0.82, 0.85], [0.40, 0.45])
    held_out = mds.leave_one_out(hard)
    assert held_out["answers_lost_ids"] == ["a0"] and not mds.beats(
        held_out, mds.outcome(None, hard)
    )

    curve = mds.tradeoff(good)
    assert [c["floor"] for c in curve] == [0.6, 0.78, 0.8, 0.82, 0.85, 0.9]
    at_082 = next(c for c in curve if c["floor"] == 0.82)
    assert at_082["answers_lost"] == 1 and at_082["no_answer_rejected"] == 3


def eval_set(path: Path, answerable: int, no_answer: int, status: str = "confirmed") -> Path:
    lines = ["collection: cms_content", f"status: {status}", "questions:"]
    lines += [f"  - {{id: a{i}, question: q{i}, expected: [doc{i}]}}" for i in range(answerable)]
    lines += [f"  - {{id: n{i}, question: none{i}, type: no-answer}}" for i in range(no_answer)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def fake_rag(calls: list[dict[str, Any]], found: bool = True) -> httpx.AsyncClient:
    """Answerable qN finds docN at dense 0.80 + N/1000 beside a distractor at 0.70; no-answer
    questions find only the distractor at 0.55."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        q = body["query"]
        sources = [{"doc_id": "distractor", "dense_score": 0.55 if q.startswith("none") else 0.70}]
        if found and not q.startswith("none"):
            n = int(q[1:])
            sources.insert(0, {"doc_id": f"doc{n}", "dense_score": 0.80 + n / 1000})
        return httpx.Response(200, json={"sources": sources})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag")


async def test_trainer_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[dict[str, Any]] = []

    async def fake_register(conn: Any, kind: str, collection: str, **kw: Any) -> dict[str, Any]:
        registered.append({"kind": kind, "collection": collection, **kw})
        return {"collection": collection, "version": "v1", "status": "?"}

    monkeypatch.setattr(mds, "register", fake_register)
    calls: list[dict[str, Any]] = []
    ctx = job.JobContext(conn=None, settings=make_settings(), rag=fake_rag(calls))

    # No eval set for three collections; cms_content's is complete.
    eval_set(tmp_path / "cms_content.yaml", answerable=40, no_answer=6)
    await mds.train(ctx, sets_dir=tmp_path)
    by = {r["collection"]: r for r in registered}
    assert set(by) == {"sre_knowledge", "cms_content", "seo_intel", "github_repos"}
    assert by["seo_intel"]["collecting_data"] and "no eval set" in by["seo_intel"]["notes"]
    cms = by["cms_content"]
    assert (
        cms["beats"] is True
        and cms["eval_set"] == "cms_content"
        and len(cms["eval_set_sha256"]) == 64
    )
    # 0.800 is the lowest answer score, 0.801 the next: 0.800 - 0.001 rounded down = 0.79.
    assert cms["metrics"]["floor"] == 0.79
    assert mds.load(unpack(cms["artifact"]), {}) == 0.79
    assert cms["metrics"]["held_out"]["no_answer_rejected"] == 6
    assert cms["rule_metrics"]["held_out"]["no_answer_rejected"] == 0
    assert all(c["min_dense_score"] == -1.0 and c["rerank"] == "off" for c in calls)
    assert all(c["include_answer"] is False and c["top_k"] == 20 for c in calls)

    registered.clear()
    eval_set(tmp_path / "cms_content.yaml", answerable=30, no_answer=6)
    await mds.train_collection(ctx, "cms_content", tmp_path / "cms_content.yaml")
    assert registered[0]["collecting_data"] and "needs 40 and 6" in registered[0]["notes"]

    # A draft nobody confirmed (python -m rag_api.eval_draft) trains nothing, however big.
    registered.clear()
    eval_set(tmp_path / "cms_content.yaml", answerable=40, no_answer=6, status="draft")
    await mds.train_collection(ctx, "cms_content", tmp_path / "cms_content.yaml")
    assert registered[0]["collecting_data"] and "the eval set is draft" in registered[0]["notes"]

    registered.clear()
    eval_set(tmp_path / "cms_content.yaml", answerable=40, no_answer=6)
    empty = job.JobContext(conn=None, settings=make_settings(), rag=fake_rag([], found=False))
    await mds.train_collection(empty, "cms_content", tmp_path / "cms_content.yaml")
    assert registered[0]["collecting_data"] and "indexed" in registered[0]["notes"]

    no_token = job.JobContext(conn=None, settings=make_settings(), rag=None)
    with pytest.raises(RuntimeError, match="RAG_ML_TOKEN"):
        await mds.train_collection(no_token, "cms_content", tmp_path / "cms_content.yaml")


def test_searches_use_the_floor(fakes: dict[str, Any]) -> None:
    floor = 0.99  # the fake embedder's cosines: only a near-identical chunk passes
    blob = pack({"floor": np.asarray([floor])})
    active = replace(
        version(1, "v1", active=True, status="activated", artifact=blob), kind="min_dense_score"
    )
    store = FakeStore()
    store.add(active, blob)
    registry = ModelRegistry(store, clock=lambda: NOW)  # type: ignore[arg-type]
    log = FakeRecords()
    settings = make_settings(default_min_dense_score=0.2, query_log_enabled=True)
    with build_client(settings, fakes, model_registry=registry, records=log) as client:
        ingest(client, "cms_content", "blog:helm", "Helm renders templates")
        ingest(client, "cms_content", "blog:other", "Kafka partitions and consumer groups")
        asyncio.run(registry.refresh())
        body = {"collection": "cms_content", "query": "Helm renders templates"}
        body["include_answer"] = False
        chat = {"model": "moks-cms", "messages": [{"role": "user", "content": body["query"]}]}

        used = client.post("/query", headers=svc("moks-cms"), json=body).json()
        assert used["min_dense_score"] == floor and used["ml"]["min_dense_score"] == "model v1"
        assert [s["doc_id"] for s in used["sources"]] == ["blog:helm"]  # the rest is under it
        assert client.post("/v1/chat/completions", headers=auth(), json=chat).status_code == 200
        assert log.queries[-1]["min_dense_score"] == floor  # chat uses the model too
        assert log.queries[-1]["decisions"]["min_dense_score"] == "model v1"

        own = client.post("/query", headers=svc("moks-cms"), json={**body, "min_dense_score": -1})
        assert own.json()["ml"]["min_dense_score"] == "request"  # the request's floor wins
        assert len(own.json()["sources"]) == 2

        asyncio.run(registry.set_override("min_dense_score", "*", "rule", "rag-admin"))
        rule = client.post("/query", headers=svc("moks-cms"), json=body).json()
        assert rule["min_dense_score"] is None and rule["ml"]["min_dense_score"] == "rule"
        assert len(rule["sources"]) == 2
        # Chat's rule is DEFAULT_MIN_DENSE_SCORE.
        assert client.post("/v1/chat/completions", headers=auth(), json=chat).status_code == 200
        assert log.queries[-1]["min_dense_score"] == 0.2
        assert log.queries[-1]["decisions"]["min_dense_score"] == "rule"

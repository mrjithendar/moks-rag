"""The database layer (db.py) on a real PostgreSQL: RAG_TEST_DATABASE_URL names a server where the
test role may create databases (CI starts one; README "Local Development"). Each test gets its own
empty database. Tests that need one skip without the variable (fail with
RAG_TEST_DATABASE_REQUIRED=1, as in CI); the others run anyway."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest
from prometheus_client import REGISTRY

from rag_api import db, metrics
from rag_api.eval import build_parser, store_report
from rag_api.eval import run as eval_run
from tests.conftest import (
    POLICY,
    TOKENS,
    build_client,
    ingest,
    make_settings,
    require_ml,
)

BASE_URL = os.environ.get("RAG_TEST_DATABASE_URL", "")
REQUIRED = os.environ.get("RAG_TEST_DATABASE_REQUIRED") == "1"  # CI: fail instead of skipping
EVAL_TOKEN = "eval-token-0123456789abcdef"


@pytest.fixture()
def pg_url() -> Iterator[str]:
    if not BASE_URL:
        if REQUIRED:
            pytest.fail("RAG_TEST_DATABASE_REQUIRED is set but RAG_TEST_DATABASE_URL is not")
        pytest.skip("RAG_TEST_DATABASE_URL is not set")
    name = f"rag_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(BASE_URL, autocommit=True) as conn:
        conn.execute(f'create database "{name}"')
    url = psycopg.conninfo.make_conninfo(BASE_URL, dbname=name)
    try:
        yield url
    finally:
        with psycopg.connect(BASE_URL, autocommit=True) as conn:
            conn.execute(f'drop database "{name}" with (force)')


def rows(url: str, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(url, autocommit=True) as conn:
        return conn.execute(sql, args or None).fetchall()


async def wait_for(url: str, sql: str, want: int = 1) -> list[tuple[Any, ...]]:
    """The query log is written in the background: wait for it."""
    for _ in range(100):
        found = rows(url, sql)
        if len(found) >= want:
            return found
        await asyncio.sleep(0.05)
    raise AssertionError(f"{sql!r} found {len(found)} rows, wanted {want}")


def counter(table: str, outcome: str) -> float:
    return metrics.DB_WRITES.labels(table=table, outcome=outcome)._value.get()


async def test_migrations_apply_once_even_concurrently(pg_url: str) -> None:
    async def one() -> list[str]:
        async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
            return await db.migrate(conn)

    first, second = await asyncio.gather(one(), one())
    every = [version for version, _ in db.migration_files()]
    assert every[:2] == ["0001_ml_data", "0002_ml_labels"]
    assert sorted([first, second]) == [[], every]  # the advisory lock serialises them
    assert await one() == []
    tables = {
        r[0] for r in rows(pg_url, "select tablename from pg_tables where schemaname = 'public'")
    }
    assert {
        "rag_query_log",
        "rag_feedback",
        "rag_ml_models",
        "rag_ml_overrides",
        "rag_eval_runs",
        "rag_schema_migrations",
    } <= tables
    # One active version per kind and collection.
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert = (
            "insert into rag_ml_models (kind, collection, version, active) "
            "values ('fusion', 'cms_content', %s, true)"
        )
        conn.execute(insert, ("v1",))
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(insert, ("v2",))


@pytest.fixture()
async def records(pg_url: str) -> AsyncIterator[db.Records]:
    store = db.Records(make_settings(database_url=pg_url, query_log_retention_days=7))
    await store.start()
    for _ in range(100):
        if store.migrated:
            break
        await asyncio.sleep(0.05)
    assert store.migrated
    yield store
    await store.close()


async def test_query_log_feedback_and_retention(records: db.Records, pg_url: str) -> None:
    ok_before = counter("rag_query_log", "ok")
    records.log_query(
        {
            "request_id": "r-1",
            "service": "moks-cms",
            "endpoint": "query",
            "collection": "cms_content",
            "query": "helm or kustomize?",
            "top_k": 6,
            "min_dense_score": None,
            "filters": {"lang": "en"},
            "decisions": {"reranker": "off"},
            "results": [{"rank": 1, "doc_id": "blog:a", "dense_score": 0.71}],
            "timings": {"search": 3.2},
        }
    )
    found = await wait_for(pg_url, "select service, filters, results, decisions from rag_query_log")
    assert found[0][0] == "moks-cms" and found[0][1] == {"lang": "en"}
    assert found[0][2][0]["doc_id"] == "blog:a" and found[0][3] == {"reranker": "off"}
    assert counter("rag_query_log", "ok") == ok_before + 1

    row = {
        "request_id": "r-1",
        "service": "moks-cms",
        "collection": "cms_content",
        "doc_id": "blog:a",
        "grade": 2,
        "source": "caller",
    }
    first = await records.add_feedback(row)
    again = await records.add_feedback({**row, "grade": 0, "note": "changed my mind"})
    assert first == again  # one judgement per (search, service, document, source)
    assert rows(pg_url, "select grade, note from rag_feedback") == [(0, "changed my mind")]

    with psycopg.connect(pg_url, autocommit=True) as conn:
        conn.execute("update rag_query_log set at = now() - interval '8 days'")
    assert await records.apply_retention() == {"rag_query_log": 1, "rag_feedback": 0}
    assert rows(pg_url, "select count(*) from rag_feedback") == [(1,)]


async def test_records_without_a_database_never_raise_from_a_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(db, "POOL_WAIT_S", 0.3)
    monkeypatch.setattr(db, "MIGRATE_RETRY_S", 0.05)
    store = db.Records(make_settings(database_url="postgresql://nobody@127.0.0.1:1/none"))
    await store.start()
    errors_before = counter("rag_query_log", "error")
    store.log_query(
        {
            "request_id": "x",
            "service": "s",
            "endpoint": "query",
            "collection": "cms_content",
            "query": "q",
            "top_k": 1,
        }
    )
    await asyncio.wait(store._tasks, timeout=5)
    assert counter("rag_query_log", "error") == errors_before + 1
    from rag_api.errors import UpstreamError

    with pytest.raises(UpstreamError) as raised:
        await store.add_feedback(
            {
                "request_id": "x",
                "service": "s",
                "collection": "cms_content",
                "doc_id": "d",
                "grade": 1,
                "source": "caller",
            }
        )
    assert raised.value.dependency == "postgres" and raised.value.http_status == 503
    assert not store.migrated
    await store.close()


def test_eval_metrics_collector(pg_url: str) -> None:
    settings = make_settings(database_url=pg_url, eval_recall_floors={"cms_content": 0.8})

    def scrape(collector: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for family in collector.collect():
            for sample in family.samples:
                label = sample.labels.get("collection") or sample.labels.get("status")
                key = sample.name + (f"{{{label}}}" if label else "")
                out[key] = sample.value
        return out

    collector = db.EvalMetricsCollector(settings)
    assert scrape(collector) == {
        "rag_api_db_up": 1,
        "rag_eval_recall_at_3_floor{cms_content}": 0.8,
        "rag_ml_runs_waiting": 0,  # before the migration too: no table, nothing waits
    }

    asyncio.run(_migrate(pg_url))
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert = (
            "insert into rag_eval_runs (run_id, at, collection, eval_set, eval_set_sha256, config, "
            "k, top_k, metrics) values (gen_random_uuid(), %s, 'cms_content', 'cms_content', 'x', "
            "%s, '{1,3,5}', 20, %s::jsonb)"
        )
        conn.execute(
            insert, ("2026-12-01T00:00:00Z", "live", json.dumps({"all": {"recall@3": 0.7}}))
        )
        conn.execute(
            insert, ("2026-12-02T00:00:00Z", "live", json.dumps({"all": {"recall@3": 0.9}}))
        )
        conn.execute(
            insert, ("2026-12-03T00:00:00Z", "rerank-on", json.dumps({"all": {"recall@3": 1.0}}))
        )
        run = (
            "insert into rag_ml_runs (requested_by, status, finished_at) "
            "values ('schedule', %s, %s)"
        )
        conn.execute(run, ("finished", "2026-12-04T00:00:00Z"))
        conn.execute(run, ("finished", "2026-12-06T00:00:00Z"))
        conn.execute(run, ("failed", "2026-12-05T00:00:00Z"))
        conn.execute("insert into rag_ml_runs (requested_by) values ('moks-cms')")  # waiting
    got = scrape(collector)
    assert (
        got["rag_ml_last_run_timestamp_seconds{finished}"]
        == datetime(2026, 12, 6, tzinfo=UTC).timestamp()
    )
    assert (
        got["rag_ml_last_run_timestamp_seconds{failed}"]
        == datetime(2026, 12, 5, tzinfo=UTC).timestamp()
    )
    assert got["rag_ml_runs_waiting"] == 1
    assert got["rag_eval_recall_at_3{cms_content}"] == 0.9  # the latest live run only
    latest = datetime(2026, 12, 2, tzinfo=UTC).timestamp()
    assert got["rag_eval_last_run_timestamp_seconds{cms_content}"] == latest
    assert got["rag_api_db_up"] == 1

    down = db.EvalMetricsCollector(make_settings(database_url="postgresql://x@127.0.0.1:1/x"))
    assert scrape(down) == {"rag_api_db_up": 0}


async def _migrate(url: str) -> None:
    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as conn:
        await db.migrate(conn)


async def test_eval_store_writes_one_row_per_pass(pg_url: str, tmp_path: Path) -> None:
    questions = tmp_path / "cms_content.yaml"
    questions.write_text("questions: []\n", encoding="utf-8")
    report = {
        "collection": "cms_content",
        "k": [1, 3, 5],
        "top_k": 20,
        "passes": [
            {"name": "live", "all": {"recall@3": 0.9}},
            {"name": "rerank-off", "all": {"recall@3": 0.9}},
            {"name": "rerank-on", "all": {"recall@3": 0.95}},
        ],
        "compare": {"rerank-on": {"verdict": {"decision": "pass"}}},
        "server_after": {"host": {"arch": "x86_64"}},
        "model_check": {"ok": True, "max_abs_diff": 0.4, "cases": ["big"], "host": {"arch": "x"}},
    }
    stored = await store_report(report, questions, pg_url)
    assert stored["rows"] == 3
    found = rows(
        pg_url,
        "select config, verdict, model_check, k, eval_set, run_id::text from rag_eval_runs "
        "order by id",
    )
    assert [r[0] for r in found] == ["live", "rerank-off", "rerank-on"]
    assert found[0][1] is None and found[2][1] == {"verdict": {"decision": "pass"}}
    assert "cases" not in found[0][2] and found[0][2]["ok"] is True  # the check's summary only
    assert found[0][3] == [1, 3, 5] and found[0][4] == "cms_content"
    assert {r[5] for r in found} == {stored["run_id"]}


def test_api_logs_searches_and_stores_feedback(pg_url: str, fakes: dict[str, Any]) -> None:
    settings = make_settings(
        database_url=pg_url,
        query_log_enabled=True,
        query_log_exclude_services=["rag-eval"],
        rag_service_tokens={**TOKENS, "rag-eval": EVAL_TOKEN},
        rag_access_policy={**POLICY, "rag-eval": {"read": ["*"], "eval": True}},
    )
    with build_client(settings, fakes) as client:
        for _ in range(100):
            if client.app.state.records.migrated:
                break
            asyncio.run(asyncio.sleep(0.05))
        ingest(client, "cms_content", "blog:helm", "Helm renders templates; Kustomize patches.")
        body = {"collection": "cms_content", "query": "helm templates", "include_answer": False}
        headers = {"Authorization": f"Bearer {TOKENS['moks-cms']}", "X-Request-ID": "req-42"}
        resp = client.post("/query", headers=headers, json=body)
        assert resp.status_code == 200 and resp.json()["request_id"] == "req-42"
        evaluator = {"Authorization": f"Bearer {EVAL_TOKEN}"}
        assert client.post("/query", headers=evaluator, json=body).status_code == 200
        found = asyncio.run(
            wait_for(pg_url, "select request_id, service, results from rag_query_log")
        )
        assert [(r[0], r[1]) for r in found] == [("req-42", "moks-cms")]  # rag-eval is excluded
        assert found[0][2][0]["doc_id"] == "blog:helm"

        judged = client.post(
            "/feedback",
            headers=headers,
            json={
                "request_id": "req-42",
                "collection": "cms_content",
                "doc_id": "blog:helm",
                "label": "relevant",
            },
        )
        assert judged.status_code == 200, judged.text
        assert judged.json()["service"] == "moks-cms"
        assert rows(pg_url, "select grade, source from rag_feedback") == [(2, "caller")]

        # The model registry was read once the migrations had run (no failed first read).
        registry = client.app.state.models
        for _ in range(100):
            if registry.refreshed_at is not None:
                break
            asyncio.run(asyncio.sleep(0.05))
        assert registry.refreshed_at is not None and registry.error is None
        view = client.get("/ml/models", headers={"Authorization": f"Bearer {TOKENS['rag-admin']}"})
        assert view.status_code == 200 and view.json()["database"] is True


async def test_eval_run_store_without_database_url_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.test_units import fake_rag_api

    path = tmp_path / "q.yaml"
    path.write_text(
        "collection: cms_content\nquestions:\n  - {id: a, question: one, expected: [blog:x]}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_EVAL_TOKEN", "t" * 20)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    args = build_parser().parse_args(["--questions", str(path), "--store"])
    report = await eval_run(args, transport=fake_rag_api([]))
    assert report["stored"] == {"error": "DATABASE_URL is not set: nothing stored"}
    assert [p["name"] for p in report["passes"]] == ["live"]


def test_collector_registration_is_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    collector = db.EvalMetricsCollector(make_settings(database_url="postgresql://x@127.0.0.1:1/x"))
    queried: list[bool] = []
    original = collector.latest_live
    monkeypatch.setattr(collector, "latest_live", lambda: queried.append(True) or original())
    with db.registered(collector):
        assert queried == []  # registering never queries the database (describe())
        assert REGISTRY.get_sample_value("rag_api_db_up") == 0
    assert REGISTRY.get_sample_value("rag_api_db_up") is None


# --- models: register(), the registry on the real tables, the job (rag_api/ml) -------------------


@pytest.fixture()
def demo_kind(monkeypatch: pytest.MonkeyPatch) -> Any:
    from rag_api.ml import kinds
    from tests.test_ml import DEMO

    monkeypatch.setitem(kinds.KINDS, "demo", DEMO)
    return DEMO


async def test_register_applies_the_activation_rule(pg_url: str, demo_kind: Any) -> None:
    import numpy as np

    from rag_api.ml.artifacts import pack
    from rag_api.ml.train import register

    blob = pack({"w": np.asarray([1.0, 2.0])})
    common = {"n_samples": 40, "metrics": {"f1": 0.9}, "rule_metrics": {"f1": 0.8}}
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await db.migrate(conn)

        async def reg(**kw: Any) -> dict[str, Any]:
            args = {**common, "artifact": blob, "eval_set": "cms_content", "beats": True, **kw}
            return await register(conn, "demo", "cms_content", **args)

        assert (await reg())["status"] == "activated"
        lost = await reg(beats=False, notes="F1 0.78 vs rule 0.80")
        assert lost == {
            "kind": "demo",
            "collection": "cms_content",
            "version": "v2",
            "active": False,
            "status": "fallback_to_rule",  # v1 switched off at once
        }
        assert (await reg(eval_set=None))["status"] == "no_eval_set"
        assert (await reg(artifact=None, beats=False, collecting_data=True))["status"] == (
            "collecting_data"
        )
        assert (await reg(beats=False))["status"] == "rule_kept"
        assert (await reg())["status"] == "activated"
        with pytest.raises(ValueError, match="not trained for"):
            await register(
                conn, "demo", "github_repos", **common, beats=True, artifact=blob, eval_set="x"
            )
    found = rows(
        pg_url,
        "select version, active, status, artifact_sha256 is not null from rag_ml_models "
        "order by id",
    )
    assert [r[:3] for r in found] == [
        ("v1", False, "activated"),
        ("v2", False, "fallback_to_rule"),
        ("v3", False, "no_eval_set"),
        ("v4", False, "collecting_data"),
        ("v5", False, "rule_kept"),
        ("v6", True, "activated"),
    ]
    assert found[3][3] is False  # collecting data: no artifact


async def test_registry_reads_the_tables_and_overrides_live(
    records: db.Records, pg_url: str, demo_kind: Any
) -> None:
    import numpy as np

    from rag_api.ml.artifacts import pack
    from rag_api.ml.registry import MlStore, ModelRegistry
    from rag_api.ml.train import register

    registry = ModelRegistry(MlStore(records.pool))
    await registry.refresh()
    assert registry.decide("demo", "cms_content").reason == "no version trained yet"
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await register(
            conn,
            "demo",
            "cms_content",
            n_samples=10,
            metrics={},
            rule_metrics={},
            beats=True,
            artifact=pack({"w": np.asarray([2.0, 3.0])}),
            eval_set="cms_content",
        )
    assert await registry.refresh() is True
    decision = registry.decide("demo", "cms_content")
    assert (decision.mode, decision.version, decision.model) == ("model", "v1", 5.0)
    assert await registry.refresh() is False  # nothing changed: not read again

    await registry.set_override("demo", "*", "rule", "rag-admin")
    assert registry.decide("demo", "cms_content").reason == "forced to the rule"
    assert rows(pg_url, "select kind, collection, mode, updated_by from rag_ml_overrides") == [
        ("demo", "*", "rule", "rag-admin")
    ]
    await registry.set_override("demo", "*", "auto", "rag-admin")
    assert registry.decide("demo", "cms_content").mode == "model"


async def test_ml_job_runs_trainers_against_the_database(
    pg_url: str, demo_kind: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from rag_api.ml import job
    from rag_api.ml.artifacts import pack
    from rag_api.ml.train import register

    async def demo_trainer(ctx: job.JobContext) -> list[dict[str, Any]]:
        assert ctx.rag is None  # no RAG_ML_TOKEN in this test
        return [
            await register(
                ctx.conn,
                "demo",
                collection,
                n_samples=5,
                metrics={},
                rule_metrics={},
                beats=collection == "cms_content",
                artifact=pack({"w": np.asarray([1.0, 1.0])}),
                eval_set="cms_content" if collection == "cms_content" else None,
            )
            for collection in demo_kind.collections
        ]

    monkeypatch.setattr(job, "TRAINERS", {"demo": demo_trainer})
    monkeypatch.delenv("RAG_ML_TOKEN", raising=False)
    report = await job.run(None, pg_url)
    every = [version for version, _ in db.migration_files()]
    assert report["migrations_applied"] == every and report["failed"] == []
    assert job.summary(report) == ["demo cms_content: v1 activated", "demo seo_intel: v1 rule_kept"]
    assert rows(pg_url, "select collection, active from rag_ml_models order by collection") == [
        ("cms_content", True),
        ("seo_intel", False),
    ]


async def test_min_dense_score_trainer_on_the_bundled_set(pg_url: str) -> None:
    """The real cms_content set (95 questions) through a fake rag-api: answers score 0.800-0.895,
    the no-answer questions' best chunk 0.60. Every collection gets a row; cms_content trains."""
    import httpx

    from rag_api.eval import load_questions, resolve_questions
    from rag_api.ml import job
    from rag_api.ml.models import min_dense_score as mds

    questions, _ = load_questions(resolve_questions("cms_content"), None)
    expected = {q.question: q.expected for q in questions}
    order = {q.question: i for i, q in enumerate(questions)}  # deterministic, evenly spaced scores

    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.content)["query"]
        docs = expected.get(query) or []
        sources = [{"doc_id": "blog:distractor", "dense_score": 0.60}]
        if docs:
            score = 0.80 + order[query] / 1000
            sources.insert(0, {"doc_id": docs[0], "dense_score": score})
        return httpx.Response(200, json={"sources": sources})

    rag = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag")
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await db.migrate(conn)
        results = await mds.train(job.JobContext(conn, make_settings(), rag))
    by = {r["collection"]: r for r in results}
    assert by["cms_content"]["status"] == "activated"
    assert {by[c]["status"] for c in ("sre_knowledge", "seo_intel", "github_repos")} == {
        "collecting_data"
    }
    (metrics_row,) = rows(
        pg_url,
        "select metrics, rule_metrics, eval_set, n_samples from rag_ml_models "
        "where collection = 'cms_content'",
    )
    floor = metrics_row[0]["floor"]
    assert 0.6 < floor <= 0.80 and metrics_row[2] == "cms_content" and metrics_row[3] == 95
    held_out = metrics_row[0]["held_out"]
    assert held_out["no_answer"] == 11 and held_out["no_answer_rejected"] == 11
    assert metrics_row[1]["held_out"]["no_answer_rejected"] == 0  # no floor rejects nothing


async def test_fusion_weights_trainer_on_the_bundled_set(pg_url: str) -> None:
    """The real cms_content set through a fake rag-api in which every expected document is second in
    the sparse list only, behind three distractors at the top of both (plain RRF ranks it 4th):
    weighing dense down finds them all, held out; the version activates."""
    import httpx
    from qdrant_client.http import models as qm
    from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

    from rag_api.eval import load_questions, resolve_questions
    from rag_api.ml import job
    from rag_api.ml.models import fusion_weights as fw

    questions, _ = load_questions(resolve_questions("cms_content"), None)
    expected = {q.question: q.expected for q in questions}
    answerable = sum(1 for q in questions if q.expected)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        docs = {"a": "blog:x1", "b": "blog:x2", "c": "blog:x3"}
        dense, sparse = ["a", "b", "c"], ["a", "b", "c"]
        if expected.get(body["query"]):
            docs["e"] = expected[body["query"]][0]
            sparse = ["a", "e", "b", "c"]
        weights = body["fusion_weights"]
        weighted = weights != [1.0, 1.0]
        fused = reciprocal_rank_fusion(
            [[qm.ScoredPoint(id=c, version=0, score=0) for c in ids] for ids in (dense, sparse)],
            limit=body["top_k"],
            weights=weights if weighted else None,
        )
        lists = {
            name: [{"id": c, "doc_id": docs[c], "score": 0.5} for c in ids]
            for name, ids in (("dense", dense), ("sparse", sparse))
        }
        sources = [{"id": p.id, "doc_id": docs[p.id], "score": round(p.score, 6)} for p in fused]
        reply = {"sources": sources, "fusion_lists": lists}
        return httpx.Response(200, json={**reply, "fusion_weights": weights if weighted else None})

    rag = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag")
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await db.migrate(conn)
        results = await fw.train(job.JobContext(conn, make_settings(), rag))
    by = {r["collection"]: r for r in results}
    assert by["cms_content"]["status"] == "activated"
    assert {by[c]["status"] for c in ("sre_knowledge", "seo_intel", "github_repos")} == {
        "collecting_data"
    }
    ((metrics, rule, n, sha),) = rows(
        pg_url,
        "select metrics, rule_metrics, n_samples, eval_set_sha256 from rag_ml_models "
        "where kind = 'fusion_weights' and collection = 'cms_content'",
    )
    assert n == answerable and len(sha) == 64
    assert metrics["weights"] == {"dense": 0.125, "sparse": 1.0}
    assert metrics["held_out"]["recall@3"] == 1.0 and rule["held_out"]["recall@3"] == 0.0
    assert metrics["held_out"]["mcnemar"]["model_only"] == answerable


def router_set(path: Any, collection: str, prefix: str, answerable: int, no_answer: int) -> None:
    lines = [f"collection: {collection}", "status: confirmed", "questions:"]
    lines += [
        f"  - {{id: a{i}, question: '{prefix} question {i}', expected: ['{prefix}:{i}']}}"
        for i in range(answerable)
    ]
    lines += [
        f"  - {{id: n{i}, question: '{prefix} nothing {i}', type: no-answer}}"
        for i in range(no_answer)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def test_router_trainer_against_the_database(pg_url: str, tmp_path: Any) -> None:
    """A fake rag-api where routing helps: searched alone, a question's own collection ranks its
    document first; searched with the others, three of theirs come first. The teacher labels by
    the query's first word, the embeddings separate the two collections."""
    import hashlib

    import httpx
    import numpy as np

    from rag_api.ml import job
    from rag_api.ml.models import router as rt

    require_ml("sklearn")
    home = {"blog": "cms_content", "seo": "seo_intel"}
    teacher_calls: list[int] = []

    def vector(text: str) -> list[float]:
        axis = {"blog": 0, "seo": 1}.get(text.split()[0], 2)
        rng = np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        v = rng.normal(0, 0.05, 8)  # well apart: every eval question routes right
        v[axis] += 1.0
        return [float(x) for x in v]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/eval/route-labels":
            teacher_calls.append(len(body["queries"]))
            labels = [home.get(q.split()[0], "none") for q in body["queries"]]
            return httpx.Response(200, json={"model": "claude-haiku-5-5", "labels": labels})
        if request.url.path == "/eval/embed":
            return httpx.Response(200, json={"vectors": [vector(t) for t in body["texts"]]})
        prefix, _, number = body["query"].split()
        mine, other = home[prefix], ({*home.values()} - {home[prefix]}).pop()
        expected = {"collection": mine, "doc_id": f"{prefix}:{number}"}
        if body["route"] == "all":
            sources = [{"collection": other, "doc_id": f"x{i}"} for i in range(3)] + [expected]
        elif body["route"] == mine:
            sources = [expected]
        else:
            sources = [{"collection": other, "doc_id": "x0"}]
        return httpx.Response(200, json={"sources": sources})

    rag = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://rag")
    router_set(tmp_path / "cms_content.yaml", "cms_content", "blog", 40, 6)
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await db.migrate(conn)
        ctx = job.JobContext(conn, make_settings(), rag)

        (one_set,) = await rt.train(ctx, sets_dir=tmp_path)
        assert one_set["status"] == "collecting_data"
        router_set(tmp_path / "seo_intel.yaml", "seo_intel", "seo", 40, 6)
        (no_log,) = await rt.train(ctx, sets_dir=tmp_path)
        assert no_log["status"] == "collecting_data"

        texts = [f"blog log {i}" for i in range(45)] + [f"seo log {i}" for i in range(45)]
        texts += ["weather today", "weather tomorrow", "blog question 0"]  # none, none, an eval q
        for i, text in enumerate(texts):
            await conn.execute(
                "insert into rag_query_log "
                "(request_id, service, endpoint, collection, query, top_k) "
                "values (%s, 'open-webui', 'query', 'auto', %s, 6)",
                (f"r{i}", text),
            )
        (trained,) = await rt.train(ctx, sets_dir=tmp_path)
        assert trained["status"] == "activated" and trained["collection"] == "*"
        assert sum(teacher_calls) == 92  # every text once, not the eval question
        (again,) = await rt.train(ctx, sets_dir=tmp_path)
        assert sum(teacher_calls) == 92  # labels are kept: nothing asked again

    notes = rows(
        pg_url,
        "select notes from rag_ml_models where kind = 'router' order by id",
    )
    assert "two collections or more" in notes[0][0] and "no queries yet" in notes[1][0]
    ((metrics, rule, n, eval_set),) = rows(
        pg_url,
        "select metrics, rule_metrics, n_samples, eval_set from rag_ml_models "
        "where kind = 'router' and version = 'v3'",
    )
    assert n == 90 and eval_set == "cms_content+seo_intel"
    assert metrics["classes"] == ["cms_content", "seo_intel"] and metrics["labelled_now"] == 90 + 2
    assert metrics["held_out"]["recall@3"] == 1.0 and rule["held_out"]["recall@3"] == 0.0
    assert metrics["held_out"]["routed_share"] == 1.0 and metrics["eval_routing_accuracy"] == 1.0
    assert metrics["student"]["teacher_agreement_cv"] > 0.9
    (stored,) = rows(pg_url, "select count(*) from rag_ml_labels where kind = 'router'")
    assert stored[0] == 92  # a sha256 and a label each, never the text
    (labels_cols,) = rows(
        pg_url,
        "select count(*) from information_schema.columns where table_name = 'rag_ml_labels' "
        "and column_name in ('text', 'query')",
    )
    assert labels_cols[0] == 0


async def test_ranker_trainer_against_the_database(pg_url: str, tmp_path: Any) -> None:
    """Logged searches whose most similar chunk (the best dense score) sat 4th, judged relevant,
    and the first one judged not relevant: 60 searches on the first day (120 labels), 30 on the
    next, held out. A ranker learns to put it first; the version activates."""
    from datetime import UTC, datetime, timedelta

    from rag_api.ml import job
    from rag_api.ml.models import ranker as rk

    require_ml("lightgbm")
    first = datetime(2026, 12, 1, 9, tzinfo=UTC)

    def results(n: int) -> list[dict[str, Any]]:
        return [
            {
                "rank": pos,
                "doc_id": f"s{n}-d{pos}",
                "chunk_index": 0,
                "score": round(1 / (pos + 1), 6),
                "dense_score": 0.9 if pos == 4 else 0.5 + pos / 100,
                "rerank_score": None,
                "collection": "cms_content",
            }
            for pos in range(1, 6)
        ]

    async def log_search(conn: Any, n: int, at: datetime, request_id: str | None = None) -> None:
        rid = request_id or f"req-{n}"
        await conn.execute(
            "insert into rag_query_log (at, request_id, service, endpoint, collection, query, "
            "top_k, results) values (%s, %s, 'moks-cms', 'query', 'cms_content', %s, 5, %s)",
            (at, rid, f"question {n}", json.dumps(results(n))),
        )
        for doc, grade in ((f"s{n}-d4", 2), (f"s{n}-d1", 0)):
            await conn.execute(
                "insert into rag_feedback (at, request_id, service, collection, doc_id, grade, "
                "source) values (%s, %s, 'moks-cms', 'cms_content', %s, %s, 'test') "
                "on conflict do nothing",
                (at, rid, doc, grade),
            )

    eval_path = tmp_path / "cms_content.yaml"
    eval_path.write_text("status: draft\nquestions: []\n", encoding="utf-8")
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        await db.migrate(conn)
        ctx = job.JobContext(conn, make_settings(), None)
        draft = await rk.train_collection(ctx, "cms_content", eval_path)
        assert draft["status"] == "collecting_data"
        from rag_api.eval import resolve_questions

        bundled = resolve_questions("cms_content")  # confirmed: the real set
        for n in range(30):
            await log_search(conn, n, first + timedelta(minutes=n))
        few = await rk.train_collection(ctx, "cms_content", bundled)
        assert few["status"] == "collecting_data"
        for n in range(30, 60):
            await log_search(conn, n, first + timedelta(minutes=n))
        one_day = await rk.train_collection(ctx, "cms_content", bundled)
        assert one_day["status"] == "collecting_data"
        next_day = first + timedelta(days=1)
        for n in range(60, 90):
            await log_search(conn, n, next_day + timedelta(minutes=n))
        # One request_id logged twice: ambiguous, never joined.
        await log_search(conn, 90, next_day, request_id="req-89")
        trained = await rk.train_collection(ctx, "cms_content", bundled)
        assert trained["status"] == "activated", trained
        others = await rk.train(ctx)  # the other collections: no eval set, collecting
        assert {r["status"] for r in others if r["collection"] != "cms_content"} == {
            "collecting_data"
        }

    history = rows(
        pg_url,
        "select notes, n_samples from rag_ml_models where kind = 'ranker' "
        "and collection = 'cms_content' order by id",
    )
    assert "the eval set is draft" in history[0][0]
    assert "60 feedback labels" in history[1][0] and "needs 100" in history[1][0]
    assert history[1][1] == 60 and history[2][1] == 120
    assert "no search judged on a later day" in history[2][0]
    ((metrics, rule, n),) = rows(
        pg_url,
        "select metrics, rule_metrics, n_samples from rag_ml_models "
        "where kind = 'ranker' and status = 'activated' and version = 'v4'",
    )
    assert n == 178 and metrics["searches"] == 89  # req-89 and its twin are left out
    held = metrics["held_out"]
    assert held["searches"] == 29 and held["ndcg@5"] == 1.0
    assert rule["held_out"]["ndcg@5"] < 0.7 and held["sign"]["better"] == 29
    assert metrics["features"] == list(rk.FEATURES)


async def test_training_runs_queue_and_run(
    pg_url: str, demo_kind: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /ml/run's queue (ml/runs.py) and the job that serves it: one waiting request at a time,
    a request waits while a run holds the lock, a requested run trains only its kinds, the weekly
    run is recorded too, and a run whose runner died is marked failed by the next."""
    from rag_api.ml import job, runs

    trained: list[str] = []

    async def demo(ctx: Any) -> list[dict[str, Any]]:
        trained.append("demo")
        return []

    async def other(ctx: Any) -> list[dict[str, Any]]:
        trained.append("other")
        if fail:
            raise RuntimeError("broken")
        return []

    fail = False
    monkeypatch.setattr(job, "TRAINERS", {"demo": demo, "other": other})
    monkeypatch.delenv("RAG_ML_TOKEN", raising=False)
    monkeypatch.setenv("HOSTNAME", "rag-ml-requests-abc")

    assert await job.run(None, pg_url, requested=True) == {
        "idle": "no run requested",
        "failed": [],
    }
    async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as conn:
        first, new = await runs.request(conn, "moks-cms", ["demo"])
        again, still_new = await runs.request(conn, "rag-admin", [])
        assert new and not still_new and again["id"] == first["id"] and again["kinds"] == ["demo"]
        async with await psycopg.AsyncConnection.connect(pg_url, autocommit=True) as busy:
            assert await runs.lock(busy, wait=False)  # a run in progress elsewhere
            waiting = await job.run(None, pg_url, requested=True)
            assert "in progress" in waiting["idle"] and trained == []
            await runs.unlock(busy)

    report = await job.run(None, pg_url, requested=True)
    assert trained == ["demo"] and report["run"] == {"id": first["id"], "requested_by": "moks-cms"}
    ((status, runner, summary),) = rows(
        pg_url, f"select status, runner, summary from rag_ml_runs where id = {int(first['id'])}"
    )
    assert status == "finished" and runner == "rag-ml-requests-abc"
    assert list(summary["trainers"]) == ["demo"]

    weekly = await job.run(None, pg_url)  # the CronJob rag-ml: every kind, recorded as schedule
    assert trained == ["demo", "demo", "other"] and weekly["run"]["requested_by"] == "schedule"

    with psycopg.connect(pg_url, autocommit=True) as conn:  # a runner that died mid-run
        conn.execute(
            "insert into rag_ml_runs (requested_by, status) values ('schedule', 'running')"
        )
    fail = True
    failed = await job.run(["other"], pg_url)
    assert failed["failed"] == ["other"] and failed["orphans_marked_failed"] == 1
    assert rows(pg_url, "select requested_by, status, error from rag_ml_runs order by id") == [
        ("moks-cms", "finished", None),
        ("schedule", "finished", None),
        ("schedule", "failed", "its runner stopped before finishing"),
        ("schedule", "failed", None),  # a trainer failed: its error is in the summary
    ]


def test_ml_run_endpoint(pg_url: str, fakes: dict[str, Any]) -> None:
    admin = {"Authorization": f"Bearer {TOKENS['rag-admin']}"}
    with build_client(make_settings(database_url=pg_url), fakes) as client:
        for _ in range(100):
            if client.app.state.records.migrated:
                break
            asyncio.run(asyncio.sleep(0.05))
        cms = {"Authorization": f"Bearer {TOKENS['moks-cms']}"}
        denied = client.post("/ml/run", headers=cms, json={})
        assert denied.status_code == 403 and '"ml"' in denied.json()["detail"]
        unknown = client.post("/ml/run", headers=admin, json={"kinds": ["nope"]})
        assert unknown.status_code == 422 and "unknown model kinds" in unknown.json()["detail"]

        queued = client.post("/ml/run", headers=admin, json={"kinds": ["router", "router"]})
        assert queued.status_code == 202 and queued.json()["queued"] is True
        run = queued.json()["run"]
        assert run["status"] == "requested" and run["kinds"] == ["router"]
        assert run["requested_by"] == "rag-admin"
        again = client.post("/ml/run", headers=admin, json={}).json()
        assert again["queued"] is False and again["run"]["id"] == run["id"]
        view = client.get("/ml/models", headers=admin).json()
        assert [r["id"] for r in view["runs"]] == [run["id"]]

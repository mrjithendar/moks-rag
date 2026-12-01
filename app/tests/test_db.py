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
    assert sorted([first, second]) == [[], ["0001_ml_data"]]  # the advisory lock serialises them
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
                key = sample.name + (
                    f"{{{sample.labels['collection']}}}" if "collection" in sample.labels else ""
                )
                out[key] = sample.value
        return out

    collector = db.EvalMetricsCollector(settings)
    assert scrape(collector) == {"rag_api_db_up": 1, "rag_eval_recall_at_3_floor{cms_content}": 0.8}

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
    got = scrape(collector)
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

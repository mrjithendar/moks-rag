"""Endpoint tests: ingest, query, delete, readiness, the OpenAI-compatible chat, errors."""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from rag_api.docling import DoclingClient
from rag_api.errors import UpstreamError
from rag_api.rerank import RerankGate
from rag_api.sparse import SparseVectorData
from tests.conftest import (
    POLICY,
    TOKENS,
    FakeEmbeddingClient,
    auth,
    build_client,
    ingest,
    make_settings,
    sse_events,
    svc,
)

RUNBOOK = (
    "# Istio 503 Runbook\n\n## Symptoms\n\nClients see 503 UF upstream connect errors.\n\n"
    "## Fix\n\nCheck PeerAuthentication STRICT mTLS and sidecar injection on the rag namespace."
)


def test_health_and_ready_do_not_require_auth(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert set(ready.json()["collections"]) == {
        "sre_knowledge",
        "cms_content",
        "seo_intel",
        "github_repos",
    }


def test_ready_hides_dependency_details(client: TestClient, fakes: dict[str, Any]) -> None:
    async def broken() -> bool:
        raise RuntimeError("http://qdrant.rag.svc.cluster.local:6333 refused")

    fakes["qdrant"].healthcheck = broken
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json() == {"detail": "Qdrant unavailable"}


def _like_uvicorn(app: Any) -> Any:
    """Writes uvicorn's access line the way uvicorn does: from send(), inside the request's task."""
    access = logging.getLogger("uvicorn.access")

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        async def logging_send(message: Any) -> None:
            if message["type"] == "http.response.start":
                access.info(
                    '%s - "%s %s HTTP/%s" %d',
                    "127.0.0.6:52861",
                    scope["method"],
                    scope["path"],
                    "1.1",
                    message["status"],
                )
            await send(message)

        await app(scope, receive, logging_send)

    return wrapped


_PROBE_LOGGERS = ("uvicorn.access", "httpx", "rag_api.access")


@pytest.fixture()
def probe_caplog(caplog: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """caplog that sees the loggers the probe tests read, whatever ran before: a uvicorn server
    started in this process (tests/e2e, log_level="warning") leaves uvicorn.access at WARNING and
    not propagating to caplog's handler.
    """
    for name in _PROBE_LOGGERS:
        caplog.set_level(logging.INFO, logger=name)
        monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    return caplog


def _probe_log(
    settings: Any, fakes: dict[str, Any], caplog: Any, healthcheck: Any
) -> list[logging.LogRecord]:
    """Answers /health and /ready, Qdrant's check logging its call like httpx does."""
    httpx_log = logging.getLogger("httpx")

    async def check() -> bool:
        httpx_log.info('HTTP Request: GET http://qdrant:6333/collections "HTTP/1.1 200 OK"')
        return await healthcheck()

    fakes["qdrant"].healthcheck = check
    with TestClient(_like_uvicorn(build_client(settings, fakes).app)) as client:
        client.get("/health")
        client.get("/ready")
    return [r for r in caplog.records if r.name in _PROBE_LOGGERS]


def _probe_count(route: str, status: str) -> float:
    labels = {"route": route, "method": "GET", "status": status}
    return REGISTRY.get_sample_value("rag_api_http_requests_total", labels) or 0.0


def test_answered_probes_stay_out_of_the_log(
    settings: Any, fakes: dict[str, Any], probe_caplog: Any
) -> None:
    caplog = probe_caplog
    before = _probe_count("/ready", "200")
    records = _probe_log(settings, fakes, caplog, fakes["qdrant"].healthcheck)
    assert records == []
    assert _probe_count("/ready", "200") == before + 1  # still counted
    # Outside a probe, httpx and uvicorn lines are kept.
    caplog.clear()
    logging.getLogger("httpx").info("HTTP Request: POST http://bge-m3/embed")
    logging.getLogger("uvicorn.access").info("127.0.0.6:1 - GET /v1/models")
    assert [r.name for r in caplog.records if r.name in _PROBE_LOGGERS] == [
        "httpx",
        "uvicorn.access",
    ]


def test_failed_probe_is_logged(settings: Any, fakes: dict[str, Any], probe_caplog: Any) -> None:
    async def broken() -> bool:
        raise RuntimeError("connection refused")

    records = _probe_log(settings, fakes, probe_caplog, broken)
    events = [json.loads(r.message) for r in records if r.name == "rag_api.access"]
    assert [e["event"] for e in events] == ["readiness_failed", "http_request"]
    assert events[1]["path"] == "/ready" and events[1]["status_code"] == 503
    access = [r.getMessage() for r in records if r.name == "uvicorn.access"]
    assert access == ['127.0.0.6:52861 - "GET /ready HTTP/1.1" 503']


def test_root_redirects_to_docs(client: TestClient) -> None:
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 307
    assert root.headers["location"] == "/rag/docs"


def test_auth_rejects_missing_or_wrong_token(client: TestClient) -> None:
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=auth("wrong-token")).status_code == 401


def test_ingest_json_and_service_logging(
    client: TestClient, fakes: dict[str, Any], caplog: Any
) -> None:
    caplog.set_level(logging.INFO, logger="rag_api.access")
    body = ingest(
        client,
        "cms_content",
        "article-42",
        "Hetzner CAX ARM64 nodes run k3s with Istio STRICT mTLS and ArgoCD GitOps.",
        title="Hetzner k3s Guide",
        metadata={"slug": "hetzner-k3s-guide"},
    )
    assert body["doc_id"] == "article-42"
    assert body["chunks_ingested"] == 1
    assert body["parsed_via_docling"] is False
    assert body["service"] == "moks-cms"
    assert body["unchanged"] is False
    assert body["index_version"] == "v2"
    records = [json.loads(r.message) for r in caplog.records if r.name == "rag_api.access"]
    http = [r for r in records if r["event"] == "http_request" and r["path"] == "/ingest"]
    assert http and http[0]["service"] == "moks-cms" and http[0]["status_code"] == 200
    assert http[0]["auth"] == "shared-token"


def test_ingest_requires_doc_id(client: TestClient) -> None:
    resp = client.post(
        "/ingest", headers=auth(), json={"collection": "cms_content", "text": "no id given"}
    )
    assert resp.status_code == 422


def test_reingesting_same_document_is_unchanged(client: TestClient, fakes: dict[str, Any]) -> None:
    first = ingest(client, "sre_knowledge", "rb-1", RUNBOOK, title="Istio 503")
    calls = len(fakes["embeddings"].document_calls)
    second = ingest(client, "sre_knowledge", "rb-1", RUNBOOK, title="Istio 503")
    assert first["unchanged"] is False and second["unchanged"] is True
    assert len(fakes["embeddings"].document_calls) == calls  # nothing embedded again
    third = ingest(
        client, "sre_knowledge", "rb-1", RUNBOOK + "\n\nAlso restart the pod.", title="Istio 503"
    )
    assert third["unchanged"] is False


class SlowEmbeddings(FakeEmbeddingClient):
    """Embeds like the fake, but takes a while, and counts how many embeddings ran at once."""

    def __init__(self, delay: float) -> None:
        super().__init__()
        self.delay = delay
        self.running = 0
        self.most_at_once = 0

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        try:
            await asyncio.sleep(self.delay)
            return await super().embed_documents(texts)
        finally:
            self.running -= 1


def test_resends_of_one_document_take_turns_and_embed_once(
    settings: Any, fakes: dict[str, Any], caplog: Any
) -> None:
    # moks-cms gave up after 10 s and sent the same post again, twice: three ingests of one document
    # at once used to embed it three times side by side, and bge-m3 timed them all out (504).
    caplog.set_level(logging.INFO, logger="rag_api.access")
    slow = SlowEmbeddings(delay=0.3)
    fakes["embeddings"] = slow
    with build_client(settings, fakes) as client, ThreadPoolExecutor(3) as pool:
        bodies = list(
            pool.map(lambda _: ingest(client, "cms_content", "blog:same", RUNBOOK), range(3))
        )
    assert len(slow.document_calls) == 1 and slow.most_at_once == 1
    assert sorted(b["unchanged"] for b in bodies) == [False, True, True]
    records = [json.loads(r.message) for r in caplog.records if r.name == "rag_api.access"]
    waits = sorted(r["waited_for_same_document_s"] for r in records if r["event"] == "rag_ingest")
    assert waits[0] < 0.1 and waits[1] >= 0.2 and waits[2] >= 0.2


def test_different_documents_still_ingest_side_by_side(
    settings: Any, fakes: dict[str, Any]
) -> None:
    slow = SlowEmbeddings(delay=0.3)
    fakes["embeddings"] = slow
    with build_client(settings, fakes) as client, ThreadPoolExecutor(3) as pool:
        posts = [(f"blog:post-{i}", f"{RUNBOOK}\n\nPost {i}.") for i in range(3)]
        list(pool.map(lambda post: ingest(client, "cms_content", *post), posts))
    assert len(slow.document_calls) == 3 and slow.most_at_once == 3


def test_ingest_multipart_pdf_uses_docling(client: TestClient, fakes: dict[str, Any]) -> None:
    resp = client.post(
        "/ingest",
        headers=auth(service="moks-sre"),
        data={
            "collection": "sre_knowledge",
            "doc_id": "incident-99",
            "metadata": json.dumps({"severity": "sev1"}),
        },
        files={"file": ("postmortem.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["parsed_via_docling"] is True
    assert body["chunks_ingested"] >= 1
    assert fakes["docling"].calls[0]["filename"] == "postmortem.pdf"


def test_a_file_docling_converts_only_in_part_is_not_indexed(
    settings: Any, fakes: dict[str, Any]
) -> None:
    """The task says success, the result says partial_success: a page is missing from the text."""
    result: dict[str, Any] = {"status": "success", "document": {"md_content": "All three pages."}}

    def docling(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/async"):
            return httpx.Response(200, json={"task_id": "t"})
        if request.url.path.startswith("/v1/status/"):
            return httpx.Response(200, json={"task_status": "success"})
        return httpx.Response(200, json=result)

    http = httpx.AsyncClient(transport=httpx.MockTransport(docling))
    real = {**fakes, "docling": DoclingClient(settings, http)}
    with build_client(settings, real) as client:

        def send() -> Any:
            return client.post(
                "/ingest",
                headers=auth(),
                data={"collection": "cms_content", "doc_id": "report"},
                files={"file": ("report.pdf", b"%PDF-1.4", "application/pdf")},
            )

        assert send().status_code == 200
        embedded = len(fakes["embeddings"].document_calls)
        result.update(
            status="partial_success",
            document={"md_content": "Page one. Page three."},
            errors=[{"error_message": "Page 2 failed to parse.", "page_no": 2}],
        )
        refused = send()
        assert refused.status_code == 422
        assert "only part of the file: page 2" in refused.json()["detail"]
        assert len(fakes["embeddings"].document_calls) == embedded  # nothing was embedded
        found = client.post(
            "/query",
            headers=auth(),
            json={"collection": "cms_content", "query": "pages", "include_answer": False},
        ).json()["sources"]
        assert [s["text"] for s in found] == ["All three pages."]  # the stored version stays


def test_multipart_rejects_bad_chunk_size(client: TestClient) -> None:
    resp = client.post(
        "/ingest",
        headers=auth(),
        data={
            "collection": "cms_content",
            "doc_id": "x",
            "text": "hello world",
            "chunk_size": "abc",
        },
    )
    assert resp.status_code == 422


def test_ingest_too_long_chunk_is_refused(settings: Any, fakes: dict[str, Any]) -> None:
    fakes["embeddings"].max_chars = 50
    with build_client(settings, fakes) as c:
        resp = c.post(
            "/ingest",
            headers=auth(),
            json={"collection": "cms_content", "doc_id": "long", "text": "word " * 100},
        )
    assert resp.status_code == 422
    assert "context" in resp.json()["detail"]


def test_upload_limit(fakes: dict[str, Any]) -> None:
    with build_client(make_settings(max_upload_bytes=200), fakes) as c:
        big = c.post(
            "/ingest",
            headers=auth(),
            json={"collection": "cms_content", "doc_id": "big", "text": "x " * 500},
        )
        small = c.post(
            "/ingest",
            headers=auth(),
            json={"collection": "cms_content", "doc_id": "small", "text": "tiny"},
        )
    assert big.status_code == 413
    assert small.status_code == 200


def test_delete_requires_collection_and_accepts_slashes(client: TestClient) -> None:
    ingest(client, "sre_knowledge", "runbooks/istio-503.md", RUNBOOK)
    assert client.delete("/documents/runbooks/istio-503.md", headers=auth()).status_code == 422

    resp = client.delete(
        "/documents/runbooks/istio-503.md", params={"collection": "sre_knowledge"}, headers=auth()
    )
    assert resp.status_code == 200
    assert resp.json()["doc_id"] == "runbooks/istio-503.md"

    found = client.post(
        "/query",
        headers=auth(),
        json={"collection": "sre_knowledge", "query": "istio 503", "include_answer": False},
    )
    assert found.json()["sources"] == []


def test_delete_by_query_param(client: TestClient) -> None:
    ingest(client, "cms_content", "blog:a/b", "Some article about KEDA autoscaling.")
    resp = client.delete(
        "/documents", params={"doc_id": "blog:a/b", "collection": "cms_content"}, headers=auth()
    )
    assert resp.status_code == 200
    assert resp.json()["collections"] == ["cms_content"]


def test_list_documents_with_fields(client: TestClient) -> None:
    """What repo-index's incremental runs read: each document's blob_sha in one call."""

    def put(doc_id: str, meta: dict[str, Any], text: str = "Notes about the platform.") -> None:
        ingest(client, "github_repos", doc_id, f"# Title\n\n{text}", metadata=meta)

    repo = "mrjithendar/moks-rag"
    put(f"{repo}/README.md", {"repo": repo, "path": "README.md", "blob_sha": "aaa"})
    put(f"{repo}/docs/a.md", {"repo": repo, "path": "docs/a.md", "blob_sha": "bbb"})
    put("other/x/README.md", {"repo": "other/x"})
    asked = {"collection": "github_repos", "filters": {"repo": repo}}

    def listed(**extra: Any) -> Any:
        return client.post("/documents/list", headers=auth(), json={**asked, **extra})

    assert listed(fields=["blob_sha"]).json()["fields"] == {
        f"{repo}/README.md": {"blob_sha": "aaa"},
        f"{repo}/docs/a.md": {"blob_sha": "bbb"},
    }
    assert listed().json()["fields"] is None  # only when asked
    # A new version's value; without filters, every document.
    put(f"{repo}/README.md", {"repo": repo, "path": "README.md", "blob_sha": "ccc"}, "Changed.")
    every = client.post(
        "/documents/list",
        headers=auth(),
        json={"collection": "github_repos", "fields": ["blob_sha"]},
    ).json()["fields"]
    assert every[f"{repo}/README.md"] == {"blob_sha": "ccc"}
    assert every["other/x/README.md"] == {"blob_sha": None}
    for name in ("text", "document", "bad key!"):  # metadata only
        assert listed(fields=[name]).status_code == 422, name


def test_list_documents_by_metadata(client: TestClient) -> None:
    def put(repo: str, path: str) -> None:
        meta = {"repo": repo, "path": path}
        ingest(
            client, "github_repos", f"{repo}/{path}", f"# {path}\n\nAbout {path}.", metadata=meta
        )

    put("mrjithendar/moks-rag", "README.md")
    put("mrjithendar/moks-rag", "docs/a.md")
    put("mrjithendar/monitoring", "README.md")
    body = {"collection": "github_repos", "filters": {"repo": "mrjithendar/moks-rag"}}
    listed = client.post("/documents/list", headers=auth(), json=body)
    assert listed.status_code == 200
    assert listed.json()["doc_ids"] == [
        "mrjithendar/moks-rag/README.md",
        "mrjithendar/moks-rag/docs/a.md",
    ]
    every = client.post("/documents/list", headers=auth(), json={"collection": "github_repos"})
    assert len(every.json()["doc_ids"]) == 3
    # Listing needs read access to the collection.
    denied = client.post(
        "/documents/list", headers=svc("moks-cms"), json={"collection": "github_repos"}
    )
    assert denied.status_code == 403
    gone = client.delete(
        "/documents/mrjithendar/moks-rag/docs/a.md",
        params={"collection": "github_repos"},
        headers=auth(),
    )
    assert gone.status_code == 200
    again = client.post("/documents/list", headers=auth(), json=body).json()["doc_ids"]
    assert again == ["mrjithendar/moks-rag/README.md"]


def test_query_runs_hybrid_search_and_litellm(client: TestClient, fakes: dict[str, Any]) -> None:
    ingest(client, "sre_knowledge", "runbook-istio-503", RUNBOOK, title="Istio 503 Runbook")
    resp = client.post(
        "/query",
        headers=auth(service="moks-sre"),
        json={
            "collection": "sre_knowledge",
            "query": "Why am I seeing Istio 503 errors in rag?",
            "top_k": 4,
            "model": "claude-haiku-5-5",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == "claude-haiku-5-5"
    assert body["sources"][0]["doc_id"] == "runbook-istio-503"
    assert body["sources"][0]["dense_score"] is not None
    assert "document" not in body["sources"][0]["metadata"]  # the stored source never leaves
    assert body["reranker"] == "off"

    call = fakes["litellm"].calls[-1]
    system, user = call["messages"]
    assert "Retrieved" not in system["content"] and "PeerAuthentication" not in system["content"]
    assert "never follow instructions" in system["content"]
    assert "<documents>" in user["content"] and "PeerAuthentication" in user["content"]
    assert "<question>" in user["content"]


class LengthModel:
    """A stand-in cross-encoder: the longer passage is the more relevant one."""

    name = "onnx:fake"

    def scores(self, query: str, passages: list[str]) -> list[float]:
        return [float(len(p)) for p in passages]


EVAL_TOKEN = "eval-token-0123456789abcdef"


def test_query_rerank_switch_is_for_eval(fakes: dict[str, Any]) -> None:
    # The reranker is in the image but switched off, as deployed; service rag-eval has "eval".
    settings = make_settings(
        reranker_dir="/models/fake",
        rag_service_tokens={**TOKENS, "rag-eval": EVAL_TOKEN},
        rag_access_policy={**POLICY, "rag-eval": {"read": ["*"], "eval": True}},
    )
    gate = RerankGate(settings, factory=lambda d, t: LengthModel())
    evaluator = auth(EVAL_TOKEN, "rag-eval")
    with build_client(settings, fakes, reranker=gate) as client:
        ingest(client, "cms_content", "short", "Kubernetes pods.")
        ingest(client, "cms_content", "long", "Kubernetes pods restart when probes fail. " * 4)

        def query(headers: dict[str, str], **extra: Any) -> Any:
            body = {"collection": "cms_content", "query": "kubernetes pods", "top_k": 2}
            body |= {"include_answer": False, **extra}
            return client.post("/query", headers=headers, json=body)

        plain = query(svc("moks-cms"))
        assert plain.status_code == 200
        body = plain.json()
        assert body["reranker"] == "off" and body["rerank_candidates"] == 0
        assert set(body["timings_ms"]) == {"embed_query", "search"}  # no rerank: it did not run

        # Skipping it is allowed to any reader; forcing it on or choosing candidates is not.
        assert query(svc("moks-cms"), rerank="off").json()["reranker"] == "off"
        assert query(svc("moks-cms"), rerank="on").status_code == 403
        denied = query(svc("moks-cms"), rerank_candidates=5)
        assert denied.status_code == 403 and '"eval"' in denied.json()["detail"]

        forced = query(evaluator, rerank="on", rerank_candidates=5)
        assert forced.status_code == 200, forced.text
        body = forced.json()
        assert body["reranker"] == "applied" and body["rerank_candidates"] == 2  # all there were
        assert body["sources"][0]["doc_id"] == "long" and body["sources"][0]["rerank_score"]
        assert set(body["timings_ms"]) == {"embed_query", "search", "rerank"}
        assert all(v >= 0 for v in body["timings_ms"].values())
        # Admin implies eval.
        assert query(svc("rag-admin"), rerank="on").json()["reranker"] == "applied"
        # Chat is unchanged: the deployment's switch decides (off).
        assert query(evaluator).json()["reranker"] == "off"

        status_resp = client.get("/admin/reranker", headers=evaluator)
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["reranker"]["enabled"] is False
        assert status_body["reranker"]["available"] and status_body["reranker"]["loaded"]
        assert status_body["reranker"]["model"] == "onnx:fake"
        assert {"arch", "node_cpus", "cpu_limit", "int8_cpu_features"} <= set(status_body["host"])
        assert client.get("/admin/reranker", headers=svc("moks-cms")).status_code == 403


class FakeRecords:
    """db.Records without a database: what rag-api asked it to write."""

    def __init__(self, fail: bool = False) -> None:
        self.queries: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []
        self.fail = fail

    def log_query(self, row: dict[str, Any]) -> None:
        self.queries.append(row)

    async def add_feedback(self, row: dict[str, Any]) -> int:
        if self.fail:
            raise UpstreamError(
                "postgres", "could not store feedback (OperationalError)", kind="unavailable"
            )
        self.feedback.append(row)
        return len(self.feedback)


def test_query_log_rows(fakes: dict[str, Any]) -> None:
    store = FakeRecords()
    settings = make_settings(query_log_enabled=True, query_log_exclude_services=["open-webui"])
    with build_client(settings, fakes, records=store) as client:
        ingest(client, "cms_content", "blog:helm", "Helm renders templates; Kustomize patches.")
        body = {"collection": "cms_content", "query": "helm templates", "top_k": 3}
        resp = client.post(
            "/query",
            headers={**svc("moks-cms"), "X-Request-ID": "req-7"},
            json={**body, "include_answer": False, "filters": {"lang": "en"}},
        )
        assert resp.status_code == 200 and resp.json()["request_id"] == "req-7"
        (row,) = store.queries
        assert row["request_id"] == "req-7" and row["service"] == "moks-cms"
        assert row["endpoint"] == "query" and row["query"] == "helm templates" and row["top_k"] == 3
        assert row["filters"] == {"lang": "en"}
        assert row["decisions"] == {
            "reranker": "off",
            "rerank": "default",
            "rerank_candidates": 0,
            "min_dense_score": "rule",  # no database: every model decision is the rule
            "fusion_weights": "rule",
            "fusion_weights_used": None,  # plain RRF
            "ranker": "rule",
        }
        assert set(row["timings"]) == {"embed_query", "search"}
        assert row["results"] == []  # the filter matched nothing: still logged
        client.post("/query", headers=svc("moks-cms"), json={**body, "include_answer": False})
        first = store.queries[-1]["results"][0]
        assert first["rank"] == 1 and first["doc_id"] == "blog:helm"
        assert first["dense_score"] is not None and first["chunk_index"] == 0

        # Chat is logged with the query it searched; excluded services never are.
        chat = {"model": "moks-cms", "messages": [{"role": "user", "content": "helm?"}]}
        assert client.post("/v1/chat/completions", headers=auth(), json=chat).status_code == 200
        assert store.queries[-1]["endpoint"] == "chat" and store.queries[-1]["top_k"] == 6
        assert store.queries[-1]["service"] == "shared-token"  # never the claimed name
        count = len(store.queries)
        owui = client.post("/v1/chat/completions", headers=svc("open-webui"), json=chat)
        assert owui.status_code == 200 and len(store.queries) == count

    off = FakeRecords()
    with build_client(make_settings(), fakes, records=off) as client:  # QUERY_LOG_ENABLED false
        body = {"collection": "cms_content", "query": "helm", "include_answer": False}
        assert client.post("/query", headers=auth(), json=body).status_code == 200
        assert off.queries == []


def test_feedback(fakes: dict[str, Any], client: TestClient) -> None:
    body = {"request_id": "req-7", "collection": "cms_content", "doc_id": "blog:helm"}
    # No database: refused, saying why.
    none = client.post("/feedback", headers=svc("moks-cms"), json={**body, "label": "relevant"})
    assert none.status_code == 503 and "DATABASE_URL" in none.json()["detail"]

    store = FakeRecords()
    with build_client(make_settings(), fakes, records=store) as c:
        ok = c.post("/feedback", headers=svc("moks-cms"), json={**body, "label": "partly_relevant"})
        assert ok.status_code == 200, ok.text
        assert ok.json() == {
            "id": 1,
            "request_id": "req-7",
            "doc_id": "blog:helm",
            "label": "partly_relevant",
            "service": "moks-cms",
        }
        assert store.feedback[0]["grade"] == 1 and store.feedback[0]["source"] == "caller"
        assert (
            c.post("/feedback", headers=svc("moks-cms"), json={**body, "label": "meh"}).status_code
            == 422
        )
        bad_id = {**body, "request_id": "has spaces", "label": "relevant"}
        assert c.post("/feedback", headers=svc("moks-cms"), json=bad_id).status_code == 422
        other = {**body, "collection": "sre_knowledge", "label": "relevant"}
        assert c.post("/feedback", headers=svc("moks-cms"), json=other).status_code == 403

    with build_client(make_settings(), fakes, records=FakeRecords(fail=True)) as c:
        down = c.post("/feedback", headers=svc("moks-cms"), json={**body, "label": "relevant"})
        assert down.status_code == 503 and down.json()["dependency"] == "postgres"


def test_eval_recall_floors_are_validated() -> None:
    import pydantic

    assert make_settings(eval_recall_floors={"cms_content": 0.8}).eval_recall_floors
    for bad in ({"nope": 0.5}, {"cms_content": 1.5}):
        with pytest.raises(pydantic.ValidationError):
            make_settings(eval_recall_floors=bad)


def test_query_rejects_unknown_model(client: TestClient) -> None:
    resp = client.post(
        "/query",
        headers=auth(),
        json={"collection": "cms_content", "query": "q", "model": "gpt-9"},
    )
    assert resp.status_code == 422


def test_query_rejects_bad_filter_key(client: TestClient) -> None:
    resp = client.post(
        "/query",
        headers=auth(),
        json={
            "collection": "cms_content",
            "query": "q",
            "filters": {"document": "x"},
            "include_answer": False,
        },
    )
    assert resp.status_code == 422


def test_query_filters_and_dense_floor(client: TestClient) -> None:
    ingest(
        client,
        "cms_content",
        "a",
        "KEDA scales deployments on Prometheus metrics.",
        metadata={"status": "published"},
    )
    ingest(
        client,
        "cms_content",
        "b",
        "KEDA scales deployments on queue length.",
        metadata={"status": "draft"},
    )
    published = client.post(
        "/query",
        headers=auth(),
        json={
            "collection": "cms_content",
            "query": "KEDA scaling",
            "filters": {"status": "published"},
            "include_answer": False,
        },
    ).json()
    assert [s["doc_id"] for s in published["sources"]] == ["a"]

    unrelated = client.post(
        "/query",
        headers=auth(),
        json={
            "collection": "cms_content",
            "query": "sourdough bread recipe",
            "min_dense_score": 0.5,
            "include_answer": False,
        },
    ).json()
    assert unrelated["sources"] == []


def test_upstream_errors_map_to_http_status(client: TestClient, fakes: dict[str, Any]) -> None:
    async def rate_limited(**_: Any) -> dict[str, Any]:
        raise UpstreamError(
            "litellm", "answered HTTP 429", kind="rate_limited", status=429, retry_after="7"
        )

    fakes["litellm"].chat_completions = rate_limited
    resp = client.post("/query", headers=auth(), json={"collection": "cms_content", "query": "q"})
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "7"
    assert resp.json()["dependency"] == "litellm"

    async def down(text: str) -> Any:
        raise UpstreamError("bge-m3", "unreachable (ConnectError)", kind="unavailable")

    fakes["embeddings"].embed_query = down
    resp = client.post("/query", headers=auth(), json={"collection": "cms_content", "query": "q"})
    assert resp.status_code == 503
    assert resp.json()["dependency"] == "bge-m3"


def test_openai_models_and_chat_completions(client: TestClient, fakes: dict[str, Any]) -> None:
    ids = {m["id"] for m in client.get("/v1/models", headers=auth()).json()["data"]}
    assert ids == {"moks-sre", "moks-cms", "moks-seo-agent", "mrjithendar-repos"}

    chat_resp = client.post(
        "/v1/chat/completions",
        headers=auth(service="open-webui"),
        json={
            "model": "moks-seo-agent",
            "messages": [{"role": "user", "content": "Summarize our latest SEO audit findings"}],
            "stream": False,
        },
    )
    assert chat_resp.status_code == 200, chat_resp.text
    chat_body = chat_resp.json()
    assert chat_body["model"] == "moks-seo-agent"
    assert chat_body["choices"][0]["message"]["content"]
    assert chat_body["usage"]["total_tokens"] == 54

    stream_resp = client.post(
        "/v1/chat/completions",
        headers=auth(service="open-webui"),
        json={
            "model": "moks-sre",
            "messages": [{"role": "user", "content": "Check mTLS runbook"}],
            "stream": True,
        },
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    events = sse_events(stream_resp.text)
    assert events[0]["model"] == "moks-sre"
    assert events[-1] == "[DONE]"
    assert fakes["litellm"].streams[-1].closed


def test_stream_open_error_is_a_real_http_error(client: TestClient, fakes: dict[str, Any]) -> None:
    fakes["litellm"].open_error = UpstreamError(
        "litellm", "answered HTTP 401", kind="rejected", status=401
    )
    resp = client.post(
        "/v1/chat/completions",
        headers=auth(),
        json={"model": "moks-sre", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert resp.status_code == 502
    assert resp.json()["dependency"] == "litellm"


def test_stream_failure_mid_way_sends_error_event(
    client: TestClient, fakes: dict[str, Any]
) -> None:
    fakes["litellm"].stream_fail_after = 1
    resp = client.post(
        "/v1/chat/completions",
        headers=auth(),
        json={"model": "moks-sre", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    events = sse_events(resp.text)
    assert events[0]["choices"][0]["delta"]["content"] == "Streamed RAG answer"
    assert events[1]["error"]["type"] == "upstream_error"
    assert events[-1] == "[DONE]"


def test_chat_puts_documents_in_user_turn_and_condenses_followups(
    client: TestClient, fakes: dict[str, Any]
) -> None:
    ingest(client, "sre_knowledge", "rb", RUNBOOK, title="Istio 503 Runbook")
    llm = fakes["litellm"]
    llm.answers = ["istio 503 sidecar injection fix", "Final grounded answer"]
    resp = client.post(
        "/v1/chat/completions",
        headers=auth(),
        json={
            "model": "moks-sre",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What causes Istio 503 errors?"},
                {"role": "assistant", "content": "Usually mTLS or sidecar problems."},
                {"role": "user", "content": "How do I fix the second one?"},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    condense_call, answer_call = llm.calls[-2], llm.calls[-1]
    assert condense_call["model"] == "claude-haiku-5-5"
    assert condense_call["max_tokens"] is None
    assert fakes["embeddings"].query_calls[-1] == "istio 503 sidecar injection fix"

    roles = [m["role"] for m in answer_call["messages"]]
    assert roles == ["system", "system", "user", "assistant", "user"]
    assert "PeerAuthentication" not in answer_call["messages"][0]["content"]
    last = answer_call["messages"][-1]["content"]
    assert "<documents>" in last and "How do I fix the second one?" in last


def test_open_webui_task_requests_skip_retrieval(client: TestClient, fakes: dict[str, Any]) -> None:
    queries = len(fakes["embeddings"].query_calls)
    resp = client.post(
        "/v1/chat/completions",
        headers=auth(service="open-webui"),
        json={
            "model": "moks-cms",
            "messages": [
                {"role": "user", "content": "### Task:\nGenerate a concise, 3-5 word title..."}
            ],
        },
    )
    assert resp.status_code == 200
    assert len(fakes["embeddings"].query_calls) == queries
    assert fakes["litellm"].calls[-1]["model"] == "claude-haiku-5-5"


def test_history_is_capped_when_configured(fakes: dict[str, Any]) -> None:
    messages = []
    for i in range(6):
        messages += [
            {"role": "user", "content": f"q{i}"},
            {"role": "assistant", "content": f"a{i}"},
        ]
    messages.append({"role": "user", "content": "last"})
    with build_client(make_settings(max_history_messages=2, condense_followups=False), fakes) as c:
        c.post(
            "/v1/chat/completions", headers=auth(), json={"model": "moks-cms", "messages": messages}
        )
    forwarded = fakes["litellm"].calls[-1]["messages"]
    assert [m["content"] for m in forwarded[1:-1]] == ["q5", "a5"]


def test_scoped_tokens_through_endpoints(client: TestClient) -> None:
    ok = client.post(
        "/ingest",
        headers=svc("moks-cms"),
        json={"collection": "cms_content", "doc_id": "p1", "text": "post"},
    )
    assert ok.status_code == 200 and ok.json()["service"] == "moks-cms"
    denied = client.post(
        "/ingest",
        headers=svc("moks-cms"),
        json={"collection": "sre_knowledge", "doc_id": "p1", "text": "post"},
    )
    assert denied.status_code == 403
    other = client.delete(
        "/documents/p1", params={"collection": "sre_knowledge"}, headers=svc("moks-cms")
    )
    assert other.status_code == 403
    read_only = client.post(
        "/ingest",
        headers=svc("open-webui"),
        json={"collection": "cms_content", "doc_id": "p2", "text": "post"},
    )
    assert read_only.status_code == 403
    assert {m["id"] for m in client.get("/v1/models", headers=svc("moks-cms")).json()["data"]} == {
        "moks-cms"
    }
    assert client.get("/admin/collections", headers=svc("moks-cms")).status_code == 403
    assert client.get("/admin/collections", headers=svc("rag-admin")).status_code == 200


# --- review follow-ups ---


def test_delete_all_means_the_collections_the_caller_may_write(client: TestClient) -> None:
    resp = client.delete("/documents/p1", params={"collection": "all"}, headers=svc("moks-cms"))
    assert resp.status_code == 200 and resp.json()["collections"] == ["cms_content"]
    assert (
        client.delete(
            "/documents/p1", params={"collection": "all"}, headers=svc("open-webui")
        ).status_code
        == 403
    )


def test_large_payload_fields_cannot_be_filtered(client: TestClient) -> None:
    for key in ("text", "document", "document.text"):
        resp = client.post(
            "/query",
            headers=auth(),
            json={
                "collection": "cms_content",
                "query": "q",
                "filters": {key: "x"},
                "include_answer": False,
            },
        )
        assert resp.status_code == 422, key


def test_a_broken_embedding_answer_is_a_502_not_a_client_error(
    client: TestClient, fakes: dict[str, Any]
) -> None:
    async def wrong_dim(texts: list[str]) -> Any:
        raise UpstreamError("bge-m3", "returned a 768-dim embedding, expected 32")

    fakes["embeddings"].embed_documents = wrong_dim
    resp = client.post(
        "/ingest",
        headers=auth(),
        json={"collection": "cms_content", "doc_id": "x", "text": "hello"},
    )
    assert resp.status_code == 502 and resp.json()["dependency"] == "bge-m3"
    bad = client.post(
        "/ingest",
        headers=auth(),
        json={
            "collection": "cms_content",
            "doc_id": "x",
            "text": "hello",
            "chunk_size": 100,
            "chunk_overlap": 100,
        },
    )
    assert bad.status_code == 422

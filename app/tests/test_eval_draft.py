"""Eval-set drafts (docs/ML.md "Eval sets"): what the fast model is asked and how its reply is read
(drafting.py), the passage a draft starts from (QdrantStore.passage), POST /eval/draft, and the
drafting CLI (eval_draft.py) end to end against rag-api with a fake LiteLLM."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from rag_api import drafting, eval_draft
from rag_api.eval import load_questions
from rag_api.indexer import Indexer
from rag_api.ml.evalset import unusable
from rag_api.store import QdrantStore
from tests.conftest import (
    POLICY,
    TOKENS,
    FakeEmbeddingClient,
    auth,
    build_client,
    ingest,
    make_settings,
    svc,
)
from tests.test_api import EVAL_TOKEN
from tests.test_store import doc

EVAL = {
    "rag_service_tokens": {**TOKENS, "rag-eval": EVAL_TOKEN},
    "rag_access_policy": {**POLICY, "rag-eval": {"read": ["*"], "eval": True}},
}
EVALUATOR = auth(EVAL_TOKEN, "rag-eval")


def reply(*questions: dict[str, str]) -> str:
    return json.dumps({"questions": list(questions)})


# --- drafting.py -------------------------------------------------------------------------------


def test_parse_reads_the_json_asked_for() -> None:
    q = {"question": "How do I roll back a Helm release?", "type": "how-to"}
    assert drafting.parse(reply(q), "answerable", 1) == [q]
    fenced = f"```json\n{reply(q, q)}\n```"
    assert drafting.parse(fenced, "answerable", 1) == [q]  # at most `count`
    # No-answer questions are no-answer whatever the model says.
    assert drafting.parse(reply({"question": "Kafka on Windows?"}), "no-answer", 3) == [
        {"question": "Kafka on Windows?", "type": "no-answer"}
    ]
    for bad in (
        "Sure! Here are some questions.",
        '{"questions": []}',
        reply({"question": "", "type": "concept"}),
        reply({"question": "What is Helm?", "type": "opinion"}),
        "{not json}",
    ):
        with pytest.raises(ValueError):
            drafting.parse(bad, "answerable", 1)


def test_prompts_carry_the_passage_or_the_listing() -> None:
    messages = drafting.answerable_messages(
        "cms_content", "blog:helm", "Rollbacks", "helm rollback <release> <revision>", 1
    )
    user = messages[-1]["content"]
    assert "blog:helm › Rollbacks" in user and "helm rollback <release> <revision>" in user
    assert "MOKS CMS Content Knowledge Base" in user  # the collection's description
    listing = drafting.no_answer_messages("cms_content", ["blog:a", "blog:b"], 4)[-1]["content"]
    assert "blog:a\nblog:b" in listing and "Write 4 question(s)" in listing


# --- the passage ---------------------------------------------------------------------------------

LONG = "\n\n".join(f"## Part {i}\n\nParagraph {i} " + "words " * 60 for i in range(6))


async def test_passage_is_chosen_without_randomness(qdrant: AsyncQdrantClient) -> None:
    settings = make_settings(chunk_size=400, chunk_overlap=0)
    store = QdrantStore(settings, client=qdrant)
    await store.ensure_collections()
    indexer = Indexer(settings, store, FakeEmbeddingClient())
    await indexer.ingest(doc("guide", LONG, collection="cms_content"))

    first = await store.passage("cms_content", "guide")
    assert first is not None and first.chunk_count > 2 and first.text
    again = await store.passage("cms_content", "guide")
    assert again is not None and again.chunk_index == first.chunk_index  # same doc, same chunk
    picks = [await store.passage("cms_content", "guide", pick=p) for p in range(first.chunk_count)]
    indexes = [p.chunk_index for p in picks if p is not None]
    assert sorted(indexes) == list(range(first.chunk_count))  # each chunk once, then it wraps
    wrapped = await store.passage("cms_content", "guide", pick=first.chunk_count)
    assert wrapped is not None and wrapped.chunk_index == first.chunk_index

    # Only the newest version counts.
    await indexer.ingest(doc("guide", "Short replacement text.", collection="cms_content"))
    newest = await store.passage("cms_content", "guide", pick=3)
    assert newest is not None and newest.chunk_count == 1 and "replacement" in newest.text
    assert await store.passage("cms_content", "missing") is None


# --- POST /eval/draft ----------------------------------------------------------------------------


def test_draft_endpoint(fakes: dict[str, Any]) -> None:
    llm = fakes["litellm"]
    with build_client(make_settings(**EVAL), fakes) as client:
        ingest(client, "cms_content", "blog:helm", "Helm renders templates; helm rollback undoes")
        ingest(client, "cms_content", "blog:kafka", "Kafka partitions and consumer groups")
        body = {"collection": "cms_content", "kind": "answerable", "doc_id": "blog:helm"}

        denied = client.post("/eval/draft", headers=svc("moks-cms"), json=body)
        assert denied.status_code == 403 and '"eval"' in denied.json()["detail"]

        llm.answers = [reply({"question": "How do I undo a Helm upgrade?", "type": "how-to"})]
        resp = client.post("/eval/draft", headers=EVALUATOR, json=body)
        assert resp.status_code == 200, resp.text
        drafted = resp.json()
        assert drafted["questions"] == [
            {"question": "How do I undo a Helm upgrade?", "type": "how-to"}
        ]
        assert drafted["doc_id"] == "blog:helm" and drafted["chunk_count"] == 1
        assert drafted["model"] == "claude-haiku-5-5"  # FAST_LLM_MODEL
        call = llm.calls[-1]
        assert call["model"] == "claude-haiku-5-5" and "helm rollback undoes" in str(call)

        llm.answers = [reply({"question": "How do I run Kafka on Windows?"})]
        no_answer = client.post(
            "/eval/draft",
            headers=EVALUATOR,
            json={"collection": "cms_content", "kind": "no-answer", "count": 2},
        ).json()
        assert no_answer["documents"] == 2 and no_answer["questions"][0]["type"] == "no-answer"
        assert "blog:helm\nblog:kafka" in llm.calls[-1]["messages"][-1]["content"]

        missing = client.post("/eval/draft", headers=EVALUATOR, json={**body, "doc_id": "nope"})
        assert missing.status_code == 404
        no_doc = {k: v for k, v in body.items() if k != "doc_id"}
        assert client.post("/eval/draft", headers=EVALUATOR, json=no_doc).status_code == 422
        empty = {"collection": "seo_intel", "kind": "no-answer"}
        assert client.post("/eval/draft", headers=EVALUATOR, json=empty).status_code == 404

        llm.answers = ["I cannot help with that."]
        refused = client.post("/eval/draft", headers=EVALUATOR, json=body)
        assert refused.status_code == 502 and "no usable questions" in refused.json()["detail"]


# --- the CLI -------------------------------------------------------------------------------------


def bridge(client: TestClient) -> httpx.MockTransport:
    """The CLI's async HTTP calls, answered by the test app."""

    def handler(request: httpx.Request) -> httpx.Response:
        resp = client.request(
            request.method, request.url.path, content=request.content, headers=request.headers
        )
        return httpx.Response(resp.status_code, content=resp.content, headers=resp.headers)

    return httpx.MockTransport(handler)


def args(*argv: str) -> Any:
    return eval_draft.build_parser().parse_args(["--url", "http://rag", *argv])


DOCS = {
    "blog:helm": "Helm renders Kubernetes templates; helm rollback undoes an upgrade",
    "blog:kafka": "Kafka partitions and consumer groups",
    "blog:argo": "Argo CD syncs manifests from Git",
}


def test_the_cli_drafts_a_set_to_review(
    fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RAG_EVAL_TOKEN", EVAL_TOKEN)
    llm = fakes["litellm"]
    with build_client(make_settings(**EVAL), fakes) as client:
        for doc_id, text in DOCS.items():
            ingest(client, "cms_content", doc_id, text)
        llm.answers = [reply({"question": f"Question {i}?", "type": "concept"}) for i in range(4)]
        llm.answers[3] = reply({"question": "question 0?", "type": "concept"})  # a duplicate
        llm.answers.append(
            reply({"question": "How do I run Kafka on Windows?"}, {"question": "Pulsar vs NATS?"})
        )
        drafts, empty = asyncio.run(
            eval_draft.run(
                args(
                    "--collection",
                    "cms_content",
                    "--collection",
                    "seo_intel",
                    "--answerable",
                    "4",
                    "--no-answer",
                    "2",
                ),
                transport=bridge(client),
            )
        )
    assert empty == ["seo_intel"]  # nothing indexed there: nothing drafted
    (draft,) = drafts
    ids = [q["id"] for q in draft.questions]
    assert ids == ["d001", "d002", "d003", "n001", "n002"]  # the duplicate is dropped
    answerable = draft.questions[0]
    assert answerable["expected"][0] in DOCS and answerable["drafted_from"].startswith("blog:")
    assert all(d in DOCS for d in answerable["pool"]) and len(answerable["pool"]) <= 5
    # Three documents, four questions: the fourth asks a document again (its next chunk; with one
    # chunk, the same one), and its duplicate question is dropped.
    asked = [c for c in llm.calls if "Passage from document" in str(c["messages"])]
    assert len(asked) == 4

    text = eval_draft.render(draft, "2026-12-01")
    path = tmp_path / "cms_content.yaml"
    path.write_text(text, encoding="utf-8")
    questions, data = load_questions(path, None)
    assert data["status"] == "draft" and data["drafted_by"] == "claude-haiku-5-5"
    assert [q.type for q in questions][-2:] == ["no-answer", "no-answer"]
    assert (
        unusable(questions, data) == "the eval set is draft: review it, then set status: confirmed"
    )
    assert "Never drop or reword a question because the search misses it" in text


def test_cli_counts_and_targets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="give --answerable and --no-answer"):
        eval_draft.counts(args("--missing"))
    monkeypatch.setenv("EVAL_DRAFT_ANSWERABLE", "48")
    monkeypatch.setenv("EVAL_DRAFT_NO_ANSWER", "8")
    assert eval_draft.counts(args("--missing")) == (48, 8)
    assert eval_draft.counts(args("--answerable", "10", "--no-answer", "0")) == (10, 0)

    # --missing: every collection without a confirmed set (cms_content's is confirmed).
    assert eval_draft.confirmed_set("cms_content")
    assert not eval_draft.confirmed_set("github_repos")
    (tmp_path / "seo_intel.yaml").write_text("status: confirmed\nquestions: []\n")
    (tmp_path / "github_repos.yaml").write_text("status: draft\nquestions: []\n")
    assert eval_draft.confirmed_set("seo_intel", tmp_path)
    assert not eval_draft.confirmed_set("github_repos", tmp_path)

    # --out DIR never writes over a confirmed set.
    monkeypatch.setenv("RAG_EVAL_TOKEN", EVAL_TOKEN)
    confirmed = (tmp_path / "seo_intel.yaml").read_text()

    async def fake_run(parsed: Any) -> Any:
        return [eval_draft.Draft("seo_intel", (1, 0), "m", [])], []

    monkeypatch.setattr(eval_draft, "run", fake_run)
    assert eval_draft.main(["--collection", "seo_intel", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "seo_intel.yaml").read_text() == confirmed
    yaml.safe_load(confirmed)

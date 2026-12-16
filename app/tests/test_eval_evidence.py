"""The evaluation's evidence metrics (Phase 07): precision and nDCG at k, citation support,
no-answer accuracy, duplicate evidence and the reranker's effect on them, on representative
Kubernetes, AWS, Terraform, Python and AI questions against a fake rag-api. No number here is a real
measurement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag_api.eval import (
    Outcome,
    Question,
    build_parser,
    compare,
    headline,
    load_questions,
    normalize,
    summarize,
)
from rag_api.eval import run as eval_run

FIXTURE = Path(__file__).parent / "fixtures" / "eval" / "technical_evidence.yaml"

PASSAGES = {
    "docs:k8s-pod-lifecycle": "By default, all deletes are graceful within 30 seconds: the "
    "terminationGracePeriodSeconds field of the Pod spec sets it.",
    "docs:s3-versioning": "Once you version-enable a bucket, it can never return to an "
    "unversioned state. You can, however, suspend versioning on that bucket.",
    "docs:terraform-s3-backend": "use_lockfile - (Optional) Whether to use a lockfile for "
    "locking the state file. Defaults to false.",
    "docs:python-asyncio-task": "The first time any of the tasks belonging to the group fails "
    "with an exception other than CancelledError, the remaining tasks in the group are cancelled.",
    "paper:rag-lewis-2020": "We combine pre-trained parametric and non-parametric memory for "
    "language generation.",
    "blog:rag-explained": "Retrieval-augmented generation looks things up before it answers.",
    "blog:k8s-intro": "Kubernetes runs containers. Pods are the smallest unit.",
    "blog:aws-intro": "S3 stores objects in buckets.",
}


def test_fixture_covers_the_representative_topics() -> None:
    questions, data = load_questions(FIXTURE, None)
    assert data["status"] == "draft"  # a fixture never trains models (ml/evalset.py)
    tags = {t for q in questions for t in q.tags}
    assert tags == {"kubernetes", "aws", "terraform", "python", "ai"}
    assert all(q.evidence for q in questions if q.type != "no-answer")
    assert normalize("“Use_LockFile”  is\n set") == '"use_lockfile" is set'


def outcome(q: Question, docs: list[str], dense: float | None = 0.8, **kw: Any) -> Outcome:
    return Outcome(q, docs, dense, chunks=[(d, PASSAGES.get(d, "")) for d in docs], **kw)


def test_precision_ndcg_and_citation_support() -> None:
    questions, _ = load_questions(FIXTURE, None)
    by = {q.id: q for q in questions}
    outcomes = [
        outcome(by["k8s"], ["docs:k8s-pod-lifecycle", "blog:k8s-intro"]),
        # The right document but the passage that came back does not say it: found, not supported.
        Outcome(
            by["aws"],
            ["docs:s3-versioning"],
            0.7,
            chunks=[("docs:s3-versioning", "Versioning keeps every version of an object.")],
        ),
        outcome(by["terraform"], ["blog:aws-intro", "docs:terraform-s3-backend"]),
        outcome(by["python"], ["blog:k8s-intro", "blog:aws-intro", "blog:rag-explained"]),
        outcome(by["ai"], ["blog:rag-explained", "paper:rag-lewis-2020"]),
        outcome(by["none"], ["blog:k8s-intro"], dense=0.31),
    ]
    report = summarize(outcomes, [1, 3], no_answer_threshold=0.5)
    a = report["all"]
    assert a["questions"] == 5 and a["with_evidence"] == 5
    assert a["recall@3"] == 0.8  # python missed
    assert a["precision@1"] == round((1 + 1 + 0 + 0 + 1) / 5, 4)
    # Both expected AI documents first: nDCG 1.0; terraform's answer second: 1/log2(3).
    assert report["by_tag"]["ai"]["ndcg@3"] == 1.0
    assert report["by_tag"]["terraform"]["ndcg@3"] == round(1 / 1.584962500721156, 4)
    assert a["citation_support@3"] == round(3 / 5, 4)  # k8s, terraform, ai
    assert report["by_tag"]["aws"]["recall@1"] == 1.0
    assert report["by_tag"]["aws"]["citation_support@1"] == 0.0
    assert report["no_answer"]["accuracy"] == 1.0  # 0.31 < 0.5: counted as no answer
    assert report["no_answer"]["false_abstention_rate"] == 0.0
    assert (
        summarize(outcomes, [3])["no_answer"]["accuracy"] == 0.0
    )  # no threshold: it returned docs
    assert report["duplicates"] == {
        "chunks": 11,
        "duplicate_chunks": 0,
        "duplicate_evidence_rate": 0.0,
    }
    assert summarize([outcome(by["k8s"], [])], [3])["all"]["citation_support@3"] == 0.0
    assert Question("q", "?", ["a"]).evidence == []
    assert (
        summarize([Outcome(Question("q", "?", ["a"]), ["a"], 0.9)], [3])["all"][
            "citation_support@3"
        ]
        is None
    )  # no evidence given: not measured, never counted as supported


def test_duplicate_evidence_counts_repeated_passages() -> None:
    q = Question("k8s", "?", ["docs:k8s-pod-lifecycle"])
    text = PASSAGES["docs:k8s-pod-lifecycle"]
    o = Outcome(
        q,
        ["docs:k8s-pod-lifecycle", "blog:copy"],
        0.9,
        chunks=[
            ("docs:k8s-pod-lifecycle", text),
            ("blog:copy", text.upper()),  # the same passage under another doc_id
            ("docs:k8s-pod-lifecycle", "Pods are mortal."),
        ],
    )
    assert o.duplicates() == 1
    assert summarize([o], [3])["duplicates"]["duplicate_evidence_rate"] == round(1 / 3, 4)


def fake_rag_api(calls: list[dict[str, Any]]) -> httpx.MockTransport:
    """Without the reranker every answer comes after three distractors, one of them returned twice;
    with it, the expected documents come first and the duplicate drops out."""
    answers = {
        "How long does Kubernetes wait before killing a pod on delete?": ["docs:k8s-pod-lifecycle"],
        "Can I turn off versioning on an S3 bucket?": ["docs:s3-versioning"],
        "Which argument enables S3 native state locking in Terraform?": [
            "docs:terraform-s3-backend"
        ],
        "What does asyncio.TaskGroup do when a task fails?": ["docs:python-asyncio-task"],
        "What is retrieval-augmented generation?": ["paper:rag-lewis-2020"],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/reranker":
            return httpx.Response(200, json={"reranker": {"enabled": False}})
        body = json.loads(request.content)
        calls.append(body)
        on = body.get("rerank") == "on"
        expected = answers.get(body["query"], [])
        noise = ["blog:k8s-intro", "blog:k8s-intro", "blog:aws-intro", "blog:rag-explained"]
        docs = [*expected, "blog:aws-intro"] if on else [*noise, *expected]
        dense = 0.8 if expected else 0.3
        sources = [{"doc_id": d, "dense_score": dense, "text": PASSAGES[d]} for d in docs]
        timings = {"embed_query": 4.0, "search": 2.0} | ({"rerank": 50.0} if on else {})
        return httpx.Response(
            200,
            json={
                "sources": sources,
                "reranker": "applied" if on else "off",
                "rerank_candidates": body["top_k"] if on else 0,
                "timings_ms": timings,
            },
        )

    return httpx.MockTransport(handler)


async def test_rerank_comparison_reports_evidence_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EVAL_TOKEN", "t" * 20)
    argv = ["--questions", str(FIXTURE), "--compare-rerank", "--no-answer-threshold", "0.5"]
    calls: list[dict[str, Any]] = []
    report = await eval_run(build_parser().parse_args(argv), transport=fake_rag_api(calls))
    assert all(c["collection"] == "technical_docs" and c["include_answer"] is False for c in calls)
    passes = {p["name"]: p for p in report["passes"]}
    off, on = passes["rerank-off"], passes["rerank-on"]
    assert off["all"]["citation_support@3"] == 0.0 and on["all"]["citation_support@3"] == 1.0
    assert (
        off["duplicates"]["duplicate_chunks"] == 6
    )  # the second copy of blog:k8s-intro, every question
    assert on["duplicates"]["duplicate_chunks"] == 0
    assert on["no_answer"] == {
        **on["no_answer"],
        "accuracy": 1.0,
        "false_abstention_rate": 0.0,
        "threshold": 0.5,
    }
    c = report["compare"]["rerank-on"]
    assert c["citation_support@3"] == {"off": 0.0, "on": 1.0, "gain_points": 100.0}
    # AI has two expected documents and the reranked answer has one of them: 1 / (1 + 1/log2(3)).
    assert c["ndcg@3"]["on"] == round((4 + 1 / (1 + 1 / 1.584962500721156)) / 5, 4)
    assert c["ndcg@3"]["gain_points"] > 0
    assert c["duplicate_evidence_rate"]["on"] == 0.0 and c["duplicate_evidence_rate"]["off"] > 0
    assert on["latency_ms"]["rerank"]["p95"] == 50.0
    assert report["no_answer_threshold"] == 0.5
    assert any("citation support@3 1.0" in line for line in headline(report))


def test_compare_without_k3_reports_no_evidence_deltas() -> None:
    q = Question("a", "?", ["d"], evidence=["x"])
    base = [Outcome(q, ["d"], 0.9, chunks=[("d", "x")])]
    assert "citation_support@3" not in compare(base, base, [1], None, None)


def test_bundled_cms_content_set_has_evidence_phrases() -> None:
    """The bundled set the weekly job runs carries the evidence phrases copied from moks-cms, so
    citation support is measured on a real share of the questions, not on none of them."""
    from rag_api.eval import resolve_questions

    questions, data = load_questions(resolve_questions("cms_content"), None)
    with_evidence = [q for q in questions if q.evidence]
    assert len(with_evidence) >= 25
    assert data.get("collection")
    for q in with_evidence:
        assert q.expected, f"{q.id}: evidence on a question with no expected article"
        for phrase in q.evidence:
            assert 3 <= len(phrase) <= 100, f"{q.id}: {phrase!r}"
            assert normalize(phrase) == normalize(normalize(phrase))

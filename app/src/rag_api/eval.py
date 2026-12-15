"""Retrieval evaluation against a running rag-api: Recall@k, MRR, precision and nDCG at k,
citation support, no-answer accuracy, duplicate evidence, retrieval latency, and what the reranker
changes and costs.

    python -m rag_api.eval --url http://127.0.0.1:8000 --questions cms_content \\
        [--collection cms_content] [--k 1 3 5] [--top-k 20] [--min-dense-score 0.5] \\
        [--rerank default|on|off] [--no-answer-threshold 0.5] [--json report.json]

    python -m rag_api.eval --questions cms_content --compare-rerank \\
        [--rerank-candidates N [N ...]] [--min-recall3-gain G --max-p95-ms MS] [--check-model] \\
        [--live] [--store]

The token comes from RAG_EVAL_TOKEN (any token that may read the collection; --compare-rerank,
--rerank on and --rerank-candidates need one whose access rule has "eval", like service rag-eval).
Only POST /query with include_answer=false is called, so nothing is spent on an LLM. Questions are
asked one at a time, so the eval never competes with itself for the reranker.

--questions is a YAML file, or the name of a set shipped in the image (rag_api/eval_sets/):
cms_content = moks-seo-agent's 95-question blog set (eval_sets/cms_content.yaml says where from).

--compare-rerank asks every question with the reranker off, then on (once per --rerank-candidates
value; without it, the server's RERANKER_CANDIDATES), on the same pod and index, and reports per
on-pass the change in Recall@k and MRR, the questions it moved, and the server-side rerank time
(timings_ms.rerank: from the start of the computation, model loading excluded; p95 by nearest rank).
Each pass starts with one uncounted search, so loading the model and ONNX Runtime's first run are
not in the numbers. With --min-recall3-gain and --max-p95-ms (the owner's activation rule, given
in the CronJob, never defaulted here) each on-pass gets a verdict: pass = Recall@3 gain >= G and
rerank p95 < MS with every search reranked; inconclusive when some searches were not (timeout,
busy, unavailable). --check-model also runs rag_api.rerank_check in this process: the int8 file
against fp32 on this pod's CPU.

The single pass without --rerank is "live": rag-api's own settings, what searches get now. --live
adds it before the other passes. --store writes one rag_eval_runs row per pass to DATABASE_URL
(db.py; pending migrations first); rag-api exports the latest live Recall@3 as
rag_eval_recall_at_3. Without DATABASE_URL nothing is stored and the exit status is 1.

Question files (YAML):

    collection: cms_content            # optional, --collection wins
    doc_id_template: "blog:{slug}"     # optional: how `slugs` map to doc_ids
    status: confirmed                  # only a confirmed set trains models (docs/ML.md "Eval sets")
    questions:
      - id: c01
        question: What is the difference between Helm and Kustomize?
        expected: ["blog:15-essential-kubernetes-tools"]   # any one counts as a hit
        type: concept                    # reported per type; "no-answer" is special
      - id: n01
        question: How do I run Kafka on Windows?
        type: no-answer                  # nothing should be retrieved convincingly
      - id: k01
        question: How long does Kubernetes wait before killing a pod on delete?
        expected: ["docs:k8s-pod-lifecycle"]
        evidence: ["terminationGracePeriodSeconds", "30 seconds"]  # optional, see below

Metrics, per pass (the answerable questions, overall, by type and by tag):

- recall@k: an expected document is among the first k distinct documents; mrr: 1/rank of the first.
- precision@k and ndcg@k (retrieval relevance): the share of the first k documents that are
  expected, and the binary nDCG of that order (1.0 = every expected document first).
- citation_support@k (questions with `evidence` only): some chunk of the first k documents contains
  every `evidence` phrase (case, spacing and quote marks ignored), so a citation to it would support
  the answer. A question can find the right document and still miss the passage that supports it.
- duplicate_evidence_rate: the share of returned chunks whose text repeats an earlier chunk of the
  same answer (the same passage indexed twice, or under two doc_ids). Over every question.
- no_answer.accuracy: a no-answer question is answered correctly when nothing comes back, or (with
  --no-answer-threshold, else --min-dense-score) when the best dense score is under the threshold;
  false_abstention_rate is the share of answerable questions that would be refused that way.
- latency_ms: client round trip and the server's embed, search and rerank times (p50, p95, max).

--compare-rerank also reports each on-pass's change in precision@3, ndcg@3, citation_support@3 and
the duplicate rate (reranking effectiveness beyond Recall@k). Numbers come only from a real run
against a real collection: nothing here estimates or fills in a metric that was not measured.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

NO_ANSWER = "no-answer"
SETS_DIR = Path(__file__).resolve().parent / "eval_sets"


@dataclass
class Question:
    id: str
    question: str
    expected: list[str]
    type: str = "other"
    tags: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


@dataclass
class Outcome:
    question: Question
    ranked_doc_ids: list[str]
    top_dense: float | None
    reranker: str = "off"
    rerank_candidates: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    client_ms: float | None = None
    chunks: list[tuple[str, str]] = field(default_factory=list)  # (doc_id, text), in answer order

    def rank(self) -> int | None:
        for i, doc_id in enumerate(self.ranked_doc_ids, start=1):
            if doc_id in self.question.expected:
                return i
        return None

    def precision(self, k: int) -> float:
        top = self.ranked_doc_ids[:k]
        return sum(1 for d in top if d in self.question.expected) / k if k else 0.0

    def ndcg(self, k: int) -> float:
        """Binary nDCG@k: each expected document is equally relevant, counted once."""
        gains = [1.0 if d in self.question.expected else 0.0 for d in self.ranked_doc_ids[:k]]
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(set(self.question.expected)))))
        return dcg / ideal if ideal else 0.0

    def supported(self, k: int) -> bool | None:
        """Whether a chunk of the first k documents contains every evidence phrase (None when the
        question gives none)."""
        phrases = [normalize(p) for p in self.question.evidence if normalize(p)]
        if not phrases:
            return None
        top = set(self.ranked_doc_ids[:k])
        return any(
            doc_id in top and all(p in normalize(text) for p in phrases)
            for doc_id, text in self.chunks
        )

    def duplicates(self) -> int:
        seen: set[str] = set()
        dup = 0
        for _, text in self.chunks:
            key = normalize(text)
            if not key:
                continue
            dup += key in seen
            seen.add(key)
        return dup


QUOTES = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def normalize(text: str) -> str:
    """Text as compared for evidence and duplicates: NFKC, lower case, plain quotes, one space."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(QUOTES).lower().split())


@dataclass
class Pass:
    name: str
    rerank: str = "default"  # default | on | off
    candidates: int | None = None


def resolve_questions(value: str) -> Path:
    """A path, or the name of a bundled set (eval_sets/<name>.yaml)."""
    path = Path(value)
    if path.is_file():
        return path
    named = SETS_DIR / f"{value}.yaml"
    if "/" not in value and named.is_file():
        return named
    have = sorted(p.stem for p in SETS_DIR.glob("*.yaml"))
    raise SystemExit(f"{value}: no such file, and no bundled set of that name (bundled: {have})")


def load_questions(
    path: Path, doc_id_template: str | None
) -> tuple[list[Question], dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    template = doc_id_template or data.get("doc_id_template")
    out: list[Question] = []
    for raw in data.get("questions") or []:
        expected = [str(x) for x in raw.get("expected") or []]
        if not expected and raw.get("slugs"):
            if not template:
                raise SystemExit(f"{raw.get('id')}: has slugs but no --doc-id-template")
            expected = [template.format(slug=s) for s in raw["slugs"]]
        out.append(
            Question(
                id=str(raw.get("id") or len(out) + 1),
                question=str(raw["question"]),
                expected=expected,
                type=str(raw.get("type") or ("no-answer" if not expected else "other")),
                tags=[str(t) for t in raw.get("tags") or []],
                evidence=[str(e) for e in raw.get("evidence") or []],
            )
        )
    return out, data


def distinct_docs(sources: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for s in sources:
        doc_id = str(s.get("doc_id") or "")
        if doc_id and doc_id not in seen:
            seen.append(doc_id)
    return seen


def answerable(outcomes: list[Outcome]) -> list[Outcome]:
    return [o for o in outcomes if o.question.type != NO_ANSWER and o.question.expected]


def abstains(o: Outcome, threshold: float | None) -> bool:
    """Whether a search would count as "nothing found": no document, or a best dense score under the
    threshold (when one is given)."""
    if not o.ranked_doc_ids:
        return True
    return threshold is not None and (o.top_dense is None or o.top_dense < threshold)


def summarize(
    outcomes: list[Outcome], ks: list[int], no_answer_threshold: float | None = None
) -> dict[str, Any]:
    with_answer = answerable(outcomes)
    no_answer = [o for o in outcomes if o.question.type == NO_ANSWER]

    def block(items: list[Outcome]) -> dict[str, Any]:
        n = len(items)
        if not n:
            return {"questions": 0}
        ranks = [o.rank() for o in items]
        result: dict[str, Any] = {"questions": n}
        for k in ks:
            result[f"recall@{k}"] = round(sum(1 for r in ranks if r is not None and r <= k) / n, 4)
        result["mrr"] = round(sum(1.0 / r for r in ranks if r) / n, 4)
        for k in ks:
            result[f"precision@{k}"] = round(sum(o.precision(k) for o in items) / n, 4)
            result[f"ndcg@{k}"] = round(sum(o.ndcg(k) for o in items) / n, 4)
        with_evidence = [o for o in items if o.question.evidence]
        result["with_evidence"] = len(with_evidence)
        for k in ks:
            result[f"citation_support@{k}"] = (
                round(sum(1 for o in with_evidence if o.supported(k)) / len(with_evidence), 4)
                if with_evidence
                else None
            )
        return result

    report: dict[str, Any] = {"all": block(with_answer), "by_type": {}, "by_tag": {}}
    for t in sorted({o.question.type for o in with_answer}):
        report["by_type"][t] = block([o for o in with_answer if o.question.type == t])
    for tag in sorted({tag for o in with_answer for tag in o.question.tags}):
        report["by_tag"][tag] = block([o for o in with_answer if tag in o.question.tags])
    report["no_answer"] = {
        "questions": len(no_answer),
        "returned_something": sum(1 for o in no_answer if o.ranked_doc_ids),
        "top_dense_scores": [o.top_dense for o in no_answer],
        "threshold": no_answer_threshold,
        "accuracy": (
            round(sum(abstains(o, no_answer_threshold) for o in no_answer) / len(no_answer), 4)
            if no_answer
            else None
        ),
        "false_abstention_rate": (
            round(sum(abstains(o, no_answer_threshold) for o in with_answer) / len(with_answer), 4)
            if with_answer
            else None
        ),
    }
    chunks = sum(len(o.chunks) for o in outcomes)
    dups = sum(o.duplicates() for o in outcomes)
    report["duplicates"] = {
        "chunks": chunks,
        "duplicate_chunks": dups,
        "duplicate_evidence_rate": round(dups / chunks, 4) if chunks else None,
    }
    report["misses"] = [
        {"id": o.question.id, "expected": o.question.expected, "got": o.ranked_doc_ids[: max(ks)]}
        for o in with_answer
        if o.rank() is None or o.rank() > max(ks)
    ]
    return report


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..1): a value that was observed, never interpolated."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def spread(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def latency(outcomes: list[Outcome]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "client": spread([o.client_ms for o in outcomes if o.client_ms is not None])
    }
    for step in ("embed_query", "search", "rerank"):
        out[step] = spread([o.timings_ms[step] for o in outcomes if step in o.timings_ms])
    return out


def reranker_summary(outcomes: list[Outcome]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.reranker] = counts.get(o.reranker, 0) + 1
    return {
        "outcomes": dict(sorted(counts.items())),
        "candidates": sorted({o.rerank_candidates for o in outcomes if o.rerank_candidates}),
    }


def hits_at(outcomes: list[Outcome], k: int) -> int:
    return sum(1 for o in answerable(outcomes) if (r := o.rank()) is not None and r <= k)


def compare(
    baseline: list[Outcome],
    candidate: list[Outcome],
    ks: list[int],
    min_recall3_gain: float | None,
    max_p95_ms: float | None,
) -> dict[str, Any]:
    """Reranker on (candidate) vs off (baseline), question by question, and the verdict."""
    n = len(answerable(baseline))
    result: dict[str, Any] = {"questions": n}
    for k in ks:
        off, on = hits_at(baseline, k), hits_at(candidate, k)
        result[f"recall@{k}"] = {
            "off": round(off / n, 4) if n else None,
            "on": round(on / n, 4) if n else None,
            "gain_points": round((on - off) / n * 100, 2) if n else None,
        }
    base_by_id = {o.question.id: o for o in answerable(baseline)}

    def rr(o: Outcome | None) -> float:
        r = o.rank() if o else None
        return 1.0 / r if r else 0.0

    mrr_off = sum(rr(o) for o in answerable(baseline)) / n if n else 0.0
    mrr_on = sum(rr(o) for o in answerable(candidate)) / n if n else 0.0
    result["mrr"] = {"off": round(mrr_off, 4), "on": round(mrr_on, 4)}

    def mean(items: list[Outcome], value: Any) -> float | None:
        vals = [v for v in (value(o) for o in items) if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def delta(name: str, value: Any, items: Any = answerable) -> None:
        off_v, on_v = mean(items(baseline), value), mean(items(candidate), value)
        result[name] = {
            "off": off_v,
            "on": on_v,
            "gain_points": round((on_v - off_v) * 100, 2)
            if off_v is not None and on_v is not None
            else None,
        }

    if 3 in ks:
        delta("precision@3", lambda o: o.precision(3))
        delta("ndcg@3", lambda o: o.ndcg(3))
        delta(
            "citation_support@3",
            lambda o: None if o.supported(3) is None else float(o.supported(3)),
        )

    def dup_rate(items: list[Outcome]) -> float | None:
        chunks = sum(len(o.chunks) for o in items)
        return round(sum(o.duplicates() for o in items) / chunks, 4) if chunks else None

    result["duplicate_evidence_rate"] = {"off": dup_rate(baseline), "on": dup_rate(candidate)}
    moved = [
        (o.question.id, rr(base_by_id.get(o.question.id)), rr(o)) for o in answerable(candidate)
    ]
    result["improved"] = [qid for qid, before, after in moved if after > before]
    result["worsened"] = [qid for qid, before, after in moved if after < before]

    rerank_times = [o.timings_ms["rerank"] for o in candidate if "rerank" in o.timings_ms]
    p95 = percentile(rerank_times, 0.95)
    result["rerank_p95_ms"] = p95
    not_reranked = {o.reranker for o in candidate if o.reranker != "applied"}
    skipped = sum(1 for o in candidate if o.reranker != "applied")
    if min_recall3_gain is None or max_p95_ms is None:
        result["verdict"] = {"decision": "no thresholds given"}
        return result
    gain = (hits_at(candidate, 3) - hits_at(baseline, 3)) / n if n else 0.0
    gain_ok = gain >= min_recall3_gain - 1e-9
    p95_ok = p95 is not None and p95 < max_p95_ms
    if skipped:
        decision = "inconclusive"
        why = f"{skipped} of {len(candidate)} searches were not reranked ({sorted(not_reranked)})"
    else:
        decision = "pass" if gain_ok and p95_ok else "fail"
        why = (
            f"Recall@3 {gain * 100:+.2f} points (needs >= {min_recall3_gain * 100:+.2f}), "
            f"rerank p95 {p95} ms (needs < {max_p95_ms})"
        )
    result["verdict"] = {
        "decision": decision,
        "recall3_gain_ok": gain_ok,
        "p95_ok": p95_ok,
        "why": why,
        "rule": {"min_recall3_gain": min_recall3_gain, "max_p95_ms": max_p95_ms},
    }
    return result


def plan(args: argparse.Namespace) -> list[Pass]:
    """The passes to run. "live" = rag-api's own settings (what searches get now; rag_eval_runs'
    live rows feed rag_eval_recall_at_3), first when --live is given with other passes."""
    candidates: list[int | None] = list(args.rerank_candidates or [None])
    on = [Pass(f"rerank-on@{c}" if c else "rerank-on", "on", c) for c in candidates]
    live = [Pass("live")] if args.live else []
    if args.compare_rerank:
        return [*live, Pass("rerank-off", "off"), *on]
    if args.rerank_candidates and args.rerank != "on":
        raise SystemExit("--rerank-candidates needs --rerank on or --compare-rerank")
    if args.rerank == "on":
        return [*live, *on]
    if args.rerank == "off":
        return [*live, Pass("rerank-off", "off")]
    return [Pass("live")]


async def ask(client: httpx.AsyncClient, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    resp = await client.post("/query", json=body)
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail")
        except ValueError:
            detail = resp.text[:300]
        raise SystemExit(f"POST /query answered {resp.status_code}: {detail}")
    return resp.json(), elapsed


async def server_status(client: httpx.AsyncClient) -> dict[str, Any]:
    """GET /admin/reranker, or why it could not be read (an older rag-api, a token without eval)."""
    try:
        resp = await client.get("/admin/reranker")
    except httpx.HTTPError as exc:
        return {"error": type(exc).__name__}
    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}"}
    return resp.json()


async def run_pass(
    client: httpx.AsyncClient,
    questions: list[Question],
    p: Pass,
    collection: str,
    top_k: int,
    min_dense_score: float | None,
) -> list[Outcome]:
    def body(q: Question) -> dict[str, Any]:
        b: dict[str, Any] = {
            "collection": collection,
            "query": q.question,
            "top_k": top_k,
            "include_answer": False,
        }
        if min_dense_score is not None:
            b["min_dense_score"] = min_dense_score
        if p.rerank != "default":
            b["rerank"] = p.rerank
        if p.candidates is not None:
            b["rerank_candidates"] = p.candidates
        return b

    if questions:  # uncounted: model load and ONNX Runtime's first run stay out of the numbers
        await ask(client, body(questions[0]))
    outcomes: list[Outcome] = []
    for q in questions:
        data, elapsed = await ask(client, body(q))
        if p.rerank != "default" and "timings_ms" not in data:
            raise SystemExit("this rag-api does not take `rerank` (no timings_ms): deploy it first")
        sources = data.get("sources") or []
        dense = [s.get("dense_score") for s in sources if s.get("dense_score") is not None]
        outcomes.append(
            Outcome(
                q,
                distinct_docs(sources),
                max(dense) if dense else None,
                reranker=str(data.get("reranker") or "off"),
                rerank_candidates=int(data.get("rerank_candidates") or 0),
                timings_ms=dict(data.get("timings_ms") or {}),
                client_ms=elapsed,
                chunks=[(str(s.get("doc_id") or ""), str(s.get("text") or "")) for s in sources],
            )
        )
    return outcomes


async def run(
    args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, Any]:
    """The report. `transport` replaces the network (tests)."""
    path = resolve_questions(args.questions)
    questions, data = load_questions(path, args.doc_id_template)
    collection = args.collection or data.get("collection")
    if not collection:
        raise SystemExit("--collection is required (or `collection:` in the file)")
    ks = sorted(args.k)
    gated = args.min_recall3_gain is not None or args.max_p95_ms is not None
    if gated and (args.min_recall3_gain is None or args.max_p95_ms is None):
        raise SystemExit("give both --min-recall3-gain and --max-p95-ms, or neither")
    if gated and 3 not in ks:
        raise SystemExit("the verdict reads Recall@3: include 3 in --k")
    passes = plan(args)
    threshold = (
        args.no_answer_threshold if args.no_answer_threshold is not None else args.min_dense_score
    )
    token = os.environ.get("RAG_EVAL_TOKEN", "")
    if not token:
        raise SystemExit("set RAG_EVAL_TOKEN")
    headers = {"Authorization": f"Bearer {token}", "X-Service-Name": "rag-eval"}
    # Several chunks of one document are common: ask for more, rank distinct documents.
    top_k = args.top_k or min(50, max(ks) * 4)
    report: dict[str, Any] = {
        "collection": collection,
        "questions_file": str(path),
        # Only a confirmed set trains models (ml/evalset.py); a draft can still be measured.
        "eval_set_status": data.get("status") or "not marked",
        "questions": len(questions),
        "url": args.url,
        "k": ks,
        "top_k": top_k,
        "min_dense_score": args.min_dense_score,
        "no_answer_threshold": threshold,
    }
    if args.check_model:
        from rag_api.rerank_check import run as check_model

        report["model_check"] = check_model()
    results: dict[str, list[Outcome]] = {}
    async with httpx.AsyncClient(
        base_url=args.url.rstrip("/"), headers=headers, timeout=60, transport=transport
    ) as client:
        report["server_before"] = await server_status(client)
        for p in passes:
            results[p.name] = await run_pass(
                client, questions, p, collection, top_k, args.min_dense_score
            )
        report["server_after"] = await server_status(client)
    report["passes"] = [
        {
            "name": p.name,
            "rerank": p.rerank,
            "rerank_candidates_requested": p.candidates,
            **summarize(results[p.name], ks, threshold),
            "latency_ms": latency(results[p.name]),
            "reranker": reranker_summary(results[p.name]),
            **note(p, top_k),
        }
        for p in passes
    ]
    if args.compare_rerank:
        baseline = results["rerank-off"]
        report["compare"] = {
            p.name: compare(baseline, results[p.name], ks, args.min_recall3_gain, args.max_p95_ms)
            for p in passes
            if p.rerank == "on"
        }
    if args.store:
        database_url = os.environ.get("DATABASE_URL", "")
        if not database_url:
            report["stored"] = {"error": "DATABASE_URL is not set: nothing stored"}
        else:
            try:
                report["stored"] = await store_report(report, path, database_url)
            except Exception as exc:  # noqa: BLE001 - the report is still printed
                report["stored"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return report


async def store_report(
    report: dict[str, Any], questions: Path, database_url: str
) -> dict[str, Any]:
    """One rag_eval_runs row per pass (db.py), in one transaction, after applying any pending
    migration. Returns the run id and the number of rows."""
    import psycopg

    from rag_api.db import migrate

    run_id = str(uuid.uuid4())
    data = questions.read_bytes()
    check = report.get("model_check")
    model_check = (
        {k: check.get(k) for k in ("ok", "error", "max_abs_diff", "file_is_reference_int8", "host")}
        if check
        else None
    )
    async with await psycopg.AsyncConnection.connect(database_url, autocommit=True) as conn:
        await migrate(conn)
        async with conn.transaction():
            for p in report["passes"]:
                await conn.execute(
                    "insert into rag_eval_runs (run_id, collection, eval_set, eval_set_sha256, "
                    "config, k, top_k, metrics, verdict, server, model_check, job) values "
                    "(%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s)",
                    (
                        run_id,
                        report["collection"],
                        questions.stem,
                        hashlib.sha256(data).hexdigest(),
                        p["name"],
                        report["k"],
                        report["top_k"],
                        json.dumps(p),
                        json.dumps((report.get("compare") or {}).get(p["name"])),
                        json.dumps(report.get("server_after")),
                        json.dumps(model_check),
                        os.environ.get("HOSTNAME"),
                    ),
                )
    return {"run_id": run_id, "rows": len(report["passes"])}


def note(p: Pass, top_k: int) -> dict[str, str]:
    """A pass asked for fewer candidates than each search fetches: the server reranks them all."""
    if p.candidates is None or p.candidates >= top_k:
        return {}
    return {"note": f"reads at least top_k = {top_k}: lower --top-k to measure {p.candidates}"}


def headline(report: dict[str, Any]) -> list[str]:
    """One line per result, for the log's last lines."""
    lines = []
    for p in report.get("passes", []):
        a = p["all"]
        p95 = p["latency_ms"]["rerank"]["p95"]
        lines.append(
            f"{p['name']}: Recall@3 {a.get('recall@3')}, MRR {a.get('mrr')}"
            f", nDCG@3 {a.get('ndcg@3')}"
            f", citation support@3 {a.get('citation_support@3')}"
            f", no-answer accuracy {p['no_answer'].get('accuracy')}"
            f", duplicate rate {p['duplicates'].get('duplicate_evidence_rate')}"
            f", search p95 {p['latency_ms']['client']['p95']} ms, rerank p95 {p95} ms"
        )
        if p.get("note"):
            lines.append(f"  note: {p['note']}")
    for name, c in (report.get("compare") or {}).items():
        verdict = c["verdict"]
        lines.append(f"{name} vs rerank-off: {verdict['decision']}: {verdict.get('why', '')}")
    stored = report.get("stored")
    if stored:
        lines.append(
            f"stored: run {stored['run_id']}, {stored['rows']} rows in rag_eval_runs"
            if "run_id" in stored
            else f"NOT stored: {stored['error']}"
        )
    check = report.get("model_check")
    if check:
        lines.append(
            f"model check on {check['host']['arch']}: {'passed' if check.get('ok') else 'FAILED'}"
            f" ({check.get('error') or 'largest difference ' + str(check.get('max_abs_diff'))})"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--collection")
    parser.add_argument("--questions", required=True, help="a YAML file or a bundled set's name")
    parser.add_argument("--doc-id-template")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--top-k", type=int, help="chunks per search (default 4 x the largest k)")
    parser.add_argument("--min-dense-score", type=float)
    parser.add_argument(
        "--no-answer-threshold",
        type=float,
        help="best dense score under which a search counts as no answer "
        "(default --min-dense-score)",
    )
    parser.add_argument("--rerank", choices=["default", "on", "off"], default="default")
    parser.add_argument("--compare-rerank", action="store_true")
    parser.add_argument("--rerank-candidates", type=int, nargs="+")
    parser.add_argument("--min-recall3-gain", type=float, help="e.g. 0.03 = 3 points")
    parser.add_argument("--max-p95-ms", type=float)
    parser.add_argument("--check-model", action="store_true")
    parser.add_argument("--live", action="store_true", help="also a pass with rag-api's settings")
    parser.add_argument("--store", action="store_true", help="write rag_eval_runs (DATABASE_URL)")
    parser.add_argument("--json", help="also write the report to this file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = asyncio.run(run(args))
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    for line in headline(report):
        print(line, file=sys.stderr)
    return 1 if "error" in (report.get("stored") or {}) else 0


if __name__ == "__main__":
    sys.exit(main())

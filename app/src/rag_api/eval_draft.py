"""Draft an eval set for a collection from what it holds (docs/ML.md "Eval sets"). The fast model
(FAST_LLM_MODEL, Haiku) writes the questions through rag-api's POST /eval/draft; the owner reviews
them and confirms the set, and only then does any model train on it.

    python -m rag_api.eval_draft --url http://127.0.0.1:8000 --collection github_repos \\
        --answerable N --no-answer M [--out DIR | -]
    python -m rag_api.eval_draft --missing --answerable N --no-answer M
        (every collection without a confirmed set of its own in rag_api/eval_sets)

The token comes from RAG_EVAL_TOKEN (its access rule needs "eval", like service rag-eval).
--answerable and --no-answer fall back to EVAL_DRAFT_ANSWERABLE and EVAL_DRAFT_NO_ANSWER. There is
no default: drafting spends LLM tokens, and at least 40 questions with 6 no-answer must survive the
review (ml/evalset.py), so draft more than that.

1. POST /documents/list: the collection's doc_ids, ordered by sha256 (an even spread, no random
   number).
2. Answerable questions: one per document from one chunk of it (POST /eval/draft); with fewer
   documents than questions, each document's next chunk in turn. A question's expected document is
   the one it was drafted from.
3. No-answer questions: one POST /eval/draft, shown the collection's doc_ids.
4. The pool to review against: each question searched once (POST /query, no floor, reranker off;
   service rag-eval is never in the query log), its first 5 distinct documents (Recall@5's).
5. One YAML file per collection, status: draft, with the review rules on top.

--out DIR writes DIR/<collection>.yaml (never over a confirmed set). --out - (the default) prints
the files as one YAML stream, each after a `# file:` comment, and progress as comments on stderr:
a Job's log is the YAML.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from rag_api.config import COLLECTIONS
from rag_api.drafting import NO_ANSWER, describe
from rag_api.eval import SETS_DIR, distinct_docs
from rag_api.ml.evalset import CONFIRMED, MIN_NO_ANSWER, MIN_QUESTIONS

POOL = 5  # documents per question to review against: what Recall@5 reads
SEARCH_TOP_K = 20  # chunks per search, as rag_api.eval asks (4 x the largest k)


@dataclass
class Draft:
    collection: str
    asked: tuple[int, int]  # answerable, no-answer
    model: str | None = None
    questions: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def no_answer(self) -> int:
        return sum(1 for q in self.questions if q["type"] == NO_ANSWER)


def say(message: str) -> None:
    print(f"# {message}", file=sys.stderr, flush=True)


def spread(doc_ids: list[str]) -> list[str]:
    return sorted(doc_ids, key=lambda d: hashlib.sha256(d.encode()).hexdigest())


def why(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except ValueError:
        detail = resp.text
    return f"HTTP {resp.status_code}: {str(detail)[:200]}"


def confirmed_set(collection: str, sets_dir: Path = SETS_DIR) -> bool:
    path = sets_dir / f"{collection}.yaml"
    if not path.is_file():
        return False
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("status") == CONFIRMED


async def pool(client: httpx.AsyncClient, collection: str, question: str) -> list[str]:
    resp = await client.post(
        "/query",
        json={
            "collection": collection,
            "query": question,
            "top_k": SEARCH_TOP_K,
            "include_answer": False,
            "min_dense_score": -1.0,
            "rerank": "off",
        },
    )
    if resp.status_code != 200:
        return [f"(search failed: {why(resp)})"]
    return distinct_docs(resp.json().get("sources") or [])[:POOL]


async def draft_collection(
    client: httpx.AsyncClient, collection: str, answerable: int, no_answer: int
) -> Draft | None:
    """The draft, or None when the collection holds no documents."""
    resp = await client.post("/documents/list", json={"collection": collection})
    resp.raise_for_status()
    doc_ids = spread([str(d) for d in resp.json().get("doc_ids") or []])
    if not doc_ids:
        say(f"{collection}: holds no documents, nothing to draft from")
        return None
    say(f"{collection}: {len(doc_ids)} documents; drafting {answerable} + {no_answer} no-answer")
    draft = Draft(collection, (answerable, no_answer))
    seen: set[str] = set()

    def add(question: dict[str, str], prefix: str, **extra: Any) -> None:
        key = " ".join(question["question"].lower().split())
        if key in seen:
            return
        seen.add(key)
        number = sum(1 for q in draft.questions if q["id"].startswith(prefix)) + 1
        draft.questions.append(
            {
                "id": f"{prefix}{number:03d}",
                "question": question["question"],
                "type": question["type"],
                **extra,
            }
        )

    for i in range(answerable):
        doc_id, pick = doc_ids[i % len(doc_ids)], i // len(doc_ids)
        resp = await client.post(
            "/eval/draft",
            json={
                "collection": collection,
                "kind": "answerable",
                "doc_id": doc_id,
                "pick": pick,
                "count": 1,
            },
        )
        if resp.status_code != 200:
            draft.failures.append(f"{doc_id} (pick {pick}): {why(resp)}")
            continue
        body = resp.json()
        draft.model = body.get("model") or draft.model
        for q in body.get("questions") or []:
            add(q, "d", expected=[doc_id], drafted_from=f"{doc_id}#{body.get('chunk_index')}")
    if no_answer:
        resp = await client.post(
            "/eval/draft",
            json={"collection": collection, "kind": NO_ANSWER, "count": no_answer},
        )
        if resp.status_code != 200:
            draft.failures.append(f"no-answer questions: {why(resp)}")
        else:
            body = resp.json()
            draft.model = body.get("model") or draft.model
            for q in body.get("questions") or []:
                add(q, "n")
    for q in draft.questions:
        q["pool"] = await pool(client, collection, q["question"])
    say(f"{collection}: {len(draft.questions)} questions, {len(draft.failures)} not drafted")
    return draft


def render(draft: Draft, today: str) -> str:
    """The draft as an eval-set file, the review rules on top."""
    asked = f"{draft.asked[0]} answerable and {draft.asked[1]} no-answer asked"
    lines = [
        f"# Draft eval set for {draft.collection} ({describe(draft.collection)}): "
        f"{len(draft.questions)} questions, {draft.no_answer} no-answer ({asked}),",
        f"# written by {draft.model or 'FAST_LLM_MODEL'} through rag-api's POST /eval/draft on "
        f"{today} by `python -m rag_api.eval_draft`.",
        '# No model trains on it until you confirm it (docs/ML.md "Eval sets"):',
        "#   1. Answerable: does the `expected` document answer the question? If not, fix the "
        "question or drop it.",
        "#      If a `pool` document answers it too, add that one to `expected` (any one counts "
        "as a hit).",
        "#   2. No-answer: does any document answer it (look at `pool`, what the search returns "
        "first)? Then drop it,",
        "#      or make it answerable with that document in `expected`.",
        "#   3. Never drop or reword a question because the search misses it: the set measures "
        "the search and must",
        "#      not be tuned to it. Reword only what a reader would not ask.",
        f"#   4. Keep at least {MIN_QUESTIONS} questions and {MIN_NO_ANSWER} no-answer. Then set "
        f"status: {CONFIRMED}, confirmed_by, confirmed_at,",
        f"#      and save it as app/src/rag_api/eval_sets/{draft.collection}.yaml. `drafted_from` "
        "and `pool` may stay (ignored).",
    ]
    lines += [f"# Not drafted: {f}" for f in draft.failures]
    body = {
        "collection": draft.collection,
        "status": "draft",
        "drafted_by": draft.model,
        "drafted_at": today,
        "questions": draft.questions,
    }
    dumped = yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=120)
    return "\n".join(lines) + "\n" + dumped


def counts(args: argparse.Namespace) -> tuple[int, int]:
    answerable = args.answerable
    no_answer = args.no_answer
    if answerable is None:
        answerable = os.environ.get("EVAL_DRAFT_ANSWERABLE", "")
    if no_answer is None:
        no_answer = os.environ.get("EVAL_DRAFT_NO_ANSWER", "")
    try:
        a, n = int(answerable), int(no_answer)
    except ValueError:
        raise SystemExit(
            "give --answerable and --no-answer (or EVAL_DRAFT_ANSWERABLE, EVAL_DRAFT_NO_ANSWER): "
            f"at least {MIN_QUESTIONS} questions with {MIN_NO_ANSWER} no-answer must survive "
            "your review"
        ) from None
    if a < 0 or n < 0 or a + n == 0:
        raise SystemExit("--answerable and --no-answer must be >= 0, and not both 0")
    return a, n


async def run(
    args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[list[Draft], list[str]]:
    """The drafts, and the collections that had nothing to draft from. `transport` replaces the
    network (tests)."""
    answerable, no_answer = counts(args)
    collections = list(args.collection or [])
    if args.missing:
        collections += [c for c in COLLECTIONS if c not in collections and not confirmed_set(c)]
    if not collections:
        raise SystemExit("name a --collection, or --missing (every one without a confirmed set)")
    token = os.environ.get("RAG_EVAL_TOKEN", "")
    if not token:
        raise SystemExit("set RAG_EVAL_TOKEN")
    headers = {"Authorization": f"Bearer {token}", "X-Service-Name": "rag-eval"}
    drafts: list[Draft] = []
    empty: list[str] = []
    async with httpx.AsyncClient(
        base_url=args.url.rstrip("/"), headers=headers, timeout=120, transport=transport
    ) as client:
        for collection in collections:
            draft = await draft_collection(client, collection, answerable, no_answer)
            if draft is None:
                empty.append(collection)
            else:
                drafts.append(draft)
    return drafts, empty


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--collection", action="append", choices=COLLECTIONS)
    parser.add_argument(
        "--missing", action="store_true", help="every collection without a confirmed set"
    )
    parser.add_argument("--answerable", type=int)
    parser.add_argument("--no-answer", type=int)
    parser.add_argument("--out", default="-", help="a directory, or - for stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    drafts, empty = asyncio.run(run(args))
    today = datetime.now(UTC).date().isoformat()
    for draft in drafts:
        text = render(draft, today)
        if args.out == "-":
            print(f"---\n# file: app/src/rag_api/eval_sets/{draft.collection}.yaml\n{text}", end="")
            continue
        path = Path(args.out) / f"{draft.collection}.yaml"
        if confirmed_set(draft.collection, Path(args.out)):
            say(f"{path} is a confirmed set: not overwritten")
            continue
        path.write_text(text, encoding="utf-8")
        say(f"wrote {path}")
    if empty:
        say(f"nothing to draft from (no documents): {', '.join(empty)}")
    return 0 if drafts and not empty else 1


if __name__ == "__main__":
    sys.exit(main())

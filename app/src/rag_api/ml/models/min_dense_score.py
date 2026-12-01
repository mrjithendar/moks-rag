"""Model kind min_dense_score: a cosine floor per collection, so a question the collection cannot
answer gets nothing convincing back (README "ML models").

Rule: no floor (POST /query), or DEFAULT_MIN_DENSE_SCORE (chat; empty = no floor). A request's own
min_dense_score always wins over both.

Data: the collection's eval set (rag_api/eval_sets/<collection>.yaml; none = nothing to train),
asked through rag-api by service rag-ml with no floor (min_dense_score -1), the reranker off:
- an answerable question gives the best dense score among the chunks of its expected documents
  (None when none came back: no floor can lose it, the rule already does);
- a no-answer question gives the top dense score of everything that came back.
A floor f keeps an answer when its best score >= f, and rejects a no-answer question when its top
score < f (nothing would come back).

Calibration (no number chosen here): f = the lowest best score among the answers, minus the gap
between the two lowest, rounded down to 0.01. A floor at the lowest score seen would, by
construction, lose the next answer that scores a little lower; the spacing of the two smallest
values estimates how far below the smallest one the next one may fall (order statistics).

Held-out evaluation: leave-one-out. Each question is judged with the floor calibrated on the other
questions. The model beats the rule when, held out, it loses no answer the rule finds and rejects
more no-answer questions than the rule. Needs an eval set of at least 40 questions with at least 6
no-answer ones (moks-cms's rule for rag_eval.yaml) and two answers found.

Stored: the floor as one float (npz). `tradeoff` in the metrics lists, for each floor between the
observed scores, the answers lost and no-answer questions rejected on the whole set: what a floor
would cost, for choosing DEFAULT_MIN_DENSE_SCORE by hand.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rag_api.config import COLLECTIONS
from rag_api.eval import NO_ANSWER, SETS_DIR, Question, load_questions
from rag_api.ml.artifacts import pack
from rag_api.ml.job import JobContext, register_trainer
from rag_api.ml.kinds import Kind, register_kind
from rag_api.ml.train import register

NAME = "min_dense_score"
MIN_QUESTIONS = 40  # moks-cms's rule for its eval set (rag_eval.yaml): at least 40 questions...
MIN_NO_ANSWER = 6  # ...and at least 6 no-answer ones
TOP_K = 20  # chunks per question, as rag_api.eval asks (4 x the largest k)


def load(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> float:
    floor = np.asarray(arrays["floor"], dtype=float)
    if floor.shape != (1,) or not np.isfinite(floor).all() or not -1.0 <= floor[0] <= 1.0:
        raise ValueError("floor must be one cosine within -1..1")
    return float(floor[0])


KIND = register_kind(
    Kind(
        name=NAME,
        title="Dense score floor",
        rule="no floor (POST /query) or DEFAULT_MIN_DENSE_SCORE (chat)",
        load=load,
    )
)


@dataclass
class Scores:
    answers: list[tuple[str, float | None]]  # (question id, best expected-document dense score)
    no_answer: list[tuple[str, float | None]]  # (question id, top dense score of everything)


async def collect(rag: Any, collection: str, questions: list[Question]) -> Scores:
    """Ask every question with no floor and the reranker off (POST /query)."""
    scores = Scores([], [])
    for q in questions:
        resp = await rag.post(
            "/query",
            json={
                "collection": collection,
                "query": q.question,
                "top_k": TOP_K,
                "include_answer": False,
                "min_dense_score": -1.0,  # no floor, also not an active model's
                "rerank": "off",
            },
        )
        resp.raise_for_status()
        sources = resp.json().get("sources") or []
        dense = [
            (str(s.get("doc_id") or ""), float(s["dense_score"]))
            for s in sources
            if s.get("dense_score") is not None
        ]
        if q.type == NO_ANSWER or not q.expected:
            scores.no_answer.append((q.id, max((d for _, d in dense), default=None)))
        else:
            hits = [d for doc, d in dense if doc in q.expected]
            scores.answers.append((q.id, max(hits) if hits else None))
    return scores


def calibrate(answer_scores: list[float]) -> float | None:
    """The floor from the answers' best scores (module docstring); None with fewer than two."""
    if len(answer_scores) < 2:
        return None
    low, second = sorted(answer_scores)[:2]
    # 1e-9: 0.70 - 0.05 is 0.6499999... in floating point, which must still round down to 0.65.
    return math.floor((low - (second - low)) * 100 + 1e-9) / 100


def outcome(floor: float | None, scores: Scores) -> dict[str, int]:
    found = [d for _, d in scores.answers if d is not None]
    return {
        "answers_found": len(found),
        "answers_lost": sum(1 for d in found if floor is not None and d < floor),
        "no_answer": len(scores.no_answer),
        "no_answer_rejected": sum(
            1 for _, d in scores.no_answer if d is None or (floor is not None and d < floor)
        ),
    }


def leave_one_out(scores: Scores) -> dict[str, Any]:
    """Each question judged with the floor calibrated on the other questions' answers."""
    found = [(qid, d) for qid, d in scores.answers if d is not None]
    lost: list[str] = []
    for qid, d in found:
        floor = calibrate([x for other, x in found if other != qid])
        if floor is not None and d < floor:
            lost.append(qid)
    whole = calibrate([d for _, d in found])  # no-answer questions do not move the floor
    rejected = [
        qid for qid, d in scores.no_answer if d is None or (whole is not None and d < whole)
    ]
    return {
        "answers_found": len(found),
        "answers_lost": len(lost),
        "answers_lost_ids": lost,
        "no_answer": len(scores.no_answer),
        "no_answer_rejected": len(rejected),
        "no_answer_rejected_ids": rejected,
    }


def tradeoff(scores: Scores) -> list[dict[str, Any]]:
    """Answers lost and no-answer questions rejected at each floor between the observed scores."""
    observed = sorted({round(d, 4) for _, d in scores.answers + scores.no_answer if d is not None})
    return [{"floor": f, **outcome(f, scores)} for f in observed]


def beats(model: dict[str, Any], rule: dict[str, Any]) -> bool:
    return (
        model["answers_lost"] <= rule["answers_lost"]
        and model["no_answer_rejected"] > rule["no_answer_rejected"]
    )


async def train_collection(ctx: JobContext, collection: str, path: Path | None) -> dict[str, Any]:
    async def not_yet(why: str, **extra: Any) -> dict[str, Any]:
        return await register(
            ctx.conn,
            NAME,
            collection,
            n_samples=extra.pop("n", 0),
            metrics=extra,
            rule_metrics={},
            beats=False,
            artifact=None,
            eval_set=path.stem if path else None,
            collecting_data=True,
            notes=why,
        )

    if path is None:
        return await not_yet(f"no eval set for {collection} yet (rag_api/eval_sets)")
    questions, _ = load_questions(path, None)
    no_answer = sum(1 for q in questions if q.type == NO_ANSWER or not q.expected)
    if len(questions) < MIN_QUESTIONS or no_answer < MIN_NO_ANSWER:
        return await not_yet(
            f"the eval set has {len(questions)} questions, {no_answer} no-answer: it needs "
            f"{MIN_QUESTIONS} and {MIN_NO_ANSWER}",
            n=len(questions),
        )
    if ctx.rag is None:
        raise RuntimeError("RAG_ML_TOKEN is not set: scripts/issue-service-token.sh rag-ml")
    scores = await collect(ctx.rag, collection, questions)
    found = [d for _, d in scores.answers if d is not None]
    floor = calibrate(found)
    if floor is None:
        return await not_yet(
            f"{len(found)} answers found: is {collection} indexed?", n=len(questions)
        )
    model = leave_one_out(scores)
    rule = outcome(None, scores)  # no floor
    data = path.read_bytes()
    return await register(
        ctx.conn,
        NAME,
        collection,
        n_samples=len(questions),
        metrics={
            "floor": floor,
            "held_out": model,
            "whole_set": outcome(floor, scores),
            "method": "leave-one-out; floor = lowest answer score minus the gap to the second "
            "lowest, rounded down to 0.01",
            "tradeoff": tradeoff(scores),
        },
        rule_metrics={"floor": None, "held_out": rule},
        beats=beats(model, rule),
        artifact=pack({"floor": np.asarray([floor])}),
        eval_set=path.stem,
        eval_set_sha256=hashlib.sha256(data).hexdigest(),
        notes=(
            f"held out: {model['answers_lost']} of {model['answers_found']} answers lost, "
            f"{model['no_answer_rejected']} of {model['no_answer']} no-answer rejected "
            f"(rule: {rule['no_answer_rejected']})"
        ),
    )


async def train(ctx: JobContext, sets_dir: Path = SETS_DIR) -> list[dict[str, Any]]:
    results = []
    for collection in COLLECTIONS:
        path = sets_dir / f"{collection}.yaml"
        results.append(await train_collection(ctx, collection, path if path.is_file() else None))
    return results


register_trainer(NAME, train)

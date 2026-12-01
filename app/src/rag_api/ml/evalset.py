"""What the trainers that learn from a collection's eval set share (the questions rag_api.eval asks,
rag_api/eval_sets/<collection>.yaml): when a set counts, and how deep each question reads.

A set counts only once the owner confirmed it (`status: confirmed` in the file; docs/ML.md "Eval
sets"): python -m rag_api.eval_draft writes drafts (`status: draft`), and no model trains on one.
"""

from __future__ import annotations

from typing import Any

from rag_api.eval import NO_ANSWER, Question

CONFIRMED = "confirmed"
MIN_QUESTIONS = 40  # moks-cms's rule for its eval set (rag_eval.yaml): at least 40 questions...
MIN_NO_ANSWER = 6  # ...and at least 6 no-answer ones
TOP_K = 20  # chunks per question, as rag_api.eval asks (4 x the largest k)


def is_no_answer(q: Question) -> bool:
    return q.type == NO_ANSWER or not q.expected


def is_confirmed(data: dict[str, Any]) -> bool:
    return data.get("status") == CONFIRMED


def too_small(questions: list[Question]) -> str | None:
    """Why the set is too small to train on, or None."""
    no_answer = sum(1 for q in questions if is_no_answer(q))
    if len(questions) < MIN_QUESTIONS or no_answer < MIN_NO_ANSWER:
        return (
            f"the eval set has {len(questions)} questions, {no_answer} no-answer: it needs "
            f"{MIN_QUESTIONS} and {MIN_NO_ANSWER}"
        )
    return None


def unusable(questions: list[Question], data: dict[str, Any]) -> str | None:
    """Why no model may train on this set, or None: not confirmed by the owner, or too small."""
    if not is_confirmed(data):
        status = data.get("status") or "not marked confirmed"
        return f"the eval set is {status}: review it, then set status: {CONFIRMED}"
    return too_small(questions)

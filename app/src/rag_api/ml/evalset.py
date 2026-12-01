"""What the trainers that learn from a collection's eval set share (the questions rag_api.eval asks,
rag_api/eval_sets/<collection>.yaml): when a set is big enough, and how deep each question reads."""

from __future__ import annotations

from rag_api.eval import NO_ANSWER, Question

MIN_QUESTIONS = 40  # moks-cms's rule for its eval set (rag_eval.yaml): at least 40 questions...
MIN_NO_ANSWER = 6  # ...and at least 6 no-answer ones
TOP_K = 20  # chunks per question, as rag_api.eval asks (4 x the largest k)


def is_no_answer(q: Question) -> bool:
    return q.type == NO_ANSWER or not q.expected


def too_small(questions: list[Question]) -> str | None:
    """Why the set is too small to train on, or None."""
    no_answer = sum(1 for q in questions if is_no_answer(q))
    if len(questions) < MIN_QUESTIONS or no_answer < MIN_NO_ANSWER:
        return (
            f"the eval set has {len(questions)} questions, {no_answer} no-answer: it needs "
            f"{MIN_QUESTIONS} and {MIN_NO_ANSWER}"
        )
    return None

"""What POST /eval/draft asks the fast model (FAST_LLM_MODEL), and how its reply is read: questions
for a collection's eval set, which the owner reviews before any model trains on them (README "Eval
sets"; the client is python -m rag_api.eval_draft).

- answerable: one stored passage (a chunk of one document) and its doc_id; the questions must be
  answerable from that passage, worded the way a reader would ask, not copied from it.
- no-answer: the collection's doc_ids (what it holds); the questions must be on the collection's
  subject but answered by none of them, preferably near misses.

The question types are the ones of the cms_content set (moks-cms's rag_eval.yaml).
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag_api.config import VIRTUAL_MODELS

ANSWER_TYPES = ("concept", "how-to", "exact-term", "troubleshooting")
NO_ANSWER = "no-answer"
MAX_QUESTION_CHARS = 400

_TYPES_HELP = (
    "concept (what something is or why), how-to (steps to do something), exact-term (a command, "
    "flag, config key, error string or version), troubleshooting (something fails: why, what to do)"
)
_SYSTEM = (
    "You write questions for evaluating a search engine over one document collection. Reply with "
    'JSON only, no prose and no code fence: {"questions": [...]}.'
)


def describe(collection: str) -> str:
    """The collection's description, as its virtual model gives it (config.VIRTUAL_MODELS)."""
    for model in VIRTUAL_MODELS.values():
        if model.get("collection") == collection:
            return str(model.get("description") or collection)
    return collection


def answerable_messages(
    collection: str, doc_id: str, heading_path: str, text: str, count: int
) -> list[dict[str, str]]:
    where = f"{doc_id} › {heading_path}" if heading_path else doc_id
    user = (
        f"Collection: {collection}, {describe(collection)}.\n"
        f"Passage from document {where}:\n<<<\n{text}\n>>>\n\n"
        f"Write {count} question(s) that a user of this collection would ask and that this passage "
        "answers on its own. Rules:\n"
        "- Ask the way a reader would, in your own words. Do not copy distinctive phrases from the "
        "passage, except for exact-term questions about a command, flag, key, error or version.\n"
        "- Not about the passage or document itself (no 'what does this section say').\n"
        "- One question each: no 'and also'.\n"
        f"- type is one of: {_TYPES_HELP}.\n"
        'JSON: {"questions": [{"question": "...", "type": "concept"}]}'
    )
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def no_answer_messages(collection: str, doc_ids: list[str], count: int) -> list[dict[str, str]]:
    listing = "\n".join(doc_ids)
    user = (
        f"Collection: {collection}, {describe(collection)}.\n"
        f"Its documents ({len(doc_ids)} doc_ids):\n<<<\n{listing}\n>>>\n\n"
        f"Write {count} question(s) that a user of this collection could plausibly ask, on its "
        "subject, but that none of these documents answers. Near misses are best: a neighbouring "
        "tool, version, setting or task the collection does not cover, not an unrelated topic.\n"
        'JSON: {"questions": [{"question": "..."}]}'
    )
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}]


def parse(content: str, kind: str, count: int) -> list[dict[str, str]]:
    """The drafted questions, at most `count`; ValueError when the reply is not the JSON asked
    for."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    try:
        data: Any = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    items = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError('no "questions" list in the reply')
    out: list[dict[str, str]] = []
    for item in items[:count]:
        question = str((item or {}).get("question") or "").strip() if isinstance(item, dict) else ""
        if not question or len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"not a usable question: {str(item)[:120]!r}")
        if kind == NO_ANSWER:
            out.append({"question": question, "type": NO_ANSWER})
            continue
        qtype = str(item.get("type") or "").strip()
        if qtype not in ANSWER_TYPES:
            raise ValueError(f"type {qtype!r} is not one of {', '.join(ANSWER_TYPES)}")
        out.append({"question": question, "type": qtype})
    return out

"""Model kind fusion_weights: how much the dense list (bge-m3 cosine) and the sparse list (lexical)
count when hybrid search fuses them, per collection (README "ML models").

Rule: plain RRF, both lists alike (Qdrant's Fusion.RRF, as rag-api always searched). A request's own
fusion_weights (services with "eval") wins over both.

How Qdrant fuses with weights (its Rrf weights; qdrant_client/hybrid/fusion.py is the client's copy
of the server's code): the candidate at rank r (1 = best) of a list with weight w scores
1 / (r / w + k - 1), k = 2, summed over the lists it is in. Weights 1 and 1 are plain RRF,
1 / (r + 1). A weight above 1 lifts its list and flattens its curve (rank 4 at weight 4 scores like
rank 1 at weight 1), so both weights matter, not only their ratio.

Data: every answerable question of the collection's eval set, asked once through rag-api as service
rag-ml with plain RRF (fusion_weights [1, 1]), no floor, the reranker off and include_fusion_lists:
the dense and sparse lists as fused, each candidate with its doc_id. Fusion is then replayed offline
for each weight pair: documents in the order of their best chunk among the top 20 fused chunks, as
rag_api.eval ranks them.

Replay check, so the numbers describe the fusion that is served: replaying plain RRF must give every
chunk the score Qdrant gave it, and the chosen weights, asked of rag-api once more, must give the
replayed scores too. If either differs the trainer stops (the job fails) instead of registering.

Search: the dense and the sparse weight each from 1/8 to 8 in powers of two (49 pairs, plain RRF one
of them). The best pair finds the most questions in the top 3, then has the highest MRR, then lies
closest to plain RRF.

Held out: leave-one-out, each question ranked with the pair chosen on the other questions. The model
beats the rule when, held out, it finds more questions in the top 3 than plain RRF by more than
chance (McNemar's exact test, one-sided, p < 0.05, on the questions only one of the two finds there)
and its MRR is not lower. Needs a confirmed eval set (ml/evalset.py: 40 questions, 6 no-answer).

Stored: the two weights (npz), dense then sparse. Weights 1 and 1 are served as plain RRF.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from rag_api.config import COLLECTIONS
from rag_api.eval import SETS_DIR, Question, load_questions
from rag_api.ml.artifacts import pack
from rag_api.ml.evalset import TOP_K, is_no_answer, unusable
from rag_api.ml.job import JobContext, register_trainer
from rag_api.ml.kinds import Kind, register_kind
from rag_api.ml.train import register

NAME = "fusion_weights"
QDRANT_RRF_K = 2  # Qdrant's default k (qdrant_client.hybrid.fusion.DEFAULT_RANKING_CONSTANT_K)
PLAIN = (1.0, 1.0)
GRID = tuple(2.0**e for e in range(-3, 4))  # 1/8 ... 8, per list
HIT_AT = 3  # Recall@3, the eval's headline number
ALPHA = Fraction(1, 20)  # 0.05, exactly: McNemar's test, one-sided
TOLERANCE = 1e-5  # Qdrant scores in float32; rag-api rounds them to 6 decimals


def load(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> tuple[float, float]:
    weights = np.asarray(arrays["weights"], dtype=float)
    if weights.shape != (2,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("weights must be two positive numbers: dense, sparse")
    return float(weights[0]), float(weights[1])


KIND = register_kind(
    Kind(
        name=NAME,
        title="Fusion weights",
        rule="plain RRF: dense and sparse alike",
        load=load,
    )
)


# --- fusion, as Qdrant computes it ---------------------------------------------------------------


def rrf(rank: int, weight: float) -> float:
    return 1.0 / (rank / weight + QDRANT_RRF_K - 1)


def fuse(lists: Sequence[Sequence[str]], weights: Sequence[float]) -> list[tuple[str, float]]:
    """Every candidate with its weighted RRF score, best first. Equal scores go by the rank in the
    first list, then the second, then id (Qdrant's own order among equal scores is arbitrary)."""
    scores: dict[str, float] = {}
    ranks: dict[str, list[float]] = {}
    for i, (ids, weight) in enumerate(zip(lists, weights, strict=True)):
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + rrf(rank, weight)
            ranks.setdefault(cid, [math.inf] * len(lists))[i] = rank
    return sorted(scores.items(), key=lambda item: (-item[1], *ranks[item[0]], item[0]))


@dataclass
class Asked:
    """One answerable question and what rag-api fused for it."""

    id: str
    expected: list[str]
    dense: list[str]  # chunk ids, best first
    sparse: list[str]
    doc_of: dict[str, str]  # chunk id -> doc_id
    served: list[tuple[str, float]]  # the chunks rag-api returned, with their fused scores
    weights: list[float] | None  # what rag-api says it fused with (None = plain RRF)

    @property
    def lists(self) -> list[list[str]]:
        return [self.dense, self.sparse]

    def doc_rank(self, weights: Sequence[float]) -> int | None:
        """The rank of the first expected document among the top fused chunks' documents."""
        docs: list[str] = []
        for cid, _ in fuse(self.lists, weights)[:TOP_K]:
            doc = self.doc_of.get(cid, "")
            if doc and doc not in docs:
                docs.append(doc)
        return next((i for i, d in enumerate(docs, start=1) if d in self.expected), None)

    def replays(self, weights: Sequence[float]) -> bool:
        """Whether replaying `weights` gives the chunks rag-api served, with their scores: every
        served chunk scores the same, and nothing left out scores higher than the last one."""
        offline = dict(fuse(self.lists, weights))
        if len(self.served) != min(TOP_K, len(offline)):
            return False
        for cid, score in self.served:
            if cid not in offline or abs(offline[cid] - score) > TOLERANCE:
                return False
        served = {cid for cid, _ in self.served}
        last = self.served[-1][1] if self.served else math.inf
        return all(s <= last + TOLERANCE for cid, s in offline.items() if cid not in served)


def asked_from(q: Question, body: dict[str, Any]) -> Asked:
    lists = body.get("fusion_lists") or {}
    dense = lists.get("dense") or []
    sparse = lists.get("sparse") or []
    return Asked(
        id=q.id,
        expected=q.expected,
        dense=[str(c["id"]) for c in dense],
        sparse=[str(c["id"]) for c in sparse],
        doc_of={str(c["id"]): str(c.get("doc_id") or "") for c in [*dense, *sparse]},
        served=[(str(s["id"]), float(s["score"])) for s in body.get("sources") or []],
        weights=body.get("fusion_weights"),
    )


async def ask(rag: Any, collection: str, q: Question, weights: Sequence[float]) -> Asked:
    resp = await rag.post(
        "/query",
        json={
            "collection": collection,
            "query": q.question,
            "top_k": TOP_K,
            "include_answer": False,
            "min_dense_score": -1.0,  # no floor, also not an active model's
            "rerank": "off",
            "fusion_weights": list(weights),
            "include_fusion_lists": True,
        },
    )
    resp.raise_for_status()
    return asked_from(q, resp.json())


async def collect(rag: Any, collection: str, questions: list[Question]) -> list[Asked]:
    """Ask every answerable question once, fused by plain RRF (POST /query)."""
    return [await ask(rag, collection, q, PLAIN) for q in questions if not is_no_answer(q)]


async def verify(
    rag: Any, collection: str, questions: list[Question], weights: Sequence[float]
) -> list[str]:
    """Ask every answerable question with `weights`: the ids of those Qdrant did not fuse as the
    replay does (or did not fuse with the weights at all)."""
    wrong = []
    for q in questions:
        if is_no_answer(q):
            continue
        asked = await ask(rag, collection, q, weights)
        if asked.sparse:
            ok = asked.weights == list(weights) and asked.replays(weights)
        else:  # one list, nothing to weigh: rag-api fuses it as plain RRF
            ok = asked.weights is None and asked.replays(PLAIN)
        if not ok:
            wrong.append(q.id)
    return wrong


# --- choosing and judging the weights -----------------------------------------------------------


@dataclass
class Table:
    """Every question's document rank under every weight pair."""

    pairs: list[tuple[float, float]]
    ranks: dict[tuple[float, float], list[int | None]]

    @classmethod
    def of(cls, asked: list[Asked]) -> Table:
        pairs = list(product(GRID, GRID))
        return cls(pairs, {p: [a.doc_rank(p) for a in asked] for p in pairs})

    def best(self, leave_out: int | None = None) -> tuple[float, float]:
        """The pair with the most questions in the top 3, then the highest MRR, then the closest to
        plain RRF, on every question but `leave_out`."""

        def key(pair: tuple[float, float]) -> tuple[int, Fraction, float]:
            ranks = [r for i, r in enumerate(self.ranks[pair]) if i != leave_out]
            hits = sum(1 for r in ranks if hit(r))
            reciprocal = sum((Fraction(1, r) for r in ranks if r), Fraction(0))
            distance = abs(math.log2(pair[0])) + abs(math.log2(pair[1]))
            return hits, reciprocal, -distance

        return max(self.pairs, key=key)


def summary(ranks: list[int | None]) -> dict[str, Any]:
    n = len(ranks)
    out: dict[str, Any] = {"questions": n}
    for k in (1, 3, 5):
        out[f"recall@{k}"] = round(sum(1 for r in ranks if r and r <= k) / n, 4) if n else 0.0
    out["mrr"] = round(sum(1.0 / r for r in ranks if r) / n, 4) if n else 0.0
    return out


def hit(rank: int | None) -> bool:
    return rank is not None and rank <= HIT_AT


def mcnemar_p(gained: int, lost: int) -> Fraction:
    """McNemar's exact test, one-sided: how likely chance alone would make the model find at least
    `gained` of the gained + lost questions that only one of the two finds (exact)."""
    n = gained + lost
    return Fraction(sum(math.comb(n, x) for x in range(gained, n + 1)), 2**n)


def mcnemar(model_hits: list[bool], rule_hits: list[bool]) -> dict[str, Any]:
    gained = sum(1 for m, r in zip(model_hits, rule_hits, strict=True) if m and not r)
    lost = sum(1 for m, r in zip(model_hits, rule_hits, strict=True) if r and not m)
    return {"model_only": gained, "rule_only": lost, "p": round(float(mcnemar_p(gained, lost)), 6)}


def beats(model: list[int | None], rule: list[int | None]) -> tuple[bool, dict[str, Any]]:
    test = mcnemar([hit(r) for r in model], [hit(r) for r in rule])
    significant = mcnemar_p(test["model_only"], test["rule_only"]) < ALPHA
    model_rr = sum((Fraction(1, r) for r in model if r), Fraction(0))
    rule_rr = sum((Fraction(1, r) for r in rule if r), Fraction(0))
    return significant and model_rr >= rule_rr, test


def leave_one_out(table: Table, asked: list[Asked]) -> dict[str, Any]:
    """Each question ranked with the pair chosen on the others; how that compares with plain RRF."""
    chosen = [table.best(leave_out=i) for i in range(len(asked))]
    model = [table.ranks[pair][i] for i, pair in enumerate(chosen)]
    rule = table.ranks[PLAIN]
    wins, test = beats(model, rule)
    return {
        "beats": wins,
        "model": model,
        "rule": rule,
        "metrics": {
            **summary(model),
            "mcnemar": test,
            "gained_ids": [
                a.id for a, m, r in zip(asked, model, rule, strict=True) if hit(m) and not hit(r)
            ],
            "lost_ids": [
                a.id for a, m, r in zip(asked, model, rule, strict=True) if hit(r) and not hit(m)
            ],
            "chosen": {f"{d:g}:{s:g}": n for (d, s), n in Counter(chosen).most_common()},
        },
    }


def grid(table: Table) -> list[dict[str, Any]]:
    """Each pair on the whole set (in sample): Recall@3 and MRR."""
    rows = []
    for d, s in table.pairs:
        whole = summary(table.ranks[(d, s)])
        rows.append({"dense": d, "sparse": s, "recall@3": whole["recall@3"], "mrr": whole["mrr"]})
    return rows


# --- the trainer --------------------------------------------------------------------------------


async def train_collection(ctx: JobContext, collection: str, path: Path | None) -> dict[str, Any]:
    async def not_yet(why: str, n: int = 0) -> dict[str, Any]:
        return await register(
            ctx.conn,
            NAME,
            collection,
            n_samples=n,
            metrics={},
            rule_metrics={},
            beats=False,
            artifact=None,
            eval_set=path.stem if path else None,
            collecting_data=True,
            notes=why,
        )

    if path is None:
        return await not_yet(f"no eval set for {collection} yet (rag_api/eval_sets)")
    questions, data = load_questions(path, None)
    problem = unusable(questions, data)
    if problem:
        return await not_yet(problem, n=len(questions))
    if ctx.rag is None:
        raise RuntimeError("RAG_ML_TOKEN is not set: scripts/issue-service-token.sh rag-ml")
    asked = await collect(ctx.rag, collection, questions)
    if not any(a.doc_rank(PLAIN) for a in asked):
        return await not_yet(f"no expected document found: is {collection} indexed?", len(asked))
    wrong = [a.id for a in asked if a.weights is not None or not a.replays(PLAIN)]
    if wrong:
        raise RuntimeError(
            f"{collection}: replaying plain RRF does not give Qdrant's scores for {len(wrong)} of "
            f"{len(asked)} questions ({', '.join(wrong[:5])}): nothing registered"
        )

    table = Table.of(asked)
    held_out = leave_one_out(table, asked)
    weights = table.best()
    if weights != PLAIN:
        wrong = await verify(ctx.rag, collection, questions, weights)
        if wrong:
            raise RuntimeError(
                f"{collection}: Qdrant did not fuse with weights {list(weights)} as replayed for "
                f"{len(wrong)} of {len(asked)} questions ({', '.join(wrong[:5])}): nothing "
                "registered"
            )
    model, rule = held_out["metrics"], summary(held_out["rule"])
    test = model["mcnemar"]
    data = path.read_bytes()
    return await register(
        ctx.conn,
        NAME,
        collection,
        n_samples=len(asked),
        metrics={
            "weights": {"dense": weights[0], "sparse": weights[1]},
            "held_out": model,
            "whole_set": summary(table.ranks[weights]),
            "grid": grid(table),
            "method": "leave-one-out over dense and sparse weights 1/8..8 (powers of two); "
            "beats plain RRF when McNemar's exact one-sided p < 0.05 on hits at 3 and MRR is "
            "not lower; Qdrant's fusion checked against the replay",
        },
        rule_metrics={"weights": {"dense": 1.0, "sparse": 1.0}, "held_out": rule},
        beats=held_out["beats"],
        artifact=pack({"weights": np.asarray(weights)}),
        eval_set=path.stem,
        eval_set_sha256=hashlib.sha256(data).hexdigest(),
        notes=(
            f"held out: Recall@3 {model['recall@3']} (plain RRF {rule['recall@3']}), MRR "
            f"{model['mrr']} ({rule['mrr']}); {test['model_only']} questions gained, "
            f"{test['rule_only']} lost, p {test['p']}; weights dense {weights[0]:g}, sparse "
            f"{weights[1]:g}"
        ),
    )


async def train(ctx: JobContext, sets_dir: Path = SETS_DIR) -> list[dict[str, Any]]:
    results = []
    for collection in COLLECTIONS:
        path = sets_dir / f"{collection}.yaml"
        results.append(await train_collection(ctx, collection, path if path.is_file() else None))
    return results


register_trainer(NAME, train)

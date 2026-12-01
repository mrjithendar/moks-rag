"""Model kind ranker: the order of a search's results, learned from relevance feedback, per
collection (docs/ML.md "Models").

Rule: the order the search gave (fused, then the reranker's when it ran).

Model: LightGBM's lambdarank on features each returned chunk already has (FEATURES: no extra call).
It reorders the chunks a search returns; it never brings back one the search did not return. Equal
scores keep the search's order, so a model that learned nothing is the rule.

Data: POST /feedback grades (2 relevant, 1 partly, 0 not) joined to the search they judge in
rag_query_log (request_id, service, collection; a request_id logged twice there is ambiguous and
left out). The features come from that log row, computed by `features` exactly as rag-api computes
them when serving, in the order the search had before any ranker (`position`). A document's grade
is its latest judgement, whatever its source; each of its chunks in the list carries it. Only
judged chunks train.

Needs the collection's own confirmed eval set and at least 100 feedback labels on documents its
logged searches returned (the ML plan).

Held out, in time: each search is judged with a model trained only on the days before it (forward
chaining by day), once those days hold 100 labels; no split ratio is chosen. Metric: NDCG@5 over
the judged documents of the search, in the order of their first chunk (unjudged documents are left
out, not counted as irrelevant). It beats the rule when its NDCG@5 is higher on more searches than
chance explains (ml/judge.sign_test: one-sided p < 0.05 on the searches where the two differ) and
its mean is not lower.

Stored: the trees as numpy arrays and the feature names. rag-api scores them in numpy (its image has
no LightGBM); the trainer stops if those scores differ from LightGBM's.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from rag_api.config import COLLECTIONS
from rag_api.eval import SETS_DIR, load_questions
from rag_api.ml.artifacts import pack
from rag_api.ml.evalset import unusable
from rag_api.ml.job import JobContext, register_trainer
from rag_api.ml.judge import sign_test
from rag_api.ml.kinds import Kind, register_kind
from rag_api.ml.train import register

NAME = "ranker"
MIN_LABELS = 100  # the ML plan: no ranker before 100 labels
NDCG_AT = 5
FEATURES = (
    "position",  # 1 = first, in the search's own order
    "score",  # the fused score
    "dense_score",  # cosine to the query
    "rerank_score",  # the cross-encoder's, when it ran
    "dense_gap",  # dense_score minus the best dense_score of the list
    "chunk_index",  # where the chunk sits in its document
    "doc_chunks",  # chunks of the same document in the list
    "doc_first",  # 1 for the first chunk of its document in the list
    "query_words",
)
PARITY = 1e-9  # numpy's scores against LightGBM's
ZERO = 1e-35  # LightGBM's kZeroThreshold
MISSING = {"None": 0, "Zero": 1, "NaN": 2}  # LightGBM's missing_type


def _num(value: Any) -> float:
    return float(value) if value is not None else math.nan


def features(query: str, results: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """One row per result, in the search's own order: FEATURES. `results` carry doc_id,
    chunk_index, score, dense_score and rerank_score, as rag_query_log stores them."""
    x = np.full((len(results), len(FEATURES)), math.nan)
    dense = [_num(r.get("dense_score")) for r in results]
    top = max((d for d in dense if not math.isnan(d)), default=math.nan)
    docs = [str(r.get("doc_id") or "") for r in results]
    counts = Counter(docs)
    words = len(query.split())
    seen: set[str] = set()
    for i, r in enumerate(results):
        x[i] = [
            i + 1,
            _num(r.get("score")),
            dense[i],
            _num(r.get("rerank_score")),
            dense[i] - top,
            _num(r.get("chunk_index")),
            counts[docs[i]],
            0.0 if docs[i] in seen else 1.0,
            words,
        ]
        seen.add(docs[i])
    return x


# --- the trees, in numpy --------------------------------------------------------------------------


@dataclass(frozen=True)
class Forest:
    """LightGBM's trees as arrays: one entry per node; a leaf has feature -1 and a value."""

    feature: np.ndarray
    threshold: np.ndarray
    default_left: np.ndarray
    missing: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    roots: np.ndarray

    def score(self, x: np.ndarray) -> np.ndarray:
        """The sum of every tree's leaf for each row, deciding each split as LightGBM does
        (tree.h NumericalDecision): a missing value takes the default side."""
        node = np.tile(self.roots, (x.shape[0], 1))
        rows = np.arange(x.shape[0])[:, None]
        for _ in range(len(self.feature)):
            f = self.feature[node]
            inner = f >= 0
            if not inner.any():
                break
            v = x[rows, np.where(inner, f, 0)]
            kind = self.missing[node]
            v = np.where(np.isnan(v) & (kind != MISSING["NaN"]), 0.0, v)
            absent = ((kind == MISSING["Zero"]) & (np.abs(v) <= ZERO)) | (
                (kind == MISSING["NaN"]) & np.isnan(v)
            )
            go_left = np.where(absent, self.default_left[node], v <= self.threshold[node])
            node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
        return self.value[node].sum(axis=1)

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "feature": self.feature,
            "threshold": self.threshold,
            "default_left": self.default_left,
            "missing": self.missing,
            "left": self.left,
            "right": self.right,
            "value": self.value,
            "roots": self.roots,
            "features": np.asarray(FEATURES),
        }


@dataclass(frozen=True)
class Ranker:
    forest: Forest

    def order(
        self, query: str, results: Sequence[Mapping[str, Any]]
    ) -> tuple[list[int], list[float]]:
        """The results' indices best first (equal scores keep the search's order), and each
        result's score."""
        scores = self.forest.score(features(query, results))
        order = sorted(range(len(results)), key=lambda i: (-scores[i], i))
        return order, [float(s) for s in scores]


def from_lightgbm(dump: dict[str, Any]) -> Forest:
    """A LightGBM model (Booster.dump_model()) as a Forest; only numerical splits."""
    if dump.get("average_output") or dump.get("num_tree_per_iteration", 1) != 1:
        raise ValueError("only a plain boosted model of one tree per iteration")
    nodes: dict[str, list[Any]] = {k: [] for k in ("f", "t", "d", "m", "l", "r", "v")}

    def add(node: dict[str, Any]) -> int:
        i = len(nodes["f"])
        for k, blank in zip("ftdmlrv", (-1, 0.0, False, 0, -1, -1, 0.0), strict=True):
            nodes[k].append(blank)
        if "split_feature" not in node:
            nodes["v"][i] = float(node["leaf_value"])
            return i
        if node.get("decision_type") != "<=":
            raise ValueError(f"split {node.get('decision_type')!r}: only numerical splits")
        nodes["f"][i] = int(node["split_feature"])
        nodes["t"][i] = float(node["threshold"])
        nodes["d"][i] = bool(node["default_left"])
        nodes["m"][i] = MISSING[str(node["missing_type"])]
        nodes["l"][i] = add(node["left_child"])
        nodes["r"][i] = add(node["right_child"])
        return i

    roots = [add(tree["tree_structure"]) for tree in dump["tree_info"]]
    return Forest(
        feature=np.asarray(nodes["f"], dtype=np.int32),
        threshold=np.asarray(nodes["t"], dtype=float),
        default_left=np.asarray(nodes["d"], dtype=bool),
        missing=np.asarray(nodes["m"], dtype=np.uint8),
        left=np.asarray(nodes["l"], dtype=np.int32),
        right=np.asarray(nodes["r"], dtype=np.int32),
        value=np.asarray(nodes["v"], dtype=float),
        roots=np.asarray(roots, dtype=np.int32),
    )


def load(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> Ranker:
    names = tuple(str(n) for n in np.asarray(arrays["features"]).tolist())
    if names != FEATURES:
        raise ValueError(f"trained on features {names}, rag-api computes {FEATURES}")
    forest = Forest(
        feature=np.asarray(arrays["feature"], dtype=np.int32),
        threshold=np.asarray(arrays["threshold"], dtype=float),
        default_left=np.asarray(arrays["default_left"], dtype=bool),
        missing=np.asarray(arrays["missing"], dtype=np.uint8),
        left=np.asarray(arrays["left"], dtype=np.int32),
        right=np.asarray(arrays["right"], dtype=np.int32),
        value=np.asarray(arrays["value"], dtype=float),
        roots=np.asarray(arrays["roots"], dtype=np.int32),
    )
    n = len(forest.feature)
    columns = (forest.threshold, forest.default_left, forest.missing, forest.left, forest.right)
    if forest.feature.ndim != 1 or any(a.shape != (n,) for a in (*columns, forest.value)):
        raise ValueError("node arrays must be one-dimensional and of one length")
    roots = forest.roots
    if roots.ndim != 1 or not len(roots) or not ((roots >= 0) & (roots < n)).all():
        raise ValueError("roots must index nodes")
    inner = forest.feature >= 0
    if (forest.feature >= len(FEATURES)).any() or (forest.feature < -1).any():
        raise ValueError("a split names a feature rag-api does not compute")
    children = np.concatenate([forest.left[inner], forest.right[inner]])
    if not ((children > 0) & (children < n)).all():
        raise ValueError("children must index nodes")
    if not set(np.unique(forest.missing).tolist()) <= set(MISSING.values()):
        raise ValueError("unknown missing_type")
    if np.isnan(forest.threshold).any() or not np.isfinite(forest.value).all():
        raise ValueError("thresholds and leaf values must be numbers")
    return Ranker(forest)


KIND = register_kind(
    Kind(
        name=NAME,
        title="Result ranker",
        rule="the order the search gave (fused, then reranked when the reranker ran)",
        load=load,
    )
)


# --- data ----------------------------------------------------------------------------------------


@dataclass
class Search:
    """One logged search with its judgements."""

    id: int
    day: date
    query: str
    results: list[dict[str, Any]]  # in the search's own order (before any ranker)
    grades: dict[str, int] = field(default_factory=dict)  # doc_id -> latest grade, docs returned

    @property
    def docs(self) -> list[str]:
        return [str(r.get("doc_id") or "") for r in self.results]

    @property
    def labels(self) -> list[int | None]:
        return [self.grades.get(d) for d in self.docs]


def own_order(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A logged result list in the search's own order: `position` (before the ranker), or `rank`
    for rows logged before there was one."""
    return sorted(results, key=lambda r: int(r.get("position") or r.get("rank") or 0))


async def judged_searches(conn: Any, collection: str) -> list[Search]:
    cur = await conn.execute(
        "select q.id, q.at, q.query, q.results, f.doc_id, f.grade "
        "from rag_query_log q join rag_feedback f on f.request_id = q.request_id "
        "and f.service = q.service and f.collection = q.collection "
        "where q.collection = %s and q.endpoint in ('query', 'chat') and not exists ("
        "select 1 from rag_query_log o where o.request_id = q.request_id "
        "and o.service = q.service and o.collection = q.collection and o.id <> q.id) "
        "order by q.at, q.id, f.at, f.id",
        (collection,),
    )
    searches: dict[int, Search] = {}
    for qid, at, query, results, doc_id, grade in await cur.fetchall():
        search = searches.get(qid)
        if search is None:
            search = searches[qid] = Search(qid, at.date(), str(query), own_order(results or []))
        if str(doc_id) in search.docs:
            search.grades[str(doc_id)] = int(grade)  # later rows win: the latest judgement
    return [s for s in searches.values() if s.grades]


def label_count(searches: Sequence[Search]) -> int:
    return sum(len(s.grades) for s in searches)


# --- training and judging ------------------------------------------------------------------------


def fit(searches: Sequence[Search]) -> Any:
    """LightGBM's lambdarank (the rag-ml image's extra), its defaults, deterministic, on the
    judged chunks of `searches`."""
    import lightgbm as lgb

    rows, labels, groups = [], [], []
    for s in searches:
        x = features(s.query, s.results)
        judged = [i for i, label in enumerate(s.labels) if label is not None]
        rows.append(x[judged])
        labels += [s.labels[i] for i in judged]
        groups.append(len(judged))
    model = lgb.LGBMRanker(
        objective="lambdarank", deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1
    )
    model.fit(np.vstack(rows), np.asarray(labels), group=groups)
    return model


def gain(grade: int) -> float:
    return float(2**grade - 1)


def ndcg(search: Search, order: Sequence[int]) -> float | None:
    """NDCG@5 of `order` (result indices) over the search's judged documents; None when none of
    them is relevant (nothing to put first)."""
    docs = list(dict.fromkeys(search.docs[i] for i in order))
    judged = [d for d in docs if d in search.grades][:NDCG_AT]
    ideal = sorted(search.grades.values(), reverse=True)[:NDCG_AT]
    best = sum(gain(g) / math.log2(i + 2) for i, g in enumerate(ideal))
    if best == 0:
        return None
    return sum(gain(search.grades[d]) / math.log2(i + 2) for i, d in enumerate(judged)) / best


def forward_chaining(searches: Sequence[Search]) -> dict[str, Any]:
    """Each search judged by a model trained on the days before its own, once those hold
    MIN_LABELS labels: the model's and the rule's NDCG@5 for every such search."""
    model_ndcg, rule_ndcg, judged_ids = [], [], []
    for day in sorted({s.day for s in searches}):
        before = [s for s in searches if s.day < day]
        if label_count(before) < MIN_LABELS:
            continue
        booster = fit(before)
        for s in (s for s in searches if s.day == day):
            scores = booster.predict(features(s.query, s.results))
            by_model = sorted(range(len(s.results)), key=lambda i: (-scores[i], i))
            m, r = ndcg(s, by_model), ndcg(s, range(len(s.results)))
            if m is None or r is None:
                continue
            model_ndcg.append(m)
            rule_ndcg.append(r)
            judged_ids.append(s.id)
    return {"model": model_ndcg, "rule": rule_ndcg, "ids": judged_ids}


def mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


# --- the trainer ---------------------------------------------------------------------------------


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
        return await not_yet(problem)
    searches = await judged_searches(ctx.conn, collection)
    labels = label_count(searches)
    if labels < MIN_LABELS:
        return await not_yet(
            f"{labels} feedback labels on documents {collection}'s logged searches returned; "
            f"the ranker needs {MIN_LABELS} (POST /feedback)",
            n=labels,
        )
    held = forward_chaining(searches)
    if not held["model"]:
        return await not_yet(
            f"{labels} labels, but no search judged on a later day than the first {MIN_LABELS}: "
            "nothing to hold out yet",
            n=labels,
        )
    wins, test = sign_test(held["model"], held["rule"])
    booster = fit(searches)
    forest = from_lightgbm(booster.booster_.dump_model())
    x = np.vstack([features(s.query, s.results) for s in searches])
    if not np.allclose(forest.score(x), booster.predict(x), atol=PARITY, rtol=0):
        raise RuntimeError("the ranker's numpy trees do not reproduce LightGBM's scores")
    data_bytes = path.read_bytes()
    model, rule = mean(held["model"]), mean(held["rule"])
    return await register(
        ctx.conn,
        NAME,
        collection,
        n_samples=labels,
        metrics={
            "held_out": {"searches": len(held["model"]), f"ndcg@{NDCG_AT}": model, "sign": test},
            "searches": len(searches),
            "labels": labels,
            "days": len({s.day for s in searches}),
            "trees": int(len(forest.roots)),
            "features": list(FEATURES),
            "importance": dict(
                zip(FEATURES, (int(v) for v in booster.booster_.feature_importance()), strict=True)
            ),
            "method": "LightGBM lambdarank (defaults) on feedback joined to the query log; held "
            "out by forward chaining over days; beats the rule when a one-sided sign test on "
            f"per-search NDCG@{NDCG_AT} gives p < 0.05 and the mean is not lower",
        },
        rule_metrics={"held_out": {"searches": len(held["rule"]), f"ndcg@{NDCG_AT}": rule}},
        beats=wins,
        artifact=pack(forest.arrays()),
        eval_set=path.stem,
        eval_set_sha256=hashlib.sha256(data_bytes).hexdigest(),
        notes=(
            f"held out: NDCG@{NDCG_AT} {model} (rule {rule}) on {len(held['model'])} searches; "
            f"better on {test['better']}, worse on {test['worse']}, p {test['p']}"
        ),
    )


async def train(ctx: JobContext, sets_dir: Path = SETS_DIR) -> list[dict[str, Any]]:
    results = []
    for collection in COLLECTIONS:
        path = sets_dir / f"{collection}.yaml"
        results.append(await train_collection(ctx, collection, path if path.is_file() else None))
    return results


register_trainer(NAME, train)

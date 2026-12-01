"""Model kind router: which collections a search that names none (`"collection": "auto"`) reads
(docs/ML.md "Models"). One model for every collection ("*").

Rule: every collection the caller may read, searched alike, the hits merged by dense score.

Model: a multinomial logistic regression on the query's bge-m3 dense vector, the one the search
computes anyway (no LLM call, no second embedding). When its likeliest collection reaches the
probability threshold it was trained with, only that collection is searched; otherwise the rule.

Teacher: FAST_LLM_MODEL (Haiku), asked through rag-api (POST /eval/route-labels, labeling.py) which
collection answers each distinct query of the query log (rag_query_log: what callers really ask).
Each text is labelled once: rag_ml_labels keeps the label under the text's sha256, never the text.
Texts labelled "none", or with a collection that has no confirmed eval set, are left out: the
router only routes to collections it can be judged on. So are texts equal to an eval question.

Student: scikit-learn's LogisticRegression, C chosen on its default grid by 5-fold stratified
cross-validation (no shuffling: no random number) on log loss, on the vectors of POST /eval/embed
(computed as searches compute them). Stored as numpy arrays (weights, bias, classes, threshold);
rag-api computes the softmax itself, and the trainer stops if its probabilities differ from
scikit-learn's.

Held out: the answerable questions of the confirmed eval sets, never trained on, each asked twice
through rag-api as rag-ml ("auto", no floor, reranker off): of every collection (route "all", the
rule) and of the router's likeliest collection only (route = it). The threshold is chosen by
leave-one-out: each question judged with the threshold chosen on the others, among 0, the midpoints
between their probabilities and NEVER (the most questions in the top 3, then the highest MRR, then
the highest threshold: the closest to the rule). It beats the rule as ml/judge.py says.

Needs confirmed eval sets for at least two collections, and at least 40 teacher-labelled queries
for each (moks-cms's eval-set size). Until then: collecting_data, saying how many there are.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from rag_api.config import COLLECTIONS
from rag_api.eval import SETS_DIR, load_questions
from rag_api.ml.artifacts import pack
from rag_api.ml.evalset import MIN_QUESTIONS, TOP_K, is_no_answer, unusable
from rag_api.ml.job import JobContext, register_trainer
from rag_api.ml.judge import beats, changed, hit, reciprocal, summary
from rag_api.ml.kinds import GLOBAL, Kind, register_kind
from rag_api.ml.train import register

NAME = "router"
NEVER = 2.0  # a threshold above every probability: never route (the rule)
LABEL_BATCH = 25  # queries per POST /eval/route-labels (it takes up to 50)
EMBED_BATCH = 32  # texts per POST /eval/embed (it takes up to 64)
PARITY = 1e-9  # numpy's softmax against scikit-learn's predict_proba
CS = tuple(float(c) for c in np.logspace(-4, 4, 10))  # scikit-learn's default grid for C


@dataclass(frozen=True)
class Router:
    weights: np.ndarray  # (classes, dimension)
    bias: np.ndarray  # (classes,)
    classes: tuple[str, ...]
    threshold: float

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        """Softmax over the classes, for one vector (dimension,) or a batch (n, dimension)."""
        z = x @ self.weights.T + self.bias
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def route(self, dense: list[float]) -> tuple[str, float]:
        """The likeliest collection for a query vector, and its probability."""
        x = np.asarray(dense, dtype=float)
        if x.shape != (self.weights.shape[1],):
            raise ValueError(f"a query vector of {x.shape} for a router of {self.weights.shape[1]}")
        p = self.probabilities(x)
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])


def load(arrays: dict[str, np.ndarray], metrics: dict[str, Any]) -> Router:
    weights = np.asarray(arrays["weights"], dtype=float)
    bias = np.asarray(arrays["bias"], dtype=float)
    classes = tuple(str(c) for c in np.asarray(arrays["classes"]).tolist())
    threshold = np.asarray(arrays["threshold"], dtype=float)
    if weights.ndim != 2 or weights.shape[0] < 2 or bias.shape != (weights.shape[0],):
        raise ValueError("weights must be (classes, dimension) and bias (classes,), classes >= 2")
    if len(classes) != weights.shape[0] or len(set(classes)) != len(classes):
        raise ValueError("classes must name each row of weights once")
    if not set(classes) <= set(COLLECTIONS):
        raise ValueError(f"unknown collections in {classes}")
    if not (np.isfinite(weights).all() and np.isfinite(bias).all()):
        raise ValueError("weights and bias must be finite")
    if threshold.shape != (1,) or not 0.0 <= threshold[0] <= NEVER:
        raise ValueError(f"threshold must be one number within 0..{NEVER}")
    return Router(weights, bias, classes, float(threshold[0]))


KIND = register_kind(
    Kind(
        name=NAME,
        title="Query router",
        rule='"auto": every collection the caller may read, merged by dense score',
        load=load,
        collections=(GLOBAL,),
    )
)


def normalized(text: str) -> str:
    return " ".join(text.split())


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalized(text).encode()).hexdigest()


# --- data ----------------------------------------------------------------------------------------


@dataclass
class Question:
    id: str  # <collection>/<question id>
    collection: str
    question: str
    expected: list[str]


def eval_sets(sets_dir: Path) -> tuple[list[Question], list[str], dict[str, str], str]:
    """The answerable questions of the confirmed sets, their collections, why the others do not
    count, and one sha256 over the sets used."""
    questions: list[Question] = []
    classes: list[str] = []
    problems: dict[str, str] = {}
    digest = hashlib.sha256()
    for collection in COLLECTIONS:
        path = sets_dir / f"{collection}.yaml"
        if not path.is_file():
            problems[collection] = "no eval set"
            continue
        loaded, data = load_questions(path, None)
        problem = unusable(loaded, data)
        if problem:
            problems[collection] = problem
            continue
        classes.append(collection)
        digest.update(path.read_bytes())
        questions += [
            Question(f"{collection}/{q.id}", collection, q.question, q.expected)
            for q in loaded
            if not is_no_answer(q)
        ]
    return questions, classes, problems, digest.hexdigest()


async def query_log_texts(conn: Any) -> list[str]:
    """Every distinct query the query log holds (POST /query and chat), in a fixed order."""
    cur = await conn.execute(
        "select distinct query from rag_query_log where endpoint in ('query', 'chat') "
        "and length(btrim(query)) > 0 order by query"
    )
    return [str(row[0]) for row in await cur.fetchall()]


async def teacher_labels(conn: Any, rag: Any, texts: list[str]) -> tuple[dict[str, str], int]:
    """Each text's label: kept ones from rag_ml_labels, the rest asked of the teacher (and kept).
    Returns the labels by text and how many were asked now."""
    keys = {text: text_sha256(text) for text in texts}
    cur = await conn.execute(
        "select text_sha256, label from rag_ml_labels where kind = %s and text_sha256 = any(%s)",
        (NAME, list(set(keys.values()))),
    )
    kept = {str(k): str(label) for k, label in await cur.fetchall()}
    missing = [text for text in texts if keys[text] not in kept]
    for start in range(0, len(missing), LABEL_BATCH):
        batch = missing[start : start + LABEL_BATCH]
        resp = await rag.post("/eval/route-labels", json={"queries": batch})
        resp.raise_for_status()
        body = resp.json()
        for text, label in zip(batch, body["labels"], strict=True):
            kept[keys[text]] = label
            await conn.execute(
                "insert into rag_ml_labels (kind, text_sha256, teacher, label) values "
                "(%s, %s, %s, %s) on conflict (kind, text_sha256) do nothing",
                (NAME, keys[text], body["model"], label),
            )
    return {text: kept[keys[text]] for text in texts}, len(missing)


async def embed(rag: Any, texts: list[str]) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        resp = await rag.post("/eval/embed", json={"texts": texts[start : start + EMBED_BATCH]})
        resp.raise_for_status()
        vectors += resp.json()["vectors"]
    return np.asarray(vectors, dtype=float)


async def rank(rag: Any, q: Question, route: str) -> int | None:
    """Where an "auto" search routed `route` (all, or a collection) puts q's first expected
    document, among the documents of its top 20 chunks; None when not there."""
    resp = await rag.post(
        "/query",
        json={
            "collection": "auto",
            "route": route,
            "query": q.question,
            "top_k": TOP_K,
            "include_answer": False,
            "min_dense_score": -1.0,
            "rerank": "off",
        },
    )
    resp.raise_for_status()
    docs: list[tuple[str, str]] = []
    for s in resp.json().get("sources") or []:
        doc = (str(s.get("collection") or ""), str(s.get("doc_id") or ""))
        if doc[1] and doc not in docs:
            docs.append(doc)
    wanted = {(q.collection, d) for d in q.expected}
    return next((i for i, doc in enumerate(docs, start=1) if doc in wanted), None)


# --- the student ---------------------------------------------------------------------------------


def fit(x: np.ndarray, y: list[str]) -> tuple[Router, dict[str, float]]:
    """Logistic regression (scikit-learn, in the rag-ml image only) as a Router with no threshold
    yet. C is chosen among CS by 5-fold stratified cross-validation (no shuffling) on log loss: the
    probabilities decide the routing, so they must be calibrated. Also returns the chosen C, its
    cross-validated log loss and agreement with the teacher."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    classes = sorted(set(y))
    folds = StratifiedKFold(n_splits=5)
    scored = []
    for c in CS:
        held = cross_val_predict(
            LogisticRegression(C=c, max_iter=5000), x, y, cv=folds, method="predict_proba"
        )
        scored.append((log_loss(y, held, labels=classes), -c, c, held))
    loss, _, best_c, held = min(scored, key=lambda row: row[:2])  # ties: the smaller C
    model = LogisticRegression(C=best_c, max_iter=5000).fit(x, y)
    weights, bias = np.asarray(model.coef_, float), np.asarray(model.intercept_, float)
    if len(classes) == 2:  # one row for P(second class): as a softmax, the first row is zero
        weights = np.vstack([np.zeros_like(weights[0]), weights[0]])
        bias = np.asarray([0.0, bias[0]])
    router = Router(weights, bias, tuple(str(c) for c in model.classes_), NEVER)
    if not np.allclose(router.probabilities(x), model.predict_proba(x), atol=PARITY, rtol=0):
        raise RuntimeError("the router's softmax does not reproduce scikit-learn's probabilities")
    agreement = float(np.mean(np.asarray(classes)[held.argmax(axis=1)] == np.asarray(y)))
    return router, {
        "C": float(best_c),
        "cv_log_loss": float(loss),
        "teacher_agreement_cv": agreement,
    }


# --- the threshold, held out ---------------------------------------------------------------------


@dataclass
class Outcomes:
    probability: list[float]  # each question's likeliest-collection probability
    routed: list[int | None]  # its rank searching that collection only
    rule: list[int | None]  # its rank searching every collection

    def at(self, i: int, threshold: float) -> int | None:
        return self.routed[i] if self.probability[i] >= threshold else self.rule[i]


def candidates(probabilities: list[float]) -> list[float]:
    """0 (route every question), the midpoints between the distinct probabilities (a boundary
    halfway between two observed questions, not on either), and NEVER (the rule)."""
    p = sorted(set(probabilities))
    return [0.0, *[(a + b) / 2 for a, b in zip(p, p[1:], strict=False)], NEVER]


def choose(o: Outcomes, leave_out: int | None = None) -> float:
    """The threshold, among the candidates of every question but `leave_out`: the most questions
    in the top 3, then the highest MRR, then the highest threshold (the closest to the rule)."""
    keep = [i for i in range(len(o.rule)) if i != leave_out]

    def key(t: float) -> tuple[int, Fraction, float]:
        ranks = [o.at(i, t) for i in keep]
        return sum(1 for r in ranks if hit(r)), reciprocal(ranks), t

    return max(candidates([o.probability[i] for i in keep]), key=key)


def leave_one_out(o: Outcomes, ids: list[str]) -> dict[str, Any]:
    thresholds = [choose(o, leave_out=i) for i in range(len(ids))]
    model = [o.at(i, t) for i, t in enumerate(thresholds)]
    wins, test = beats(model, o.rule)
    routed = sum(1 for i, t in enumerate(thresholds) if o.probability[i] >= t)
    return {
        "beats": wins,
        "metrics": {
            **summary(model),
            "mcnemar": test,
            **changed(ids, model, o.rule),
            "routed_share": round(routed / len(ids), 4) if ids else 0.0,
        },
    }


# --- the trainer ---------------------------------------------------------------------------------


async def train(ctx: JobContext, sets_dir: Path = SETS_DIR) -> list[dict[str, Any]]:
    async def not_yet(why: str, n: int = 0, eval_set: str | None = None) -> list[dict[str, Any]]:
        return [
            await register(
                ctx.conn,
                NAME,
                GLOBAL,
                n_samples=n,
                metrics={},
                rule_metrics={},
                beats=False,
                artifact=None,
                eval_set=eval_set,
                collecting_data=True,
                notes=why,
            )
        ]

    questions, classes, problems, sets_sha = eval_sets(sets_dir)
    if len(classes) < 2:
        why = "; ".join(f"{c}: {p}" for c, p in problems.items())
        return await not_yet(
            f"the router needs confirmed eval sets for two collections or more; has "
            f"{', '.join(classes) or 'none'} ({why})"
        )
    eval_set = "+".join(classes)
    asked = {normalized(q.question) for q in questions}
    texts = [t for t in await query_log_texts(ctx.conn) if normalized(t) not in asked]
    if not texts:
        return await not_yet("the query log holds no queries yet", eval_set=eval_set)
    if ctx.rag is None:
        raise RuntimeError("RAG_ML_TOKEN is not set: scripts/issue-service-token.sh rag-ml")
    labels, asked_now = await teacher_labels(ctx.conn, ctx.rag, texts)
    train_texts = [t for t in texts if labels[t] in classes]
    counts = Counter(labels[t] for t in train_texts)
    short = {c: counts.get(c, 0) for c in classes if counts.get(c, 0) < MIN_QUESTIONS}
    if short:
        have = ", ".join(f"{c} {counts.get(c, 0)}" for c in classes)
        return await not_yet(
            f"teacher-labelled queries per collection: {have}; each needs {MIN_QUESTIONS}",
            n=len(train_texts),
            eval_set=eval_set,
        )

    router, student = fit(await embed(ctx.rag, train_texts), [labels[t] for t in train_texts])
    vectors = await embed(ctx.rag, [q.question for q in questions])
    best = [router.route(list(v)) for v in vectors]
    outcomes = Outcomes(
        probability=[p for _, p in best],
        routed=[await rank(ctx.rag, q, to) for q, (to, _) in zip(questions, best, strict=True)],
        rule=[await rank(ctx.rag, q, "all") for q in questions],
    )
    ids = [q.id for q in questions]
    held_out = leave_one_out(outcomes, ids)
    threshold = choose(outcomes)
    model = held_out["metrics"]
    rule = summary(outcomes.rule)
    test = model["mcnemar"]
    accuracy = sum(1 for q, (to, _) in zip(questions, best, strict=True) if to == q.collection)
    return [
        await register(
            ctx.conn,
            NAME,
            GLOBAL,
            n_samples=len(train_texts),
            metrics={
                "classes": list(router.classes),
                "threshold": threshold,
                "training_queries": dict(counts),
                "labelled_now": asked_now,
                "student": {k: round(v, 6) for k, v in student.items()},
                "eval_routing_accuracy": round(accuracy / len(questions), 4),
                "held_out": model,
                "whole_set": summary([outcomes.at(i, threshold) for i in range(len(ids))]),
                "method": "logistic regression on bge-m3 query vectors, distilled from "
                "FAST_LLM_MODEL's labels of the query log; threshold by leave-one-out on the "
                "confirmed eval sets; beats the rule when McNemar's exact one-sided p < 0.05 on "
                "hits at 3 and MRR is not lower",
            },
            rule_metrics={"held_out": rule},
            beats=held_out["beats"],
            artifact=pack(
                {
                    "weights": router.weights,
                    "bias": router.bias,
                    "classes": np.asarray(router.classes),
                    "threshold": np.asarray([threshold]),
                }
            ),
            eval_set=eval_set,
            eval_set_sha256=sets_sha,
            notes=(
                f"held out: Recall@3 {model['recall@3']} (rule {rule['recall@3']}), MRR "
                f"{model['mrr']} ({rule['mrr']}); {test['model_only']} questions gained, "
                f"{test['rule_only']} lost, p {test['p']}; routed {model['routed_share']:.0%}, "
                f"threshold {'never' if threshold >= NEVER else round(threshold, 4)}"
            ),
        )
    ]


register_trainer(NAME, train)

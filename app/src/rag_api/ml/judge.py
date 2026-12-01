"""How a model is judged against its rule on held-out data (docs/ML.md "Models"), the same for every
kind: on eval questions, the rank of each question's first expected document, None when it was not
found (fusion_weights, router); on graded searches, a score per search (ranker, `sign_test`).

A model beats its rule when, held out, it finds more questions in the top 3 than the rule by more
than chance (McNemar's exact test, one-sided, p < 0.05, on the questions only one of the two finds
there) and its MRR is not lower.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

HIT_AT = 3  # Recall@3, the eval's headline number
ALPHA = Fraction(1, 20)  # 0.05, exactly: McNemar's test, one-sided


def summary(ranks: list[int | None]) -> dict[str, Any]:
    n = len(ranks)
    out: dict[str, Any] = {"questions": n}
    for k in (1, 3, 5):
        out[f"recall@{k}"] = round(sum(1 for r in ranks if r and r <= k) / n, 4) if n else 0.0
    out["mrr"] = round(sum(1.0 / r for r in ranks if r) / n, 4) if n else 0.0
    return out


def hit(rank: int | None) -> bool:
    return rank is not None and rank <= HIT_AT


def reciprocal(ranks: list[int | None]) -> Fraction:
    """The sum of 1/rank, exactly (comparing MRRs without float ties)."""
    return sum((Fraction(1, r) for r in ranks if r), Fraction(0))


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
    return significant and reciprocal(model) >= reciprocal(rule), test


def changed(
    ids: list[str], model: list[int | None], rule: list[int | None]
) -> dict[str, list[str]]:
    """The questions the model found in the top 3 and the rule did not, and the other way round."""
    rows = list(zip(ids, model, rule, strict=True))
    return {
        "gained_ids": [i for i, m, r in rows if hit(m) and not hit(r)],
        "lost_ids": [i for i, m, r in rows if hit(r) and not hit(m)],
    }


TIE = 1e-12  # graded scores closer than this are equal


def sign_test(model: list[float], rule: list[float]) -> tuple[bool, dict[str, Any]]:
    """For graded per-search scores (the ranker's NDCG): the model beats the rule when it scores
    higher on more searches than chance explains (the sign test, one-sided: McNemar's binomial on
    the searches where the two differ, p < 0.05) and its mean is not lower."""
    pairs = list(zip(model, rule, strict=True))
    better = sum(1 for m, r in pairs if m > r + TIE)
    worse = sum(1 for m, r in pairs if r > m + TIE)
    significant = mcnemar_p(better, worse) < ALPHA
    not_lower = sum(model) >= sum(rule) - TIE * len(pairs)
    return significant and not_lower, {
        "better": better,
        "worse": worse,
        "p": round(float(mcnemar_p(better, worse)), 6),
    }

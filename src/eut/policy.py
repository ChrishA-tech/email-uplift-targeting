"""Turn uplift scores into an email plan and value it on held-out customers.

Value of emailing a group = (treated mean spend - control mean spend) * margin * customers - cost per email * customers.
Margin and cost are assumptions (not in the data): 30% gross margin, $0.10 per email.
Because assignment was random, the treated/control comparison inside any targeted group is unbiased."""
from __future__ import annotations

import numpy as np

MARGIN, COST = 0.30, 0.10


def value_of_targeting(score, t, spend, top: float, margin: float = MARGIN, cost: float = COST) -> dict:
    k = max(1, int(len(score) * top))
    o = np.argsort(-score)[:k]
    tt, ss = t[o], spend[o]
    inc_spend = ss[tt == 1].mean() - ss[tt == 0].mean()
    per_1000 = 1000 * (top * (inc_spend * margin - cost))  # per 1,000 customers in the base
    return {"top": top, "incremental_spend_per_targeted": float(inc_spend), "profit_per_1000_customers": float(per_1000)}


def bootstrap_policy(score, t, spend, top: float, n: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(score), len(score))
        out.append(value_of_targeting(score[i], t[i], spend[i], top)["profit_per_1000_customers"])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

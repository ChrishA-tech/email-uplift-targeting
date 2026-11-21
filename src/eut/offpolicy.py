"""Off-policy evaluation of 'which email to send each customer' on randomised data.

With each arm assigned with probability 1/3, the value of any policy pi is estimated without bias by inverse
propensity weighting: V(pi) = mean( spend_i * 1[arm_i == pi(x_i)] / p(arm_i) ) (Horvitz-Thompson)."""
from __future__ import annotations

import numpy as np


def ipw_value(arm: np.ndarray, spend: np.ndarray, chosen: np.ndarray, propensity: dict) -> float:
    p = np.array([propensity[a] for a in arm])
    return float(np.mean(spend * (arm == chosen) / p))


def compare(arm, spend, policies: dict, propensity: dict, n_boot: int = 2000, seed: int = 0, cost: float = 0.10,
            margin: float = 0.30, ref: str = "email_all_mens") -> dict:
    """Profit per 1,000 customers for each policy (margin on spend minus email cost), with bootstrap CIs and the
    difference against a reference policy (default: emailing everyone the men's email,
    the best single email on average)."""
    rng = np.random.default_rng(seed)
    n = len(arm)

    def profit(idx, chosen):
        v = ipw_value(arm[idx], spend[idx], chosen[idx], propensity)
        emails = np.mean(chosen[idx] != "control")
        return 1000 * (v * margin - emails * cost)

    base = {k: profit(np.arange(n), c) for k, c in policies.items()}
    boots = {k: [] for k in policies}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for k, c in policies.items():
            boots[k].append(profit(i, c))
    out = {}
    for k in policies:
        d = np.array(boots[k]) - np.array(boots[ref])
        out[k] = {"profit_per_1000": round(base[k], 1),
                  "ci95": [round(float(np.percentile(boots[k], 2.5)), 1), round(float(np.percentile(boots[k], 97.5)), 1)],
                  "vs_reference": round(base[k] - base[ref], 1),
                  "vs_reference_ci95": [round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)],
                  "share_emailed": round(float(np.mean(policies[k] != "control")), 3)}
    return out

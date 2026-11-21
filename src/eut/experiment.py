"""Check the randomisation, then estimate average effects with confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

OUTCOMES = ["visit", "conversion", "spend"]


def balance(d: pd.DataFrame) -> dict:
    """Standardised mean differences of each arm vs control (|SMD| < 0.1 is the usual 'balanced' bar) and a
    chi-square test of arm sizes against equal allocation."""
    X = pd.get_dummies(d[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]], dtype=float)
    out = {"arm_sizes": d["arm"].value_counts().to_dict(),
           "equal_allocation_p": float(stats.chisquare(d["arm"].value_counts().to_numpy()).pvalue), "max_abs_smd": {}}
    c = X[d["arm"] == "control"]
    for arm in ["mens", "womens"]:
        t = X[d["arm"] == arm]
        smd = (t.mean() - c.mean()) / np.sqrt((t.var() + c.var()) / 2)
        out["max_abs_smd"][arm] = {"value": round(float(smd.abs().max()), 4), "covariate": str(smd.abs().idxmax())}
    return out


def ate(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Difference in means vs control for each email and outcome: Welch CI, bootstrap CI, Holm-adjusted p-values."""
    rng = np.random.default_rng(seed)
    rows = []
    for arm in ["mens", "womens"]:
        for y in OUTCOMES:
            t, c = d.loc[d["arm"] == arm, y].to_numpy(float), d.loc[d["arm"] == "control", y].to_numpy(float)
            diff = t.mean() - c.mean()
            se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
            p = stats.ttest_ind(t, c, equal_var=False).pvalue
            boots = [rng.choice(t, len(t)).mean() - rng.choice(c, len(c)).mean() for _ in range(n_boot)]
            rows.append({"arm": arm, "outcome": y, "treated_mean": t.mean(), "control_mean": c.mean(), "ate": diff,
                         "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se,
                         "boot_ci_low": np.percentile(boots, 2.5), "boot_ci_high": np.percentile(boots, 97.5),
                         "relative_lift": diff / c.mean() if c.mean() else np.nan, "p_value": p})
    r = pd.DataFrame(rows)
    r["p_holm"] = multipletests(r["p_value"], method="holm")[1]
    return r


def heterogeneity(d: pd.DataFrame, arm: str, outcome: str = "conversion") -> pd.DataFrame:
    """Effect within pre-registered-style subgroups, with an interaction test against the rest of the population."""
    rows = []
    groups = {"bought_mens_last_year": d["mens"] == 1, "bought_womens_last_year": d["womens"] == 1,
              "new_customer": d["newbie"] == 1, "web_channel": d["channel"] == "Web",
              "spent_over_350": d["history"] > 350}
    sub = d[d["arm"].isin([arm, "control"])]
    tr = (sub["arm"] == arm).to_numpy()
    y = sub[outcome].to_numpy(float)
    for name, mask_all in groups.items():
        m = mask_all.loc[sub.index].to_numpy()
        eff = {}
        for k, g in [("in", m), ("out", ~m)]:
            a, b = y[g & tr], y[g & ~tr]
            eff[k] = (a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)), int(g.sum()))
        diff = eff["in"][0] - eff["out"][0]
        z = diff / np.sqrt(eff["in"][1] ** 2 + eff["out"][1] ** 2)
        rows.append({"subgroup": name, "customers": eff["in"][2], "effect_in": eff["in"][0], "effect_rest": eff["out"][0],
                     "interaction_p": 2 * (1 - stats.norm.cdf(abs(z)))})
    r = pd.DataFrame(rows)
    r["interaction_p_holm"] = multipletests(r["interaction_p"], method="holm")[1]
    return r

"""End-to-end: randomisation check -> average effects -> subgroups -> uplift models -> targeting and policy value."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from . import data, experiment, offpolicy, policy, uplift


def split(d: pd.DataFrame, seed: int = 0):
    """50% train, 20% validation, 30% test, stratified by arm."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(d))
    part = np.where(u < 0.5, "train", np.where(u < 0.7, "val", "test"))
    return {p: d[part == p] for p in ["train", "val", "test"]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hillstrom.csv")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    R, A = Path("reports"), Path("artifacts"); R.mkdir(exist_ok=True); A.mkdir(exist_ok=True)
    d = data.load(a.data)
    res = {"data": {"source": "Hillstrom MineThatData E-Mail Analytics challenge (2008)", "customers": len(d),
                    "visit_rate": round(float(d["visit"].mean()), 4), "conversion_rate": round(float(d["conversion"].mean()), 4),
                    "mean_spend": round(float(d["spend"].mean()), 3)},
           "balance": experiment.balance(d)}
    ate = experiment.ate(d, n_boot=a.boot)
    res["ate"] = ate.round(5).to_dict("records")
    res["heterogeneity"] = {f"{arm}_{y}": experiment.heterogeneity(d, arm, y).round(5).to_dict("records")
                            for arm in ["mens", "womens"] for y in ["visit", "conversion"]}

    parts = split(d)
    X = {k: data.features(v) for k, v in parts.items()}
    cols = X["train"].columns
    X = {k: v.reindex(columns=cols, fill_value=0) for k, v in X.items()}
    models, scores = {}, {}
    for arm in ["mens", "womens"]:
        sel = {k: v["arm"].isin([arm, "control"]).to_numpy() for k, v in parts.items()}
        tr, va, te = (parts[k][sel[k]] for k in ["train", "val", "test"])
        Xt, Xv, Xs = X["train"][sel["train"]], X["val"][sel["val"]], X["test"][sel["test"]]
        t_tr, t_va, t_te = ((p["arm"] == arm).to_numpy().astype(int) for p in (tr, va, te))
        val, test = {}, {}
        for name, fn in uplift.MODELS.items():
            s_va = fn(Xt, t_tr, tr["visit"].to_numpy(), Xv)
            val[name] = uplift.qini_coefficient(s_va, t_va, va["visit"].to_numpy())
        rng = np.random.default_rng(0)
        val["random"] = float(np.mean([uplift.qini_coefficient(rng.random(len(va)), t_va, va["visit"].to_numpy()) for _ in range(50)]))
        best = max(uplift.MODELS, key=lambda m: val[m])  # chosen on validation
        # heterogeneity is only usable if the best model clearly beats random targeting on validation
        usable = val[best] > max(0.5, val["random"] + 0.5)
        for name, fn in uplift.MODELS.items():
            s_te = fn(Xt, t_tr, tr["visit"].to_numpy(), Xs)
            test[name] = {"qini_per_1000": round(uplift.qini_coefficient(s_te, t_te, te["visit"].to_numpy()), 2),
                          "visit_uplift_top30pct": round(uplift.uplift_at(s_te, t_te, te["visit"].to_numpy(), 0.3), 4)}
            if name == best:
                scores[arm] = s_te
                curve = uplift.qini_curve(s_te, t_te, te["visit"].to_numpy())
        test["random"] = {"qini_per_1000": 0.0, "visit_uplift_top30pct": round(float(te.loc[t_te == 1, "visit"].mean() - te.loc[t_te == 0, "visit"].mean()), 4)}
        # targeting value on spend at several depths, using the chosen model
        s_best = scores[arm]
        tv = [policy.value_of_targeting(s_best, t_te, te["spend"].to_numpy(), k) | {"ci95": policy.bootstrap_policy(s_best, t_te, te["spend"].to_numpy(), k, n=min(a.boot, 1000))}
              for k in [0.1, 0.3, 0.5, 1.0]]
        models[arm] = {"validation_qini_per_1000": {k: round(v, 2) for k, v in val.items()}, "chosen_on_validation": best,
                       "targeting_signal_on_validation": bool(usable),
                       "test": test, "targeting_value_test": tv,
                       "qini_curve": {"fraction": [round(float(x), 3) for x in curve[0]], "incremental_visits": [round(float(x), 2) for x in curve[1]]}}
    res["uplift"] = models

    # which email per customer: score every test customer with both chosen models (trained on their arm vs control)
    te = parts["test"]
    Xte = X["test"]
    full = {}
    for arm in ["mens", "womens"]:
        sel = parts["train"]["arm"].isin([arm, "control"]).to_numpy()
        tr = parts["train"][sel]
        fn = uplift.MODELS[models[arm]["chosen_on_validation"]]
        full[arm] = fn(X["train"][sel], (tr["arm"] == arm).to_numpy().astype(int), tr["visit"].to_numpy(), Xte)
    import joblib
    for arm_ in ["mens", "womens"]:
        sel = parts["train"]["arm"].isin([arm_, "control"]).to_numpy()
        tr_ = parts["train"][sel]
        f = uplift.Fitted(models[arm_]["chosen_on_validation"]).fit(X["train"][sel], (tr_["arm"] == arm_).to_numpy().astype(int), tr_["visit"].to_numpy())
        joblib.dump(f, A / f"uplift_{arm_}.joblib")
    best_arm = np.where(full["womens"] >= full["mens"], "womens", "mens")
    best_score = np.maximum(full["womens"], full["mens"])
    thr = np.quantile(best_score, 0.5)
    arm = te["arm"].to_numpy(); spend = te["spend"].to_numpy(float)
    rule = np.where((te["mens"].to_numpy() == 1) & (te["womens"].to_numpy() == 0), "mens", "womens")
    policies = {"email_none": np.full(len(te), "control"), "email_all_mens": np.full(len(te), "mens"),
                "email_all_womens": np.full(len(te), "womens"), "rule_mens_buyers_get_mens": rule,
                "model_best_email_for_all": best_arm, "model_best_email_top_50pct": np.where(best_score >= thr, best_arm, "control")}
    res["policy_value_test"] = offpolicy.compare(arm, spend, policies, {"control": 1 / 3, "mens": 1 / 3, "womens": 1 / 3},
                                                 n_boot=min(a.boot, 1000), ref="email_all_mens")
    vis = te["visit"].to_numpy(float)
    res["policy_visits_test"] = {k: round(1000 * offpolicy.ipw_value(arm, vis, c, {"control": 1 / 3, "mens": 1 / 3, "womens": 1 / 3}), 1)
                                 for k, c in policies.items()}
    res["assumptions"] = {"gross_margin_on_spend": policy.MARGIN, "cost_per_email_usd": policy.COST}

    w = ate[(ate["arm"] == "womens") & (ate["outcome"] == "conversion")].iloc[0]
    es = proportion_effectsize(w["treated_mean"], w["control_mean"])
    res["follow_up_test"] = {"observed_womens_conversion_lift_pp": round(100 * w["ate"], 3),
                             "customers_per_arm_to_detect_it": int(np.ceil(NormalIndPower().solve_power(abs(es), alpha=0.05, power=0.8))),
                             "alpha": 0.05, "power": 0.8}
    (R / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (A / "policy.json").write_text(json.dumps({"assumptions": res["assumptions"], "models": {k: v["chosen_on_validation"] for k, v in models.items()},
                                               "policy_value_test": res["policy_value_test"], "ate": res["ate"]}, indent=1))
    print(json.dumps({k: res[k] for k in ["data", "balance", "follow_up_test", "policy_value_test"]}, indent=1, default=float))
    for arm in models:
        print(arm, models[arm]["validation_qini_per_1000"], models[arm]["chosen_on_validation"], models[arm]["test"])


if __name__ == "__main__":
    main()

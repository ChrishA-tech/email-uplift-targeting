import numpy as np
import pandas as pd
import synth

from eut import data, experiment, offpolicy, uplift


def _df(tmp_path):
    p = tmp_path / "h.csv"; synth.make(4000).to_csv(p, index=False)
    return data.load(str(p))


def test_load_maps_arms_and_fixes_typo(tmp_path):
    d = _df(tmp_path)
    assert set(d["arm"]) == {"control", "mens", "womens"} and "Surburban" not in set(d["zip_code"])


def test_ate_and_holm(tmp_path):
    a = experiment.ate(_df(tmp_path), n_boot=50)
    assert len(a) == 6 and (a["p_holm"] >= a["p_value"]).all()
    assert (a["ci_low"] <= a["ate"]).all() and (a["ate"] <= a["ci_high"]).all()


def test_qini_perfect_vs_random():
    rng = np.random.default_rng(0)
    n = 4000; t = rng.integers(0, 2, n); x = rng.random(n)
    y = (rng.random(n) < 0.1 + 0.3 * t * (x > 0.5)).astype(int)  # only x > 0.5 responds to treatment
    assert uplift.qini_coefficient(x, t, y) > uplift.qini_coefficient(-x, t, y)


def test_ipw_recovers_arm_means():
    arm = np.array(["control", "mens", "womens"] * 1000)
    spend = np.where(arm == "mens", 3.0, np.where(arm == "womens", 2.0, 1.0))
    p = {"control": 1 / 3, "mens": 1 / 3, "womens": 1 / 3}
    assert abs(offpolicy.ipw_value(arm, spend, np.full(3000, "mens"), p) - 3.0) < 1e-9
    assert abs(offpolicy.ipw_value(arm, spend, np.full(3000, "control"), p) - 1.0) < 1e-9


def test_fitted_model_scores_new_rows(tmp_path):
    d = _df(tmp_path); s = d[d["arm"].isin(["womens", "control"])]
    f = uplift.Fitted("s_learner").fit(data.features(s), (s["arm"] == "womens").astype(int), s["visit"])
    assert len(f.predict(data.features(s.head(5)))) == 5

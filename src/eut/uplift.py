"""Uplift models (S-, T-, X-learner and class transformation) and Qini evaluation on held-out customers."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz

P = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, verbose=-1, random_state=0)


def _clf():
    return lgb.LGBMClassifier(**P)


def _reg():
    return lgb.LGBMRegressor(**P)


def s_learner(X, t, y, Xn):
    m = _clf().fit(X.assign(_t=t), y)
    return m.predict_proba(Xn.assign(_t=1))[:, 1] - m.predict_proba(Xn.assign(_t=0))[:, 1]


def t_learner(X, t, y, Xn):
    m1, m0 = _clf().fit(X[t == 1], y[t == 1]), _clf().fit(X[t == 0], y[t == 0])
    return m1.predict_proba(Xn)[:, 1] - m0.predict_proba(Xn)[:, 1]


def x_learner(X, t, y, Xn, propensity: float = 0.5):
    m1, m0 = _clf().fit(X[t == 1], y[t == 1]), _clf().fit(X[t == 0], y[t == 0])
    d1 = y[t == 1] - m0.predict_proba(X[t == 1])[:, 1]
    d0 = m1.predict_proba(X[t == 0])[:, 1] - y[t == 0]
    g1, g0 = _reg().fit(X[t == 1], d1), _reg().fit(X[t == 0], d0)
    return propensity * g0.predict(Xn) + (1 - propensity) * g1.predict(Xn)


def class_transformation(X, t, y, Xn):
    """Jaskowski & Jaroszewicz (2012): with 50/50 assignment, uplift = 2 * P(z=1) - 1 where z = 1 if (t=1, y=1) or (t=0, y=0)."""
    z = ((t == 1) & (y == 1)) | ((t == 0) & (y == 0))
    return 2 * _clf().fit(X, z.astype(int)).predict_proba(Xn)[:, 1] - 1


MODELS = {"s_learner": s_learner, "t_learner": t_learner, "x_learner": x_learner, "class_transformation": class_transformation}


def qini_curve(score, t, y, points: int = 101):
    """Cumulative incremental responders when targeting customers in descending score order (Radcliffe, 2007)."""
    o = np.argsort(-score)
    t, y = t[o], y[o]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    q = yt - yc * np.divide(nt, nc, out=np.zeros_like(nt, dtype=float), where=nc > 0)
    idx = np.linspace(0, len(score) - 1, points).astype(int)
    return np.r_[0, (idx + 1) / len(score)][1:], q[idx]


def qini_coefficient(score, t, y) -> float:
    """Area between the model's Qini curve and the random-targeting line, normalised by the population size."""
    frac, q = qini_curve(score, t, y)
    random_line = frac * q[-1]
    return float(_trapz(q - random_line, frac) / len(score) * 1000)  # per 1,000 customers


def uplift_at(score, t, y, top: float) -> float:
    """Observed uplift (treated rate - control rate) among the top fraction by score."""
    k = max(1, int(len(score) * top))
    o = np.argsort(-score)[:k]
    tt, yy = t[o], y[o]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


class Fitted:
    """A fitted uplift model that can score new customers (used by the API)."""

    def __init__(self, method: str):
        self.method = method

    def fit(self, X, t, y):
        self.cols = list(X.columns)
        t, y = np.asarray(t), np.asarray(y)
        if self.method == "s_learner":
            self.m = _clf().fit(X.assign(_t=t), y)
        elif self.method == "class_transformation":
            z = ((t == 1) & (y == 1)) | ((t == 0) & (y == 0))
            self.m = _clf().fit(X, z.astype(int))
        else:  # t_learner and x_learner share the two outcome models; x adds the imputed-effect models
            self.m1, self.m0 = _clf().fit(X[t == 1], y[t == 1]), _clf().fit(X[t == 0], y[t == 0])
            if self.method == "x_learner":
                self.g1 = _reg().fit(X[t == 1], y[t == 1] - self.m0.predict_proba(X[t == 1])[:, 1])
                self.g0 = _reg().fit(X[t == 0], self.m1.predict_proba(X[t == 0])[:, 1] - y[t == 0])
        return self

    def predict(self, X):
        X = X.reindex(columns=self.cols, fill_value=0)
        if self.method == "s_learner":
            return self.m.predict_proba(X.assign(_t=1))[:, 1] - self.m.predict_proba(X.assign(_t=0))[:, 1]
        if self.method == "class_transformation":
            return 2 * self.m.predict_proba(X)[:, 1] - 1
        if self.method == "t_learner":
            return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]
        return 0.5 * self.g0.predict(X) + 0.5 * self.g1.predict(X)

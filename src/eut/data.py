"""Hillstrom MineThatData E-Mail Analytics challenge: 64,000 customers randomised to a men's email, a women's
email or no email; visit, conversion and spend tracked for two weeks."""
from __future__ import annotations

import pandas as pd

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
ARMS = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}
COVARIATES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]


def load(path: str = "data/hillstrom.csv") -> pd.DataFrame:
    d = pd.read_csv(path)
    d.columns = [c.strip().lower() for c in d.columns]
    d["arm"] = d["segment"].map(ARMS)
    if d["arm"].isna().any():
        raise ValueError(f"unexpected segment values: {d.loc[d['arm'].isna(), 'segment'].unique()}")
    d["zip_code"] = d["zip_code"].replace({"Surburban": "Suburban"})
    return d.reset_index(drop=True)


def features(d: pd.DataFrame) -> pd.DataFrame:
    X = d[["recency", "history", "mens", "womens", "newbie"]].astype(float).copy()
    for c in ["zip_code", "channel"]:
        X = X.join(pd.get_dummies(d[c], prefix=c, dtype=float))
    return X

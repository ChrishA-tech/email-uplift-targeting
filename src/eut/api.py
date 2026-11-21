"""FastAPI: recommend which email (or none) to send one customer. Run: uvicorn eut.api:app --port 8080"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import data

A = Path("artifacts")
app = FastAPI(title="Email uplift targeting", version="1.0.0")


@lru_cache(maxsize=1)
def _load():
    return {arm: joblib.load(A / f"uplift_{arm}.joblib") for arm in ["mens", "womens"]}, json.loads((A / "policy.json").read_text())


class Customer(BaseModel):
    recency: int = Field(ge=1, le=12, description="months since last purchase")
    history: float = Field(ge=0, description="dollars spent in the past year")
    mens: Literal[0, 1]
    womens: Literal[0, 1]
    newbie: Literal[0, 1]
    zip_code: Literal["Urban", "Suburban", "Rural"]
    channel: Literal["Web", "Phone", "Multichannel"]


def recommend(c: Customer) -> dict:
    models, pol = _load()
    X = data.features(pd.DataFrame([c.model_dump()]))
    up = {arm: float(m.predict(X)[0]) for arm, m in models.items()}
    best = max(up, key=up.get)
    return {"predicted_visit_uplift": {k: round(v, 4) for k, v in up.items()}, "recommended_email": best,
            "note": "Men's email lifts visits for almost everyone; the women's email mainly works for past women's-wear buyers. "
                    "On held-out profit no targeting rule beat emailing everyone the men's email (CI crosses zero)."}


@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"))
def health() -> dict:
    _, pol = _load()
    return {"status": "ok", "models": pol["models"]}


@app.post("/recommend")
def recommend_one(c: Customer) -> dict:
    return recommend(c)


class Batch(BaseModel):
    instances: list[Customer]


@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
def predict(b: Batch) -> dict:
    return {"predictions": [recommend(c) for c in b.instances]}


@app.get("/effects")
def effects() -> dict:
    _, pol = _load()
    return {"average_effects": pol["ate"], "assumptions": pol["assumptions"]}

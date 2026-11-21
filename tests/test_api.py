from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(not Path("artifacts/uplift_mens.joblib").exists(), reason="run the pipeline first")


def test_recommend():
    from eut.api import app
    c = TestClient(app)
    r = c.post("/recommend", json={"recency": 3, "history": 250.0, "mens": 0, "womens": 1, "newbie": 0,
                                   "zip_code": "Urban", "channel": "Web"}).json()
    assert r["recommended_email"] in {"mens", "womens"}
    assert c.get("/health").json()["status"] == "ok"
    bad = c.post("/recommend", json={"recency": 99, "history": 1, "mens": 0, "womens": 1, "newbie": 0, "zip_code": "Urban", "channel": "Web"})
    assert bad.status_code == 422

"""Small synthetic file with the Hillstrom schema, for tests only (never for results)."""
import numpy as np
import pandas as pd


def make(n=3000, seed=0):
    r = np.random.default_rng(seed)
    seg = r.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    mens = r.integers(0, 2, n); womens = r.integers(0, 2, n)
    base = 0.1 + 0.05 * womens
    lift = np.where(seg == "Womens E-Mail", 0.05 * womens, np.where(seg == "Mens E-Mail", 0.05 * mens, 0))
    visit = (r.random(n) < base + lift).astype(int)
    conv = (visit * (r.random(n) < 0.1)).astype(int)
    hist = r.gamma(2, 120, n)
    return pd.DataFrame({"recency": r.integers(1, 13, n), "history_segment": "x", "history": hist, "mens": mens,
                         "womens": womens, "zip_code": r.choice(["Urban", "Surburban", "Rural"], n), "newbie": r.integers(0, 2, n),
                         "channel": r.choice(["Web", "Phone", "Multichannel"], n), "segment": seg, "visit": visit,
                         "conversion": conv, "spend": conv * r.gamma(2, 50, n)})

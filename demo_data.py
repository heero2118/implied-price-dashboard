"""Synthetic option chain for testing and for the demo mode of the dashboard.
The 'true' smile is known, so tests can check that the estimator recovers it."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from estimator import black76, year_fraction


def true_smile(k, T, atm=0.16, skew=-0.9, curv=1.5):
    """IV as a function of k = ln(K/F). Typical equity put skew."""
    x = np.asarray(k) / math.sqrt(max(T, 1e-6))
    return np.clip(atm + skew * 0.1 * x + curv * 0.01 * x * x, 0.05, 1.5)


def next_fridays(now: datetime, n: int):
    d = now.date()
    out = []
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() == 4:
            out.append(d)
    return out


def make_chain(now: datetime, spot=600.0, r=0.04, q=0.012, n_exp=8, step=1.0,
               flat_vol: float | None = None, noise=0.0, seed=0, messy=False, **smile_kw) -> pd.DataFrame:
    """messy=True imitates a bad free feed: wide spreads, stale far-wing quotes, 1-cent options."""
    rng = np.random.default_rng(seed)
    rows = []
    for exp in next_fridays(now, n_exp):
        T = year_fraction(now, exp)
        F = spot * math.exp((r - q) * T)
        disc = math.exp(-r * T)
        width = max(4 * 0.2 * math.sqrt(T), 0.05)
        strikes = np.arange(math.floor(spot * math.exp(-1.5 * width)), math.ceil(spot * math.exp(width)) + step, step)
        for K in strikes:
            k = math.log(K / F)
            iv = flat_vol if flat_vol else float(true_smile(k, T, **smile_kw))
            for typ in ("C", "P"):
                px = float(black76(F, K, T, iv, typ == "C")) * disc
                if noise:
                    px *= 1 + noise * rng.standard_normal()
                half = max(0.01, 0.02 * px)
                if messy:
                    half = max(0.02, rng.uniform(0.03, 0.15) * px)
                    far = abs(k) > 0.5 * 0.2 * math.sqrt(T) * 3
                    if far and rng.random() < 0.3:          # stale quote: price from another vol
                        px = float(black76(F, K, T, iv * rng.uniform(0.6, 1.6), typ == "C")) * disc
                    if px < 0.03:
                        px = 0.01 * rng.integers(1, 4)
                        half = 0.01
                bid, ask = round(max(px - half, 0), 2), round(px + half, 2)
                if bid < (0.01 if messy else 0.03):
                    continue
                rows.append({"expiration": pd.Timestamp(exp), "strike": float(K), "type": typ,
                             "bid": bid, "ask": ask})
    return pd.DataFrame(rows)

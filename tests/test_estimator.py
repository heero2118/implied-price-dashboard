import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alpaca_data import parse_occ  # noqa: E402
from demo_data import make_chain, true_smile  # noqa: E402
from estimator import NY, analyze_chain, black76, implied_vol  # noqa: E402

NOW = datetime(2026, 12, 7, 11, 0, tzinfo=NY)


def test_parse_occ():
    p = parse_occ("SPY261218P00600000")
    assert p["type"] == "P" and p["strike"] == 600.0 and p["expiration"] == pd.Timestamp("2026-12-18")
    assert parse_occ("BRKB270115C00450500")["strike"] == 450.5
    assert parse_occ("junk") is None


def test_implied_vol_roundtrip():
    for cp in (True, False):
        px = float(black76(600, 580, 0.1, 0.23, cp))
        assert abs(implied_vol(px, 600, 580, 0.1, cp) - 0.23) < 1e-5


def test_flat_vol_matches_lognormal():
    res = analyze_chain(make_chain(NOW, flat_vol=0.2), 600, NOW)
    assert len(res) == 8
    for x in res:
        sd = 0.2 * math.sqrt(x.T)
        F = x.forward
        assert abs(x.atm_iv - 0.2) < 0.002
        for p in (0.025, 0.16, 0.5, 0.84, 0.975):
            true_q = F * math.exp(-0.5 * sd * sd + norm.ppf(p) * sd)
            assert abs(x.quantile(p) - true_q) / F < 0.002, (x.expiry, p)
        assert abs(x.straddle - 0.7979 * F * sd) / x.straddle < 0.01
        assert x.quality() == "OK"


def test_forward_from_parity():
    res = analyze_chain(make_chain(NOW, r=0.04, q=0.012), 600, NOW, r=0.04)
    for x in res:
        assert abs(x.forward - 600 * math.exp(0.028 * x.T)) < 0.15


def test_skewed_smile_recovered():
    res = analyze_chain(make_chain(NOW), 600, NOW)
    x = res[3]
    F, T = x.forward, x.T
    # true distribution from the true smile on a fine grid
    g = np.linspace(F * 0.6, F * 1.4, 20001)
    c = black76(F, g, T, true_smile(np.log(g / F), T), True)
    cdf = 1 + np.gradient(c, g[1] - g[0])
    for p in (0.05, 0.16, 0.5, 0.84, 0.95):
        true_q = float(np.interp(p, cdf, g))
        assert abs(x.quantile(p) - true_q) / F < 0.003, (p, x.quantile(p), true_q)
    assert x.stats["skew"] < 0          # equity put skew gives a left tail
    assert abs(np.trapezoid(x.density, x.grid) + x.cdf[0] - 1) < 0.01


def test_noisy_quotes_still_ok():
    res = analyze_chain(make_chain(NOW, noise=0.02, seed=3), 600, NOW)
    assert len(res) == 8
    for x in res:
        assert 0.10 < x.atm_iv < 0.22
        assert x.stats["p16"] < x.forward < x.stats["p84"]


def test_messy_feed_stays_sane():
    for seed in range(5):
        res = analyze_chain(make_chain(NOW, messy=True, seed=seed), 600, NOW)
        assert len(res) == 8
        for x in res:
            sd = 0.16 * math.sqrt(x.T) * x.forward
            assert abs(x.stats["p50"] - x.forward) < 0.5 * sd, (seed, x.expiry, x.stats["p50"])
            assert 0.25 < x.stats["prob_up"] < 0.75, (seed, x.expiry)
            assert x.stats["p16"] < x.forward < x.stats["p84"]
            assert x.usable, (seed, x.expiry, x.quality())


def test_asof_uses_quote_time():
    ch = make_chain(NOW, flat_vol=0.2)
    ch["quote_time"] = pd.Timestamp(NOW)
    later = NOW.replace(day=8)
    res = analyze_chain(ch, 600, later)
    assert abs(res[0].atm_iv - 0.2) < 0.003

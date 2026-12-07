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
from estimator import (NY, analyze_chain, analyze_expiry, black76, check_term_structure,  # noqa: E402
                       implied_vol, sanity_notes, year_fraction)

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
    flagged = 0
    for seed in range(5):
        res = analyze_chain(make_chain(NOW, messy=True, seed=seed), 600, NOW)
        assert len(res) == 8
        for x in res:
            if not x.usable:          # a flagged expiry is left out of the dashboard
                flagged += 1
                continue
            sd = 0.16 * math.sqrt(x.T) * x.forward
            assert abs(x.stats["p50"] - x.forward) < 0.5 * sd, (seed, x.expiry, x.stats["p50"])
            assert 0.25 < x.stats["prob_up"] < 0.75, (seed, x.expiry)
            assert x.stats["p16"] < x.forward < x.stats["p84"]
            band = (x.stats["p84"] - x.stats["p16"]) / (2 * sd)
            assert 0.75 < band < 1.3, (seed, x.expiry, band)
    assert flagged <= 3           # most expiries of a messy feed must still pass


def test_asof_uses_quote_time():
    ch = make_chain(NOW, flat_vol=0.2)
    ch["quote_time"] = pd.Timestamp(NOW)
    later = NOW.replace(day=8)
    res = analyze_chain(ch, 600, later)
    assert abs(res[0].atm_iv - 0.2) < 0.003


# ---------------------------------------------------------------- bad-quote checks
BLDR_NOW = datetime(2026, 12, 4, 16, 0, tzinfo=NY)
BLDR_EXP = pd.Timestamp("2027-01-15")


def bldr_like(stale_iv=None, stale_from=62.5, spot=59.11):
    """A volatile stock (ATM IV 50%) with 2.50 strikes. Calls at stale_from and above can be stale:
    priced from a much lower IV, as if quoted before the stock moved."""
    T = year_fraction(BLDR_NOW, BLDR_EXP)
    F = spot * math.exp(0.04 * T)
    rows = []
    for K in np.arange(45, 75, 2.5):
        k = math.log(K / F)
        iv = 0.50 - 0.25 * k + 0.3 * k * k
        for t in "CP":
            v = stale_iv if (stale_iv and t == "C" and K >= stale_from) else iv
            px = float(black76(F, K, T, v, t == "C")) * math.exp(-0.04 * T)
            half = max(0.05, 0.08 * px)
            rows.append({"strike": float(K), "type": t, "bid": round(max(px - half, 0), 2), "ask": round(px + half, 2)})
    return pd.DataFrame(rows), F


def test_stale_cheap_calls_are_dropped():
    """The BLDR Jan 15 case: stale, too-cheap calls pulled the median up and squeezed the band."""
    clean, F = bldr_like()
    good = analyze_expiry(clean, 59.11, BLDR_NOW, BLDR_EXP)
    for stale_iv, start in [(0.15, 62.5), (0.25, 62.5), (0.25, 65.0)]:
        ch, _ = bldr_like(stale_iv, start)
        x = analyze_expiry(ch, 59.11, BLDR_NOW, BLDR_EXP)
        assert x.n_dropped_parity > 0, (stale_iv, start)
        sd = F * 0.5 * math.sqrt(x.T)
        assert abs(x.stats["p50"] - good.stats["p50"]) < 0.1 * sd, (stale_iv, start, x.stats["p50"])
        assert abs((x.stats["p84"] - x.stats["p16"]) / (good.stats["p84"] - good.stats["p16"]) - 1) < 0.1
        assert x.usable, x.quality()


def test_sanity_flags_shifted_distribution():
    ch, _ = bldr_like()
    x = analyze_expiry(ch, 59.11, BLDR_NOW, BLDR_EXP)
    assert sanity_notes(x) == []
    # Move the whole distribution up 20%, as in the bad BLDR chart (median about 72 with spot 59).
    x.grid = x.grid * 1.2
    for p, key in [(0.16, "p16"), (0.5, "p50"), (0.84, "p84")]:
        x.stats[key] = x.quantile(p)
    notes = sanity_notes(x)
    assert any("median" in n for n in notes)


def test_sanity_flags_narrow_band():
    ch, _ = bldr_like()
    x = analyze_expiry(ch, 59.11, BLDR_NOW, BLDR_EXP)
    m = x.stats["p50"]
    x.stats["p16"], x.stats["p84"] = m - 1.0, m + 1.0      # far narrower than ATM IV says
    assert any("band" in n for n in sanity_notes(x))


def test_later_expiry_with_narrower_band_is_flagged():
    res = analyze_chain(make_chain(NOW, flat_vol=0.2), 600, NOW)
    assert all(x.usable for x in res)
    late = res[3]
    mid = late.stats["p50"]
    late.stats["p16"], late.stats["p84"] = mid - 1.0, mid + 1.0
    check_term_structure(res)
    assert not late.usable and any("narrower" in n for n in late.notes)
    assert all(x.usable for i, x in enumerate(res) if i != 3)


def test_old_quotes_dropped():
    ch = make_chain(NOW, flat_vol=0.2)
    ch["quote_time"] = pd.Timestamp(NOW)
    first = ch["expiration"] == ch["expiration"].min()
    ch.loc[first, "quote_time"] = pd.Timestamp(NOW) - pd.Timedelta(days=2)     # one expiry not updated
    res = analyze_chain(ch, 600, NOW)
    assert len(res) == 7 and ch["expiration"].min() not in [x.expiry for x in res]


def test_bldr_jan15_noisy_smile():
    """Market IVs read from the live BLDR Jan 15 chart (Dec 4 close). Nine noisy points made the old
    fit bend hard near 70: 30% negative density and a median near 66 with the forward at 59.48."""
    T = year_fraction(BLDR_NOW, BLDR_EXP)
    F = 59.48
    ivs = {50: .545, 52.5: .532, 55: .515, 57.5: .513, 60: .503, 62.5: .524, 65: .497, 67.5: .507, 70: .539}
    rows = []
    for K, iv in ivs.items():
        for t in "CP":
            px = float(black76(F, K, T, iv, t == "C")) * math.exp(-0.04 * T)
            half = max(0.05, 0.06 * px)
            rows.append({"strike": K, "type": t, "bid": round(px - half, 2), "ask": round(px + half, 2)})
    x = analyze_expiry(pd.DataFrame(rows), 59.11, BLDR_NOW, BLDR_EXP)
    sd = F * 0.51 * math.sqrt(T)
    assert x.neg_share < 0.02, x.quality()
    assert abs(x.stats["p50"] - F) < 0.1 * sd, x.stats["p50"]
    band = (x.stats["p84"] - x.stats["p16"]) / (2 * sd)
    assert 0.8 < band < 1.2, band
    assert x.usable, x.quality()

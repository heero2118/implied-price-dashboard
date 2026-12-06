"""Market-implied price estimates from an option chain.

For each expiry this module finds:
- the forward price (from put-call parity),
- the implied volatility (IV) smile (Black-76 on the forward),
- the expected move (ATM straddle) and the 1-sigma move (ATM IV),
- the risk-neutral price distribution (Breeden-Litzenberger: density = d2C/dK2),
- price ranges and probabilities from that distribution.

The distribution is RISK-NEUTRAL. It is the market's pricing, not a forecast of
real-world odds. Downside tails are usually fatter than real-world odds because
investors pay extra for crash protection.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.optimize import brentq
from scipy.stats import norm

NY = ZoneInfo("America/New_York")
YEAR_SECONDS = 365.0 * 24 * 3600
MIN_T_HOURS = 2.0          # skip expiries closer than this (prices too noisy)


# ---------------------------------------------------------------- Black-76
def black76(F, K, T, sigma, is_call):
    """Undiscounted Black-76 price. Works on numpy arrays."""
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    sd = np.maximum(sigma * math.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    return np.where(is_call, call, call - F + K)


def implied_vol(price_undisc, F, K, T, is_call):
    """Black-76 IV from an undiscounted price. Returns nan if no solution."""
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    upper = F if is_call else K
    if not (intrinsic + 1e-9 < price_undisc < upper):
        return float("nan")
    f = lambda s: float(black76(F, K, T, s, is_call)) - price_undisc
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-7)
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------- time
def year_fraction(now: datetime, expiry) -> float:
    """Years from now to 4:00 PM New York time on the expiry date."""
    exp_dt = datetime.combine(pd.Timestamp(expiry).date(), time(16, 0), tzinfo=NY)
    if now.tzinfo is None:
        now = now.replace(tzinfo=NY)
    return (exp_dt - now).total_seconds() / YEAR_SECONDS


# ---------------------------------------------------------------- results
@dataclass
class ExpiryResult:
    expiry: pd.Timestamp
    T: float
    dte: float
    spot: float
    forward: float
    forward_source: str
    atm_iv: float
    straddle: float              # ATM straddle price at the forward (expected move, $)
    sigma_move: float            # F * ATM IV * sqrt(T) (1 standard deviation, $)
    n_quotes: int
    quotes: pd.DataFrame         # strike, type, bid, ask, mid, iv (used points)
    grid: np.ndarray = field(repr=False)      # price grid
    density: np.ndarray = field(repr=False)   # risk-neutral density on grid
    cdf: np.ndarray = field(repr=False)
    iv_fit: np.ndarray = field(repr=False)    # fitted IV on grid
    raw_mass: float = float("nan")            # integral of density before cleanup (should be ~1)
    neg_share: float = float("nan")           # share of |density| that was negative (arbitrage/noise)
    stats: dict = field(default_factory=dict)

    def quantile(self, p: float) -> float:
        return float(np.interp(p, self.cdf, self.grid))

    def prob_below(self, level: float) -> float:
        return float(np.interp(level, self.grid, self.cdf, left=0.0, right=1.0))

    def prob_above(self, level: float) -> float:
        return 1.0 - self.prob_below(level)

    def prob_between(self, lo: float, hi: float) -> float:
        return max(self.prob_below(hi) - self.prob_below(lo), 0.0)

    def quality(self) -> str:
        notes = []
        if self.n_quotes < 8:
            notes.append("few quotes")
        if not 0.9 <= self.raw_mass <= 1.1:
            notes.append(f"mass {self.raw_mass:.2f}")
        if self.neg_share > 0.02:
            notes.append(f"{self.neg_share:.0%} neg. density")
        if self.forward_source != "parity":
            notes.append("forward not from parity")
        return "OK" if not notes else "; ".join(notes)


# ---------------------------------------------------------------- cleaning
def clean_quotes(ch: pd.DataFrame, max_rel_spread: float = 0.6) -> pd.DataFrame:
    """Keep two-sided quotes with a sane spread. Columns: strike, type (C/P), bid, ask."""
    c = ch.copy()
    c = c[(c["bid"] > 0) & (c["ask"] > 0) & (c["ask"] >= c["bid"])]
    c["mid"] = (c["bid"] + c["ask"]) / 2
    spread = c["ask"] - c["bid"]
    c = c[(spread <= max_rel_spread * c["mid"]) | (spread <= 0.05)]
    return c.sort_values(["type", "strike"]).reset_index(drop=True)


def find_forward(c: pd.DataFrame, spot: float, T: float, r: float, q: float = 0.0):
    """Forward from put-call parity at the strikes where |C - P| is smallest."""
    calls = c[c["type"] == "C"].set_index("strike")["mid"]
    puts = c[c["type"] == "P"].set_index("strike")["mid"]
    both = calls.index.intersection(puts.index)
    if len(both) >= 1:
        diff = (calls[both] - puts[both])
        near = diff.abs().nsmallest(min(3, len(both))).index
        fwd = [k + math.exp(r * T) * diff[k] for k in near]
        F = float(np.median(fwd))
        if 0.8 * spot < F < 1.2 * spot:
            return F, "parity"
    return spot * math.exp((r - q) * T), "spot*exp(rT)"


def _straddle_at(c: pd.DataFrame, F: float) -> float:
    calls = c[c["type"] == "C"].set_index("strike")["mid"]
    puts = c[c["type"] == "P"].set_index("strike")["mid"]
    both = calls.index.intersection(puts.index).sort_values()
    if len(both) == 0:
        return float("nan")
    s = (calls[both] + puts[both])
    if len(both) == 1:
        return float(s.iloc[0])
    return float(np.interp(F, both.to_numpy(float), s.to_numpy(float)))


# ---------------------------------------------------------------- smile
def _fit_smile(k: np.ndarray, iv: np.ndarray, atm_iv: float, T: float):
    """Smooth IV(k), k = ln(K/F). Inside the data: smoothing spline.
    Outside: the edge slope fades out (tanh), so the curve stays smooth and goes flat."""
    order = np.argsort(k)
    k, iv = k[order], iv[order]
    # merge duplicate k (call and put at the same strike are not both used, but be safe)
    k, idx = np.unique(k, return_index=True)
    iv = iv[idx]
    n = len(k)
    if n >= 5:
        tol = 0.004  # target RMS fit error, IV points (0.4 vol)
        spl = UnivariateSpline(k, iv, k=3, s=n * tol * tol)
        f, df = spl, spl.derivative()
    else:
        deg = min(2, n - 1)
        coef = np.polyfit(k, iv, deg)
        p = np.poly1d(coef)
        f, df = p, p.deriv()
    lo, hi = k[0], k[-1]
    width = max(0.5 * atm_iv * math.sqrt(T), 0.02)
    f_lo, f_hi = float(f(lo)), float(f(hi))
    s_lo, s_hi = float(df(lo)), float(df(hi))

    def smile(x):
        x = np.asarray(x, float)
        out = np.asarray(f(np.clip(x, lo, hi)), float)
        left, right = x < lo, x > hi
        out = np.where(left, f_lo + s_lo * width * np.tanh((x - lo) / width), out)
        out = np.where(right, f_hi + s_hi * width * np.tanh((x - hi) / width), out)
        return np.clip(out, 0.01, 3.0)

    return smile


# ---------------------------------------------------------------- main
def analyze_expiry(chain: pd.DataFrame, spot: float, now: datetime, expiry,
                   r: float = 0.04, q: float = 0.0, n_grid: int = 801) -> ExpiryResult | None:
    """chain: rows for ONE expiry. Columns: strike, type ('C'/'P'), bid, ask."""
    T = year_fraction(now, expiry)
    if T * 365 * 24 < MIN_T_HOURS:
        return None
    c = clean_quotes(chain)
    if len(c) < 4:
        return None
    F, fsrc = find_forward(c, spot, T, r, q)
    disc = math.exp(r * T)

    # Out-of-the-money options only: puts below F, calls at/above F.
    otm = c[((c["type"] == "P") & (c["strike"] < F)) | ((c["type"] == "C") & (c["strike"] >= F))].copy()
    otm["iv"] = [implied_vol(m * disc, F, K, T, t == "C")
                 for m, K, t in zip(otm["mid"], otm["strike"], otm["type"])]
    otm = otm[np.isfinite(otm["iv"])]
    if len(otm) < 4:
        return None
    k = np.log(otm["strike"].to_numpy(float) / F)
    iv = otm["iv"].to_numpy(float)

    # ATM IV: linear interpolation at k = 0 from the nearest points.
    o = np.argsort(k)
    atm_iv = float(np.interp(0.0, k[o], iv[o]))

    smile = _fit_smile(k, iv, atm_iv, T)
    sd = atm_iv * math.sqrt(T)
    lo = F * math.exp(-max(7 * sd, 0.05))
    hi = F * math.exp(max(5 * sd, 0.04))
    grid = np.linspace(lo, hi, n_grid)
    iv_grid = smile(np.log(grid / F))
    call = black76(F, grid, T, iv_grid, True)        # undiscounted
    h = grid[1] - grid[0]
    dens = np.gradient(np.gradient(call, h), h)
    raw_mass = float(np.trapezoid(dens, grid))
    neg = float(np.trapezoid(np.clip(-dens, 0, None), grid))
    absm = float(np.trapezoid(np.abs(dens), grid)) or 1.0
    dens = np.clip(dens, 0, None)
    # mass below the grid start = P(S_T < lo) = 1 + dC/dK at lo (undiscounted)
    left_mass = float(np.clip(1 + (call[1] - call[0]) / h, 0, 1))
    body = float(np.trapezoid(dens, grid))
    cdf = np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * h)])
    cdf = left_mass + cdf * (1 - left_mass) / max(body, 1e-12) if body > 0 else cdf
    cdf = np.clip(cdf, 0, 1)
    cdf = np.maximum.accumulate(cdf)
    dens = dens / max(body, 1e-12) * (1 - left_mass)

    straddle = _straddle_at(c, F) * disc  # forward value; very close to spot value

    res = ExpiryResult(
        expiry=pd.Timestamp(expiry), T=T, dte=T * 365, spot=spot, forward=F, forward_source=fsrc,
        atm_iv=atm_iv, straddle=straddle, sigma_move=F * sd, n_quotes=len(otm),
        quotes=otm[["strike", "type", "bid", "ask", "mid", "iv"]].reset_index(drop=True),
        grid=grid, density=dens, cdf=cdf, iv_fit=iv_grid, raw_mass=raw_mass, neg_share=neg / absm,
    )
    mean = float(np.trapezoid(grid * dens, grid) + left_mass * lo)
    var = float(np.trapezoid((grid - mean) ** 2 * dens, grid))
    std = math.sqrt(max(var, 0))
    skew = float(np.trapezoid(((grid - mean) / std) ** 3 * dens, grid)) if std > 0 else float("nan")
    res.stats = {
        "mean": mean, "std": std, "skew": skew,
        "p2.5": res.quantile(0.025), "p16": res.quantile(0.16), "p50": res.quantile(0.5),
        "p84": res.quantile(0.84), "p97.5": res.quantile(0.975),
        "prob_up": res.prob_above(spot),
    }
    return res


def analyze_chain(chain: pd.DataFrame, spot: float, now: datetime, r: float = 0.04,
                  q: float = 0.0) -> list[ExpiryResult]:
    """chain: columns expiration, strike, type, bid, ask. Returns results sorted by expiry."""
    out = []
    for exp, g in chain.groupby("expiration"):
        try:
            res = analyze_expiry(g, spot, now, exp, r, q)
        except Exception:  # one bad expiry must not stop the dashboard
            res = None
        if res is not None:
            out.append(res)
    return sorted(out, key=lambda x: x.expiry)


def summary_table(results: list[ExpiryResult]) -> pd.DataFrame:
    rows = []
    for x in results:
        s = x.stats
        rows.append({
            "expiry": x.expiry.date(), "days": round(x.dte, 1), "forward": x.forward,
            "ATM IV": x.atm_iv, "exp. move $": x.straddle, "exp. move %": x.straddle / x.spot,
            "1-sigma $": x.sigma_move,
            "68% low": s["p16"], "68% high": s["p84"], "95% low": s["p2.5"], "95% high": s["p97.5"],
            "median": s["p50"], "P(up)": s["prob_up"], "skew": s["skew"],
            "quotes": x.n_quotes, "check": x.quality(),
        })
    return pd.DataFrame(rows)

"""Market mood labels. Each label comes from simple, visible rules.
These labels describe the market now. They are not forecasts."""
from __future__ import annotations

import io
import math
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

VIX_URL = "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"


@dataclass
class Signal:
    name: str
    value: str
    score: int        # +1 bullish, 0 neutral, -1 bearish
    why: str


def get_vix() -> pd.Series:
    """Daily VIX closes (Cboe, via a GitHub mirror updated each trading day)."""
    raw = urllib.request.urlopen(VIX_URL, timeout=30).read()
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    return pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["date"]), name="VIX").sort_index()


def iv_at_days(results, days: float) -> float:
    """Constant-maturity ATM IV: interpolate total variance between the expiries around `days`."""
    pts = sorted((x.dte, x.atm_iv) for x in results)
    if not pts:
        return float("nan")
    d = np.array([p[0] for p in pts])
    w = np.array([p[1] ** 2 * p[0] for p in pts])
    if days <= d[0]:
        return pts[0][1]
    if days >= d[-1]:
        return pts[-1][1]
    return float(math.sqrt(np.interp(days, d, w) / days))


def skew_30d(results) -> float:
    """Put IV minus call IV at 1 standard deviation from the forward, for the expiry nearest 30 days (vol points)."""
    if not results:
        return float("nan")
    x = min(results, key=lambda r: abs(r.dte - 30))
    sd = x.atm_iv * math.sqrt(x.T)
    k_put, k_call = x.forward * math.exp(-sd), x.forward * math.exp(sd)
    return float(np.interp(k_put, x.grid, x.iv_fit) - np.interp(k_call, x.grid, x.iv_fit))


def realized_vol(closes: pd.Series, n: int = 20) -> pd.Series:
    r = np.log(closes).diff()
    return r.rolling(n).std() * math.sqrt(252)


def build(results, closes: pd.Series | None, vix: pd.Series | None, spot: float) -> dict:
    sig: list[Signal] = []
    out = {"signals": sig}

    # 1-2. Price trend
    if closes is not None and len(closes) >= 200:
        sma50, sma200 = closes.rolling(50).mean().iloc[-1], closes.rolling(200).mean().iloc[-1]
        above = spot > sma50
        sig.append(Signal("Price vs 50-day average", f"{spot / sma50 - 1:+.1%}", 1 if above else -1,
                          f"Price {spot:,.2f}, 50-day average {sma50:,.2f}"))
        sig.append(Signal("50-day vs 200-day average", f"{sma50 / sma200 - 1:+.1%}", 1 if sma50 > sma200 else -1,
                          "Golden cross (50 above 200) is bullish. Death cross is bearish."))
        out["sma50"], out["sma200"] = sma50, sma200

    # 3. Term structure
    iv7, iv30 = iv_at_days(results, 7), iv_at_days(results, 30)
    out["iv7"], out["iv30"] = iv7, iv30
    if np.isfinite(iv7) and np.isfinite(iv30) and iv30 > 0:
        ratio = iv7 / iv30
        sc = 1 if ratio < 0.95 else (-1 if ratio > 1.05 else 0)
        txt = "upward (calm)" if sc == 1 else ("inverted (stress)" if sc == -1 else "flat")
        sig.append(Signal("IV term structure", f"7d/30d = {ratio:.2f}", sc,
                          f"7-day ATM IV {iv7:.1%}, 30-day ATM IV {iv30:.1%}: {txt}"))

    # 4. Market fear trend (VIX)
    if vix is not None and len(vix) >= 260:
        v, ma20 = vix.iloc[-1], vix.rolling(20).mean().iloc[-1]
        pct = float((vix.iloc[-252:] < v).mean())
        sc = 1 if v < 0.9 * ma20 else (-1 if v > 1.1 * ma20 else 0)
        sig.append(Signal("VIX vs 20-day average", f"{v:.1f} vs {ma20:.1f}", sc,
                          "Fear falling is bullish. Fear rising is bearish."))
        out["vix"], out["vix_pct"], out["vix_date"] = v, pct, vix.index[-1]

    # Info only: skew and implied vs realized
    out["skew"] = skew_30d(results)
    if closes is not None and len(closes) > 25:
        out["rv20"] = float(realized_vol(closes).iloc[-1])

    total = sum(s.score for s in sig)
    n = len(sig)
    if n == 0:
        mood = ("NO SIGNAL", "neutral")
    elif total >= max(2, math.ceil(n / 2)):
        mood = ("BULLISH MARKET", "bull")
    elif total <= -max(2, math.ceil(n / 2)):
        mood = ("BEARISH MARKET", "bear")
    else:
        mood = ("MIXED / NEUTRAL", "neutral")
    out["mood"], out["score"], out["n"] = mood, total, n

    # Volatility regime from VIX level (market-wide)
    if "vix" in out:
        v = out["vix"]
        out["vol_regime"] = (("CALM", "good") if v < 15 else ("NORMAL", "neutral") if v < 20
                             else ("ELEVATED VOL", "warning") if v < 30 else ("HIGH FEAR", "critical"))
    return out

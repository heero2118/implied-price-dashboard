"""Option chain and stock price from the Alpaca Market Data API. Read only. No orders.

Keys come from environment variables APCA_API_KEY_ID and APCA_API_SECRET_KEY.
Feeds:
- 'indicative' (free): delayed trades and modified quotes. Good enough for estimates.
- 'opra' (paid subscription): real exchange quotes.
"""
from __future__ import annotations

import os
import re
from datetime import date, timedelta

import pandas as pd
import requests

BASE = "https://data.alpaca.markets"
OCC = re.compile(r"^(?P<root>[A-Z0-9.]+?)(?P<ymd>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


class AlpacaError(RuntimeError):
    pass


def _headers():
    key, sec = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not key or not sec:
        raise AlpacaError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in your environment.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec, "Accept": "application/json"}


def _get(path, params, session=None):
    s = session or requests
    r = s.get(BASE + path, params=params, headers=_headers(), timeout=30)
    if r.status_code != 200:
        raise AlpacaError(f"Alpaca {r.status_code} on {path}: {r.text[:300]}")
    return r.json()


def parse_occ(symbol: str):
    m = OCC.match(symbol)
    if not m:
        return None
    ymd = m["ymd"]
    return {"root": m["root"], "expiration": pd.Timestamp(f"20{ymd[:2]}-{ymd[2:4]}-{ymd[4:]}"),
            "type": m["cp"], "strike": int(m["strike"]) / 1000.0}


def get_spot(symbol: str, feed: str = "iex") -> tuple[float, pd.Timestamp | None]:
    """Last price of the stock: quote mid if both sides exist, else last trade."""
    j = _get(f"/v2/stocks/{symbol}/snapshot", {"feed": feed})
    q, t = j.get("latestQuote") or {}, j.get("latestTrade") or {}
    bp, ap = q.get("bp") or 0, q.get("ap") or 0
    if bp > 0 and ap > 0 and ap >= bp and (ap - bp) / ap < 0.002:
        return (bp + ap) / 2, pd.Timestamp(q.get("t")) if q.get("t") else None
    if t.get("p"):
        return float(t["p"]), pd.Timestamp(t.get("t")) if t.get("t") else None
    bar = j.get("dailyBar") or j.get("prevDailyBar") or {}
    if bar.get("c"):
        return float(bar["c"]), pd.Timestamp(bar.get("t")) if bar.get("t") else None
    raise AlpacaError(f"No price for {symbol}")


def get_chain(symbol: str, spot: float, max_days: int = 60, strike_pct: float = 0.25,
              feed: str = "indicative", today: date | None = None, max_pages: int = 40) -> pd.DataFrame:
    """All calls and puts within +/- strike_pct of spot that expire in max_days.
    Returns columns: expiration, strike, type, bid, ask, quote_time, vendor_iv."""
    today = today or date.today()
    params = {
        "feed": feed, "limit": 1000,
        "expiration_date_gte": today.isoformat(),
        "expiration_date_lte": (today + timedelta(days=max_days)).isoformat(),
        "strike_price_gte": round(spot * (1 - strike_pct), 2),
        "strike_price_lte": round(spot * (1 + strike_pct), 2),
    }
    rows = []
    with requests.Session() as s:
        for _ in range(max_pages):
            j = _get(f"/v1beta1/options/snapshots/{symbol}", params, s)
            for sym, snap in (j.get("snapshots") or {}).items():
                p = parse_occ(sym)
                if p is None:
                    continue
                q = snap.get("latestQuote") or {}
                rows.append({"expiration": p["expiration"], "strike": p["strike"], "type": p["type"],
                             "bid": float(q.get("bp") or 0), "ask": float(q.get("ap") or 0),
                             "quote_time": q.get("t"), "vendor_iv": snap.get("impliedVolatility")})
            token = j.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    df = pd.DataFrame(rows)
    if df.empty:
        raise AlpacaError(f"No option quotes for {symbol}. Check the symbol and your data plan.")
    df["quote_time"] = pd.to_datetime(df["quote_time"], utc=True, errors="coerce")
    return df.sort_values(["expiration", "type", "strike"]).reset_index(drop=True)


def get_daily_bars(symbol: str, days: int = 420, feed: str = "iex") -> pd.Series:
    """Daily closes (split and dividend adjusted) for about `days` calendar days."""
    start = (date.today() - timedelta(days=days)).isoformat()
    params = {"timeframe": "1Day", "start": start, "limit": 10000, "adjustment": "all", "feed": feed}
    rows = []
    with requests.Session() as s:
        for _ in range(10):
            j = _get(f"/v2/stocks/{symbol}/bars", params, s)
            rows += j.get("bars") or []
            token = j.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    if not rows:
        raise AlpacaError(f"No daily bars for {symbol}")
    df = pd.DataFrame(rows)
    return pd.Series(df["c"].to_numpy(float), index=pd.to_datetime(df["t"]).dt.tz_localize(None).dt.normalize(),
                     name=symbol)

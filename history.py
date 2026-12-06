"""Append each refresh to a CSV, so you can watch how the estimates change."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLS = ["time", "symbol", "expiry", "days", "spot", "forward", "atm_iv", "exp_move", "exp_move_pct",
        "p2.5", "p16", "p50", "p84", "p97.5", "prob_up", "skew"]


def append(path: Path, symbol: str, now, results) -> None:
    rows = [{"time": pd.Timestamp(now).isoformat(), "symbol": symbol, "expiry": x.expiry.date().isoformat(),
             "days": round(x.dte, 3), "spot": x.spot, "forward": x.forward, "atm_iv": x.atm_iv,
             "exp_move": x.straddle, "exp_move_pct": x.straddle / x.spot,
             **{k: x.stats[k] for k in ["p2.5", "p16", "p50", "p84", "p97.5"]},
             "prob_up": x.stats["prob_up"], "skew": x.stats["skew"]} for x in results]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)


def load(path: Path, symbol: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path)
    df = df[df["symbol"] == symbol]
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def append_iv30(path: Path, symbol: str, now, iv30: float, spot: float) -> None:
    if not (iv30 == iv30):  # nan
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"time": pd.Timestamp(now).isoformat(), "symbol": symbol, "iv30": iv30, "spot": spot}]).to_csv(
        path, mode="a", header=not path.exists(), index=False)


def load_iv30(path: Path, symbol: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["time", "symbol", "iv30", "spot"])
    df = pd.read_csv(path)
    df = df[df["symbol"] == symbol].copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df

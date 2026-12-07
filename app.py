"""Implied price estimator dashboard.  Run:  streamlit run app.py
Read only. This app never places orders."""
from __future__ import annotations

import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import alpaca_data
import demo_data
import history
import signals
from estimator import NY, analyze_chain, summary_table

HIST = Path(__file__).parent / "data" / "history.csv"
HIST_IV = Path(__file__).parent / "data" / "iv30.csv"

# Colors (validated reference palette): blue = estimate, orange = market data, gray = reference.
BLUE, BLUE_DARK, BAND68, BAND95 = "#257de0", "#1757ac", "#84b9f3", "#cce3fd"
ORANGE, GRAY, AQUA = "#f47230", "#666666", "#00b894"
# Status colors (always shown with an icon and a word, never color alone)
TONE = {"bull": ("#0aac23", "▲"), "good": ("#0aac23", "●"), "neutral": ("#666666", "◆"),
        "warning": ("#fbb315", "▲"), "bear": ("#dc3c3d", "▼"), "critical": ("#dc3c3d", "▲")}
TILE_CSS = """<style>
.tile{border-left:10px solid var(--c);background:color-mix(in srgb,var(--c) 12%,transparent);
      border-radius:8px;padding:14px 18px;margin-bottom:6px}
.tile .lab{font-size:0.85rem;opacity:.75;margin:0}
.tile .big{font-size:2.3rem;font-weight:800;line-height:1.15;margin:2px 0}
.tile .sub{font-size:0.9rem;opacity:.8;margin:0}
</style>"""


def tile(col, label, text, tone, sub=""):
    c, icon = TONE[tone]
    col.markdown(f'<div class="tile" style="--c:{c}"><p class="lab">{label}</p>'
                 f'<p class="big">{icon} {text}</p><p class="sub">{sub}</p></div>', unsafe_allow_html=True)
LAYOUT = dict(template="plotly_white", height=380, margin=dict(l=10, r=10, t=40, b=10),
              hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0))

st.set_page_config(page_title="Implied price estimator", layout="wide")

# On Streamlit Community Cloud, keys come from the app's Secrets. Copy them to env vars.
try:
    for _k in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        if not os.environ.get(_k) and _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file on a local PC
    pass

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    symbol = st.text_input("Symbol", "SPY").strip().upper()
    has_keys = bool(os.environ.get("APCA_API_KEY_ID") and os.environ.get("APCA_API_SECRET_KEY"))
    source = st.radio("Data source", ["Alpaca", "Demo (synthetic)"], index=0 if has_keys else 1,
                      help="Demo is selected when no Alpaca keys are found.")
    feed = st.selectbox("Alpaca options feed", ["indicative", "opra"], index=0,
                        help="indicative = free, delayed/modified quotes. opra = paid real-time.")
    max_days = st.slider("Expiries up to (days)", 7, 365, 60)
    hist_days = st.slider("Price history on cone chart (days)", 0, 365, 90)
    strike_pct = st.slider("Strikes within +/- % of price", 5, 60, 25) / 100
    r = st.number_input("Risk-free rate (%)", 0.0, 10.0, 4.0, 0.1) / 100
    levels_txt = st.text_input("Price levels to check (comma separated)", "")
    auto = st.checkbox("Auto refresh", True)
    every = st.number_input("Refresh every (seconds)", 15, 3600, 60, 15)
    save_hist = st.checkbox("Save each refresh to history", True)
    st.caption("Estimates are risk-neutral: the market's pricing, not real-world odds. No orders are placed.")


@st.cache_data(ttl=10, show_spinner=False)
def load(symbol, source, feed, max_days, strike_pct, minute_key):
    now = datetime.now(NY)
    if source.startswith("Demo"):
        spot = 600 * (1 + 0.002 * math.sin(now.timestamp() / 600))
        return demo_data.make_chain(now, spot=spot, noise=0.01, seed=int(now.timestamp()) // 60), spot, now, None
    spot, spot_time = alpaca_data.get_spot(symbol)
    chain = alpaca_data.get_chain(symbol, spot, max_days, strike_pct, feed, now.date())
    return chain, spot, now, spot_time


@st.cache_data(ttl=3600, show_spinner=False)
def load_context(symbol, source):
    """Daily closes for the trend, and daily VIX. Either can be None if unavailable."""
    closes = vix = None
    try:
        vix = signals.get_vix()
    except Exception:
        pass
    try:
        if source.startswith("Demo"):
            idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
            rng = np.random.default_rng(1)
            closes = pd.Series(600 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx)))), index=idx)
            closes *= 600 / closes.iloc[-1]
        else:
            closes = alpaca_data.get_daily_bars(symbol)
    except Exception:
        pass
    return closes, vix


def parse_levels(txt):
    out = []
    for t in txt.replace(";", ",").split(","):
        try:
            out.append(float(t))
        except ValueError:
            pass
    return sorted(out)


# ---------------------------------------------------------------- body
@st.fragment(run_every=(every if auto else None))
def body():
    try:
        chain, spot, now, spot_time = load(symbol, source, feed, max_days, strike_pct,
                                           int(datetime.now().timestamp() // max(every, 10)))
    except alpaca_data.AlpacaError as e:
        st.error(str(e))
        return
    except Exception as e:  # network errors etc.
        st.error(f"Data error: {e}")
        return
    results = analyze_chain(chain, spot, now, r)
    if not results:
        st.warning("No expiry had enough clean quotes. Widen the strike range or check the market hours.")
        return
    # ---- only expiries whose quotes passed the checks go into the header, cone and history
    all_results = results
    results = [x for x in all_results if x.usable]
    all_bad = not results
    if all_bad:
        results = all_results
    if save_hist and not all_bad:
        last = st.session_state.get("last_saved")
        if last != (symbol, now.replace(second=0, microsecond=0)):
            history.append(HIST, symbol, now, results)
            st.session_state["last_saved"] = (symbol, now.replace(second=0, microsecond=0))
    near = results[0]
    month = next((x for x in results if x.dte >= 25), results[-1])

    # ---- big mood labels
    closes, vix = load_context(symbol, source)
    mood = signals.build(results, closes, vix, spot)
    if save_hist:
        key = ("iv30", symbol, now.replace(second=0, microsecond=0))
        if st.session_state.get("last_iv30") != key:
            history.append_iv30(HIST_IV, symbol, now, mood["iv30"], spot)
            st.session_state["last_iv30"] = key
    st.markdown(TILE_CSS, unsafe_allow_html=True)
    t = st.columns([2, 1.3, 1.3])
    m_text, m_tone = mood["mood"]
    tile(t[0], f"{symbol} market mood ({mood['score']:+d} of {mood['n']} signals)", m_text, m_tone,
         "From price trend, IV term structure and VIX trend. Not a forecast.")
    if "vol_regime" in mood:
        v_text, v_tone = mood["vol_regime"]
        tile(t[1], "Volatility regime (VIX)", v_text, v_tone,
             f"VIX {mood['vix']:.1f}, higher than {mood['vix_pct']:.0%} of the last year")
    else:
        tile(t[1], "Volatility regime (VIX)", "NO DATA", "neutral", "VIX data could not load")
    iv30 = mood["iv30"]
    rv = mood.get("rv20", float("nan"))
    iv_tone = "warning" if iv30 > 1.3 * rv else ("good" if iv30 < rv else "neutral")
    iv_word = "OPTIONS RICH" if iv_tone == "warning" else ("OPTIONS CHEAP" if iv_tone == "good" else "OPTIONS FAIR")
    tile(t[2], f"{symbol} 30-day ATM IV", f"{iv30:.1%}", iv_tone,
         f"{iv_word}: 20-day realized vol {rv:.1%}" if rv == rv else "")
    with st.expander("Why these labels?"):
        st.dataframe(pd.DataFrame([{"Signal": s_.name, "Value": s_.value,
                                    "Vote": {1: "▲ bullish", 0: "◆ neutral", -1: "▼ bearish"}[s_.score],
                                    "Rule": s_.why} for s_ in mood["signals"]]), hide_index=True, width="stretch")
        st.caption(f"Bullish needs at least {max(2, -(-mood['n'] // 2))} net bullish votes; bearish the same in reverse. "
                   f"30-day skew (put IV minus call IV at 1 sd): {mood['skew'] * 100:.1f} vol points.")

    c = st.columns(5)
    c[0].metric(f"{symbol} price", f"{spot:,.2f}")
    c[1].metric(f"Expected move, {near.expiry:%b %d} (±{near.straddle / spot:.1%})", f"±{near.straddle:,.2f}")
    c[2].metric(f"Expected move, {month.expiry:%b %d} (±{month.straddle / spot:.1%})", f"±{month.straddle:,.2f}")
    c[3].metric(f"ATM IV, {month.expiry:%b %d}", f"{month.atm_iv:.1%}")
    c[4].metric("Updated", now.strftime("%H:%M:%S ET"))
    if "quote_time" in chain and chain["quote_time"].notna().any():
        age = (pd.Timestamp.now(tz="UTC") - chain["quote_time"].max()).total_seconds() / 60
        if age > 30:
            st.info(f"Newest option quote is {age:,.0f} minutes old. The market may be closed.")

    # ---- price cone
    tbl = summary_table(results)
    # The cone starts at today's price, so the bands grow out of the price history line.
    today = pd.Timestamp(now).tz_localize(None).normalize()
    x = [today] + [r_.expiry for r_ in results]
    cone = pd.concat([pd.DataFrame([{c_: spot for c_ in ["95% high", "95% low", "68% high", "68% low", "median"]}]),
                      tbl[["95% high", "95% low", "68% high", "68% low", "median"]]], ignore_index=True)
    if all_bad:
        st.warning("No expiry passed the quote checks, so all expiries are shown. Do not trust these ranges. "
                   "Reasons: " + "; ".join(f"{x_.expiry:%b %d}: {x_.quality()}" for x_ in all_results))
    skipped = [x_ for x_ in all_results if x_ not in results]
    if skipped:
        st.warning("Left out of the cone and the header because the quotes failed the checks (often stale "
                   "quotes when the market is closed):\n\n"
                   + "\n".join(f"- {x_.expiry:%b %d}: {x_.quality()}" for x_ in skipped))
    got = {x_.expiry.normalize() for x_ in all_results}
    lost = sorted(e for e in pd.to_datetime(chain["expiration"]).unique() if pd.Timestamp(e).normalize() not in got
                  and pd.Timestamp(e) >= today)
    if lost:
        st.caption("No usable quotes (too few, too wide, or older than the rest): "
                   + ", ".join(f"{pd.Timestamp(e):%b %d}" for e in lost))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=cone["95% high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=cone["95% low"], mode="lines", fill="tonexty", fillcolor=BAND95, line=dict(width=0),
                             name="95% range", customdata=cone["95% high"],
                             hovertemplate="95%%: %{y:.2f} to %{customdata:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=cone["68% high"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=cone["68% low"], mode="lines", fill="tonexty", fillcolor=BAND68, line=dict(width=0),
                             name="68% range", customdata=cone["68% high"],
                             hovertemplate="68%%: %{y:.2f} to %{customdata:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=cone["median"], mode="lines", line=dict(color=BLUE_DARK, width=2), name="Median",
                             hovertemplate="Median %{y:.2f}<extra></extra>"))
    em_hi, em_lo = tbl["forward"] + tbl["exp. move $"], tbl["forward"] - tbl["exp. move $"]
    for y_, nm, show in [(em_hi, "Expected move (straddle)", True), (em_lo, "Expected move low", False)]:
        fig.add_trace(go.Scatter(x=x[1:], y=y_, mode="markers", marker=dict(color=ORANGE, size=8, symbol="line-ew-open",
                                 line=dict(width=2, color=ORANGE)), name=nm, showlegend=show,
                                 hovertemplate=nm + " %{y:.2f}<extra></extra>"))
    if closes is not None and hist_days > 0:
        h_ = closes[closes.index >= today - pd.Timedelta(days=hist_days)]
        h_ = h_[h_.index < today]
        hx, hy = list(h_.index) + [today], list(h_.to_numpy()) + [spot]
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", line=dict(color="#191919", width=2), name="Price history",
                                 hovertemplate="%{x|%b %d %Y}<br>Close %{y:,.2f}<extra></extra>"))
    fig.add_vline(x=today, line=dict(color=GRAY, width=1, dash="dot"))
    fig.add_hline(y=spot, line=dict(color=GRAY, width=1, dash="dot"), annotation_text=f"Now {spot:,.2f}",
                  annotation_position="top left")
    fig.update_layout(title="Price history and implied price cone by expiry", yaxis_title="Price", **LAYOUT)
    st.plotly_chart(fig, width="stretch")

    # ---- IV trend
    fiv = go.Figure()
    if vix is not None:
        v1 = vix.iloc[-260:]
        fiv.add_trace(go.Scatter(x=v1.index, y=v1 / 100, mode="lines", line=dict(color=BLUE, width=2), name="VIX (market 30-day IV)",
                                 hovertemplate="%{x|%b %d %Y}<br>VIX %{y:.1%}<extra></extra>"))
        fiv.add_trace(go.Scatter(x=v1.index, y=vix.rolling(20).mean().iloc[-260:] / 100, mode="lines",
                                 line=dict(color=GRAY, width=1.5, dash="dash"), name="VIX 20-day average",
                                 hovertemplate="20-day avg %{y:.1%}<extra></extra>"))
    if closes is not None and len(closes) > 25:
        rv_s = signals.realized_vol(closes).iloc[-260:]
        fiv.add_trace(go.Scatter(x=rv_s.index, y=rv_s, mode="lines", line=dict(color=AQUA, width=2),
                                 name=f"{symbol} 20-day realized vol",
                                 hovertemplate="Realized %{y:.1%}<extra></extra>"))
    hiv = history.load_iv30(HIST_IV, symbol)
    xs = list(hiv["time"].dt.tz_convert(NY).dt.tz_localize(None)) if len(hiv) else []
    ys = list(hiv["iv30"]) if len(hiv) else []
    if not xs:
        xs, ys = [pd.Timestamp(now).tz_localize(None)], [mood["iv30"]]
    fiv.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=ORANGE, width=2),
                             marker=dict(size=8, color=ORANGE, line=dict(width=2, color="white")),
                             name=f"{symbol} 30-day ATM IV (this app)",
                             hovertemplate="%{x|%b %d %H:%M}<br>ATM IV %{y:.1%}<extra></extra>"))
    fiv.update_layout(title="Implied volatility trend (last year)", yaxis_tickformat=".0%", **LAYOUT)
    st.plotly_chart(fiv, width="stretch")
    st.caption("VIX is the market-wide 30-day implied vol for the S&P 500. The orange line is this symbol's "
               "30-day ATM IV, saved at each refresh. On the free cloud host, saved points reset when the app sleeps.")

    # ---- table
    fmt = {"days": "{:.1f}", "forward": "{:,.2f}", "ATM IV": "{:.1%}", "exp. move $": "{:,.2f}", "exp. move %": "{:.2%}",
           "1-sigma $": "{:,.2f}", "68% low": "{:,.2f}", "68% high": "{:,.2f}", "95% low": "{:,.2f}",
           "95% high": "{:,.2f}", "median": "{:,.2f}", "P(up)": "{:.0%}", "skew": "{:.2f}"}
    st.dataframe(summary_table(all_results).style.format(fmt), width="stretch", hide_index=True)
    st.caption("The table shows every expiry. Rows whose check is not OK are left out of the cone.")

    # ---- one expiry in detail
    labels = [f"{r_.expiry:%Y-%m-%d} ({r_.dte:.0f} d)" + ("" if r_.usable else " - failed checks")
              for r_ in all_results]
    default = next(i for i, r_ in enumerate(all_results) if r_ is month)
    pick = st.selectbox("Expiry to inspect", labels, index=default, key="pick")
    sel = all_results[labels.index(pick)]
    if not sel.usable:
        st.warning(f"This expiry failed the quote checks: {sel.quality()}. Do not trust its ranges.")
    levels = parse_levels(levels_txt)

    left, right = st.columns(2)
    with left:
        g, d = sel.grid, sel.density
        m68 = (g >= sel.stats["p16"]) & (g <= sel.stats["p84"])
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=g[m68], y=d[m68], fill="tozeroy", fillcolor=BAND68, line=dict(width=0),
                                name="68% range", hoverinfo="skip"))
        f2.add_trace(go.Scatter(x=g, y=d, line=dict(color=BLUE, width=2), name="Implied density",
                                customdata=1 - sel.cdf,
                                hovertemplate="Price %{x:.2f}<br>P(above) %{customdata:.1%}<extra></extra>"))
        f2.add_vline(x=spot, line=dict(color=GRAY, width=1, dash="dot"), annotation_text="Now")
        for L in levels:
            f2.add_vline(x=L, line=dict(color=ORANGE, width=1, dash="dash"), annotation_text=f"{L:g}")
        lo, hi = sel.quantile(0.002), sel.quantile(0.998)
        f2.update_layout(title=f"Implied price distribution at {sel.expiry:%b %d}", xaxis_title="Price",
                         yaxis_title="Density", xaxis_range=[lo, hi], **(LAYOUT | {"hovermode": "closest"}))
        st.plotly_chart(f2, width="stretch")
    with right:
        qd = sel.quotes
        f3 = go.Figure()
        for typ, sym, nm in [("P", "circle", "Put IV (market)"), ("C", "diamond", "Call IV (market)")]:
            s_ = qd[qd["type"] == typ]
            f3.add_trace(go.Scatter(x=s_["strike"], y=s_["iv"], mode="markers", name=nm,
                                    marker=dict(color=ORANGE, size=8, symbol=sym, line=dict(width=2, color="white")),
                                    hovertemplate="K %{x:.2f}<br>IV %{y:.1%}<extra></extra>"))
        mk = (sel.grid >= qd["strike"].min()) & (sel.grid <= qd["strike"].max())
        f3.add_trace(go.Scatter(x=sel.grid[mk], y=sel.iv_fit[mk], line=dict(color=BLUE, width=2), name="Fitted smile",
                                hovertemplate="K %{x:.2f}<br>Fit %{y:.1%}<extra></extra>"))
        f3.add_vline(x=sel.forward, line=dict(color=GRAY, width=1, dash="dot"), annotation_text="Forward")
        f3.update_layout(title="Volatility smile", xaxis_title="Strike", yaxis_title="Implied volatility",
                         yaxis_tickformat=".0%", **(LAYOUT | {"hovermode": "closest"}))
        st.plotly_chart(f3, width="stretch")

    # ---- probabilities
    rows = [{"Question": f"Price above {L:,.2f}", "Probability": sel.prob_above(L)} for L in levels]
    rows += [{"Question": f"Price below {L:,.2f}", "Probability": sel.prob_below(L)} for L in levels]
    rows += [{"Question": f"Inside expected move {sel.forward - sel.straddle:,.2f} to {sel.forward + sel.straddle:,.2f}",
              "Probability": sel.prob_between(sel.forward - sel.straddle, sel.forward + sel.straddle)},
             {"Question": f"Price above today ({spot:,.2f})", "Probability": sel.stats["prob_up"]}]
    for p in [0.05, 0.10]:
        rows.append({"Question": f"{p:.0%} chance below {sel.quantile(p):,.2f}", "Probability": p})
        rows.append({"Question": f"{p:.0%} chance above {sel.quantile(1 - p):,.2f}", "Probability": p})
    st.subheader(f"Probabilities at {sel.expiry:%b %d} (risk-neutral)")
    st.dataframe(pd.DataFrame(rows).style.format({"Probability": "{:.1%}"}), hide_index=True,
                 width="stretch")
    st.caption(f"Data check for this expiry: {sel.quality()}. Forward {sel.forward:,.2f} ({sel.forward_source}). "
               f"{sel.n_quotes} out-of-the-money quotes used.")

    # ---- term structure and history
    a, b = st.columns(2)
    with a:
        f4 = go.Figure(go.Scatter(x=tbl["days"], y=tbl["ATM IV"], mode="lines+markers",
                                  line=dict(color=BLUE, width=2), marker=dict(size=8),
                                  hovertemplate="%{x:.0f} days<br>ATM IV %{y:.1%}<extra></extra>"))
        f4.update_layout(title="ATM implied volatility by days to expiry", xaxis_title="Days",
                         yaxis_tickformat=".1%", **LAYOUT)
        st.plotly_chart(f4, width="stretch")
    with b:
        h = history.load(HIST, symbol)
        h = h[h["expiry"] == sel.expiry.date().isoformat()]
        if len(h) >= 2:
            f5 = go.Figure(go.Scatter(x=h["time"].dt.tz_convert(NY), y=h["exp_move_pct"], mode="lines",
                                      line=dict(color=BLUE, width=2),
                                      hovertemplate="%{x|%b %d %H:%M}<br>Expected move ±%{y:.2%}<extra></extra>"))
            f5.update_layout(title=f"Expected move history, {sel.expiry:%b %d} expiry",
                             yaxis_tickformat=".2%", **LAYOUT)
            st.plotly_chart(f5, width="stretch")
        else:
            st.info("History chart appears after two saved refreshes for this expiry.")


st.title("Implied price estimator")
st.caption("Market-implied price ranges from option prices. Expected move = at-the-money straddle. "
           "Ranges come from the risk-neutral distribution (Breeden-Litzenberger).")
body()

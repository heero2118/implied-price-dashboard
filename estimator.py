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
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

NY = ZoneInfo("America/New_York")
YEAR_SECONDS = 365.0 * 24 * 3600
MIN_T_HOURS = 2.0          # skip expiries closer than this (prices too noisy)
MIN_MID = 0.05             # option prices below this are mostly tick noise
MAX_SD = 6.0               # ignore strikes more than this many ATM standard deviations away
STALE_HOURS = 20.0         # drop quotes this much older than the newest quote (older than the last session)
# Sanity limits for one expiry (see sanity_notes). Wider than normal market behavior.
MAX_MEDIAN_SHIFT_SD = 0.5  # |median - forward| in ATM standard deviations
BAND_RATIO = (0.6, 1.6)    # 68% band width / (2 x 1-sigma move)
MAD_RATIO = (0.75, 1.33)   # mean |S - F| of the distribution / straddle (equal in theory)


# ---------------------------------------------------------------- Black-76
def black76(F, K, T, sigma, is_call):
    """Undiscounted Black-76 price. Works on numpy arrays."""
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    sd = np.maximum(sigma * math.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = F * ndtr(d1) - K * ndtr(d2)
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


def implied_vol_vec(prices, F, K, T, is_call):
    """Vectorized Black-76 IV by bisection. Undiscounted prices. nan where no solution."""
    p = np.asarray(prices, float)
    K = np.asarray(K, float)
    c = np.asarray(is_call, bool)
    intrinsic = np.where(c, np.maximum(F - K, 0), np.maximum(K - F, 0))
    upper = np.where(c, F, K)
    ok = (p > intrinsic + 1e-9) & (p < upper)
    lo = np.full(p.shape, 1e-4)
    hi = np.full(p.shape, 5.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = black76(F, K, T, mid, c)
        high = val > p
        hi = np.where(high, mid, hi)
        lo = np.where(high, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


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
    n_dropped_parity: int = 0                 # quotes dropped because they broke put-call parity
    notes: list = field(default_factory=list) # failed sanity checks (empty = all passed)

    def quantile(self, p: float) -> float:
        return float(np.interp(p, self.cdf, self.grid))

    def prob_below(self, level: float) -> float:
        return float(np.interp(level, self.grid, self.cdf, left=0.0, right=1.0))

    def prob_above(self, level: float) -> float:
        return 1.0 - self.prob_below(level)

    def prob_between(self, lo: float, hi: float) -> float:
        return max(self.prob_below(hi) - self.prob_below(lo), 0.0)

    @property
    def usable(self) -> bool:
        """False when the quotes are too noisy to trust the distribution."""
        return (self.n_quotes >= 6 and self.neg_share <= 0.10 and 0.8 <= self.raw_mass <= 1.2
                and not self.notes)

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
        if self.n_dropped_parity:
            notes.append(f"{self.n_dropped_parity} stale quotes dropped")
        notes += self.notes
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


def parity_filter(c: pd.DataFrame, F: float, T: float, r: float) -> tuple[pd.DataFrame, int]:
    """Drop call/put pairs that break put-call parity: C - P = exp(-rT) * (F - K).
    A stale quote (made before the stock moved) breaks parity, because its partner moved and it did not.
    The tolerance is half the two spreads, plus room for early exercise of American options.
    Returns the kept quotes and the number of quotes dropped."""
    calls = c[c["type"] == "C"].set_index("strike")
    puts = c[c["type"] == "P"].set_index("strike")
    both = calls.index.intersection(puts.index)
    if len(both) < 3:
        return c, 0
    K = both.to_numpy(float)
    disc = math.exp(-r * T)
    gap = (calls.loc[both, "mid"] - puts.loc[both, "mid"]).to_numpy(float) - disc * (F - K)
    spr = ((calls.loc[both, "ask"] - calls.loc[both, "bid"]) + (puts.loc[both, "ask"] - puts.loc[both, "bid"])).to_numpy(float)
    tol = 0.5 * spr + K * (1 - disc) + 0.002 * F + 0.02
    bad = set(K[np.abs(gap) > tol])
    if not bad or len(bad) > 0.5 * len(both):   # too many: the forward is the problem, not the quotes
        return c, 0
    keep = ~c["strike"].isin(bad)
    return c[keep].reset_index(drop=True), int((~keep).sum())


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
def _svi_w(params, k):
    a, b, rho, m, sig = params
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))


def _fit_smile(k: np.ndarray, iv: np.ndarray, atm_iv: float, T: float, iv_err: np.ndarray | None = None):
    """Fit an SVI smile (total variance w = a + b*(rho*(k-m) + sqrt((k-m)^2 + sig^2))).
    SVI is smooth with straight wings, so the implied density has no wiggles.
    The fit is robust (soft-L1 loss), so a few stale or bad quotes do not pull it.
    Each point counts by 1 / its IV error (half the bid-ask spread in IV terms)."""
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    err = np.full_like(iv, 0.01) if iv_err is None else np.asarray(iv_err, float)
    err = np.clip(np.nan_to_num(err, nan=0.05), 0.003, 0.2)
    w0 = atm_iv ** 2 * T
    sd = max(atm_iv * math.sqrt(T), 1e-3)

    def resid(p):
        w = np.maximum(_svi_w(p, k), 1e-10)
        return (np.sqrt(w / T) - iv) / err

    w_floor = 0.15 * w0
    kg = np.linspace(-7 * sd - 0.05, 5 * sd + 0.04, 61)   # the price grid used later, in k units

    def durrleman(p):
        """Durrleman's g(k). The implied density is negative where g < 0 (butterfly arbitrage)."""
        a, b, rho, m, sig = p
        x = kg - m
        rt = np.sqrt(x * x + sig * sig)
        w = np.maximum(a + b * (rho * x + rt), 1e-10)
        w1 = b * (rho + x / rt)
        w2 = b * sig * sig / rt ** 3
        return (1 - kg * w1 / (2 * w)) ** 2 - w1 * w1 / 4 * (1 / w + 0.25) + w2 / 2

    def resid_all(p):
        a, b, rho, m, sig = p
        # Minimum total variance of SVI is a + b*sig*sqrt(1-rho^2). A low or negative minimum makes the
        # IV collapse on one side, which piles fake probability at one strike.
        w_min = a + b * sig * math.sqrt(max(1 - rho * rho, 0.0))
        pen = 10.0 * max(w_floor - w_min, 0.0) / max(w0, 1e-12) * math.sqrt(len(k))
        # No negative density anywhere on the grid. With few, noisy quotes an unconstrained fit can bend
        # hard between strikes, which gives a negative dip next to a tall fake spike.
        g_pen = 20.0 * np.clip(-durrleman(p), 0, None)
        return np.concatenate([resid(p), [pen], g_pen])

    # b <= 1 keeps both wing slopes b*(1 +/- rho) <= 2 (Roger Lee's no-arbitrage bound).
    # sig >= 0.1 sd keeps the smile round at the bottom: a sharp V gives a fake density spike.
    lo_b = [-w0, 1e-6, -0.999, -2 * sd - 0.05, 0.1 * sd]
    hi_b = [3 * w0 + 1e-4, 1.0, 0.999, 2 * sd + 0.05, 5 * sd + 0.05]
    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        for sig0 in (0.5 * sd, 2 * sd):
            b0 = max(w0 / (sig0 * 2), 1e-4)
            x0 = np.clip([w0 * 0.5, b0, rho0, 0.0, sig0], np.array(lo_b) + 1e-9, np.array(hi_b) - 1e-9)
            try:
                r = least_squares(resid_all, x0, bounds=(lo_b, hi_b), loss="soft_l1", f_scale=1.5, max_nfev=2000)
            except ValueError:
                continue
            if best is None or r.cost < best.cost:
                best = r
    if best is None:
        p = np.poly1d(np.polyfit(k, iv, min(2, len(k) - 1)))
        return lambda x: np.clip(p(np.asarray(x, float)), 0.01, 3.0)
    params = best.x

    def smile(x):
        w = np.maximum(_svi_w(params, np.asarray(x, float)), 1e-10)
        return np.clip(np.sqrt(w / T), 0.01, 3.0)

    return smile


def _drop_outliers(k, iv, err, atm_iv, T):
    """Remove IV points far from a heavily smoothed first fit (stale or bad quotes)."""
    if len(k) < 8:
        return np.ones(len(k), bool)
    o = np.argsort(k)
    rough = UnivariateSpline(k[o], iv[o], k=3, s=len(k) * 0.02 ** 2)
    resid = iv - rough(k)
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    lim = np.maximum(4 * mad, 2.5 * err) + 0.01
    return np.abs(resid) <= lim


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
    c, n_drop = parity_filter(c, F, T, r)
    if n_drop:
        F, fsrc = find_forward(c, spot, T, r, q)
    disc = math.exp(r * T)

    # Out-of-the-money options only: puts below F, calls at/above F.
    otm = c[((c["type"] == "P") & (c["strike"] < F)) | ((c["type"] == "C") & (c["strike"] >= F))].copy()
    # Tiny far-wing prices are mostly tick noise: drop them when enough other quotes exist.
    if (otm["mid"] >= MIN_MID).sum() >= 8:
        otm = otm[otm["mid"] >= MIN_MID]
    Ks, cp = otm["strike"].to_numpy(float), (otm["type"] == "C").to_numpy()
    otm["iv"] = implied_vol_vec(otm["mid"].to_numpy(float) * disc, F, Ks, T, cp)
    iv_b = implied_vol_vec(otm["bid"].to_numpy(float) * disc, F, Ks, T, cp)
    iv_a = implied_vol_vec(otm["ask"].to_numpy(float) * disc, F, Ks, T, cp)
    iv_b = np.where(np.isfinite(iv_b), iv_b, 0.0)            # bid below intrinsic -> IV 0
    iv_a = np.where(np.isfinite(iv_a), iv_a, otm["iv"].to_numpy() + 0.1)
    otm["iv_err"] = np.maximum((iv_a - iv_b) / 2, 0.002)
    otm = otm[np.isfinite(otm["iv"])]
    if len(otm) < 4:
        return None
    k = np.log(otm["strike"].to_numpy(float) / F)
    iv = otm["iv"].to_numpy(float)

    # ATM IV: linear interpolation at k = 0 from the nearest points.
    o = np.argsort(k)
    atm_iv = float(np.interp(0.0, k[o], iv[o]))

    # Keep strikes within a sane distance of the money, then drop outliers.
    keep = np.abs(k) <= max(MAX_SD * atm_iv * math.sqrt(T), 0.03)
    otm, k, iv = otm[keep], k[keep], iv[keep]
    keep = _drop_outliers(k, iv, otm["iv_err"].to_numpy(float), atm_iv, T)
    otm, k, iv = otm[keep], k[keep], iv[keep]
    if len(otm) < 4:
        return None
    o = np.argsort(k)
    atm_iv = float(np.interp(0.0, k[o], iv[o]))

    smile = _fit_smile(k, iv, atm_iv, T, otm["iv_err"].to_numpy(float))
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
        n_dropped_parity=n_drop,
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
        # mean |S - F|. In theory this equals the straddle at the forward.
        "mad": float(np.trapezoid(np.abs(grid - F) * dens, grid) + left_mass * (F - lo)),
    }
    res.notes = sanity_notes(res)
    return res


def sanity_notes(x: ExpiryResult) -> list[str]:
    """Checks that the distribution agrees with the simple numbers from the same quotes.
    Returns a list of failed checks. An empty list means the expiry passed."""
    notes = []
    s = x.stats
    sd_px = x.forward * x.atm_iv * math.sqrt(x.T)
    if sd_px <= 0 or not np.isfinite(s["p50"]):
        return ["no valid distribution"]
    shift = (s["p50"] - x.forward) / sd_px
    if abs(shift) > MAX_MEDIAN_SHIFT_SD:
        notes.append(f"median {s['p50']:.2f} far from forward {x.forward:.2f}")
    band = (s["p84"] - s["p16"]) / (2 * sd_px)
    if not BAND_RATIO[0] <= band <= BAND_RATIO[1]:
        notes.append(f"68% band {band:.1f}x the ATM IV width")
    if x.straddle > 0 and np.isfinite(x.straddle):
        mr = s["mad"] / x.straddle
        if not MAD_RATIO[0] <= mr <= MAD_RATIO[1]:
            notes.append(f"spread of prices {mr:.1f}x the straddle")
    return notes


def check_term_structure(results: list[ExpiryResult]) -> None:
    """A later expiry must have a wider band than an earlier one. Where it does not,
    flag the later expiry (unless the earlier one already failed its own checks)."""
    good = [x for x in sorted(results, key=lambda r: r.expiry) if x.usable]
    widest, widest_x = 0.0, None
    for x in good:
        w = x.stats["p84"] - x.stats["p16"]
        if widest_x is not None and w < 0.95 * widest:
            x.notes.append(f"68% band narrower than {widest_x.expiry:%b %d}")
            continue
        if w > widest:
            widest, widest_x = w, x


def analyze_chain(chain: pd.DataFrame, spot: float, now: datetime, r: float = 0.04,
                  q: float = 0.0) -> list[ExpiryResult]:
    """chain: columns expiration, strike, type, bid, ask. Returns results sorted by expiry."""
    out = []
    if "quote_time" in chain and chain["quote_time"].notna().any():
        newest = chain["quote_time"].max()
        old = chain["quote_time"] < newest - pd.Timedelta(hours=STALE_HOURS)
        if (~old).sum() >= 8:                 # keep everything if almost all quotes are old
            chain = chain[~old | chain["quote_time"].isna()]
    for exp, g in chain.groupby("expiration"):
        asof = now
        if "quote_time" in g and g["quote_time"].notna().any():
            last = pd.Timestamp(g["quote_time"].max()).to_pydatetime()
            if last.tzinfo is not None and last < now:
                asof = last          # price the quotes at the time they were made
        try:
            res = analyze_expiry(g, spot, asof, exp, r, q)
        except Exception:  # one bad expiry must not stop the dashboard
            res = None
        if res is not None:
            out.append(res)
    out = sorted(out, key=lambda x: x.expiry)
    check_term_structure(out)
    return out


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

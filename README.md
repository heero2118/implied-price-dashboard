# Implied price estimator dashboard

This app reads option prices and shows what the options market implies about future prices.
It is read only. It never places orders.

## What it shows

| Item | Meaning |
|---|---|
| Expected move | Price of the at-the-money straddle (call + put at the forward). About a 57% chance that the price ends inside it. |
| 1-sigma move | Forward x ATM implied volatility x square root of time. |
| 68% / 95% range | Price ranges from the implied distribution. |
| Median, P(up) | Middle price, and chance to finish above today's price. |
| Implied price cone | The 68% and 95% ranges for every expiry, in one chart. |
| Implied distribution | Full price distribution for one expiry (Breeden-Litzenberger). |
| Volatility smile | Market IV by strike, and the smooth fit the math uses. |
| Probabilities | Chance to finish above or below price levels that you type. |
| History | Each refresh is saved to `data/history.csv`. The chart shows how the expected move changes. |

## How the math works

1. Clean the quotes. Keep two-sided quotes with a reasonable spread. Drop quotes more than 20 hours older
   than the newest quote.
2. Find the forward price from put-call parity at the strikes near the money.
   Drop call/put pairs that break put-call parity. A stale quote breaks parity, because the other side moved.
3. Find the implied volatility (Black-76) of each out-of-the-money put and call.
4. Drop 1-cent options, far strikes, and outlier quotes. Fit a smooth SVI curve through the volatilities.
   The fit is not allowed to bend so hard that the distribution goes negative (no butterfly arbitrage).
   The fit is robust, and wide bid-ask quotes count less. SVI has no wiggles, so the distribution stays clean.
5. Price calls on a fine strike grid from the curve. The second derivative of the call price is the implied distribution.
6. Read the ranges and probabilities from that distribution.

The "check" column flags problems: few quotes, negative density (noisy or stale quotes), no parity forward,
or a failed sanity check. The sanity checks are:

1. The median must be near the forward (within 0.5 standard deviation).
2. The 68% band must be 0.6 to 1.6 times the width that the ATM IV gives.
3. The average distance from the forward must match the straddle price (0.75 to 1.33 times).
4. A later expiry must not have a narrower 68% band than an earlier expiry.

An expiry that fails a check is left out of the cone, the header numbers and the history.
A yellow box names it and gives the reason. The table and the expiry detail still show it, marked.

## Limits

- The distribution is **risk-neutral**. It is the market's price, not a forecast. The downside tail is
  usually fatter than real-world odds, because investors pay extra for crash protection.
- The free Alpaca `indicative` feed has delayed trades and modified quotes. Use `opra` if you pay for it.
- SPY and stock options are American style. The math treats them as European. For out-of-the-money options
  the error is small.
- Outside market hours, quotes are stale. The math prices them at their quote time, not at the current time.
- Expiries whose quotes fail the checks are left out of the cone and the header numbers.
- Index options (SPX) are not on Alpaca. Use SPY, QQQ, IWM, or single stocks.

## Set up on Windows

1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `python -m pytest -q tests`. All 14 tests must pass.
5. Set your Alpaca keys as environment variables, one time:
   `setx APCA_API_KEY_ID "your key id"` and `setx APCA_API_SECRET_KEY "your secret"`.
6. Close the terminal and open a new one, so that the keys load.

## Run

1. Double-click `run_dashboard.bat`, or run `python -m streamlit run app.py`.
2. The browser opens at http://localhost:8501.
3. Set the symbol and the settings in the left panel.
4. Keep "Auto refresh" on to monitor. Default is every 60 seconds.

Without keys, the app opens in Demo mode with synthetic prices.

## Files

| File | Job |
|---|---|
| `app.py` | Dashboard (Streamlit) |
| `estimator.py` | All the math |
| `alpaca_data.py` | Alpaca option chain and stock price (read only) |
| `history.py` | Saves each refresh to `data/history.csv` |
| `demo_data.py` | Synthetic chain for tests and Demo mode |
| `tests/test_estimator.py` | Checks that the math recovers a known distribution, also from a messy feed |

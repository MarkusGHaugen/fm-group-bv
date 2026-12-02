"""
strategy.py - shared engine for the 2270 Financial Modeling group assignment (Group BV).

Used by BOTH the Colab notebook and the Streamlit app, so every number is computed
by the same code. Strategy spec: fm_strategy_Group_BV.xlsx.

Sections
  1. Settings (tickers, weights, dates, costs)
  2. Data (yfinance prices, FRED risk-free rate and Buffett Indicator)
  3. Signal (base vs defensive regime, using only information available at the time)
  4. Backtest engine (annual rebalancing, drifting weights, transaction costs)
  5. Performance measures
  6. Stress periods and signal history
  7. Model checks
"""

import time

import numpy as np
import pandas as pd

# =============================================================================
# 1. SETTINGS
# =============================================================================
START = "2005-01-03"          # first trading day of 2005 (GLD exists from Nov 2004)
END = "2025-12-31"            # last day of the sample (inclusive)

TICKERS = ["VTI", "IWF", "IWD", "EEM", "AGG", "GLD"]
BENCH_TICKERS = ["SPY", "AGG"]

# IWF (Russell 1000 Growth) and IWD (Russell 1000 Value) split the same universe,
# so the tilt is a clean growth-vs-value bet. Defensive: 5 points from growth to value and
# 5 points from equities to bonds.
WEIGHTS_BASE = {"VTI": 0.40, "IWF": 0.10, "IWD": 0.10, "EEM": 0.10, "AGG": 0.20, "GLD": 0.10}
WEIGHTS_DEFENSIVE = {"VTI": 0.35, "IWF": 0.05, "IWD": 0.15, "EEM": 0.10, "AGG": 0.25, "GLD": 0.10}
WEIGHTS_BENCH = {"SPY": 0.70, "AGG": 0.30}      # primary benchmark, rebalanced annually
WEIGHTS_SPY = {"SPY": 1.00}                     # secondary benchmark, buy and hold

TC = 0.0010                   # 10 bps of traded value, on every buy and sell
TRADING_DAYS = 252

# --- Signal settings --------------------------------------------------------
# The market is "expensive" when the latest PUBLISHED Buffett Indicator is above the
# THRESHOLD_PCTL percentile of its values over the previous WINDOW_YEARS years.
# A rolling window (not the full history since 1945) adapts to the indicator's structural
# upward trend (foreign earnings, higher margins, lower rates); 20 years covers 2-3 cycles.
# Top quartile (0.75): defensive is the exception, used only when clearly expensive.
THRESHOLD_PCTL = 0.75
WINDOW_YEARS = 20
# The quarterly data is published with a delay. A quarter is treated as known only
# PUB_LAG_DAYS after the quarter ends. The Fed's Z.1 release (NCBEILQ027S) comes ~10 weeks after
# quarter end (Q3 data in early/mid December) and GDP even earlier. 90 days leaves a safety margin
# for late releases while the January decision still uses the Q3 data investors actually had.
# Caveat: a release can slip (Q3 2025 data reportedly came out only in January 2026); for the
# January 2005-2025 decisions in our sample, Q3 data was out in December.
PUB_LAG_DAYS = 90

# FRED series codes
FRED_RF = "DTB3"              # 3-month T-bill, secondary market, % p.a.
FRED_EQUITY = "NCBEILQ027S"   # nonfinancial corporate equities, market value, USD millions, quarterly
FRED_GDP = "GDP"              # nominal GDP, USD billions, SAAR, quarterly


# =============================================================================
# 2. DATA
# =============================================================================
def _retry(fetch, what, tries=3, wait=10):
    """Run fetch(); on failure wait and try again. Yahoo and FRED sometimes refuse or time out
    requests from shared cloud servers (Colab, Streamlit), so one failed call should not stop a run."""
    for attempt in range(1, tries + 1):
        try:
            return fetch()
        except Exception as err:
            if attempt == tries:
                raise RuntimeError(f"{what} failed after {tries} attempts: {err}. "
                                   "Wait a minute and run again.") from err
            print(f"{what}: attempt {attempt} failed ({err}); retrying in {wait} s")
            time.sleep(wait)


def get_prices(tickers, start=START, end=END):
    """Daily adjusted close prices (dividends and splits included = total return)."""
    import yfinance as yf
    tickers = list(tickers)
    # yfinance's `end` is exclusive, so add one day to include END itself
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def fetch():
        data = yf.download(tickers, start=start, end=end_excl, interval="1d",
                           auto_adjust=True, progress=False)
        prices = data["Close"].reindex(columns=tickers)
        if prices.empty or prices.isna().all().any():   # a ticker came back empty: try again
            raise ValueError("incomplete download")
        return prices

    prices = _retry(fetch, "Yahoo Finance download")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices.copy()


def get_fred(series_id, start="1940-01-01", end=END):
    """One FRED series via the public CSV endpoint (no API key needed)."""
    def fetch():
        df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", na_values=".")
        if df.shape[1] != 2:
            raise ValueError("unexpected FRED response")
        return df

    df = _retry(fetch, f"FRED download of {series_id}", wait=5)
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")[series_id].astype(float)
    return s.loc[start:end]


def get_rf_daily(index, start=START, end=END):
    """DTB3 (% p.a., discount basis) -> effective daily rate on the trading-day index.

    - The return on day t is earned from the close of t-1 to the close of t, so it uses the
      T-bill rate KNOWN at the close of t-1 (shift by one observation, no look-ahead).
    - FRED lists bond-market holidays (e.g. Columbus Day, Veterans Day) as missing while stocks
      trade; those days take the previous rate (combine both date indexes, then forward-fill).
    """
    d = get_fred(FRED_RF, start=pd.Timestamp(start) - pd.Timedelta(days=30), end=end) / 100
    # DTB3 is quoted on a DISCOUNT basis: price of a 91-day bill = 1 - d x 91/360.
    # Effective annual yield = (1 / price) ^ (365/91) - 1, then spread over 252 trading days.
    price = 1 - d * 91 / 360
    y = (1 / price) ** (365 / 91) - 1
    rf = (1 + y) ** (1 / TRADING_DAYS) - 1
    rf = rf.reindex(rf.index.union(index)).ffill().shift(1).reindex(index)
    assert not rf.isna().any(), "missing risk-free rate after forward-fill"
    return rf.rename("rf")


def get_buffett_indicator():
    """Buffett Indicator (%) = corporate equities market value / GDP, quarterly.
    FRED dates quarterly data at the START of the quarter (Q3 2024 -> 2024-07-01)."""
    equity = get_fred(FRED_EQUITY) / 1000           # millions -> billions
    gdp = get_fred(FRED_GDP)
    bi = (equity / gdp * 100).dropna()
    bi.name = "buffett_indicator"
    return bi


def load_all(start=START, end=END):
    """Everything the notebook and app need, in one call."""
    tickers = sorted(set(TICKERS) | set(BENCH_TICKERS))
    prices = get_prices(tickers, start, end)
    # A missing price must stop the run, never be filled in silently.
    assert not prices.isna().any().any(), "missing prices - check tickers and dates"
    returns = prices.pct_change(fill_method=None)    # simple daily returns, no forward-filling
    returns.iloc[0] = 0.0                            # START: day of the initial purchase
    assert not returns.isna().any().any(), "missing returns - check tickers and dates"
    assert len(returns) == len(prices), "a trading day was dropped"
    rf = get_rf_daily(prices.index, start, end)
    bi = get_buffett_indicator()
    return prices, returns, rf, bi


# =============================================================================
# 3. SIGNAL
# =============================================================================
def rebalance_dates(index):
    """First trading day of each calendar year in the sample."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.year).first().values)


def regime_signal(bi, dates, pctl=THRESHOLD_PCTL, lag_days=PUB_LAG_DAYS, window_years=WINDOW_YEARS):
    """For each rebalancing date: 'defensive' or 'base'.

    Uses only quarters whose data was published before the decision date:
    quarter end = observation date + 3 months - 1 day; known at quarter end + lag_days.
    Limitation: FRED serves today's (revised) values, not the original vintages.
    """
    q_end = bi.index + pd.DateOffset(months=3) - pd.Timedelta(days=1)
    available = pd.Series(bi.values, index=q_end + pd.Timedelta(days=lag_days)).sort_index()

    rows = []
    for d in dates:
        known = available.loc[:d]                    # only what was published by date d
        latest = known.iloc[-1]
        window = known.loc[d - pd.DateOffset(years=window_years):]   # last N years only
        threshold = window.quantile(pctl)
        rows.append({"date": d,
                     "data_published": known.index[-1].date(),
                     "buffett_indicator": latest,
                     "threshold": threshold,
                     "regime": "defensive" if latest > threshold else "base"})
    return pd.DataFrame(rows).set_index("date")


def target_weights(signal, w_base=WEIGHTS_BASE, w_def=WEIGHTS_DEFENSIVE):
    """Rebalancing date x ticker table of target weights."""
    w = pd.DataFrame([w_def if r == "defensive" else w_base for r in signal["regime"]],
                     index=signal.index)
    assert np.allclose(w.sum(axis=1), 1), "weights must sum to 1"
    return w


# =============================================================================
# 4. BACKTEST ENGINE
# =============================================================================
def backtest(returns, targets, tc=TC):
    """Long-only portfolio rebalanced to `targets` on the dates in targets.index.

    Convention: we trade at the CLOSE of each rebalancing date. The first rebalance
    is the initial purchase (turnover = 100%). Between rebalances the weights drift
    with prices (buy and hold). Costs = tc x traded value, deducted on the trade date.
    The signal behind each target only uses data published before that date.

    returns : daily simple returns (date x ticker); row t = return from close t-1 to close t
    targets : rebalancing date x ticker target weights
    Returns a DataFrame with daily net return, turnover, cost and weights held.
    """
    tickers = list(targets.columns)
    r = returns[tickers].loc[targets.index[0]:]
    R = r.values
    reb = set(targets.index)

    w = np.zeros(len(tickers))                       # start in cash
    out_ret, out_turn, out_cost, out_w = [], [], [], []
    for i, d in enumerate(r.index):
        # 1) earn today's return on the weights held since yesterday's close
        if i == 0:
            gross = 0.0                              # money arrives at today's close
        else:
            growth = w * (1 + R[i])
            gross = growth.sum() - 1
            w = growth / growth.sum()               # drifted weights at today's close
        # 2) rebalance at today's close if scheduled
        turnover = 0.0
        if d in reb:
            new_w = targets.loc[d].values
            turnover = np.abs(new_w - w).sum()
            w = new_w.copy()
        cost = tc * turnover
        out_ret.append((1 + gross) * (1 - cost) - 1)
        out_turn.append(turnover)
        out_cost.append(cost)
        out_w.append(w.copy())

    res = pd.DataFrame({"ret": out_ret, "turnover": out_turn, "cost": out_cost}, index=r.index)
    weights = pd.DataFrame(out_w, index=r.index, columns=tickers)
    return res, weights


def fixed_targets(weights_dict, dates):
    """Same weights on every rebalancing date (used for the benchmarks)."""
    return pd.DataFrame([weights_dict] * len(dates), index=dates)


def run_all(returns, bi, pctl=THRESHOLD_PCTL, lag_days=PUB_LAG_DAYS, tc=TC,
            w_base=WEIGHTS_BASE, w_def=WEIGHTS_DEFENSIVE, window_years=WINDOW_YEARS,
            use_signal=True, return_details=False):
    """Strategy, the same portfolio with the signal switched off (base weights every year) and both
    benchmarks. Returns (daily returns DataFrame, signal table).
    use_signal=False: the strategy holds the base weights every year (signal table still shown).
    return_details=True also returns a dict: {portfolio: backtest DataFrame with ret, turnover, cost,
    "weights": daily weights held by the strategy}."""
    dates = rebalance_dates(returns.index)
    signal = regime_signal(bi, dates, pctl, lag_days, window_years)
    if not use_signal:
        signal = signal.assign(regime="base")
    strat, held = backtest(returns, target_weights(signal, w_base, w_def), tc)
    off, _ = backtest(returns, fixed_targets(w_base, dates), tc)
    bench, _ = backtest(returns, fixed_targets(WEIGHTS_BENCH, dates), tc)
    spy, _ = backtest(returns, fixed_targets(WEIGHTS_SPY, dates[:1]), tc)   # buy and hold
    rets = pd.DataFrame({"Strategy": strat["ret"],
                         "Signal off": off["ret"],
                         "70/30 SPY/AGG": bench["ret"],
                         "SPY": spy["ret"]})
    if return_details:
        return rets, signal, {"Strategy": strat, "Signal off": off, "70/30 SPY/AGG": bench,
                              "SPY": spy, "weights": held}
    return rets, signal


# =============================================================================
# 5. PERFORMANCE MEASURES
# =============================================================================
def cumulative(rets):
    """Growth of 1. Every series starts at exactly 1 on the trading day BEFORE the first return
    (the money before the initial purchase); the cost of that purchase shows in the first return."""
    wealth = (1 + rets).cumprod()
    start = rets.index[0] - pd.offsets.BDay(1)
    first = pd.DataFrame([[1.0] * wealth.shape[1]], index=[start], columns=wealth.columns) \
        if isinstance(wealth, pd.DataFrame) else pd.Series([1.0], index=[start], name=wealth.name)
    return pd.concat([first, wealth])


def drawdown(rets):
    wealth = cumulative(rets)
    return wealth / wealth.cummax() - 1


def ols_alpha_beta(y, x):
    """OLS of y on x with a constant: (alpha, beta, t-stat of alpha). Same as statsmodels OLS.
    beta = cov(y, x) / var(x); alpha = mean(y) - beta mean(x);
    se(alpha) = sqrt(s2 (1/n + mean(x)^2 / sum((x - mean(x))^2))), s2 = SSR / (n - 2)."""
    n = len(y)
    beta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = y.mean() - beta * x.mean()
    resid = y - alpha - beta * x
    s2 = (resid ** 2).sum() / (n - 2)
    se = np.sqrt(s2 * (1 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    return alpha, beta, (alpha / se if se > 1e-15 else np.nan)


def performance(port, bench, rf, market=None, periods=TRADING_DAYS, detail=None):
    """Performance measures of `port` vs the 70/30 benchmark `bench` and, if given, the market
    (`market` = SPY), all from daily simple returns.

    Assumptions (state these in the prospectus):
      - annualised mean = daily mean x 252; volatility = daily std x sqrt(252)
      - Sharpe = annualised mean excess return / annualised std of excess return
      - alpha, beta from OLS: (r_p - r_f) = alpha + beta (r_b - r_f) + e; alpha x 252, beta NOT annualised
      - information ratio = annualised mean active return / annualised tracking error (vs 70/30)
      - Calmar ratio = CAGR / |max drawdown|
      - turnover and cost drag (if `detail` from backtest() is given) exclude the initial purchase:
        turnover = sum of |weight changes| per year; cost drag = costs per year in basis points
    """
    m = market if market is not None else bench
    df = pd.concat([port, bench, m, rf], axis=1, keys=["p", "b", "m", "rf"]).dropna()
    ex_p, ex_b, ex_m = df["p"] - df["rf"], df["b"] - df["rf"], df["m"] - df["rf"]
    active = df["p"] - df["b"]

    alpha_b, beta_b, t_b = ols_alpha_beta(ex_p, ex_b)
    alpha_m, beta_m, t_m = ols_alpha_beta(ex_p, ex_m)
    wealth = cumulative(df["p"])                      # starts at 1, so the first-day cost counts
    years = len(df) / periods

    same = active.std() < 1e-12                       # portfolio vs itself
    same_m = (df["p"] - df["m"]).std() < 1e-12
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    max_dd = (wealth / wealth.cummax() - 1).min()
    if detail is not None:
        ongoing = detail.iloc[1:]                      # skip day 0 = initial purchase
        turnover_pa = ongoing["turnover"].sum() / years
        cost_bps_pa = ongoing["cost"].sum() / years * 10_000
    else:
        turnover_pa = cost_bps_pa = np.nan
    return pd.Series({
        "Annualised mean return": df["p"].mean() * periods,
        "CAGR": cagr,
        "Annualised volatility": df["p"].std() * np.sqrt(periods),
        "Sharpe ratio": ex_p.mean() / ex_p.std() * np.sqrt(periods),
        "Alpha vs 70/30 (annualised)": 0.0 if same else alpha_b * periods,
        "Alpha t-stat vs 70/30": np.nan if same else t_b,
        "Beta vs 70/30": beta_b,
        "Alpha vs SPY (annualised)": 0.0 if same_m else alpha_m * periods,
        "Alpha t-stat vs SPY": np.nan if same_m else t_m,
        "Beta vs SPY": beta_m,
        "Tracking error vs 70/30": active.std() * np.sqrt(periods),
        "Information ratio vs 70/30": np.nan if same else active.mean() / active.std() * np.sqrt(periods),
        "Max drawdown": max_dd,
        "Calmar ratio": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "Turnover (per year)": turnover_pa,
        "Cost drag (bps per year)": cost_bps_pa,
    })


def performance_table(rets, rf, bench_col="70/30 SPY/AGG", market_col="SPY", details=None):
    """One column per portfolio, measured against the 70/30 benchmark and the market (SPY).
    Pass `details` from run_all(..., return_details=True) to add turnover and cost drag."""
    market = rets[market_col] if market_col in rets else None
    return pd.DataFrame({c: performance(rets[c], rets[bench_col], rf, market=market,
                                        detail=details.get(c) if details else None)
                         for c in rets.columns})


# =============================================================================
# 6. STRESS PERIODS AND SIGNAL HISTORY
# =============================================================================
CRISES = {
    "Global financial crisis (9 Oct 2007 - 9 Mar 2009)": ("2007-10-09", "2009-03-09"),
    "Calendar year 2008": ("2008-01-01", "2008-12-31"),
    "COVID-19 crash (19 Feb - 23 Mar 2020)": ("2020-02-19", "2020-03-23"),
    "Calendar year 2020": ("2020-01-01", "2020-12-31"),
    "Inflation / rate shock (2022)": ("2022-01-01", "2022-12-31"),
}


def crisis_table(rets, periods=CRISES):
    """Total return and maximum drawdown inside each stress period (dates = S&P 500 peak/trough).
    The period return runs from the close before the start date to the end date."""
    rows = {}
    for name, (a, b) in periods.items():
        r = rets.loc[a:b]
        if r.empty:
            continue
        wealth = (1 + r).cumprod()
        for col in rets.columns:
            rows[(name, "Return")] = rows.get((name, "Return"), {})
            rows[(name, "Return")][col] = wealth[col].iloc[-1] - 1
            rows[(name, "Max drawdown")] = rows.get((name, "Max drawdown"), {})
            peak = np.maximum.accumulate(np.r_[1.0, wealth[col].values])[1:]
            rows[(name, "Max drawdown")][col] = (wealth[col].values / peak - 1).min()
    return pd.DataFrame(rows).T


def indicator_history(bi, pctl=THRESHOLD_PCTL, lag_days=PUB_LAG_DAYS, window_years=WINDOW_YEARS):
    """Buffett Indicator and its rolling threshold as an investor saw them on each publication date."""
    q_end = bi.index + pd.DateOffset(months=3) - pd.Timedelta(days=1)
    available = pd.Series(bi.values, index=q_end + pd.Timedelta(days=lag_days)).sort_index()
    thr = [available.loc[d - pd.DateOffset(years=window_years):d].quantile(pctl) for d in available.index]
    return pd.DataFrame({"Buffett Indicator": available.values, "Threshold": thr}, index=available.index)


# =============================================================================
# 7. MODEL CHECKS (run every time; the notebook and the app show the results)
# =============================================================================
def integrity_checks(rets, signal, details, rf, tc=TC):
    """Checks anyone can verify independently. Returns {description: True/False}."""
    strat, bench, held = details["Strategy"], details["70/30 SPY/AGG"], details["weights"]
    traded = strat.index[strat["turnover"] > 1e-12]
    ex_b = bench["ret"] - rf.reindex(bench.index)
    a, b, _ = ols_alpha_beta(ex_b, ex_b)
    published = pd.to_datetime(pd.Series(signal["data_published"].values, index=signal.index))
    return {
        "Weights always sum to 100% and are never negative":
            bool(np.allclose(held.sum(axis=1), 1) and (held >= -1e-12).all().all()),
        "Trades only on the first trading day of each January":
            bool(set(traded) <= set(signal.index)),
        "Trading costs = turnover x cost rate on every day":
            bool(np.allclose(strat["cost"], strat["turnover"] * tc)),
        "Benchmark against itself: beta = 1 and alpha = 0":
            bool(np.isclose(b, 1) and abs(a) < 1e-12),
        "Risk-free rate available on every trading day":
            bool(rf.reindex(rets.index).notna().all()),
        "Each January decision uses only data published before that date":
            bool((published.values < published.index.values).all()),
        "Every portfolio starts at exactly 1 on the same day":
            bool(np.allclose(cumulative(rets).iloc[0], 1.0)),
        "Returns on every trading day, none filled in or dropped":
            bool(rets.notna().all().all()
                 and len(pd.concat([rets, rf.reindex(rets.index)], axis=1).dropna()) == len(rets)),
    }

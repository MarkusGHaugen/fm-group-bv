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
"""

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
# so the tilt is a clean growth-vs-value bet. Defensive: drop the growth tilt, add to value and bonds.
WEIGHTS_BASE = {"VTI": 0.40, "IWF": 0.10, "IWD": 0.10, "EEM": 0.10, "AGG": 0.20, "GLD": 0.10}
WEIGHTS_DEFENSIVE = {"VTI": 0.35, "IWF": 0.00, "IWD": 0.20, "EEM": 0.10, "AGG": 0.25, "GLD": 0.10}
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
PUB_LAG_DAYS = 90

# FRED series codes
FRED_RF = "DTB3"              # 3-month T-bill, secondary market, % p.a.
FRED_EQUITY = "NCBEILQ027S"   # nonfinancial corporate equities, market value, USD millions, quarterly
FRED_GDP = "GDP"              # nominal GDP, USD billions, SAAR, quarterly


# =============================================================================
# 2. DATA
# =============================================================================
def get_prices(tickers, start=START, end=END):
    """Daily adjusted close prices (dividends and splits included = total return)."""
    import yfinance as yf
    # yfinance's `end` is exclusive, so add one day to include END itself
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    data = yf.download(list(tickers), start=start, end=end_excl, interval="1d",
                       auto_adjust=True, progress=False)
    prices = data["Close"][list(tickers)].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    return prices


def get_fred(series_id, start="1940-01-01", end=END):
    """One FRED series via the public CSV endpoint (no API key needed)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, na_values=".")
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")[series_id].astype(float)
    return s.loc[start:end]


def get_rf_daily(index, start=START, end=END):
    """DTB3 (% p.a.) -> daily rate on the trading-day index.

    FRED lists bond-market holidays (e.g. Columbus Day, Veterans Day) as missing values while the
    stock market is open. Those days take the previous T-bill rate: combine both date indexes,
    forward-fill, then keep the trading days only.
    """
    y = get_fred(FRED_RF, start=pd.Timestamp(start) - pd.Timedelta(days=30), end=end) / 100
    rf = (1 + y) ** (1 / TRADING_DAYS) - 1
    rf = rf.reindex(rf.index.union(index)).ffill().reindex(index)
    assert not rf.isna().any(), "missing risk-free rate after forward-fill"
    return rf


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
    returns = prices.pct_change()                    # simple daily returns
    returns.iloc[0] = 0.0                            # START: day of the initial purchase
    assert not returns.isna().any().any(), "missing prices - check tickers and dates"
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
            return_details=False):
    """Strategy + both benchmarks. Returns (daily returns DataFrame, signal table).
    With return_details=True also returns {portfolio: backtest DataFrame with ret, turnover, cost}."""
    dates = rebalance_dates(returns.index)
    signal = regime_signal(bi, dates, pctl, lag_days, window_years)
    strat, _ = backtest(returns, target_weights(signal, w_base, w_def), tc)
    bench, _ = backtest(returns, fixed_targets(WEIGHTS_BENCH, dates), tc)
    spy, _ = backtest(returns, fixed_targets(WEIGHTS_SPY, dates[:1]), tc)   # buy and hold
    rets = pd.DataFrame({"Strategy": strat["ret"],
                         "70/30 SPY/AGG": bench["ret"],
                         "SPY": spy["ret"]})
    if return_details:
        return rets, signal, {"Strategy": strat, "70/30 SPY/AGG": bench, "SPY": spy}
    return rets, signal


# =============================================================================
# 5. PERFORMANCE MEASURES
# =============================================================================
def cumulative(rets):
    """Growth of 1 (all series start at 1 on the day of the initial purchase)."""
    return (1 + rets).cumprod()


def drawdown(rets):
    wealth = cumulative(rets)
    return wealth / wealth.cummax() - 1


def performance(port, bench, rf, periods=TRADING_DAYS, detail=None):
    """Performance measures of `port` vs `bench` (daily simple returns).

    Assumptions (state these in the prospectus):
      - annualised mean = daily mean x 252; volatility = daily std x sqrt(252)
      - Sharpe = annualised mean excess return / annualised std of excess return
      - alpha, beta from OLS: (r_p - r_f) = alpha + beta (r_b - r_f) + e; alpha x 252, beta NOT annualised
      - information ratio = annualised mean active return / annualised tracking error
      - Calmar ratio = CAGR / |max drawdown|
      - turnover and cost drag (if `detail` from backtest() is given) exclude the initial purchase:
        turnover = sum of |weight changes| per year; cost drag = costs per year in basis points
    """
    import statsmodels.api as sm
    df = pd.concat([port, bench, rf], axis=1, keys=["p", "b", "rf"]).dropna()
    ex_p, ex_b = df["p"] - df["rf"], df["b"] - df["rf"]
    active = df["p"] - df["b"]

    ols = sm.OLS(ex_p, sm.add_constant(ex_b)).fit()
    alpha_d, beta = ols.params.iloc[0], ols.params.iloc[1]
    wealth = (1 + df["p"]).cumprod()
    years = len(df) / periods

    same = active.std() < 1e-12                       # portfolio vs itself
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
        "Alpha (annualised)": alpha_d * periods,
        "Alpha t-stat": np.nan if same else ols.tvalues.iloc[0],
        "Beta": beta,
        "Tracking error (ann.)": active.std() * np.sqrt(periods),
        "Information ratio": np.nan if same else active.mean() / active.std() * np.sqrt(periods),
        "Max drawdown": max_dd,
        "Calmar ratio": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "Turnover (per year)": turnover_pa,
        "Cost drag (bps per year)": cost_bps_pa,
    })


def performance_table(rets, rf, bench_col="70/30 SPY/AGG", details=None):
    """One column per portfolio, all measured against the primary benchmark.
    Pass `details` from run_all(..., return_details=True) to add turnover and cost drag."""
    return pd.DataFrame({c: performance(rets[c], rets[bench_col], rf,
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

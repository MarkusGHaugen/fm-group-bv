"""
Streamlit app - Growth + Value Multi-Asset Portfolio (2270 Financial Modeling, Group BV).

Run locally:   pip install -r requirements.txt && streamlit run app.py
All calculations come from strategy.py, the same module the notebook uses.
With the default settings the app reproduces the notebook's numbers.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as s

st.set_page_config(page_title="Growth + Value Portfolio", layout="wide")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance and FRED...")
def load(tickers, start, end):
    # arguments are the cache key: changing tickers or dates in strategy.py downloads fresh data
    return s.load_all(start, end)


prices, returns_full, rf_full, bi = load(tuple(sorted(set(s.TICKERS) | set(s.BENCH_TICKERS))), s.START, s.END)

# --- Sidebar: assumptions the investor can change ---------------------------
st.sidebar.header("Assumptions")
use_signal = st.sidebar.toggle("Use valuation signal", value=True,
                               help="Off = always hold the base weights.")
pctl = st.sidebar.slider("Defensive when Buffett Indicator is above this percentile of its recent history",
                         0.10, 0.95, float(s.THRESHOLD_PCTL), 0.05, disabled=not use_signal)
window = st.sidebar.select_slider("Look-back window for the threshold (years)", options=[10, 15, 20, 25, 30],
                                  value=s.WINDOW_YEARS, disabled=not use_signal)
tc_bps = st.sidebar.slider("Transaction cost (bps of traded value)", 0, 50, int(s.TC * 10_000), 1)
years = sorted(returns_full.index.year.unique())
y0, y1 = st.sidebar.select_slider("Sample period", options=years, value=(years[0], years[-1]))

# --- Run the backtest on the chosen sample ----------------------------------
returns = returns_full.loc[str(y0):str(y1)].copy()
returns.iloc[0] = 0.0                          # first day = initial purchase
rf = rf_full.loc[returns.index]
w_def = s.WEIGHTS_DEFENSIVE if use_signal else s.WEIGHTS_BASE
rets, signal = s.run_all(returns, bi, pctl=pctl, tc=tc_bps / 10_000, w_def=w_def, window_years=window)
if not use_signal:
    signal["regime"] = "base"
perf = s.performance_table(rets, rf)

# --- Layout -------------------------------------------------------------------
st.title("Growth + Value Multi-Asset Portfolio")
st.caption("70% equities / 20% bonds / 10% gold, rebalanced every January. "
           "When the market looks expensive, the portfolio shifts from growth to value and from stocks to bonds. "
           "Historical backtest, not a forecast.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annual return (strategy)", f'{perf.loc["Annualised mean return", "Strategy"]:.2%}',
          f'{perf.loc["Annualised mean return", "Strategy"] - perf.loc["Annualised mean return", "70/30 SPY/AGG"]:+.2%} vs 70/30')
c2.metric("Volatility", f'{perf.loc["Annualised volatility", "Strategy"]:.2%}')
c3.metric("Sharpe ratio", f'{perf.loc["Sharpe ratio", "Strategy"]:.2f}',
          f'{perf.loc["Sharpe ratio", "Strategy"] - perf.loc["Sharpe ratio", "70/30 SPY/AGG"]:+.2f} vs 70/30')
c4.metric("Max drawdown", f'{perf.loc["Max drawdown", "Strategy"]:.1%}')

wealth = s.cumulative(rets)
fig = go.Figure()
for col in wealth.columns:
    fig.add_trace(go.Scatter(x=wealth.index, y=wealth[col], name=col, mode="lines"))
for d, reg in signal["regime"].items():
    if reg == "defensive":
        fig.add_vrect(x0=d, x1=d + pd.DateOffset(years=1), fillcolor="grey", opacity=0.1, line_width=0)
fig.update_layout(title="Growth of 1 USD (shaded: defensive years)", yaxis_title="Value",
                  hovermode="x unified", height=450, legend=dict(orientation="h"))
st.plotly_chart(fig, width="stretch")

dd = s.drawdown(rets)
fig_dd = go.Figure([go.Scatter(x=dd.index, y=dd[c], name=c, mode="lines") for c in dd.columns])
fig_dd.update_layout(title="Drawdown from previous peak", yaxis_tickformat=".0%", height=300,
                     legend=dict(orientation="h"))
st.plotly_chart(fig_dd, width="stretch")

left, right = st.columns([3, 2])
with left:
    st.subheader("Performance measures")
    pct_rows = ["Annualised mean return", "CAGR", "Annualised volatility", "Alpha (annualised)",
                "Tracking error (ann.)", "Max drawdown"]
    shown = perf.copy().astype(object)
    for r in shown.index:
        shown.loc[r] = [("-" if pd.isna(v) else (f"{v:.2%}" if r in pct_rows else f"{v:.2f}"))
                        for v in perf.loc[r]]
    st.dataframe(shown, width="stretch")
    st.caption("Alpha, beta and information ratio are measured against the 70/30 SPY/AGG benchmark. "
               "Beta is not annualised. Risk-free rate: 3-month T-bill.")
with right:
    st.subheader("Regime each year")
    st.dataframe(signal[["buffett_indicator", "threshold", "regime"]].rename(
        index=lambda d: d.year).style.format({"buffett_indicator": "{:.0f}%", "threshold": "{:.0f}%"}),
        width="stretch", height=400)

with st.expander("Portfolio weights and method"):
    st.dataframe(pd.DataFrame({"Base": s.WEIGHTS_BASE, "Defensive": s.WEIGHTS_DEFENSIVE}).style.format("{:.0%}"))
    st.markdown(
        "- Data: Yahoo Finance daily adjusted prices (total return); FRED for T-bill (DTB3), "
        "corporate equities (NCBEILQ027S) and GDP.\n"
        f"- Signal uses only data published before each January decision "
        f"(publication lag {s.PUB_LAG_DAYS} days; threshold from the previous {window} years of data).\n"
        "- Costs are charged on the initial purchase and every rebalance, for the strategy and the 70/30 benchmark.\n"
        "- Past performance does not guarantee future results.")

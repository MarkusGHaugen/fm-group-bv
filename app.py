"""
Streamlit app - Growth + Value Multi-Asset Portfolio (2270 Financial Modeling, Group BV).

Run locally:   pip install -r requirements.txt && streamlit run app.py
All calculations come from strategy.py, the same module the notebook uses.
With the default settings the app reproduces the notebook's numbers.
"""
import hashlib

import pandas as pd
import streamlit as st

import strategy as s
from charts import line_chart

st.set_page_config(page_title="Growth + Value Portfolio", layout="wide")

# Phone-friendly tweaks (screens under 640 px only; the desktop layout is unchanged)
st.markdown("""<style>
.only-mobile { display: none; }
@media (max-width: 640px) {
  h1 { font-size: 1.75rem !important; line-height: 1.2 !important; }
  h3 { font-size: 1.2rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
  .block-container { padding-left: 0.9rem !important; padding-right: 0.9rem !important; padding-top: 2.5rem !important; }
  .only-desktop { display: none; }
  .only-mobile { display: inline; }
}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance and FRED...")
def load(tickers, start, end, code_version):
    # arguments are the cache key: any change to strategy.py (or its tickers/dates) downloads fresh data
    return s.load_all(start, end)


code_version = hashlib.md5(open(s.__file__, "rb").read()).hexdigest()
prices, returns_full, rf_full, bi = load(tuple(sorted(set(s.TICKERS) | set(s.BENCH_TICKERS))), s.START, s.END,
                                         code_version)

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
rets, signal, details = s.run_all(returns, bi, pctl=pctl, tc=tc_bps / 10_000, w_def=w_def, window_years=window,
                                  return_details=True)
if not use_signal:
    signal["regime"] = "base"
perf = s.performance_table(rets, rf, details=details)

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

# Interactive charts: scroll to zoom, hover for a dotted date line, dots and a value box (see charts.py)
try:
    theme = st.context.theme.type or "dark"
except Exception:
    theme = "dark"
shade = [(d, d + pd.DateOffset(years=1)) for d, reg in signal["regime"].items() if reg == "defensive"]
line_chart(s.cumulative(rets), "Growth of 1 USD (shaded: defensive years)", height=480,
           ytitle="Value", shade=shade, theme=theme)
line_chart(s.drawdown(rets), "Drawdown from previous peak", height=420, pct=True, tickformat=".0%",
           theme=theme)
hist = s.indicator_history(bi, pctl=pctl, window_years=window).loc[str(y0 - 10):str(y1 + 1)]
hist.columns = ["Buffett Indicator", "Threshold"]
line_chart(hist, f"Valuation signal: Buffett Indicator vs {pctl * 100:.0f}th percentile of last {window} years "
           "(as published; shaded: defensive years)", height=420, ytitle="Corporate equities / GDP (%)",
           decimals=1, suffix="%", dashed=["Threshold"], steps=["Threshold"], shade=shade, theme=theme)
st.markdown(
    '<p style="font-size: 0.875rem; opacity: 0.7">'
    '<span class="only-desktop">Scroll to zoom, drag to move the chart, double-click to reset (box zoom is in the chart '
    'toolbar). Shift + drag: right/left zooms in/out on time, up/down zooms in/out on height.</span>'
    '<span class="only-mobile">Tap a chart to see the values on that date. Open the sidebar (top left) to change '
    'the assumptions.</span></p>', unsafe_allow_html=True)

left, right = st.columns([3, 2])
with left:
    st.subheader("Performance measures")
    pct_rows = ["Annualised mean return", "CAGR", "Annualised volatility", "Alpha (annualised)",
                "Tracking error (ann.)", "Max drawdown", "Turnover (per year)"]
    shown = perf.copy().astype(object)
    for r in shown.index:
        fmt = (lambda v: f"{v:.2%}") if r in pct_rows else (
              (lambda v: f"{v:.1f}") if r == "Cost drag (bps per year)" else (lambda v: f"{v:.2f}"))
        shown.loc[r] = ["-" if pd.isna(v) else fmt(v) for v in perf.loc[r]]
    st.dataframe(shown, width="stretch")
    st.caption("Alpha, beta and information ratio are measured against the 70/30 SPY/AGG benchmark. "
               "Beta is not annualised. Risk-free rate: 3-month T-bill. Calmar = CAGR / |max drawdown|. "
               "Turnover and cost drag exclude the initial purchase.")
with right:
    st.subheader("Regime each year")
    st.dataframe(signal[["buffett_indicator", "threshold", "regime"]].rename(
        index=lambda d: d.year).style.format({"buffett_indicator": "{:.0f}%", "threshold": "{:.0f}%"}),
        width="stretch", height=400)

st.subheader("Stress periods")
crisis = s.crisis_table(rets)
if crisis.empty:
    st.caption("No stress period falls inside the selected sample.")
else:
    crisis.index = [f"{period} – {metric}" for period, metric in crisis.index]
    st.dataframe(crisis.style.format("{:.1%}"), width="stretch")
    st.caption("Return and maximum drawdown inside each period. Financial crisis and COVID-19 dates follow "
               "the S&P 500 peak and trough.")

with st.expander("Portfolio weights and method"):
    st.dataframe(pd.DataFrame({"Base": s.WEIGHTS_BASE, "Defensive": s.WEIGHTS_DEFENSIVE}).style.format("{:.0%}"))
    st.markdown(
        "- Data: Yahoo Finance daily adjusted prices (total return); FRED for T-bill (DTB3), "
        "corporate equities (NCBEILQ027S) and GDP.\n"
        f"- Signal uses only data published before each January decision "
        f"(publication lag {s.PUB_LAG_DAYS} days; threshold from the previous {window} years of data).\n"
        "- Costs are charged on the initial purchase and every rebalance, for the strategy and the 70/30 benchmark.\n"
        "- Past performance does not guarantee future results.")

"""
Streamlit app - Growth + Value Multi-Asset Portfolio (2270 Financial Modeling, Group BV).

Run locally:   pip install -r requirements.txt && streamlit run app.py
All calculations come from strategy.py, the same module the notebook uses.
With the default settings (the prospectus base case) the app reproduces the notebook's numbers.

Pages: Overview (everything a client needs on one page) and, for those who want to go deeper,
Results, Risk & crises, The signal, Portfolio and Method.
"""
import hashlib

import pandas as pd
import streamlit as st

import strategy as s
from charts import line_chart

st.set_page_config(page_title="Growth + Value Portfolio", page_icon=":material/eco:", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
h1, h2, h3 { font-family: 'Source Serif 4', Georgia, serif !important; font-weight: 600 !important; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
         letter-spacing: 0.04em; }
.badge.base { background: #D7E7E0; color: #1F4D41; }
.badge.custom { background: #F1E0C8; color: #7A4A12; }
.badge.def { background: #F3D9D2; color: #8A2F1E; }
.badge.ok { background: #D7E7E0; color: #1F4D41; }
.lead { font-size: 1.05rem; line-height: 1.55; max-width: 60rem; }
.muted { opacity: 0.72; font-size: 0.875rem; }
.only-mobile { display: none; }
/* chart captions start where the plot area starts and sit close under the chart */
.chart-help { padding-left: 60px !important; margin: 0 !important; font-size: 0.78rem !important; }
[data-testid="stElementContainer"]:has(.chart-help) { margin-top: -1.9rem; margin-bottom: 0.6rem; }
@media (max-width: 640px) {
  h1 { font-size: 1.75rem !important; line-height: 1.2 !important; }
  h2, h3 { font-size: 1.2rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
  .block-container { padding-left: 0.9rem !important; padding-right: 0.9rem !important; padding-top: 2.5rem !important; }
  .only-desktop { display: none; }
  .only-mobile { display: inline; }
  .st-key-go-deeper h3, .st-key-go-deeper [data-testid="stHeading"] { text-align: center; justify-content: center; }
  [data-testid="stElementContainer"]:has(.chart-help) { display: none !important; }
  .st-key-go-deeper [data-testid="stVerticalBlock"] { align-items: center !important; }
  .st-key-go-deeper [data-testid="stElementContainer"] { align-self: center !important; }
}
/* tables: no sideways rubber-band stretching; vertical scrolling passes on to the page */
[data-testid="stDataFrame"], [data-testid="stDataFrame"] * { overscroll-behavior-x: none !important;
                                                              overscroll-behavior-y: auto !important; }
</style>""", unsafe_allow_html=True)

ETF_INFO = {
    "VTI": ("Vanguard Total Stock Market", "The whole US stock market: several thousand large, mid and small companies"),
    "IWF": ("iShares Russell 1000 Growth", "US growth stocks: fast-growing, highly valued, heavy in technology"),
    "IWD": ("iShares Russell 1000 Value", "US value stocks: lower valuations, more finance, health care and energy"),
    "EEM": ("iShares MSCI Emerging Markets", "Companies in China, Taiwan, India, South Korea, Brazil and others"),
    "AGG": ("iShares Core US Aggregate Bond", "Investment-grade US bonds: Treasuries, mortgage bonds, corporates"),
    "GLD": ("SPDR Gold Shares", "Physical gold bars held in vaults"),
}
PORTFOLIOS = ["Strategy", "Signal off", "70/30 SPY/AGG", "SPY"]


# =============================================================================
# DATA AND ASSUMPTIONS (shared by every page)
# =============================================================================
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from Yahoo Finance and FRED...")
def load(tickers, start, end, code_version):
    # arguments are the cache key: any change to strategy.py (or its tickers/dates) downloads fresh data
    return s.load_all(start, end)


code_version = hashlib.md5(open(s.__file__, "rb").read()).hexdigest()
try:
    prices, returns_full, rf_full, bi = load(tuple(sorted(set(s.TICKERS) | set(s.BENCH_TICKERS))),
                                             s.START, s.END, code_version)
except Exception as err:                       # a data source is temporarily down
    st.error(f"Could not download the data ({err}). Please reload the page in a minute.")
    st.stop()

YEARS = [int(y) for y in sorted(returns_full.index.year.unique())]
DEFAULTS = {"use_signal": True, "pctl": float(s.THRESHOLD_PCTL), "window": s.WINDOW_YEARS,
            "tc_bps": int(round(s.TC * 10_000)), "period": (YEARS[0], YEARS[-1])}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.markdown("### Your assumptions")
    use_signal = st.toggle("Use the valuation signal", key="use_signal",
                           help="Off: the portfolio holds the base weights every year.")
    pctl = st.slider("Defensive when the market is above this percentile of its recent history",
                     0.10, 0.95, step=0.05, key="pctl", disabled=not use_signal)
    window = st.select_slider("Look-back window (years)", options=[10, 15, 20, 25, 30], key="window",
                              disabled=not use_signal)
    tc_bps = st.slider("Trading cost (basis points)", 0, 50, step=1, key="tc_bps",
                       help="Charged on every buy and sell, for the strategy and the benchmarks. 10 bps = 0.10%.")
    y0, y1 = st.slider("Backtest period", YEARS[0], YEARS[-1], key="period")
    is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())
    st.button("Reset to the prospectus base case", on_click=reset, disabled=is_default, width="stretch")
    st.caption("Data: Yahoo Finance and FRED, downloaded live and refreshed daily.")

if y1 - y0 < 2:
    st.error("Please choose a backtest period of at least three calendar years.")
    st.stop()

returns = returns_full.loc[str(y0):str(y1)].copy()
returns.iloc[0] = 0.0                          # first day = initial purchase
rf = rf_full.loc[returns.index]
rets, signal, details = s.run_all(returns, bi, pctl=pctl, tc=tc_bps / 10_000, window_years=window,
                                  use_signal=use_signal, return_details=True)
SHOWN = PORTFOLIOS if use_signal else ["Strategy", "70/30 SPY/AGG", "SPY"]
rets = rets[SHOWN]
perf = s.performance_table(rets, rf, details=details)
crisis = s.crisis_table(rets)
shade = [(d, d + pd.DateOffset(years=1)) for d, reg in signal["regime"].items() if reg == "defensive"]
THEME = "light"   # the app always uses the light theme from .streamlit/config.toml


# =============================================================================
# HELPERS
# =============================================================================
def pct(v, d=1):
    return "–" if pd.isna(v) else f"{v:.{d}%}"


def header(title, subtitle):
    badge = ('<span class="badge base">PROSPECTUS BASE CASE</span>' if is_default
             else '<span class="badge custom">YOUR OWN ASSUMPTIONS</span>')
    st.markdown(badge, unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lead">{subtitle}</p>', unsafe_allow_html=True)


def chart_help():
    st.markdown(
        '<p class="muted chart-help">Shift + Scroll to zoom and Shift + drag: right/left zooms in/out on time, '
        'up/down on height. Double-click to reset.</p>', unsafe_allow_html=True)


PCT_ROWS = {"Annualised mean return", "CAGR", "Annualised volatility", "Alpha vs 70/30 (annualised)",
            "Alpha vs SPY (annualised)", "Tracking error vs 70/30", "Max drawdown", "Turnover (per year)"}


def rows_height(table):
    """Height that shows every row, so the table never scrolls inside the page."""
    return 38 + 35 * len(table)


def formatted(table):
    out = table.astype(object).copy()
    for r in table.index:
        for c in table.columns:
            v = table.loc[r, c]
            out.loc[r, c] = ("–" if pd.isna(v) else f"{v:.2%}" if r in PCT_ROWS
                             else f"{v:.1f}" if r == "Cost drag (bps per year)" else f"{v:.2f}")
    return out


CRISIS_SHORT = {"Global financial crisis (9 Oct 2007 - 9 Mar 2009)": "Financial crisis 2007–09",
                "Calendar year 2008": "Year 2008", "COVID-19 crash (19 Feb - 23 Mar 2020)": "COVID crash 2020",
                "Calendar year 2020": "Year 2020", "Inflation / rate shock (2022)": "Rate shock 2022"}


def crisis_display(table):
    t = table.copy()
    cols = list(t.columns)
    t.insert(0, "Period", [CRISIS_SHORT.get(p, p) for p, _ in t.index])
    t.insert(1, "Measure", ["Return" if m == "Return" else "Max fall" for _, m in t.index])
    return t.reset_index(drop=True).style.format({c: "{:.1%}" for c in cols})


def kpi_cards(cards, key):
    """Key figures as equal, centred cards: 4 in a row on a computer, 2 x 2 on a phone.
    The (?) in the top-right corner opens its explanation on tap or click."""
    import html as _html
    out = []
    for c in cards:
        help_html = ""
        if c.get("help"):
            help_html = (f'<button class="kc-q" type="button" aria-label="What is this?">?</button>'
                         f'<div class="kc-tip">{_html.escape(c["help"])}</div>')
        delta_html = ""
        if c.get("delta") is not None:
            d = c["delta"]
            good = (d <= 0) if c.get("inverse") else (d >= 0)
            arrow = "&#8593;" if d >= 0 else "&#8595;"
            delta_html = (f'<span class="kc-delta {"good" if good else "bad"}">{arrow} '
                          f'{_html.escape(c["fmt"].format(d))}</span>')
        out.append(f'<div class="kc-card">{help_html}<div class="kc-label">{_html.escape(c["label"])}</div>'
                   f'<div class="kc-value">{_html.escape(c["value"])}</div>{delta_html}</div>')
    st.html(f"""
<style>
.kc-grid {{ display: grid; grid-template-columns: repeat({len(cards)}, minmax(0, 1fr)); grid-auto-rows: 1fr; gap: 1rem;
            margin: 0.25rem 0 0.5rem; }}
.kc-card {{ position: relative; display: flex; flex-direction: column; align-items: center; justify-content: center;
            text-align: center; gap: 0.35rem; padding: 1.1rem 1.6rem; border: 1px solid rgba(27,42,65,0.18);
            border-radius: 0.5rem; color: #1B2A41; min-width: 0; }}
.kc-label {{ font-size: 0.875rem; line-height: 1.3; }}
.kc-value {{ font-size: 2.1rem; line-height: 1.1; }}
.kc-delta {{ display: inline-block; font-size: 0.85rem; padding: 0.1rem 0.55rem; border-radius: 999px; }}
.kc-delta.good {{ color: #1F6B47; background: rgba(33,195,84,0.10); }}
.kc-delta.bad {{ color: #A3372A; background: rgba(255,43,43,0.09); }}
.kc-q {{ position: absolute; top: 0.45rem; right: 0.45rem; width: 1.3rem; height: 1.3rem; padding: 0; border-radius: 50%;
         border: 1.3px solid rgba(27,42,65,0.45); background: transparent; color: rgba(27,42,65,0.7);
         font-family: inherit; font-size: 0.72rem; font-weight: 600; line-height: 1; cursor: pointer; display: flex; align-items: center;
         justify-content: center; -webkit-tap-highlight-color: transparent; }}
.kc-q:focus {{ outline: none; }}
.kc-card.open .kc-q {{ background: #1B2A41; color: #fff; border-color: #1B2A41; }}
.kc-tip {{ position: absolute; top: 2.1rem; right: 0.45rem; z-index: 10; width: max-content; max-width: min(15rem, 80vw);
           padding: 0.5rem 0.7rem; border-radius: 0.4rem; background: #1B2A41; color: #fff; font-size: 0.8rem;
           line-height: 1.4; text-align: left; box-shadow: 0 4px 14px rgba(0,0,0,0.18); opacity: 0;
           transform: translateY(-4px); pointer-events: none; transition: opacity 0.15s ease, transform 0.15s ease; }}
.kc-card.open .kc-tip {{ opacity: 1; transform: none; pointer-events: auto; }}
@media (max-width: 640px) {{
  .kc-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }}
  .kc-card {{ padding: 0.9rem 1.5rem; }}
  .kc-label {{ font-size: 0.8rem; }}
  .kc-value {{ font-size: 1.45rem; }}
  .kc-delta {{ font-size: 0.72rem; }}
  .kc-q {{ top: 0.35rem; right: 0.35rem; }}
  .kc-tip {{ top: 1.9rem; right: 0.35rem; max-width: min(13rem, 70vw); }}
  .kc-card:nth-child(odd) .kc-tip {{ right: auto; left: 0.35rem; }}
}}
</style>
<div class="kc-grid" id="kc-{key}">{"".join(out)}</div>
<script>
(() => {{
  const grid = document.getElementById("kc-{key}");
  if (!grid || grid.dataset.ready) return;
  grid.dataset.ready = "1";
  grid.addEventListener("click", e => {{
    const q = e.target.closest(".kc-q");
    if (!q) return;
    const card = q.closest(".kc-card"), open = card.classList.contains("open");
    grid.querySelectorAll(".kc-card.open").forEach(c => c.classList.remove("open"));
    if (!open) card.classList.add("open");
    e.stopPropagation();
  }});
  document.addEventListener("click", e => {{
    if (!grid.isConnected) return;
    if (!e.target.closest(".kc-card")) grid.querySelectorAll(".kc-card.open").forEach(c => c.classList.remove("open"));
  }});
}})();
</script>""", unsafe_allow_javascript=True)


def checklist(checks):
    """Model checks that tick themselves off as they scroll into view (a red cross if a check fails)."""
    import html as _html
    rows = "".join(
        f'<li class="mc-row" data-ok="{int(bool(ok))}"><span class="mc-icon"></span>'
        f'<span class="mc-text">{_html.escape(name)}</span></li>' for name, ok in checks.items())
    st.html(f"""
<style>
.mc-list {{ list-style: none; margin: 0; padding: 0; }}
.mc-row {{ display: flex; align-items: center; gap: 0.75rem; padding: 0.45rem 0; color: #1B2A41; }}
.mc-text {{ opacity: 0.5; transition: opacity 0.4s ease; line-height: 1.4; }}
.mc-icon {{ flex: 0 0 26px; width: 26px; height: 26px; border-radius: 50%; border: 2px solid rgba(27,42,65,0.25);
            box-sizing: border-box; display: flex; align-items: center; justify-content: center;
            transition: background 0.35s ease, border-color 0.35s ease; }}
.mc-icon::after {{ content: ""; transition: transform 0.35s cubic-bezier(.3,1.6,.5,1) 0.15s; }}
.mc-row[data-ok="1"] .mc-icon::after {{ width: 6px; height: 11px; margin-top: -3px; border: solid #fff;
            border-width: 0 2.5px 2.5px 0; transform: rotate(45deg) scale(0); }}
.mc-row[data-ok="0"] .mc-icon::after {{ content: "\\2715"; color: #fff; font-size: 13px; font-weight: 700;
            transform: scale(0); }}
.mc-row.done .mc-text {{ opacity: 1; }}
.mc-row.done[data-ok="1"] .mc-icon::after {{ transform: rotate(45deg) scale(1); }}
.mc-row.done[data-ok="0"] .mc-icon::after {{ transform: scale(1); }}
.mc-row.done[data-ok="1"] .mc-icon {{ background: #2F6F5E; border-color: #2F6F5E; }}
.mc-row.done[data-ok="0"] .mc-icon {{ background: #B4533C; border-color: #B4533C; }}
</style>
<ul class="mc-list" id="mc-list">{rows}</ul>
<script>
(() => {{
  const list = document.getElementById("mc-list");
  const rows = [...list.querySelectorAll(".mc-row")];
  if (window.matchMedia("(max-width: 640px)").matches) {{
    // Phones: tick one by one while scrolling. The first tick comes when the bottom of the screen reaches the
    // middle of the first "Data and assumptions" bullet, the last when "Taxes are not modelled" is in view.
    const findLi = start => [...document.querySelectorAll("li")].find(li => li.textContent.trim().startsWith(start));
    let done = 0, queue = 0, scrolled = false, last = 0;
    function tickUpTo(target) {{
      while (queue < target) {{
        const r = rows[queue++];
        const wait = Math.max(0, last + 160 - performance.now());       // at least 160 ms between ticks
        last = performance.now() + wait;
        setTimeout(() => r.classList.add("done"), wait);
      }}
    }}
    function update() {{
      if (!list.isConnected) {{ document.removeEventListener("scroll", onScroll, true); return; }}
      if (!scrolled) return;
      const a = findLi("Daily adjusted prices"), b = findLi("Taxes are not modelled");
      if (!a || !b) return;
      const vh = window.innerHeight, ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
      const start = ra.top + ra.height / 2, stop = rb.bottom;
      if (start > vh) return;
      const t = Math.max(0, Math.min(1, (vh - start) / Math.max(1, stop - start)));
      tickUpTo(1 + Math.floor(t * (rows.length - 1) + 1e-9));
    }}
    function onScroll() {{ scrolled = true; requestAnimationFrame(update); }}
    document.addEventListener("scroll", onScroll, {{capture: true, passive: true}});
    return;
  }}
  if (!("IntersectionObserver" in window)) {{ rows.forEach(r => r.classList.add("done")); return; }}
  const io = new IntersectionObserver(entries => {{
    entries.filter(e => e.isIntersecting).forEach((e, k) => {{
      setTimeout(() => e.target.classList.add("done"), k * 180);   // one after the other
      io.unobserve(e.target);
    }});
  }}, {{rootMargin: "0px 0px -20% 0px"}});                          // ticks once a row is past the lower fifth
  rows.forEach(r => io.observe(r));
}})();
</script>""", unsafe_allow_javascript=True)


def go_deeper(current):
    """Links to every other page, at the bottom of each page."""
    st.divider()
    box = st.container(key="go-deeper")
    box.subheader("Go deeper")
    links = [(k, label) for k, label in [("overview", "Overview"), ("results", "All results"),
                                         ("risk", "Risk and crises"), ("signal", "The signal"),
                                         ("portfolio", "The portfolio"), ("method", "Method and checks")]
             if k != current]
    for col, (k, label) in zip(box.columns(len(links)), links):
        with col:
            st.page_link(P[k], label=label, icon=":material/arrow_forward:")


def growth_chart(height=480):
    line_chart(s.cumulative(rets), "Growth of 1 USD (shaded: defensive years)", height=height,
               ytitle="Value of 1 USD", shade=shade, theme=THEME)


S, B, M = "Strategy", "70/30 SPY/AGG", "SPY"


# =============================================================================
# PAGES
# =============================================================================
def page_overview():
    header("Growth + Value Portfolio",
           "A simple ETF portfolio for young investors with a long horizon: 70% stocks, 20% bonds and 10% gold, "
           "rebalanced every January. When US stocks look expensive, it moves a little from growth to value "
           f"stocks and from stocks to bonds. Backtest {y0}–{y1}, after trading costs. Not a forecast.")

    cagr, vol = perf.loc["CAGR"], perf.loc["Annualised volatility"]
    sharpe, mdd = perf.loc["Sharpe ratio"], perf.loc["Max drawdown"]
    kpi_cards([
        dict(label="Growth per year", value=pct(cagr[S], 2), delta=(cagr[S] - cagr[B]) * 100, fmt="{:+.2f} pts vs 70/30",
             help="Compound annual growth rate: the rate the money actually grew at."),
        dict(label="Ups and downs (volatility)", value=pct(vol[S]), delta=(vol[S] - vol[B]) * 100,
             fmt="{:+.1f} pts vs 70/30", inverse=True, help="How much the yearly return swings. Lower = smoother."),
        dict(label="Reward for risk (Sharpe)", value=f"{sharpe[S]:.2f}", delta=sharpe[S] - sharpe[B],
             fmt="{:+.2f} vs 70/30", help="Return above the T-bill rate per unit of risk. Higher is better."),
        dict(label="Worst fall", value=pct(mdd[S]), delta=(mdd[S] - mdd[B]) * 100, fmt="{:+.1f} pts vs 70/30",
             help="Largest drop from a previous peak."),
    ], key="overview")

    growth_chart()
    chart_help()

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.subheader("In plain words")
        w = s.cumulative(rets).iloc[-1] * 10_000
        lines = [
            f"**$10,000** invested in January {y0} grew to **${w[S]:,.0f}**, against ${w[B]:,.0f} in a simple "
            f"70/30 fund and ${w[M]:,.0f} in the S&P 500 (SPY).",
            f"The worst fall was **{pct(perf.loc['Max drawdown', S])}**, against {pct(perf.loc['Max drawdown', B])} "
            f"for 70/30 and {pct(perf.loc['Max drawdown', M])} for the S&P 500.",
        ]
        t = perf.loc["Alpha t-stat vs 70/30", S]
        lines.append(f"The extra return over 70/30 (alpha) is {pct(perf.loc['Alpha vs 70/30 (annualised)', S], 2)} "
                     f"a year, t = {t:.2f}: " + ("statistically significant." if abs(t) >= 2
                                                 else "too small to tell apart from luck."))
        if use_signal:
            better = perf.loc["CAGR", "Signal off"] > perf.loc["CAGR", S]
            lines.append(f"Without the signal (base weights every year) it would have grown "
                         f"{pct(perf.loc['CAGR', 'Signal off'], 2)} a year, so the signal "
                         + ("cost some return in this period." if better else "added return in this period."))
        st.markdown("\n".join(f"- {x}" for x in lines))
    with right:
        last = signal.iloc[-1]
        with st.container(border=True):
            st.markdown(f"**Signal for {signal.index[-1].year}**")
            if use_signal:
                cls = "def" if last["regime"] == "defensive" else "base"
                st.markdown(f'<span class="badge {cls}">{last["regime"].upper()}</span>', unsafe_allow_html=True)
                st.markdown(f"Stock market value / GDP was **{last['buffett_indicator']:.0f}%**, against a threshold "
                            f"of **{last['threshold']:.0f}%** (the {pctl * 100:.0f}th percentile of the last "
                            f"{window} years).")
            else:
                st.markdown("The signal is switched off: the portfolio holds the base weights every year.")
            st.page_link(P["signal"], label="How the signal works", icon=":material/arrow_forward:")

    go_deeper("overview")


def page_results():
    header("Results", f"All performance measures, {y0}–{y1}, after trading costs. "
                      "Signal off = the same portfolio with base weights every year.")
    growth_chart(height=440)
    chart_help()
    st.subheader("Performance measures")
    st.dataframe(formatted(perf), width="stretch", height=rows_height(perf))
    with st.expander("What the measures mean"):
        st.markdown(
            "- **Annualised mean return** = average daily return × 252. **CAGR** = the rate the money actually grew at.\n"
            "- **Volatility** = standard deviation of daily returns × √252: how much the return swings.\n"
            "- **Sharpe ratio** = return above the T-bill rate per unit of volatility.\n"
            "- **Alpha and beta** come from a regression of daily excess returns on the 70/30 benchmark, and separately "
            "on the S&P 500 (SPY). Alpha is annualised (× 252); beta is not. |t| below 2: alpha cannot be told apart "
            "from luck.\n"
            "- **Tracking error** = how far returns stray from 70/30; **information ratio** = extra return per unit "
            "of tracking error.\n"
            "- **Max drawdown** = largest fall from a previous peak; **Calmar** = CAGR / |max drawdown|.\n"
            "- **Turnover** and **cost drag** = how much is traded and what it costs each year, excluding the "
            "initial purchase.")
    st.subheader("Year by year")
    annual = rets.groupby(rets.index.year).apply(lambda r: (1 + r).prod() - 1)
    annual.insert(0, "Regime", signal["regime"].values)
    st.dataframe(annual.style.format({c: "{:.1%}" for c in rets.columns}), width="stretch",
                 height=rows_height(annual))
    go_deeper("results")


def page_risk():
    header("Risk and crises", "How deep the falls were, and how the portfolio did in the big sell-offs.")
    line_chart(s.drawdown(rets), "Drawdown from previous peak", height=440, pct=True, tickformat=".0%",
               theme=THEME)
    chart_help()
    figs = [("Worst fall (strategy)", S), ("Worst fall (no signal)", "Signal off"),
            ("Worst fall (70/30)", B), ("Worst fall (S&P 500)", M)]
    figs = [(label, col) for label, col in figs if col in perf.columns]
    kpi_cards([dict(label=label, value=pct(perf.loc["Max drawdown", col])) for label, col in figs], key="risk")
    st.subheader("Stress periods")
    if crisis.empty:
        st.caption("No stress period falls inside the selected sample.")
    else:
        st.dataframe(crisis_display(crisis), width="stretch", height=rows_height(crisis), hide_index=True,
                     column_config={"Period": st.column_config.TextColumn(pinned=True)})
        st.caption("Return and largest fall (max drawdown) inside each period. Financial crisis: 9 Oct 2007 – "
                   "9 Mar 2009; COVID crash: 19 Feb – 23 Mar 2020 (S&P 500 peak to trough).")
    go_deeper("risk")


def page_signal():
    header("The valuation signal", "Each January the portfolio checks whether US stocks look expensive.")
    st.markdown(
        f"1. **Measure:** the market value of US companies divided by GDP (the Buffett Indicator).\n"
        f"2. **Compare:** is the latest published value above the {pctl * 100:.0f}th percentile of its values over "
        f"the last {window} years? Then the market counts as expensive.\n"
        f"3. **Act:** expensive → defensive weights (5 points from growth to value and 5 points from stocks to bonds); "
        f"otherwise base weights.\n\n"
        f"Only data published before each decision is used: a quarter counts as known {s.PUB_LAG_DAYS} days after it "
        f"ends, so the January decision uses the third-quarter figures.")
    hist = s.indicator_history(bi, pctl=pctl, window_years=window).loc[str(y0 - 10):str(y1 + 1)]
    line_chart(hist, f"Buffett Indicator vs {pctl * 100:.0f}th percentile of last {window} years "
               "(as published; shaded: defensive years)", height=440, ytitle="Corporate equities / GDP (%)",
               decimals=1, suffix="%", dashed=["Threshold"], steps=["Threshold"], shade=shade, theme=THEME)
    chart_help()
    st.subheader("Decision each January")
    table = signal.copy()
    table["turnover"] = details["Strategy"]["turnover"].reindex(signal.index).values
    table.index = table.index.year
    st.dataframe(table.rename(columns={"data_published": "Data known since", "buffett_indicator": "Indicator",
                                       "threshold": "Threshold", "regime": "Regime", "turnover": "Traded"})
                 .style.format({"Indicator": "{:.0f}%", "Threshold": "{:.0f}%", "Traded": "{:.0%}"}),
                 width="stretch", height=rows_height(table))
    st.caption("Traded = share of the portfolio bought or sold that January (the first year is the initial purchase).")
    go_deeper("signal")


def page_portfolio():
    header("The portfolio", "Six low-cost ETFs. The signal only changes the growth/value split and 5 points of bonds.")
    rows = [{"ETF": t, "Fund": ETF_INFO[t][0], "What it holds": ETF_INFO[t][1],
             "Base": s.WEIGHTS_BASE[t], "Defensive": s.WEIGHTS_DEFENSIVE[t]} for t in s.TICKERS]
    st.dataframe(pd.DataFrame(rows).set_index("ETF").style.format({"Base": "{:.0%}", "Defensive": "{:.0%}"}),
                 width="stretch")
    st.caption("Benchmarks: 70/30 = 70% SPY (S&P 500) and 30% AGG, rebalanced every January; SPY = 100% S&P 500.")
    line_chart(details["weights"], "Weights held (rebalanced each January, drifting in between; "
               "shaded: defensive years)", height=420, pct=True, tickformat=".0%", theme=THEME, dashed=(),
               shade=shade)
    chart_help()
    go_deeper("portfolio")


def page_method():
    header("Method and checks", "How the numbers are made, and what to keep in mind.")
    st.subheader("Model checks")
    checks = s.integrity_checks(rets, signal, details, rf, tc_bps / 10_000)
    checklist(checks)
    st.subheader("Data and assumptions")
    st.markdown(
        "- Daily adjusted prices from Yahoo Finance (dividends included, fund fees already in the price); "
        "3-month T-bill (DTB3), corporate equities (NCBEILQ027S) and GDP from FRED.\n"
        "- Trades at the close of the first trading day of each January; weights drift in between.\n"
        f"- Trading costs of {tc_bps} bps on every buy and sell, including the initial purchase, for all portfolios.\n"
        "- Annualised mean = daily mean × 252; volatility = daily standard deviation × √252; beta not annualised. "
        "The risk-free rate for each day is the T-bill rate known at the previous close.\n"
        "- Taxes are not modelled (we assume a tax-free account such as a Roth IRA).")
    st.subheader("Limitations")
    st.markdown(
        "- **Past results:** a backtest is not a forecast; a different period can give a different answer.\n"
        "- **Revised data:** FRED serves today's revised GDP and market values, not the first published figures.\n"
        "- **Release dates:** we assume third-quarter data is out within 90 days. Releases can slip "
        "(Q3 2025 data reportedly came out only in January 2026).\n"
        "- **Hindsight:** the ETFs exist today and were chosen knowing how growth and technology did after 2005.\n"
        "- **Choice of rule:** the threshold was chosen on economic grounds; the notebook shows how results change "
        "with other windows and percentiles.")
    st.subheader("Code")
    st.markdown("- GitHub: https://github.com/MarkusGHaugen/fm-group-bv\n"
                "- Notebook (Colab): https://colab.research.google.com/github/MarkusGHaugen/fm-group-bv/blob/main/"
                "FM_group_BV_backtest.ipynb")
    go_deeper("method")


P = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/space_dashboard:", default=True),
    "results": st.Page(page_results, title="Results", icon=":material/monitoring:", url_path="results"),
    "risk": st.Page(page_risk, title="Risk and crises", icon=":material/shield:", url_path="risk"),
    "signal": st.Page(page_signal, title="The signal", icon=":material/speed:", url_path="signal"),
    "portfolio": st.Page(page_portfolio, title="The portfolio", icon=":material/pie_chart:", url_path="portfolio"),
    "method": st.Page(page_method, title="Method and checks", icon=":material/verified:", url_path="method"),
}
st.navigation(list(P.values())).run()

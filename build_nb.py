"""Builds the Colab notebook so that its strategy.py cell is identical to strategy.py."""
import nbformat as nbf

src = open("strategy.py").read()
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# 2270 Financial Modeling - Group Assignment
## Growth + Value Multi-Asset Portfolio with a Valuation Signal

**Moodle group:** BV
**Members:** Victoria Charlotte Nest (81292), Moritz Zwilling (77921), Sophia Antonia Schmied (81229),
Magnus Langekjend Monstad (78628), Fredrik Emil Stang Rydin (78032), Markus Gardson Haugen (78777)

**Streamlit app:** https://fm-group-bv.streamlit.app
**GitHub repository:** https://github.com/MarkusGHaugen/fm-group-bv

**How to run:** open in Google Colab (colab.research.google.com) and choose *Runtime → Run all*.
No files need uploading: data is downloaded through the Yahoo Finance (`yfinance`) and FRED APIs,
and the cell below writes `strategy.py`, the module that holds all calculations.
The same `strategy.py` powers the Streamlit app, so app and notebook give identical numbers.
Figures are saved as 300-dpi PNG files and tables as CSV/Excel; the last cell zips them.

**Sample:** 3 Jan 2005 – 31 Dec 2025, daily data (set in `START` / `END`).

**Declaration of generative-AI use**

We used Claude (Anthropic) to brainstorm and compare possible strategies, to explain financial concepts and the
assignment requirements, to structure the strategy specification, to write and debug the code and the app, and to
draft and revise the prospectus. Grammarly was used to check grammar and spelling.

The code in this notebook, `strategy.py` and the optional Streamlit app was developed together with Claude
(Anthropic), which we used when writing, debugging and deploying the code. Claude was also used to explain methods
and improve wording. AI also took part in the discussions behind three design choices: IWF instead of QQQ as the
growth ETF, the rolling 20-year top-quartile threshold for the signal, and the 90-day publication lag. The group
made these decisions and justifies them in the prospectus.

*How outputs were checked:* every performance measure is recomputed with the independent `quantstats` package
(section 5); alpha and beta match an OLS regression; eight automatic model checks must pass (section 5); the app
imports this exact `strategy.py`, and its default results were compared with this notebook; group members reviewed
the code and the results."""))

C.append(md("## 0. Setup"))
C.append(code("""# Pinned versions so the notebook downloads and computes the same way every time
# (yfinance matches the app's requirements.txt; pandas/numpy are Colab's own).
!pip -q install yfinance==1.8.0 quantstats==0.0.86"""))
C.append(code("%%writefile strategy.py\n" + src))
C.append(code("""import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import strategy as s
importlib.reload(s)          # pick up edits to strategy.py when re-running

pd.options.display.float_format = "{:.4f}".format
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ---- One figure style for the prospectus, with the same colours as the app -------------------
COLORS = {"Strategy": "#2F6F5E", "Signal off": "#7FA99B", "70/30 SPY/AGG": "#1B2A41", "SPY": "#C08A3E"}
ETF_COLORS = {"VTI": "#1B2A41", "IWF": "#2F6F5E", "IWD": "#C08A3E", "EEM": "#B4533C",
              "AGG": "#6A7FA8", "GLD": "#8E7CC3"}
INK, MUTED, GRID, SHADE = "#1B2A41", "#5B6270", "#E6E6E6", "#1B2A41"
ORDER = ["Strategy", "Signal off", "70/30 SPY/AGG", "SPY"]     # legend order
FIGSIZE = (7.2, 3.5)                                              # fits the text width of an A4 page

def house_style():
    \"\"\"Reset matplotlib (quantstats changes the defaults when imported) and apply the prospectus style.\"\"\"
    plt.style.use("default")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 22,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9AA0A8", "axes.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.labelcolor": MUTED, "axes.labelsize": 8.5, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 3, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8,
        "lines.solid_capstyle": "round"})

def shade_defensive(ax, signal, alpha=0.05):
    \"\"\"One grey band per run of consecutive defensive years (no seams between years).\"\"\"
    start = None
    for d, reg in signal["regime"].items():
        if reg == "defensive" and start is None:
            start = d
        elif reg != "defensive" and start is not None:
            ax.axvspan(start, d, color=SHADE, alpha=alpha, lw=0); start = None
    if start is not None:
        ax.axvspan(start, signal.index[-1] + pd.DateOffset(years=1), color=SHADE, alpha=alpha, lw=0)

LINE_WIDTH = {"Strategy": 0.9, "Signal off": 0.65, "70/30 SPY/AGG": 0.6, "SPY": 0.6}   # thin: daily data
DASH = (0, (3, 1.5))

def line_key(c):
    \"\"\"A thick legend sample, so the colours read well even though the plotted lines are thin.\"\"\"
    return Line2D([], [], color=COLORS[c], lw=2, ls=DASH if c == "Signal off" else "-")

def legend_top(ax, handles, labels, ncol=5):
    \"\"\"Legend in one row between the title and the plot, so it never covers the data.\"\"\"
    ax.legend(handles, labels, ncol=ncol, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.3,
              handlelength=2.2, columnspacing=1.4)

def plot_lines(ax, df):
    for z, c in enumerate(df.columns):
        ax.plot(df.index, df[c], color=COLORS[c], lw=LINE_WIDTH[c], ls=DASH if c == "Signal off" else "-",
                label=c, zorder=2 + z)

def year_axis(ax, step=4):
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

def end_labels(ax, last, fmt, min_gap):
    \"\"\"Write each series' last value at the right end of its line, spaced so labels never overlap.\"\"\"
    items = sorted(last.items(), key=lambda kv: kv[1])
    ys, prev = [], -np.inf
    for _, v in items:
        prev = max(v, prev + min_gap); ys.append(prev)
    for (c, v), y in zip(items, ys):
        ax.annotate(fmt(v), xy=(1, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=COLORS[c], fontweight="bold")

pct_axis = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
house_style()

import sys, yfinance, quantstats
print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| yfinance", yfinance.__version__, "| quantstats", quantstats.__version__)
print("Sample:", s.START, "to", s.END)
print("Base weights:     ", s.WEIGHTS_BASE)
print("Defensive weights:", s.WEIGHTS_DEFENSIVE)
print("Benchmark:        ", s.WEIGHTS_BENCH, "| transaction cost:", s.TC)
print("Signal: defensive if Buffett Indicator >", s.THRESHOLD_PCTL, "percentile of last", s.WINDOW_YEARS,
      "years | publication lag:", s.PUB_LAG_DAYS, "days")"""))

C.append(md("""## 1. Data
Daily adjusted close prices (total return: dividends and splits included; ETF expense ratios are already
reflected in the prices) from Yahoo Finance. Returns are computed without filling in missing prices; a missing
price stops the run, and a check confirms that no trading day is dropped.
Risk-free rate: 3-month T-bill (FRED `DTB3`). DTB3 is quoted on a discount basis, so it is first converted to an
effective annual yield, `(1 / (1 - d × 91/360))^(365/91) - 1`, and then to a daily rate over 252 trading days;
on bond-market holidays when stocks trade (e.g. Columbus Day) the previous rate is used.
Buffett Indicator: market value of nonfinancial corporate equities (FRED `NCBEILQ027S`) / GDP (FRED `GDP`)."""))
C.append(code("""prices, returns, rf, bi = s.load_all()

raw_rf = s.get_fred(s.FRED_RF, start=s.START, end=s.END)
rf_filled = int(raw_rf.reindex(prices.index).isna().sum())
summary = pd.DataFrame({
    "First date": prices.apply(lambda c: c.first_valid_index().date()),
    "Last date": prices.apply(lambda c: c.last_valid_index().date()),
    "Observations": prices.count(),
    "Missing values": prices.isna().sum(),
})
print(f"{len(prices)} trading days, {prices.index[0].date()} to {prices.index[-1].date()}")
print(f"Risk-free rate: {rf_filled} trading days had no T-bill quote (bond holidays) and use the previous rate")
print(f"Buffett Indicator: {len(bi)} quarters, {bi.index[0].date()} to {bi.index[-1].date()}")
summary"""))
C.append(code("returns.describe().T"))

C.append(md("""## 2. Valuation signal
Each year, on the first trading day of January, the portfolio is set to **defensive** weights if the
latest *published* Buffett Indicator is in the **top quartile of its last 20 years**
(`THRESHOLD_PCTL = 0.75`, `WINDOW_YEARS = 20`), otherwise to **base** weights.

Why a rolling 20-year window: the indicator trends upwards over time (more foreign earnings, higher margins,
lower rates), so compared with its full history since 1945 the market looks expensive almost every year.
Twenty years covers two to three business cycles while adapting to that structural shift.

Only information available at the decision date is used:
- a quarter counts as known only `PUB_LAG_DAYS` = 90 days after the quarter ends. The Fed publishes the Z.1
  Financial Accounts about ten weeks after quarter end, so each January decision uses the Q3 data investors had
  in December; the extra weeks are a safety margin for late releases;
- the threshold uses only the 20 years of data published before the decision date.

Why `NCBEILQ027S` and not the Wilshire 5000: FRED removed all Wilshire index data in June 2024. The market value of
nonfinancial corporate equities (Fed Financial Accounts, Z.1) is an official, API-accessible proxy available from 1945.

Limitations: FRED serves today's revised values, not the first published ones. Release dates can also slip:
Q3 2025 data reportedly came out only in January 2026, which would affect a January 2026 decision (outside our sample).

**Signal off** = the same portfolio holding the base weights every year. Comparing it with the strategy shows what the
signal itself adds."""))
C.append(code("""rets, signal, details = s.run_all(returns, bi, return_details=True)   # Strategy, Signal off, 70/30, SPY

turnover = details["Strategy"]["turnover"]
signal_table = signal.copy()
signal_table["turnover"] = turnover.reindex(signal.index).values      # first row = initial purchase
print(signal["regime"].value_counts().to_string())
signal_table"""))
C.append(code("""house_style()
hist = s.indicator_history(bi).loc["1995":]
fig, ax = plt.subplots(figsize=FIGSIZE)
shade_defensive(ax, signal)
ax.plot(hist.index, hist["Buffett Indicator"], color=INK, lw=1.4, label="Buffett Indicator (as published)")
ax.step(hist.index, hist["Threshold"], where="post", color="#B4533C", lw=1.2, ls=(0, (4, 2)),
        label=f"Threshold: {s.THRESHOLD_PCTL*100:.0f}th percentile of last {s.WINDOW_YEARS} years")
for reg, (m, c) in {"defensive": ("v", "#B4533C"), "base": ("^", "#2F6F5E")}.items():
    sel = signal[signal["regime"] == reg]
    ax.scatter(sel.index, sel["buffett_indicator"], marker=m, color=c, s=28, zorder=4,
               edgecolor="white", linewidth=0.6, label=f"January decision: {reg}")
ax.set_title("Valuation signal: Buffett Indicator vs rolling threshold")
ax.set_ylabel("Corporate equities / GDP (%)")
year_axis(ax)
h, l = ax.get_legend_handles_labels()
legend_top(ax, h + [Patch(color=SHADE, alpha=0.12)], l + ["Defensive years"], ncol=3)
ax.set_title("Valuation signal: Buffett Indicator vs rolling threshold", pad=34)
fig.savefig("fig2_valuation_signal.png")
plt.show()"""))

C.append(md("## 3. Backtest: weights and turnover"))
C.append(code("""detail = details["Strategy"]
weights_held = details["weights"]
print("Initial purchase turnover:", round(detail["turnover"].iloc[0], 3))
print("Ongoing turnover (sum of annual rebalances):", round(detail["turnover"].iloc[1:].sum(), 3))
print(f'Total transaction costs: {detail["cost"].sum():.4%} of portfolio value')

house_style()
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.stackplot(weights_held.index, *[weights_held[c] for c in weights_held.columns],
             colors=[ETF_COLORS[c] for c in weights_held.columns], labels=weights_held.columns, lw=0, alpha=0.92)
ax.set_ylim(0, 1); ax.set_xlim(weights_held.index[0], weights_held.index[-1])
ax.yaxis.set_major_formatter(pct_axis); ax.grid(False)
year_axis(ax)
h, l = ax.get_legend_handles_labels()
legend_top(ax, h, l, ncol=6)
ax.set_title("Portfolio weights held (rebalanced each January, drifting in between)")
fig.savefig("fig_weights.png")
plt.show()"""))

C.append(md("## 4. Cumulative performance vs benchmarks"))
C.append(code("""wealth = s.cumulative(rets)
print("Start values:", wealth.iloc[0].to_dict(), "on", wealth.index[0].date(), "(before the initial purchase)")

house_style()
fig, ax = plt.subplots(figsize=(7.2, 3.7))
shade_defensive(ax, signal, alpha=0.04)
# the strategy as a filled area with a crisp edge; the comparison series as thin lines
ax.fill_between(wealth.index, wealth["Strategy"], 0, color=COLORS["Strategy"], alpha=0.20, lw=0, zorder=2)
ax.plot(wealth.index, wealth["Strategy"], color=COLORS["Strategy"], lw=1.1, zorder=6)
for z, c in enumerate(["SPY", "70/30 SPY/AGG", "Signal off"]):
    ax.plot(wealth.index, wealth[c], color=COLORS[c], lw=0.6, ls=DASH if c == "Signal off" else "-", zorder=3 + z)
# regime changes: dotted line, label at the top and a marker on the strategy line
ymax = wealth.max().max() * 1.12
regime = signal["regime"]
for d, reg in regime[regime != regime.shift()].iloc[1:].items():
    d0 = wealth.index[wealth.index.get_indexer([d], method="bfill")[0]]
    ax.axvline(d0, color=MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.scatter([d0], [wealth.loc[d0, "Strategy"]], s=30, color="white", edgecolor=COLORS["Strategy"],
               linewidth=1.3, zorder=8)
    ax.annotate(f"{d0:%b %Y}\\n→ {reg}", xy=(d0, ymax * 0.97), xytext=(4, 0), textcoords="offset points",
                va="top", fontsize=7.5, color=INK, fontweight="bold")
ax.set_ylim(0, ymax); ax.set_xlim(wealth.index[0], wealth.index[-1])
ax.set_ylabel("Value of 1 USD invested (start = 1)")
year_axis(ax)
end_labels(ax, wealth.iloc[-1], lambda v: f"{v:.2f}", min_gap=wealth.max().max() * 0.045)
keys = ([Patch(facecolor=COLORS["Strategy"], alpha=0.35, edgecolor=COLORS["Strategy"])]
        + [line_key(c) for c in ORDER[1:]]
        + [Line2D([], [], marker="o", color="white", markeredgecolor=COLORS["Strategy"], markeredgewidth=1.3,
                  lw=0, markersize=6), Patch(color=SHADE, alpha=0.10)])
ax.legend(keys, ORDER + ["Regime change", "Defensive years"], ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0),
          borderaxespad=0.3, handlelength=2.0, columnspacing=1.1, fontsize=7.6)
ax.set_title(f"Growth of 1 USD, {wealth.index[1]:%b %Y} – {wealth.index[-1]:%b %Y}")
fig.savefig("fig1_cumulative.png")
plt.show()

dd = s.drawdown(rets)
house_style()
fig, ax = plt.subplots(figsize=FIGSIZE)
shade_defensive(ax, signal)
ax.fill_between(dd.index, dd["SPY"], 0, color=COLORS["SPY"], alpha=0.28, lw=0, zorder=2)   # SPY as an area
plot_lines(ax, dd[["70/30 SPY/AGG", "Signal off", "Strategy"]])
ax.yaxis.set_major_formatter(pct_axis); ax.set_xlim(dd.index[0], dd.index[-1])
ax.set_ylabel("Fall from previous peak")
year_axis(ax)
end_labels(ax, dd.min(), lambda v: f"max {v:.0%}", min_gap=0.035)
legend_top(ax, [line_key(c) for c in ORDER[:3]] + [Patch(color=COLORS["SPY"], alpha=0.35),
           Patch(color=SHADE, alpha=0.12)], ORDER + ["Defensive years"])
ax.set_title("Drawdown: fall from the previous peak")
fig.savefig("fig3_drawdown.png")
plt.show()"""))

C.append(md("""## 5. Performance measures
All measures use daily simple returns. Annualised mean = mean × 252; volatility = std × √252.
Sharpe uses the daily T-bill rate known at the previous close. Alpha and beta come from the OLS regression of the
portfolio's excess return on the excess return of the 70/30 benchmark, and separately of the market (SPY); alpha is
annualised (× 252), **beta is not**. Information ratio = annualised mean active return / tracking error vs 70/30.
Calmar ratio = CAGR / |max drawdown|. Turnover = sum of absolute weight changes per year and cost drag = trading
costs per year in basis points, both excluding the initial purchase."""))
C.append(code("""perf = s.performance_table(rets, rf, details=details)
perf"""))
C.append(code("""annual = rets.groupby(rets.index.year).apply(lambda r: (1 + r).prod() - 1)
annual["Regime"] = signal["regime"].values
annual["Strategy - 70/30"] = annual["Strategy"] - annual["70/30 SPY/AGG"]
annual"""))

C.append(md("### Cross-check against `quantstats` (same numbers, different code)"))
C.append(code("""import quantstats as qs
p, b = rets["Strategy"], rets["70/30 SPY/AGG"]
check = pd.DataFrame({
    "own code": [perf.loc["Annualised volatility", "Strategy"], perf.loc["Max drawdown", "Strategy"],
                 perf.loc["Information ratio vs 70/30", "Strategy"]],
    "quantstats": [qs.stats.volatility(p, periods=252), qs.stats.max_drawdown(p),
                   qs.stats.information_ratio(p, b) * np.sqrt(252)],
}, index=["Volatility", "Max drawdown", "Information ratio"])
check   # quantstats' information ratio is not annualised, hence x sqrt(252)"""))

C.append(md("""### Model checks
Independent checks of the engine, run every time (also shown in the app)."""))
C.append(code("""checks = pd.Series(s.integrity_checks(rets, signal, details, rf), name="passed")
assert checks.all(), checks[~checks]
checks.to_frame()"""))

C.append(md("""## 6. Stress periods
Return and maximum drawdown inside the main crises of the sample. Peak and trough dates follow the S&P 500
(financial crisis 9 Oct 2007 – 9 Mar 2009, COVID-19 crash 19 Feb – 23 Mar 2020); calendar years are shown as well."""))
C.append(code("""crisis = s.crisis_table(rets)
crisis"""))
C.append(code("""house_style()
short = {"Global financial crisis (9 Oct 2007 - 9 Mar 2009)": "Financial crisis\\n9 Oct 2007 – 9 Mar 2009",
         "Calendar year 2008": "Calendar year\\n2008",
         "COVID-19 crash (19 Feb - 23 Mar 2020)": "COVID-19 crash\\n19 Feb – 23 Mar 2020",
         "Calendar year 2020": "Calendar year\\n2020", "Inflation / rate shock (2022)": "Inflation and\\nrate shock, 2022"}
ret_rows = crisis.xs("Return", level=1)[ORDER]
x, bw = np.arange(len(ret_rows)), 0.2
fig, ax = plt.subplots(figsize=FIGSIZE)
for k, c in enumerate(ORDER):
    bars = ax.bar(x + (k - 1.5) * bw, ret_rows[c], bw * 0.9, color=COLORS[c], label=c, zorder=2)
    if c == "Strategy":
        for xi, v in zip(x, ret_rows[c]):
            ax.annotate(f"{v:.0%}", (xi - 1.5 * bw, v), xytext=(0, -9 if v < 0 else 3), textcoords="offset points",
                        ha="center", fontsize=7.5, fontweight="bold", color=COLORS[c])
ax.axhline(0, color="#9AA0A8", lw=0.6, zorder=3)
ax.set_xticks(x, [short.get(i, i) for i in ret_rows.index]); ax.tick_params(axis="x", length=0)
ax.yaxis.set_major_formatter(pct_axis)
h, l = ax.get_legend_handles_labels()
legend_top(ax, h, l, ncol=4)
ax.set_title("Return in stress periods")
fig.savefig("fig4_stress_periods.png")
plt.show()"""))

C.append(md("""## 7. Sensitivity (robustness of the conclusions)
How do results change with the look-back window, the threshold percentile and transaction costs? These are robustness
checks only: the strategy keeps its rule (20 years, 75th percentile, 10 bps). They are also the assumptions users can
change in the app."""))
C.append(code("""def summary_row(r_, sig_, det_):
    m = s.performance(r_["Strategy"], r_["70/30 SPY/AGG"], rf, detail=det_["Strategy"])
    return {"defensive years": int((sig_["regime"] == "defensive").sum()),
            "CAGR": m["CAGR"], "Sharpe": m["Sharpe ratio"], "alpha": m["Alpha vs 70/30 (annualised)"],
            "IR": m["Information ratio vs 70/30"], "max DD": m["Max drawdown"],
            "cost drag (bps)": m["Cost drag (bps per year)"]}

rows = []
for window in [10, 20, 30]:
    for pctl in [0.50, 0.75, 0.90]:
        r_, sig_, det_ = s.run_all(returns, bi, pctl=pctl, window_years=window, return_details=True)
        rows.append({"window (years)": window, "threshold pctl": pctl, **summary_row(r_, sig_, det_)})
r_, sig_, det_ = s.run_all(returns, bi, use_signal=False, return_details=True)    # always base weights
rows.append({"window (years)": "-", "threshold pctl": "no signal", **summary_row(r_, sig_, det_)})
print("Window and threshold (10 bps costs)")
sens_window = pd.DataFrame(rows)
sens_window"""))
C.append(code("""rows = []
for pctl in [0.65, 0.70, 0.75, 0.80, 0.85]:
    r_, sig_, det_ = s.run_all(returns, bi, pctl=pctl, return_details=True)
    rows.append({"threshold pctl": pctl, **summary_row(r_, sig_, det_)})
print("Threshold percentile (20-year window, 10 bps costs)")
sens_threshold = pd.DataFrame(rows)
sens_threshold"""))
C.append(code("""rows = []
for bps in [0, 5, 10, 20, 30]:
    r_, sig_, det_ = s.run_all(returns, bi, tc=bps / 10_000, return_details=True)
    m70 = s.performance(r_["70/30 SPY/AGG"], r_["70/30 SPY/AGG"], rf, detail=det_["70/30 SPY/AGG"])
    rows.append({"cost (bps)": bps, **summary_row(r_, sig_, det_), "benchmark CAGR": m70["CAGR"]})
print("Transaction costs (applied to strategy and 70/30 benchmark)")
sens_costs = pd.DataFrame(rows)
sens_costs"""))

C.append(md("""## 8. Optional app
**Streamlit app:** https://fm-group-bv.streamlit.app
**GitHub repository:** https://github.com/MarkusGHaugen/fm-group-bv

The app imports this exact `strategy.py`. Users can change the threshold percentile, look-back window,
transaction costs and sample period, or switch the signal off, and see performance against the benchmarks."""))

C.append(md("""## 9. Export for the prospectus
All figures (300-dpi PNG) and tables (CSV, plus one Excel file with a sheet per table) go into the folder
`prospectus_exports` and are zipped; download the zip from the folder icon on the left in Colab."""))
C.append(code("""import os, glob, shutil
out = "prospectus_exports"
os.makedirs(out, exist_ok=True)
tables = {
    "performance": perf, "year_by_year": annual, "signal_by_year": signal_table,
    "stress_periods": crisis, "model_checks": checks.to_frame(),
    "sensitivity_window_threshold": sens_window, "sensitivity_threshold": sens_threshold,
    "sensitivity_costs": sens_costs, "growth_of_1": wealth,
}
for name, t in tables.items():
    t.to_csv(f"{out}/{name}.csv")
with pd.ExcelWriter(f"{out}/tables.xlsx") as xl:
    for name, t in tables.items():
        t.to_excel(xl, sheet_name=name[:31])
for png in glob.glob("fig*.png"):
    shutil.copy(png, out)
shutil.make_archive(out, "zip", out)
print(sorted(os.listdir(out)))
DOWNLOAD_ZIP = False          # set to True to download the zip automatically in Colab
if DOWNLOAD_ZIP:
    from google.colab import files
    files.download(out + ".zip")
else:
    print("Saved", out + ".zip", "- download it from the folder icon on the left in Colab.")"""))

nb.cells = C
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
               "colab": {"provenance": []}, "language_info": {"name": "python"}}
nbf.write(nb, "FM_group_BV_backtest.ipynb")
print("ok", len(C), "cells")

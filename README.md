# Growth + Value Multi-Asset Portfolio — 2270 Financial Modeling (Group BV)

Backtest and interactive app for our investment strategy: 70% equities / 20% bonds / 10% gold in ETFs
(VTI, IWF, IWD, EEM, AGG, GLD), rebalanced every January, with a valuation signal (Buffett Indicator in the top quartile of its last 20 years)
that switches between base and defensive weights. Benchmark: 70/30 SPY/AGG.

## Files
- `strategy.py` — all calculations (data, signal, backtest, performance measures, stress periods). Shared by notebook and app.
- `FM_group_BV_backtest.ipynb` — the full analysis; reproduces every number in the prospectus.
- `app.py` — Streamlit app where users change assumptions (signal threshold, look-back window, costs, sample period).
- `charts.py` — interactive charts for the app (scroll/Shift-drag zoom, hover values).

## Run the notebook
Open `FM_group_BV_backtest.ipynb` in Google Colab and choose *Runtime → Run all*. Data is downloaded via
yfinance and FRED; no API keys or data files needed.

## Run the app locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push this folder to a public GitHub repository, then on share.streamlit.io create an app from the repo
with main file `app.py`.

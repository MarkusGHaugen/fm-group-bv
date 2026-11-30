# Growth + Value Multi-Asset Portfolio — 2270 Financial Modeling (Group BV)

Backtest and interactive app for our investment strategy: 70% equities / 20% bonds / 10% gold in ETFs
(VTI, IWF, IWD, EEM, AGG, GLD), rebalanced every January. A valuation signal (Buffett Indicator in the top
quartile of its last 20 years, third-quarter data) switches between base and defensive weights.
Benchmarks: 70/30 SPY/AGG and 100% SPY.

- **App:** https://fm-group-bv.streamlit.app
- **Notebook:** https://colab.research.google.com/github/MarkusGHaugen/fm-group-bv/blob/main/FM_group_BV_backtest.ipynb

| Regime | VTI | IWF | IWD | EEM | AGG | GLD |
|---|---|---|---|---|---|---|
| Base | 40% | 10% | 10% | 10% | 20% | 10% |
| Defensive | 35% | 5% | 15% | 10% | 25% | 10% |

## Files
- `strategy.py` — all calculations (data with retries, signal, backtest, performance measures, stress periods,
  model checks). Shared by notebook and app; the notebook writes this exact file with `%%writefile`.
- `FM_group_BV_backtest.ipynb` — the full analysis; reproduces every number in the prospectus and saves the
  figures as 300-dpi PNG files.
- `app.py` — Streamlit app: an Overview page with everything a client needs, plus Results, Risk and crises,
  The signal, The portfolio and Method and checks for those who want to go deeper.
- `charts.py` — interactive charts for the app (hover values, scroll and Shift-drag zoom, phone-friendly).
- `.streamlit/config.toml` — the app's colours.
- `requirements.txt` — exact package versions the app was tested with, so a new release cannot break it.

## Run the notebook
Open it in Google Colab and choose *Runtime → Run all*. Data is downloaded via yfinance and FRED; no API keys
or data files needed.

## Run the app locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Changing the strategy
Change `strategy.py` only, then rebuild the notebook so its `%%writefile` cell stays identical.

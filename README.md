# Steady Equity Fund — interactive strategy app

Streamlit app for the **2270 Financial Modeling** group assignment (Nova SBE). It visualises our
volatility-managed US equity strategy and lets the user change the key assumptions — target volatility,
estimation window, leverage cap, transaction cost, management fee, universe (index vs. SPY ETF) and sample period —
and immediately see performance, risk, robustness and a 10-year simulation against a benchmark.

**The rule.** At every month-end, measure the market's realised volatility over the last `window` trading days.
Next month hold `w = min(target / volatility, cap)` in equities and `1 − w` in 1-month T-bills. Only
information from the previous month-end is used (no look-ahead).

## Run locally

```bash
git clone https://github.com/sebiwohl/Financial-Modeling---Group-work.git
cd Financial-Modeling---Group-work
pip install -r requirements.txt   # Python 3.11–3.14
streamlit run app.py   # or: python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app**.
2. Repository: `sebiwohl/Financial-Modeling---Group-work`, branch `main`, main file `app.py`.
   Under **Advanced settings** choose **Python 3.12** (the pinned versions in `requirements.txt` are tested with it).
3. Click **Deploy**. No secrets or API keys are needed.

## Data

Retrieved through APIs at run time, exactly as in the notebook: Kenneth R. French Data Library
(`pandas_datareader`), Yahoo Finance (`yfinance`) and the FRED CSV endpoint. If an API is unreachable, the app falls back to
`data/snapshot.parquet` (same series, to 2025-12-31). Refresh it with `python scripts_refresh.py`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `strategy.py` | Allocation rule, backtest engine, statistics, bootstrap — the notebook's functions |
| `data.py` | API retrieval + snapshot fallback |
| `tests/test_consistency.py` | Reproduces the notebook's Tables 2–3 and the six model checks (`pytest`) |

## Consistency with the notebook

With the default settings (15% target, 21 days, 100% cap, 10 bps, no fee, 1927–2025) the app gives Sharpe 0.50,
alpha 1.12% (t = 2.17), beta 0.74, max drawdown −66.8%, as in the prospectus. Run `pytest` to verify.

## AI disclosure

Built with Claude Code (Anthropic); outputs checked with the automated tests above and against the notebook.

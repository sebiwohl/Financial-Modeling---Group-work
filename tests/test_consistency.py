"""Reproduce the notebook's headline numbers (Tables 2-3) from the bundled snapshot, plus the engine checks."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load_snapshot
from strategy import (ann_stats, build_backtest, realized_vol, run_portfolio, target_weights,
                      monthly_compound, wealth_index)

D = load_snapshot()
INFL = D["cpi"].interpolate().pct_change()
PARAMS = dict(target=0.15, window=21, cap=1.0, cost=0.001)


def test_long_run_matches_notebook_table2():
    r = build_backtest(D["mkt_d"], D["rf_d"], start="1927-01", end="2025-12", **PARAMS)
    s = ann_stats(r["bt"]["net"], r["rf"], r["bench"], INFL)
    assert round(s["Ann. average return"], 4) == 0.1039
    assert round(s["Ann. volatility"], 4) == 0.1453
    assert round(s["Sharpe ratio"], 2) == 0.50
    assert round(s["Alpha (ann.)"], 4) == 0.0112
    assert round(s["Beta"], 2) == 0.74
    assert round(s["Alpha t-stat (Newey-West)"], 2) == 2.17
    assert round(s["Max drawdown"], 3) == -0.668
    assert round(r["wbar"], 2) == 0.91


def test_etf_matches_notebook_table3():
    r_spy = D["spy_px"].pct_change().dropna()
    r = build_backtest(r_spy, D["rf_d"], start="1993-02", end="2025-12", **PARAMS)
    s = ann_stats(r["bt"]["net"], r["rf"], r["bench"], INFL)
    assert round(s["Sharpe ratio"], 2) == 0.66
    assert round(s["Alpha (ann.)"], 4) == 0.0108
    assert round(s["Ann. volatility"], 4) == 0.1153
    assert round(s["Max drawdown"], 4) == -0.3539


def test_engine_model_checks():
    mkt, rf = D["mkt_d"], D["rf_d"]
    m, rfm = monthly_compound(mkt), monthly_compound(rf)
    w = target_weights(realized_vol(mkt, 21), 0.15, 1.0)
    assert w.dropna().between(0, 1).all()
    # no look-ahead: shocking month t must not change month t's weight
    p = pd.Period("2008-10", "M")
    shocked = mkt.copy(); shocked[shocked.index.to_period("M") == p] *= 5
    w2 = target_weights(realized_vol(shocked, 21), 0.15, 1.0)
    assert np.isclose(w2[p], w[p]) and not np.isclose(w2[p + 1], w[p + 1])
    # zero cost -> net == gross; 100% equity -> equals the market
    bt0 = run_portfolio(w.loc["1927-01":"2025-12"], m, rfm, cost=0)
    assert np.allclose(bt0["net"], bt0["gross"])
    ones = pd.Series(1.0, index=m.loc["1927-01":"2025-12"].index)
    assert np.allclose(run_portfolio(ones, m, rfm, cost=0)["net"], m.loc[ones.index])
    assert wealth_index(m.loc["1927-01":"2025-12"]).iloc[0] == 1.0

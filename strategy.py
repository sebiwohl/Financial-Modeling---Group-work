"""Core strategy engine for the Steady Equity Fund app.

These functions are copied from the group notebook (vol_target_backtest_simple_FINAL.ipynb)
so that the app and the prospectus produce the same numbers. The only change: module-level
constants of the notebook became function arguments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS = 252
NW_LAGS = 6


# ----------------------------------------------------------------------------- signal & weights
def realized_vol(r_daily: pd.Series, window: int) -> pd.Series:
    """Annualised std of the last `window` daily returns, sampled at each month-end."""
    rv = r_daily.rolling(window, min_periods=int(0.8 * window)).std() * np.sqrt(TRADING_DAYS)
    return rv.groupby(rv.index.to_period("M")).last()


def target_weights(sigma_hat: pd.Series, target: float, cap: float) -> pd.Series:
    """Equity weight for month t from the volatility known at the end of month t-1 (no look-ahead)."""
    return (target / sigma_hat.shift(1)).clip(lower=0, upper=cap)


# ----------------------------------------------------------------------------- backtest engine
def run_portfolio(w: pd.Series, r_risky: pd.Series, rf: pd.Series,
                  cost: float, borrow_spread: float = 0.01) -> pd.DataFrame:
    """Monthly backtest with drifting weights, turnover and proportional transaction costs."""
    idx = w.dropna().index.intersection(r_risky.dropna().index).intersection(rf.dropna().index)
    w, r, f = w.loc[idx], r_risky.loc[idx], rf.loc[idx]
    gross = w * r + (1 - w) * f - np.maximum(w - 1, 0) * borrow_spread / 12
    w_end = w * (1 + r) / (1 + gross)
    turnover = (w - w_end.shift(1)).abs()
    turnover.iloc[0] = w.iloc[0]  # initial purchase
    net = gross - cost * turnover
    return pd.DataFrame({"weight": w, "gross": gross, "net": net, "turnover": turnover})


def monthly_compound(r_daily: pd.Series) -> pd.Series:
    return (1 + r_daily).groupby(r_daily.index.to_period("M")).prod() - 1


def wealth_index(r: pd.Series) -> pd.Series:
    """Value of 1 starting exactly one month before the first return."""
    w = (1 + r).cumprod()
    return pd.concat([pd.Series([1.0], index=[r.index[0] - 1]), w])


# ----------------------------------------------------------------------------- statistics
def sharpe(r: pd.Series, rf: pd.Series) -> float:
    ex = (r - rf).dropna()
    return 12 * ex.mean() / (np.sqrt(12) * ex.std())


def ann_stats(r: pd.Series, rf: pd.Series, bench: pd.Series, infl: pd.Series | None = None) -> pd.Series:
    """All performance measures for one monthly return series (identical to the notebook)."""
    df = pd.concat([r, rf, bench], axis=1, keys=["r", "rf", "b"]).dropna()
    ex, bex = df["r"] - df["rf"], df["b"] - df["rf"]
    ols = sm.OLS(ex, sm.add_constant(bex.rename("bench"))).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})
    alpha, beta = ols.params["const"], ols.params["bench"]
    resid_sd = ols.resid.std()
    is_bench = ols.rsquared > 0.999  # benchmark / constant mix: alpha t-stat and IR are meaningless
    wealth = (1 + df["r"]).cumprod()
    years = len(df) / 12
    out = {
        "Ann. average return": 12 * df["r"].mean(),
        "Ann. volatility": np.sqrt(12) * df["r"].std(),
        "Sharpe ratio": 12 * ex.mean() / (np.sqrt(12) * ex.std()),
        "Alpha (ann.)": 12 * alpha,
        "Alpha t-stat (Newey-West)": np.nan if is_bench else ols.tvalues["const"],
        "Beta": beta,
        "Information ratio (ann.)": np.nan if is_bench else np.sqrt(12) * alpha / resid_sd,
        "Tracking error vs benchmark (ann.)": np.sqrt(12) * (df["r"] - df["b"]).std(),
        "IR, tracking-error version (ann.)": np.nan if is_bench else
            12 * (df["r"] - df["b"]).mean() / (np.sqrt(12) * (df["r"] - df["b"]).std()),
        "CAGR": wealth.iloc[-1] ** (1 / years) - 1,
        "Max drawdown": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
        "Worst 12 months": np.expm1(np.log1p(df["r"]).rolling(12).sum().min()),
    }
    if infl is not None:
        real = (1 + df["r"]) / (1 + infl.reindex(df.index)) - 1
        out["Real CAGR (CPI-deflated)"] = (1 + real).prod() ** (1 / years) - 1
    out["Months"] = len(df)
    return pd.Series(out)


PCT_ROWS = {"Ann. average return", "Ann. volatility", "Alpha (ann.)", "Tracking error vs benchmark (ann.)",
            "CAGR", "Max drawdown", "Worst 12 months", "Real CAGR (CPI-deflated)",
            "Average equity weight", "Annual turnover", "Annual cost drag"}


def fmt_table(table: pd.DataFrame) -> pd.DataFrame:
    """Display formatting: percentages for return-type rows, 2 decimals otherwise."""
    out = table.astype(object).copy()
    for row in table.index:
        vals = table.loc[row]
        if row in PCT_ROWS:
            out.loc[row] = [f"{v:.2%}" if pd.notna(v) else "-" for v in vals]
        elif row == "Months":
            out.loc[row] = [f"{int(v)}" if pd.notna(v) else "-" for v in vals]
        else:
            out.loc[row] = [f"{v:.2f}" if pd.notna(v) else "-" for v in vals]
    return out


def breakeven_cost(w, r, rf, target_sharpe, grid=np.arange(0, 0.05001, 0.0001)):
    """Smallest one-way cost at which the net Sharpe ratio falls below `target_sharpe`."""
    if sharpe(run_portfolio(w, r, rf, cost=0)["net"], rf) <= target_sharpe:
        return 0.0
    for c in grid:
        if sharpe(run_portfolio(w, r, rf, cost=c)["net"], rf) < target_sharpe:
            return float(c)
    return float("nan")


# ----------------------------------------------------------------------------- simulation
def block_idx(n_obs: int, n_draw: int, block: int, rng: np.random.Generator, size: int = 1) -> np.ndarray:
    """Indices for a moving-block bootstrap: `size` samples of `n_draw` months built from `block`-month blocks."""
    n_blocks = int(np.ceil(n_draw / block))
    starts = rng.integers(0, n_obs - block + 1, size=(size, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(size, -1)[:, :n_draw]


def simulate_paths(returns: np.ndarray, horizon: int, n_paths: int, w0: float, seed: int = 42, block: int = 12):
    """Block-bootstrap wealth paths. `returns` is (months, k): the same months are drawn for all k columns."""
    rng = np.random.default_rng(seed)
    # Match the notebook's RNG state after its 2,000 full-sample Sharpe bootstrap draws.
    block_idx(len(returns), len(returns), 12, rng, size=2000)
    pidx = block_idx(len(returns), horizon, block, rng, size=n_paths)
    return [w0 * np.cumprod(1 + returns[pidx, j], axis=1) for j in range(returns.shape[1])]


def path_mdd(p: np.ndarray, w0: float) -> np.ndarray:
    full = np.hstack([np.full((p.shape[0], 1), w0), p])
    return (full / np.maximum.accumulate(full, axis=1) - 1).min(axis=1)


# ----------------------------------------------------------------------------- one-call pipeline
def build_backtest(r_risky_d: pd.Series, rf_d: pd.Series, *, target: float, window: int, cap: float,
                   cost: float, start: str, end: str, borrow_spread: float = 0.01) -> dict:
    """Run the Steady Equity rule and its two benchmarks from daily data.

    Returns the strategy, the constant mix with the same average equity weight, the buy-and-hold
    benchmark, the risk-free series and the realised-volatility signal.
    """
    r_m, rf_m = monthly_compound(r_risky_d), monthly_compound(rf_d)
    sig = realized_vol(r_risky_d, window)
    w = target_weights(sig, target, cap).loc[start:end]
    bt = run_portfolio(w, r_m, rf_m, cost, borrow_spread)
    wbar = bt["weight"].mean()
    mix = run_portfolio(pd.Series(wbar, index=bt.index), r_m, rf_m, cost, borrow_spread)
    return {"bt": bt, "mix": mix, "wbar": wbar, "bench": r_m.loc[bt.index], "rf": rf_m.loc[bt.index],
            "sigma": sig, "r_m": r_m, "rf_m": rf_m, "w": w}

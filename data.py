"""Data layer: live API retrieval (as in the notebook) with a bundled snapshot as fallback."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

SNAPSHOT = Path(__file__).parent / "data" / "snapshot.parquet"
START = "1926-07-01"
ETF_START = "1993-02-01"


def _to_day_index(idx) -> pd.DatetimeIndex:
    if isinstance(idx, pd.PeriodIndex):
        return idx.to_timestamp()
    return pd.to_datetime(idx.astype(str))


def _to_month_index(idx) -> pd.PeriodIndex:
    if isinstance(idx, pd.PeriodIndex):
        return idx.asfreq("M")
    return pd.to_datetime(idx.astype(str)).to_period("M")


def fetch_live(end: str) -> dict:
    """Download everything through the same APIs as the notebook."""
    import pandas_datareader.data as web
    import yfinance as yf

    # Kenneth R. French Data Library: daily market (Mkt-RF + RF) and T-bill return
    for attempt in range(3):
        try:
            ff = web.DataReader("F-F_Research_Data_Factors_daily", "famafrench", start=START, end=end)[0]
            break
        except Exception:
            time.sleep(3)
    else:
        raise RuntimeError("French Data Library not reachable")
    ff.columns = [str(c).strip() for c in ff.columns]
    ff = ff / 100
    ff.index = _to_day_index(ff.index)
    ff = ff.loc[START:end]

    # FRED via the public CSV endpoint
    fred = []
    for code in ("USREC", "CPIAUCNS"):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0].rename(code)
        fred.append(pd.to_numeric(s, errors="coerce"))
    fred = pd.concat(fred, axis=1).loc["1926-01-01":end]
    fred.index = _to_month_index(fred.index)

    # Yahoo Finance: SPY adjusted close
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    px = None
    for attempt in range(4):
        df = yf.download("SPY", start=ETF_START, end=end_excl, interval="1d", auto_adjust=True, progress=False)
        if df is not None and len(df) > 0:
            px = df["Close"]
            break
        time.sleep(5 * (attempt + 1))
    if px is None:
        raise RuntimeError("Yahoo Finance not reachable")
    if isinstance(px, pd.DataFrame):
        px = px["SPY"] if "SPY" in px.columns else px.iloc[:, 0]
    px.index = pd.to_datetime(px.index)
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)

    return {
        "mkt_d": (ff["Mkt-RF"] + ff["RF"]).rename("MKT"),
        "rf_d": ff["RF"].rename("RF"),
        "spy_px": px.rename("SPY").dropna(),
        "usrec": fred["USREC"],
        "cpi": fred["CPIAUCNS"],
    }


def save_snapshot(d: dict, path: Path = SNAPSHOT) -> None:
    """Persist the daily series to one compact parquet file (fallback when an API is down)."""
    daily = pd.concat([d["mkt_d"], d["rf_d"], d["spy_px"]], axis=1)
    monthly = pd.concat([d["usrec"], d["cpi"]], axis=1)
    monthly.index = monthly.index.to_timestamp()
    daily.index.name = "date"
    monthly.index.name = "date"
    out = pd.concat({"daily": daily, "monthly": monthly}, axis=1)
    out.to_parquet(path)


def load_snapshot(path: Path = SNAPSHOT) -> dict:
    df = pd.read_parquet(path)
    daily, monthly = df["daily"].dropna(how="all"), df["monthly"].dropna(how="all")
    monthly.index = monthly.index.to_period("M")
    return {"mkt_d": daily["MKT"].dropna(), "rf_d": daily["RF"].dropna(), "spy_px": daily["SPY"].dropna(),
            "usrec": monthly["USREC"], "cpi": monthly["CPIAUCNS"]}


def load_data(end: str) -> tuple[dict, str]:
    """Live data first; if any API fails, fall back to the bundled snapshot. Returns (data, source label)."""
    try:
        return fetch_live(end), "live APIs (French Data Library, FRED, Yahoo Finance)"
    except Exception:
        return load_snapshot(), "bundled snapshot (APIs unreachable)"

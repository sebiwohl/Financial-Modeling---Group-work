"""Steady Equity Fund — interactive strategy explorer (2270 Financial Modeling group assignment)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

from data import load_data
from strategy import (ann_stats, breakeven_cost, build_backtest, fmt_table, path_mdd, realized_vol,
                      run_portfolio, sharpe, simulate_paths, target_weights, wealth_index)

C_STRAT, C_MKT, C_MIX, C_GREY = "#2563eb", "#737373", "#a3a3a3", "#8a8a8a"
INK, MUTED, GRID = "#171717", "#525252", "rgba(23,23,23,0.07)"
MONO = "IBM Plex Mono, monospace"
END = "2025-12-31"
DEFAULTS = dict(universe="US index", target=15, window=21, cap=100, cost=10, fee=0.0,
                years=(1927, 2025))

st.set_page_config(page_title="Steady Equity Fund", page_icon=":material/show_chart:", layout="wide")

# One chart style for every figure: light graphite, faint grid, mono figures on the axes.
pio.templates["steady"] = go.layout.Template(layout=dict(
    font=dict(family="IBM Plex Sans, sans-serif", size=13, color=MUTED),
    title=dict(font=dict(size=15, color=INK, weight=500), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[C_STRAT, C_MKT, C_MIX, C_GREY],
    xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", tickfont=dict(family=MONO, size=11)),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, ticks="", tickfont=dict(family=MONO, size=11)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e8e8e8", font=dict(family=MONO, color=INK)),
))
pio.templates.default = "plotly_white+steady"


def card(title: str, caption: str | None = None):
    """Bordered card with a bold title and an optional caption."""
    box = st.container(border=True)
    box.markdown(f"**{title}**")
    if caption:
        box.caption(caption)
    return box


# ------------------------------------------------------------------------------------ data
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading data from the French Data Library, FRED and Yahoo Finance …")
def get_data():
    return load_data(END)


@st.cache_data(show_spinner=False)
def run(universe_etf: bool, target, window, cap, cost, start, end):
    d, _ = get_data()
    r_risky = d["spy_px"].pct_change().dropna() if universe_etf else d["mkt_d"]
    return build_backtest(r_risky, d["rf_d"], target=target, window=window, cap=cap, cost=cost, start=start, end=end)


@st.cache_data(show_spinner=False)
def sharpe_grid(universe_etf, targets, windows, cap, cost, start, end):
    d, _ = get_data()
    r_risky = d["spy_px"].pct_change().dropna() if universe_etf else d["mkt_d"]
    out = pd.DataFrame(index=[f"{w}d" for w in windows], columns=[f"{t:.0%}" for t in targets], dtype=float)
    for win in windows:
        for tv in targets:
            r = build_backtest(r_risky, d["rf_d"], target=tv, window=win, cap=cap, cost=cost, start=start, end=end)
            out.loc[f"{win}d", f"{tv:.0%}"] = sharpe(r["bt"]["net"], r["rf"])
    return out


@st.cache_data(show_spinner=False)
def cost_curve(universe_etf, target, window, cap, start, end, costs):
    d, _ = get_data()
    r_risky = d["spy_px"].pct_change().dropna() if universe_etf else d["mkt_d"]
    r = build_backtest(r_risky, d["rf_d"], target=target, window=window, cap=cap, cost=0, start=start, end=end)
    return [sharpe(run_portfolio(r["w"], r["r_m"], r["rf_m"], c)["net"], r["rf"]) for c in costs]


# ------------------------------------------------------------------------------------ sidebar
def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

data, source = get_data()
# shortcut: Streamlit has no sidebar-width setting, so CSS sets it (default ~300px); recheck after Streamlit upgrades.
st.markdown("<style>section[data-testid='stSidebar']{width:210px !important;min-width:210px !important;"
            "max-width:210px !important}</style>", unsafe_allow_html=True)
with st.sidebar:
    st.caption("Strategy")
    universe = st.segmented_control("Universe", ["US index", "SPY ETF"], required=True, width="stretch",
                                    key="universe", help="Index version: Fama-French US market, long history, no costs in the index. "
                        "ETF version: SPY, the product a client can actually buy. The index starts in 1927, SPY in 1993.")
    etf = universe == "SPY ETF"
    target = st.slider("Target vol. (%)", 5, 30, key="target",
                       help="The fund scales equities so that expected volatility is about this level.") / 100
    window = st.select_slider("Vol. window (days)", [10, 21, 63, 126], key="window",
                              help="Days of daily returns used to estimate realised volatility.")
    cap = st.slider("Max equity (%)", 50, 150, step=10, key="cap",
                    help="100% = no leverage, as in the fund, which never borrows. Values above 100% are shown for "
                    "analysis only: the strategy then borrows at the T-bill rate + 1%.") / 100
    st.caption("Costs")
    cost = st.slider("Trading cost (bps)", 0, 50, key="cost",
                     help="One-way cost per unit of equity traded.") / 1e4
    fee = st.slider("Fee (% p.a.)", 0.0, 1.5, step=0.05, key="fee",
                    help="Deducted monthly from the strategy return. The notebook's headline tables use 0.") / 100
    st.caption("Sample")
    first_year = 1993 if etf else 1927
    if st.session_state["years"][0] < first_year:  # switching to the ETF universe: SPY starts in 1993
        st.session_state["years"] = (first_year, 2025)
    years = st.slider("Period", first_year, 2025, key="years")
    st.button("Reset", on_click=reset, width="stretch", icon=":material/restart_alt:", help="Back to the prospectus settings.")
    st.caption(f"Data: {source}")

start, end = f"{years[0]}-01", f"{years[1]}-12"
if years[1] - years[0] < 3:
    st.warning("Choose a sample of at least 3 years.")
    st.stop()

res = run(etf, target, window, cap, cost, start, end)
bt, mix, bench, rf = res["bt"], res["mix"], res["bench"], res["rf"]
net = bt["net"] - fee / 12
bname = "SPY buy-and-hold" if etf else "US market"
infl = data["cpi"].interpolate().pct_change()

# ------------------------------------------------------------------------------------ header + KPIs
st.title("Steady Equity Fund", icon=":material/monitoring:", anchor=False)
st.caption(f"Volatility-managed US equities · {bt.index[0]} to {bt.index[-1]} · net of {cost * 1e4:.0f} bps costs"
           + (f" and {fee:.2%} fee" if fee else "") + f" · changes vs the {bname}")

s_net = ann_stats(net, rf, bench, infl)
s_b = ann_stats(bench, rf, bench, infl)
c = st.columns(4)
c[0].metric("CAGR", f"{s_net['CAGR']:.2%}", f"{(s_net['CAGR'] - s_b['CAGR']) * 100:+.2f} pp", border=True, height="stretch")
c[1].metric("Volatility", f"{s_net['Ann. volatility']:.2%}", f"{(s_net['Ann. volatility'] - s_b['Ann. volatility']) * 100:+.2f} pp",
            delta_color="inverse", border=True, height="stretch")
c[2].metric("Sharpe ratio", f"{s_net['Sharpe ratio']:.2f}", f"{s_net['Sharpe ratio'] - s_b['Sharpe ratio']:+.2f}", border=True, height="stretch")
c[3].metric("Max drawdown", f"{s_net['Max drawdown']:.1%}", f"{(s_net['Max drawdown'] - s_b['Max drawdown']) * 100:+.1f} pp", border=True, height="stretch")
c = st.columns(4)
c[0].metric("Alpha (ann.)", f"{s_net['Alpha (ann.)']:.2%}", f"t = {s_net['Alpha t-stat (Newey-West)']:.2f}",
            delta_color="off", delta_arrow="off", help="Newey-West t-statistic, 6 lags.", border=True, height="stretch")
c[1].metric("Beta", f"{s_net['Beta']:.2f}", "not annualised", delta_color="off", delta_arrow="off", border=True, height="stretch")
c[2].metric("Information ratio", f"{s_net['Information ratio (ann.)']:.2f}", "alpha / residual vol.",
            delta_color="off", delta_arrow="off", border=True, height="stretch")
c[3].metric("Average equity weight", f"{res['wbar']:.0%}", f"{1 - res['wbar']:.0%} in T-bills on average",
            delta_color="off", delta_arrow="off", border=True, height="stretch")

tabs = st.tabs(["Performance", "How the rule works", "Risk & crises", "Robustness", "10-year simulation", "About"])

# ------------------------------------------------------------------------------------ tab 1: performance
with tabs[0]:
    fig = go.Figure()
    for name, r, col in [(f"Constant mix {res['wbar']:.0%} (net)", mix["net"], C_MIX), (bname, bench, C_MKT),
                         ("Steady Equity (net)", net, C_STRAT)]:
        wi = wealth_index(r)
        fig.add_scatter(x=wi.index.to_timestamp(), y=wi.values, name=name, line=dict(color=col, width=2),
                        hovertemplate="%{x|%b %Y}: $%{y:,.2f}<extra>" + name + "</extra>")
    fig.update_yaxes(type="log", dtick=1, tickprefix="$", title="Value of $1 invested (log scale)")
    fig.update_layout(height=440, hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, traceorder="reversed"), margin=dict(l=10, r=10, t=30, b=10))
    with card("Growth of $1", f"Log scale · net of costs · the fund against the {bname} and a constant mix"):
        st.plotly_chart(fig, width="stretch", alt=f"$1 grows at {s_net['CAGR']:.1%} a year in the fund vs {s_b['CAGR']:.1%} in the {bname}, "
                        f"with lower volatility ({s_net['Ann. volatility']:.1%} vs {s_b['Ann. volatility']:.1%})")

    table = pd.DataFrame({
        "Steady Equity (net)": ann_stats(net, rf, bench, infl),
        "Steady Equity (gross)": ann_stats(bt["gross"], rf, bench, infl),
        f"Constant mix {res['wbar']:.0%} (net)": ann_stats(mix["net"], rf, bench, infl),
        bname: ann_stats(bench, rf, bench, infl),
    })
    table.loc["Average equity weight"] = [res["wbar"]] * 3 + [1.0]
    table.loc["Annual turnover"] = [12 * bt["turnover"].iloc[1:].mean()] * 2 + [12 * mix["turnover"].iloc[1:].mean(), 0.0]
    table.loc["Annual cost drag"] = [12 * (bt["gross"] - bt["net"]).mean()] * 2 + [12 * (mix["gross"] - mix["net"]).mean(), 0.0]
    with card("Performance measures"):
        st.dataframe(fmt_table(table), width="stretch", alt="Performance measures for the fund and its benchmarks")
        st.caption(f"Alpha, beta and information ratio are measured against the {bname}. Alpha is annualised; **beta is not**. "
                   "t-statistics use Newey-West standard errors (6 lags). The constant mix holds the strategy's average "
                   "equity weight every month: it answers whether timing adds value or the fund just holds less equity. "
                   "Its weight is the strategy's average over the whole sample, so this benchmark uses hindsight; "
                   "the strategy itself only uses information available at the time.")

    sr_s, sr_b, sr_m = s_net["Sharpe ratio"], s_b["Sharpe ratio"], table.iloc[:, 2]["Sharpe ratio"]
    t_alpha = s_net["Alpha t-stat (Newey-West)"]
    beta_s, ir_s = s_net["Beta"], s_net["Information ratio (ann.)"]
    card("What this means").markdown(
        f"- **Risk-adjusted return:** Sharpe ratio {sr_s:.2f} vs {sr_b:.2f} for the {bname} "
        f"and {sr_m:.2f} for a constant mix with the same average equity weight. "
        + ("Timing the equity weight added value beyond simply holding less equity." if sr_s > sr_m + 0.005 else
           "Most of the benefit comes from holding less equity, not from the timing itself.") + "\n"
        f"- **Cost of safety:** CAGR is {abs(s_net['CAGR'] - s_b['CAGR']) * 100:.2f} pp "
        f"{'below' if s_net['CAGR'] < s_b['CAGR'] else 'above'} the benchmark, with volatility "
        f"{s_net['Ann. volatility']:.1%} instead of {s_b['Ann. volatility']:.1%} (beta {s_net['Beta']:.2f}).\n"
        f"- **Downside:** worst peak-to-trough loss {s_net['Max drawdown']:.1%} vs {s_b['Max drawdown']:.1%}; "
        f"worst 12 months {s_net['Worst 12 months']:.1%} vs {s_b['Worst 12 months']:.1%}.\n"
        f"- **Alpha:** {s_net['Alpha (ann.)']:.2%} a year (t = {t_alpha:.2f}) — "
        + ("statistically significant at the 5% level." if abs(t_alpha) > 1.96 else
           "not statistically distinguishable from zero at the 5% level.") + "\n"
        f"- **Beta:** {beta_s:.2f} — a 10% move of the {bname} moved the fund by about {10 * beta_s:.1f}% on average "
        "(beta is not annualised). The fund carries less market risk, most of all in turbulent months.\n"
        f"- **Information ratio:** {ir_s:.2f} — each percentage point of risk not explained by the market earned "
        f"{abs(ir_s):.2f} points of alpha a year"
        + (" (negative: this extra risk was not rewarded)." if ir_s < 0 else
           ", a modest but positive reward." if ir_s < 0.5 else ", a strong reward.") + "\n"
        f"- **Implementation:** annual turnover {12 * bt['turnover'].iloc[1:].mean():.0%}, costing "
        f"{12 * (bt['gross'] - bt['net']).mean():.2%} a year at {cost * 1e4:.0f} bps."
    )

# ------------------------------------------------------------------------------------ tab 2: the rule
with tabs[1]:
    st.markdown(
        r"""**The rule (rebalanced every month-end).** Estimate the market's realised volatility $\hat\sigma$ from the last
`window` daily returns, annualised with $\sqrt{252}$. Next month the fund holds
$w=\min(\sigma^*/\hat\sigma,\,w^{max})$ in equities and the rest in 1-month T-bills. Calm markets → fully invested;
turbulent markets → the fund moves into cash. Only information known at the previous month-end is used (`.shift(1)`),
so there is **no look-ahead bias**.""")
    sig_last = res["sigma"].iloc[-1]
    w_next = float(np.clip(target / sig_last, 0, cap))
    k = st.columns(3)
    k[0].metric(f"Realised volatility, {res['sigma'].index[-1]}", f"{sig_last:.1%}", border=True, height="stretch")
    k[1].metric("Target volatility", f"{target:.0%}", border=True, height="stretch")
    k[2].metric(f"Equity weight for {res['sigma'].index[-1] + 1}", f"{w_next:.0%}", f"{1 - w_next:.0%} in T-bills", delta_color="off", delta_arrow="off",
                border=True, height="stretch")

    rec = data["usrec"].reindex(bt.index).fillna(0)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Market volatility, prior month", "Equity weight"))
    t = bt.index.to_timestamp()
    fig.add_scatter(x=t, y=res["sigma"].shift(1).reindex(bt.index).values, name="Realised volatility",
                    line=dict(color=C_MKT, width=1), row=1, col=1)
    fig.add_hline(y=target, line_dash="dash", line_color=MUTED, row=1, col=1,
                  annotation_text=f"target {target:.0%}", annotation_position="top left")
    fig.add_scatter(x=t, y=bt["weight"].values, name="Equity weight", line=dict(color=C_STRAT, width=1), row=2, col=1)
    on = rec.values > 0.5
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            for r_ in (1, 2):
                fig.add_vrect(x0=t[i], x1=t[j] + pd.offsets.MonthEnd(0), fillcolor=C_GREY, opacity=0.15,
                              line_width=0, layer="below", row=r_, col=1)
            i = j + 1
        else:
            i += 1
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0, max(1.05, cap + 0.05)], row=2, col=1)
    fig.update_layout(height=520, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
    with card("Volatility signal and equity weight",
              "Grey bands: NBER recessions. The fund de-risks in the crises of 1929–32, 1987, 2000–02, 2008 and 2020"):
        st.plotly_chart(fig, width="stretch", alt="Market volatility against the target, and the fund's equity weight over time")
    c1, c2, c3 = st.columns(3)
    c1.metric("Average equity weight", f"{res['wbar']:.0%}", border=True, height="stretch")
    c2.metric("Months fully invested" if cap <= 1 else f"Months at the {cap:.0%} cap",
              f"{(bt['weight'] >= cap - 1e-9).mean():.0%}", border=True, height="stretch")
    c3.metric("Months with a trade > 5% of portfolio", f"{(bt['turnover'].iloc[1:] > 0.05).mean():.0%}",
              border=True, height="stretch")

# ------------------------------------------------------------------------------------ tab 3: risk
with tabs[2]:
    fig = go.Figure()
    for name, r, col in [(bname, bench, C_MKT), ("Steady Equity (net)", net, C_STRAT)]:
        wi = wealth_index(r)
        dd = wi / wi.cummax() - 1
        fig.add_scatter(x=dd.index.to_timestamp(), y=dd.values, name=f"{name} (max {dd.min():.0%})",
                        line=dict(color=col, width=1.2), fill="tozeroy" if col == C_STRAT else None,
                        fillcolor="rgba(37,99,235,0.12)")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=340, hovermode="x unified",
                      legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
    with card("Drawdown from previous peak", "How far each portfolio sat below its last high"):
        st.plotly_chart(fig, width="stretch", alt=f"Worst drawdown {s_net['Max drawdown']:.0%} for the fund vs {s_b['Max drawdown']:.0%} for the {bname}")

    ex_s, ex_m = net - rf, bench - rf
    if len(ex_s) > 72:
        rb = ex_s.rolling(60).cov(ex_m) / ex_m.rolling(60).var()
        ra = 12 * (ex_s.rolling(60).mean() - rb * ex_m.rolling(60).mean())
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Rolling 60-month beta", "Rolling 60-month alpha (p.a.)"))
        fig.add_scatter(x=rb.index.to_timestamp(), y=rb.values, line=dict(color=C_STRAT, width=1.3), row=1, col=1)
        fig.add_hline(y=1, line_dash="dash", line_color=C_GREY, row=1, col=1)
        fig.add_scatter(x=ra.index.to_timestamp(), y=ra.values, line=dict(color=C_STRAT, width=1.3), row=2, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color=C_GREY, row=2, col=1)
        fig.update_yaxes(tickformat=".0%", row=2, col=1)
        fig.update_layout(height=440, showlegend=False, margin=dict(l=10, r=10, t=30, b=10))
        with card("Rolling beta and alpha", f"60-month windows against the {bname}"):
            st.plotly_chart(fig, width="stretch", alt="Rolling 60-month beta and alpha of the fund")

    crises = {"Great Depression": ("1929-09", "1932-06"), "Black Monday 1987": ("1987-10", "1987-11"),
              "Dot-com bust": ("2000-09", "2002-09"), "Global financial crisis": ("2007-11", "2009-02"),
              "COVID crash": ("2020-02", "2020-03"), "COVID rebound": ("2020-04", "2020-12"),
              "2022 inflation shock": ("2022-01", "2022-09")}
    rows = []
    for name, (a, b) in crises.items():
        if pd.Period(a, "M") < bt.index[0] or pd.Period(b, "M") > bt.index[-1]:
            continue
        rows.append({"Episode": name, "Period": f"{a} to {b}",
                     bname: f"{(1 + bench.loc[a:b]).prod() - 1:.1%}",
                     "Steady Equity (net)": f"{(1 + net.loc[a:b]).prod() - 1:.1%}",
                     "Avg equity weight": f"{bt.loc[a:b, 'weight'].mean():.0%}"})
    if rows:
        with card("Crisis episodes", "Total return over each episode"):
            st.dataframe(pd.DataFrame(rows).set_index("Episode"), width="stretch", alt="Returns in past crises")
            st.caption("The rule cushions slow-building crashes (1929–32, 2000–02, 2008) but cannot avoid sudden ones "
                       "(1987, Feb 2020) and misses part of fast rebounds.")
    else:
        st.info("No crisis episode lies fully inside the selected sample period.")

# ------------------------------------------------------------------------------------ tab 4: robustness
with tabs[3]:
    st.markdown("Is the result an accident of one parameter choice? Each cell is the **net Sharpe ratio** over the selected "
                "sample, using your current cap and cost settings.")
    targets = (0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25)
    windows = (10, 21, 63, 126)
    heat = sharpe_grid(etf, targets, windows, cap, cost, start, end)
    fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, colorscale=[[0, "#ffffff"], [1, "#c4c4c4"]], zmin=heat.values.min() - 0.02, showscale=False,
                               text=np.round(heat.values, 2), texttemplate="%{text:.2f}", textfont=dict(family=MONO, color=INK), hovertemplate="target %{x}, window %{y}: %{z:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="Target volatility", yaxis_title="Estimation window", height=360,
                      xaxis_type="category", yaxis_type="category", yaxis_autorange="reversed",
                      margin=dict(l=10, r=10, t=10, b=10))
    cur = (f"{target:.0%}", f"{window}d")
    if cur[0] in heat.columns and cur[1] in heat.index:
        cx, cy = heat.columns.get_loc(cur[0]), heat.index.get_loc(cur[1])
        fig.add_shape(type="rect", x0=cx - 0.5, x1=cx + 0.5, y0=cy - 0.5, y1=cy + 0.5, line=dict(color=C_STRAT, width=2))
    n_above = int((heat.values > s_b["Sharpe ratio"]).sum())
    with card("Net Sharpe ratio by target volatility and window",
              f"{n_above} of {heat.size} combinations beat the {bname}'s {s_b['Sharpe ratio']:.2f}. "
              "Blue outline: your current settings, when they are on the grid"):
        st.plotly_chart(fig, width="stretch", alt="Heatmap of the net Sharpe ratio across target volatilities and windows")

    costs = tuple(np.arange(0, 0.0101, 0.0005))
    sr_c = cost_curve(etf, target, window, cap, start, end, costs)
    fig = go.Figure()
    fig.add_scatter(x=[c_ * 1e4 for c_ in costs], y=sr_c, name="Steady Equity", line=dict(color=C_STRAT, width=2))
    fig.add_hline(y=s_b["Sharpe ratio"], line_dash="dash", line_color=C_MKT, annotation_text=bname)
    fig.add_vline(x=cost * 1e4, line_dash="dot", line_color=C_GREY, annotation_text="your setting")
    fig.update_layout(xaxis_title="Cost (bps)", yaxis_title="Sharpe ratio",
                      height=320, margin=dict(l=10, r=10, t=20, b=10))
    be = breakeven_cost(res["w"], res["r_m"], res["rf_m"], s_b["Sharpe ratio"])
    with card("Net Sharpe ratio vs one-way transaction cost",
              "Break-even cost, where the fund's Sharpe ratio falls to the benchmark's: " +
              ("the fund is below the benchmark even before costs" if be == 0 else
               "above 500 bps" if np.isnan(be) else f"{be * 1e4:.0f} bps one-way")):
        st.plotly_chart(fig, width="stretch", alt="Net Sharpe ratio falling as transaction costs rise")

# ------------------------------------------------------------------------------------ tab 5: simulation
with tabs[4]:
    st.markdown("A block bootstrap resamples **12-month blocks of actual history** (same months for strategy and benchmark), "
                "keeping crashes, fat tails and volatility clustering. It is a resampling of the past, not a forecast.")
    sc = st.columns(3, vertical_alignment="bottom")
    w0 = sc[0].number_input("Initial investment ($)", 1_000, 10_000_000, 100_000, step=10_000)
    horizon = sc[1].slider("Horizon (years)", 3, 30, 10)
    n_paths = sc[2].select_slider("Simulated paths", [1_000, 5_000, 10_000], value=10_000)
    R = pd.DataFrame({"s": net, "m": bench}).values
    ps, pm = simulate_paths(R, horizon * 12, n_paths, w0)

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Steady Equity (net)", bname))
    yrs = np.arange(1, horizon * 12 + 1) / 12
    for j, (p, col, fill) in enumerate([(ps, C_STRAT, "rgba(37,99,235,"), (pm, C_MKT, "rgba(115,115,115,")], start=1):
        q = np.percentile(p, [5, 25, 50, 75, 95], axis=0)
        for lo, hi, a in [(0, 4, 0.15), (1, 3, 0.30)]:
            fig.add_scatter(x=np.r_[yrs, yrs[::-1]], y=np.r_[q[hi], q[lo][::-1]], fill="toself", fillcolor=f"{fill}{a})",
                            line=dict(width=0), hoverinfo="skip", showlegend=False, row=1, col=j)
        fig.add_scatter(x=yrs, y=q[2], line=dict(color=col, width=2), name="Median", showlegend=False, row=1, col=j)
        fig.add_hline(y=w0, line_dash="dash", line_color=MUTED, row=1, col=j)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title="Years")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10))
    with card(f"Simulated wealth of ${w0:,.0f}", "Bands: 5th–95th and 25th–75th percentiles. Line: median"):
        st.plotly_chart(fig, width="stretch", alt="Simulated wealth paths for the fund and the benchmark")

    def summ(p):
        term, mdd = p[:, -1], path_mdd(p, w0)
        q = np.percentile(term, [5, 25, 50, 75, 95])
        return [f"${v:,.0f}" for v in q] + [f"{(term < w0).mean():.1%}", f"{np.median(mdd):.1%}", f"{(mdd < -0.30).mean():.1%}"]
    idx = ["5th percentile", "25th percentile", "Median", "75th percentile", "95th percentile",
           f"Probability of a loss after {horizon} years", "Median worst drawdown along the path",
           "Probability of a drawdown worse than -30%"]
    with card(f"Outcomes after {horizon} years"):
        st.dataframe(pd.DataFrame({"Steady Equity (net)": summ(ps), bname: summ(pm)}, index=idx), width="stretch",
                     alt="Simulated outcomes for the fund and the benchmark")

# ------------------------------------------------------------------------------------ tab 6: about
with tabs[5]:
    a, b = st.columns([3, 2])
    with a:
        st.markdown(
            """### The fund
**Steady Equity Fund** is a volatility-managed US equity portfolio for private investors aged roughly 45–65,
advised by wealth managers and private banks, who want stock-market growth with smaller losses in crises. The only decision is how much to hold in equities: more when markets are calm,
less when they are turbulent. The rest sits in 1-month US T-bills.

### Data (all via APIs, as in the notebook)
| Series | Source |
|---|---|
| US market return and T-bill (daily, 1926–2025) | Kenneth R. French Data Library, `pandas_datareader` |
| SPY adjusted close (daily, 1993–2025) | Yahoo Finance, `yfinance` |
| NBER recession indicator, CPI (monthly) | FRED CSV endpoint |

### Main limitations
- **Backtest, not a promise:** past results; the Great Depression and WWII dominate the long sample.
- **Alpha is modest and partly explained by factors:** once the Fama-French five factors and momentum are added in the
  notebook, alpha is statistically zero; the benefit is mostly lower risk.
- **Trading:** the signal is measured at the month-end close and traded at that close; a one-day delay changes little (notebook Table 9b).
- **Concentration:** one market, one cash asset. No diversification across countries or bonds.
- **Survivorship:** no bias at stock level — the French index includes stocks that were later delisted, and the fund
  holds the whole index. It exists at country level: the US had an exceptional century that an investor in 1927 could not know about.
- **Taxes and slippage** beyond the cost assumption are ignored.""")
    with b:
        st.markdown(
            """### Group
| Name | Student number |
|---|---|
| Ben Joris Schroeder | 79769 |
| Jakob Koenig Fraschetti | 78779 |
| Julius Veith | 78867 |
| Silas Constantin Krapp | 78949 |
| Sebastian Wohlkönig | 74764 |

Source: [github.com/sebiwohl/Financial-Modeling---Group-work](https://github.com/sebiwohl/Financial-Modeling---Group-work)""")

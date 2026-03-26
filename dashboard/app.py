"""
dashboard/app.py
================
CommodityAlpha — Streamlit Dashboard

Entry point for the interactive dashboard. Imports all pipeline modules
and wires them together with Streamlit controls.

Run with:
    streamlit run dashboard/app.py

(Run from the project root directory so relative imports resolve correctly.)
"""

import sys
import os

# Allow imports from the project root (when run as: streamlit run dashboard/app.py)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

# ── Project modules ──────────────────────────────────────────────────────────
from data.generate_data  import generate_universe, generate_all_data
from factors.value       import compute_value_factor
from factors.momentum    import compute_momentum_factor
from factors.carry       import compute_carry_factor
from engine.scorer       import build_composite_scores
from engine.backtest     import run_backtest
from utils.metrics       import (
    compute_metrics,
    compute_drawdown_series,
    compute_rolling_sharpe,
    compare_metrics,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "CommodityAlpha",
    page_icon   = "⚡",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  — dark industrial theme, IBM Plex Mono typography
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"]          { font-family: 'IBM Plex Sans', sans-serif; }
.stApp                              { background-color: #0d0f14; color: #c8cdd8; }
[data-testid="stSidebar"]           { background-color: #111318; border-right: 1px solid #1e2230; }

.metric-card   { background:#161a24; border:1px solid #1e2230; border-radius:8px; padding:18px 20px; margin-bottom:4px; }
.metric-label  { font-family:'IBM Plex Mono',monospace; font-size:10px; letter-spacing:.12em; color:#5a6480; text-transform:uppercase; margin-bottom:6px; }
.metric-value  { font-family:'IBM Plex Mono',monospace; font-size:26px; font-weight:500; color:#e8ecf4; line-height:1; }
.metric-delta-pos { color:#3dd68c; font-size:12px; margin-top:4px; }
.metric-delta-neg { color:#f56565; font-size:12px; margin-top:4px; }

.section-header { font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:.14em;
                  color:#3b82f6; text-transform:uppercase; margin:24px 0 12px 0;
                  padding-bottom:6px; border-bottom:1px solid #1e2230; }
.page-title    { font-family:'IBM Plex Mono',monospace; font-size:22px; font-weight:500; color:#e8ecf4; }
.page-subtitle { font-size:13px; color:#5a6480; margin-top:2px; font-weight:300; }

.stTabs [data-baseweb="tab-list"]   { background:transparent; border-bottom:1px solid #1e2230; }
.stTabs [data-baseweb="tab"]        { font-family:'IBM Plex Mono',monospace; font-size:11px;
                                       letter-spacing:.08em; color:#5a6480; padding:10px 18px;
                                       background:transparent; border:none; text-transform:uppercase; }
.stTabs [aria-selected="true"]      { color:#3b82f6 !important; border-bottom:2px solid #3b82f6 !important;
                                       background:transparent !important; }
.stSlider label                     { font-size:12px; color:#8892a4; }
hr                                  { border-color:#1e2230; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY BASE THEME
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_BASE = dict(
    paper_bgcolor = "#161a24",
    plot_bgcolor  = "#161a24",
    font          = dict(family="IBM Plex Mono, monospace", color="#8892a4", size=11),
    xaxis         = dict(gridcolor="#1e2230", linecolor="#1e2230", tickcolor="#1e2230", zeroline=False),
    yaxis         = dict(gridcolor="#1e2230", linecolor="#1e2230", tickcolor="#1e2230", zeroline=False),
    margin        = dict(l=16, r=16, t=40, b=16),
    legend        = dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=10)),
    hoverlabel    = dict(bgcolor="#1e2230", bordercolor="#2d3348", font_family="IBM Plex Mono, monospace"),
)

C_BLUE   = "#3b82f6"
C_GREEN  = "#3dd68c"
C_AMBER  = "#f59e0b"
C_CORAL  = "#f56565"
C_PURPLE = "#a78bfa"
C_MUTED  = "#2d3348"

Q_COLORS = {1: C_GREEN, 2: C_BLUE, 3: C_AMBER, 4: "#e2763b", 5: C_CORAL}


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown('<div class="page-title">⚡ CommodityAlpha</div>', unsafe_allow_html=True)
        st.markdown('<div class="page-subtitle">Multi-factor equity model</div>', unsafe_allow_html=True)
        st.markdown("---")

        # Factor weights
        st.markdown('<div class="section-header">Factor Weights</div>', unsafe_allow_html=True)
        st.caption("Weights are normalised automatically to sum to 1.0")
        w_value    = st.slider("Value",    0.0, 1.0, 0.33, 0.01, key="w_value")
        w_momentum = st.slider("Momentum", 0.0, 1.0, 0.33, 0.01, key="w_momentum")
        w_carry    = st.slider("Carry",    0.0, 1.0, 0.34, 0.01, key="w_carry")

        # Universe filters
        st.markdown('<div class="section-header">Universe</div>', unsafe_allow_html=True)
        exchange = st.selectbox("Exchange", ["All", "JSE", "US"])
        sector   = st.selectbox("Sector", [
            "All", "Oil & Gas", "Gold", "Diversified Mining",
            "Platinum/PGMs", "Coal", "Energy",
        ])

        # Portfolio settings
        st.markdown('<div class="section-header">Portfolio</div>', unsafe_allow_html=True)
        port_choice = st.radio("Portfolio Type", ["Long Only (Q1)", "Long-Short (Q1 − Q5)"])
        tc_bps      = st.slider("Transaction Cost (bps)", 0, 50, 20, 5)

        # Date range
        st.markdown('<div class="section-header">Date Range</div>', unsafe_allow_html=True)
        start_year = st.selectbox("Start Year", [2018, 2019, 2020, 2021], index=0)
        end_year   = st.selectbox("End Year",   [2022, 2023, 2024], index=2)

    return {
        "w_value":    w_value,
        "w_momentum": w_momentum,
        "w_carry":    w_carry,
        "exchange":   exchange,
        "sector":     sector,
        "port_type":  "long_only" if "Long Only" in port_choice else "long_short",
        "tc_bps":     tc_bps,
        "start_year": start_year,
        "end_year":   end_year,
    }


# ─────────────────────────────────────────────────────────────────────────────
# METRIC TILE HTML helper
# ─────────────────────────────────────────────────────────────────────────────

def tile(label: str, value: str, delta: str = "", positive: bool = True) -> str:
    delta_class = "metric-delta-pos" if positive else "metric-delta-neg"
    delta_html  = f'<div class="{delta_class}">{delta}</div>' if delta else ""
    return (
        f'<div class="metric-card">'
        f'  <div class="metric-label">{label}</div>'
        f'  <div class="metric-value">{value}</div>'
        f'  {delta_html}'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# CHART BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def chart_cumulative_nav(port_ret: pd.Series, bench_ret: pd.Series) -> go.Figure:
    """Cumulative NAV of portfolio vs benchmark (base = 100)."""
    port_cum  = (1 + port_ret).cumprod()  * 100
    bench_cum = (1 + bench_ret).cumprod() * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=port_cum.index, y=port_cum.values,
        name="Portfolio",
        line=dict(color=C_BLUE, width=2.5),
        hovertemplate="%{x|%b %Y} — NAV: %{y:.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=bench_cum.index, y=bench_cum.values,
        name="Benchmark (equal-weight)",
        line=dict(color=C_MUTED, width=1.5, dash="dot"),
        hovertemplate="%{x|%b %Y} — NAV: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Cumulative NAV  (Base = 100)", font=dict(size=12, color="#5a6480")),
    )
    return fig


def chart_drawdown(port_ret: pd.Series) -> go.Figure:
    """Underwater drawdown curve."""
    dd = compute_drawdown_series(port_ret) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values,
        fill="tozeroy",
        fillcolor="rgba(245,101,101,0.12)",
        line=dict(color=C_CORAL, width=1.5),
        name="Drawdown",
        hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Portfolio Drawdown (%)", font=dict(size=12, color="#5a6480")),
        yaxis_ticksuffix="%",
    )
    return fig


def chart_rolling_sharpe(port_ret: pd.Series, window: int = 12) -> go.Figure:
    """Rolling annualised Sharpe ratio."""
    rs = compute_rolling_sharpe(port_ret, window=window).dropna()
    fig = go.Figure()
    fig.add_hline(y=0, line_color="#2d3348", line_width=1)
    fig.add_hline(y=1, line_color=C_GREEN, line_dash="dot", line_width=0.8, opacity=0.4)
    fig.add_trace(go.Scatter(
        x=rs.index, y=rs.values,
        line=dict(color=C_PURPLE, width=2),
        name=f"Rolling {window}m Sharpe",
        hovertemplate="%{x|%b %Y}: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text=f"Rolling {window}-Month Sharpe Ratio", font=dict(size=12, color="#5a6480")),
    )
    return fig


def chart_ic_bars(ic_series: pd.Series) -> go.Figure:
    """Monthly IC bar chart with mean IC line."""
    colors = [C_GREEN if v >= 0 else C_CORAL for v in ic_series.values]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ic_series.index, y=ic_series.values,
        marker_color=colors,
        name="IC",
        hovertemplate="%{x|%b %Y}: %{y:.3f}<extra></extra>",
    ))
    mean_ic = ic_series.mean()
    fig.add_hline(
        y=mean_ic,
        line_color=C_AMBER, line_dash="dash", line_width=1,
        annotation_text=f"Mean IC = {mean_ic:.3f}",
        annotation_font_color=C_AMBER, annotation_font_size=10,
    )
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Monthly Information Coefficient (IC)", font=dict(size=12, color="#5a6480")),
        bargap=0.15,
    )
    return fig


def chart_quintile_returns(quintile_df: pd.DataFrame) -> go.Figure:
    """Bar chart of annualised return per quintile — key factor monotonicity plot."""
    if quintile_df.empty:
        return go.Figure()
    df = quintile_df.sort_values("quintile")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Q{q}" for q in df["quintile"]],
        y=df["ann_return"].values * 100,
        marker_color=[Q_COLORS.get(q, C_MUTED) for q in df["quintile"]],
        hovertemplate="Q%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Annualised Return by Quintile  (Q1 = top-scored stocks)", font=dict(size=12, color="#5a6480")),
        yaxis_ticksuffix="%",
    )
    return fig


def chart_factor_scores(scores_latest: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart — composite alpha scores for all stocks, coloured by quintile."""
    df = scores_latest.sort_values("composite_score", ascending=True).tail(40)
    bar_colors = [Q_COLORS.get(int(q), C_MUTED) for q in df["quintile"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["ticker"],
        x=df["composite_score"],
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="#161a24",
        plot_bgcolor="#161a24",
        font=dict(family="IBM Plex Mono, monospace", color="#8892a4", size=11),
        xaxis=dict(gridcolor="#1e2230", linecolor="#1e2230", tickcolor="#1e2230",
                   zeroline=False, title="Z-score"),
        yaxis=dict(gridcolor="#1e2230", linecolor="#1e2230", tickcolor="#1e2230",
                   zeroline=False),
        title=dict(text="Composite Alpha Score  (latest rebalance)",
                   font=dict(size=12, color="#5a6480")),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor="#1e2230", bordercolor="#2d3348",
                        font_family="IBM Plex Mono, monospace"),
        height=700,
        margin=dict(l=80, r=16, t=40, b=16),
    )
    return fig


def chart_factor_correlation(scores_all: pd.DataFrame) -> go.Figure:
    """Heatmap of pairwise factor score correlations."""
    corr   = scores_all[["value_score", "momentum_score", "carry_score"]].corr()
    labels = ["Value", "Momentum", "Carry"]
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels, y=labels,
        colorscale=[[0, C_CORAL], [0.5, "#161a24"], [1, C_GREEN]],
        zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        textfont=dict(size=13),
        hovertemplate="Correlation: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Factor Correlation Matrix", font=dict(size=12, color="#5a6480")),
        height=280,
    )
    return fig


def chart_return_distribution(port_ret: pd.Series, bench_ret: pd.Series) -> go.Figure:
    """Monthly return histogram: portfolio vs benchmark."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=port_ret.values * 100,
        nbinsx=30,
        marker_color=C_BLUE,
        opacity=0.8,
        name="Portfolio",
        hovertemplate="%{x:.1f}%: %{y} months<extra></extra>",
    ))
    fig.add_trace(go.Histogram(
        x=bench_ret.values * 100,
        nbinsx=30,
        marker_color=C_MUTED,
        opacity=0.6,
        name="Benchmark",
        hovertemplate="%{x:.1f}%: %{y} months<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Monthly Return Distribution", font=dict(size=12, color="#5a6480")),
        xaxis_ticksuffix="%",
        barmode="overlay",
    )
    return fig


def chart_turnover(turnover: pd.Series) -> go.Figure:
    """Monthly turnover bar chart."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=turnover.index, y=turnover.values * 100,
        marker_color=C_AMBER, opacity=0.8,
        name="Turnover",
        hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>",
    ))
    fig.add_hline(
        y=turnover.mean() * 100,
        line_color=C_BLUE, line_dash="dash", line_width=1,
        annotation_text=f"Avg: {turnover.mean()*100:.0f}%",
        annotation_font_color=C_BLUE, annotation_font_size=10,
    )
    fig.update_layout(
        **PLOTLY_BASE,
        title=dict(text="Monthly Portfolio Turnover (%)", font=dict(size=12, color="#5a6480")),
        yaxis_ticksuffix="%",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── 1. Sidebar ────────────────────────────────────────────────────────
    params = render_sidebar()

    # ── 2. Load & filter data (cached) ───────────────────────────────────
    @st.cache_data(show_spinner=False)
    def load_base_data():
        universe = generate_universe()
        prices, fundamentals, carry = generate_all_data(universe)
        return universe, prices, fundamentals, carry

    with st.spinner("Loading data..."):
        universe, prices_all, fund_all, carry_all = load_base_data()

    # Apply universe filters
    univ = universe.copy()
    if params["exchange"] != "All":
        univ = univ[univ["exchange"] == params["exchange"]]
    if params["sector"] != "All":
        univ = univ[univ["sector"] == params["sector"]]

    tickers = univ["ticker"].tolist()

    if len(tickers) < 5:
        st.warning("Too few stocks in the filtered universe — please broaden your filters.")
        return

    # Apply date range
    start_dt = pd.Timestamp(f"{params['start_year']}-01-01")
    end_dt   = pd.Timestamp(f"{params['end_year']}-12-31")

    prices = prices_all[tickers].loc[start_dt:end_dt]
    fund   = fund_all[fund_all["ticker"].isin(tickers)]
    fund   = fund[(fund["date"] >= start_dt) & (fund["date"] <= end_dt)]
    carry  = carry_all[carry_all["ticker"].isin(tickers)]
    carry  = carry[(carry["date"] >= start_dt) & (carry["date"] <= end_dt)]

    # ── 3. Compute factor scores ──────────────────────────────────────────
    @st.cache_data(show_spinner=False)
    def compute_scores(tickers_key, start_str, end_str, wv, wm, wc):
        """Cached factor computation — re-runs only when inputs change."""
        tickers_list = tickers_key
        p = prices_all[list(tickers_list)].loc[start_str:end_str]
        f = fund_all[fund_all["ticker"].isin(tickers_list)]
        f = f[(f["date"] >= start_str) & (f["date"] <= end_str)]
        c = carry_all[carry_all["ticker"].isin(tickers_list)]
        c = c[(c["date"] >= start_str) & (c["date"] <= end_str)]

        val_df  = compute_value_factor(f)
        mom_df  = compute_momentum_factor(p)
        car_df  = compute_carry_factor(c)
        return build_composite_scores(val_df, mom_df, car_df,
                                      w_value=wv, w_momentum=wm, w_carry=wc)

    with st.spinner("Computing factor scores..."):
        scores = compute_scores(
            tuple(tickers), start_dt, end_dt,
            params["w_value"], params["w_momentum"], params["w_carry"],
        )

    # ── 4. Run backtest ───────────────────────────────────────────────────
    @st.cache_data(show_spinner=False)
    def cached_backtest(tickers_key, start_str, end_str, wv, wm, wc, ptype, tc):
        sc = compute_scores(tickers_key, start_str, end_str, wv, wm, wc)
        p  = prices_all[list(tickers_key)].loc[start_str:end_str]
        return run_backtest(sc, p, portfolio_type=ptype, transaction_cost_bps=tc)

    with st.spinner("Running backtest..."):
        results = cached_backtest(
            tuple(tickers), start_dt, end_dt,
            params["w_value"], params["w_momentum"], params["w_carry"],
            params["port_type"], params["tc_bps"],
        )

    port_ret  = results["returns"]
    bench_ret = results["benchmark"]
    ic_series = results["ic_series"]
    holdings  = results["holdings"]
    q_returns = results["quintile_returns"]

    if len(port_ret) < 3:
        st.error("Not enough data — try widening the date range.")
        return

    # ── 5. Metrics ────────────────────────────────────────────────────────
    pm = compute_metrics(port_ret)
    bm = compute_metrics(bench_ret)

    # ── PAGE HEADER ───────────────────────────────────────────────────────
    col_h1, col_h2 = st.columns([6, 1])
    with col_h1:
        st.markdown('<div class="page-title">CommodityAlpha Dashboard</div>', unsafe_allow_html=True)
        exch_label   = params["exchange"]
        sector_label = params["sector"]
        port_label   = "Long Only" if params["port_type"] == "long_only" else "Long-Short"
        st.markdown(
            f'<div class="page-subtitle">'
            f'{len(tickers)} stocks · {exch_label} · {sector_label} · '
            f'{params["start_year"]}–{params["end_year"]} · {port_label}</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        st.markdown(
            f'<div style="text-align:right;margin-top:12px;font-family:IBM Plex Mono,monospace;'
            f'font-size:10px;color:#3b82f6;letter-spacing:.1em">{port_label.upper()}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── METRIC TILES ──────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    tiles = [
        (c1, "Annualised Return",
         f"{pm['ann_return']*100:.1f}%", f"Bench: {bm['ann_return']*100:.1f}%",
         pm["ann_return"] > bm["ann_return"]),
        (c2, "Sharpe Ratio",
         f"{pm['sharpe']:.2f}", f"Bench: {bm['sharpe']:.2f}",
         pm["sharpe"] > bm["sharpe"]),
        (c3, "Max Drawdown",
         f"{pm['max_dd']*100:.1f}%", f"Bench: {bm['max_dd']*100:.1f}%",
         abs(pm["max_dd"]) < abs(bm["max_dd"])),
        (c4, "Mean IC",
         f"{ic_series.mean():.3f}", "IC > 0.05 = strong",
         ic_series.mean() > 0.03),
        (c5, "Win Rate",
         f"{pm['win_rate']*100:.0f}%", f"Months: {pm['n_periods']}",
         pm["win_rate"] > 0.5),
        (c6, "Calmar Ratio",
         f"{pm['calmar']:.2f}", "Ann. Return ÷ Max DD",
         pm["calmar"] > 0.5),
    ]
    for col, label, val, delta, pos in tiles:
        col.markdown(tile(label, val, delta, pos), unsafe_allow_html=True)

    st.markdown("")

    # ── TABS ──────────────────────────────────────────────────────────────
    tab_perf, tab_factors, tab_port, tab_risk = st.tabs([
        "📈  Performance",
        "🔬  Factor Analysis",
        "📋  Portfolio Holdings",
        "⚠️  Risk",
    ])

    # ─── TAB 1: PERFORMANCE ───────────────────────────────────────────────
    with tab_perf:
        st.plotly_chart(
            chart_cumulative_nav(port_ret, bench_ret),
            use_container_width=True,
        )
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(chart_quintile_returns(q_returns), use_container_width=True)
        with col_r:
            st.plotly_chart(chart_return_distribution(port_ret, bench_ret), use_container_width=True)

    # ─── TAB 2: FACTOR ANALYSIS ───────────────────────────────────────────
    with tab_factors:
        col_l, col_r = st.columns([3, 2])
        with col_l:
            latest_date   = scores["date"].max()
            scores_latest = scores[scores["date"] == latest_date]
            st.plotly_chart(chart_factor_scores(scores_latest), use_container_width=True)
        with col_r:
            st.plotly_chart(chart_factor_correlation(scores), use_container_width=True)
            st.plotly_chart(chart_ic_bars(ic_series), use_container_width=True)

        # Factor weights display
        st.markdown('<div class="section-header">Active Factor Weights</div>', unsafe_allow_html=True)
        wc1, wc2, wc3 = st.columns(3)
        for col, name, w, color in zip(
            [wc1, wc2, wc3],
            ["Value", "Momentum", "Carry"],
            [params["w_value"], params["w_momentum"], params["w_carry"]],
            [C_GREEN, C_BLUE, C_AMBER],
        ):
            total = params["w_value"] + params["w_momentum"] + params["w_carry"]
            w_norm = w / total
            col.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{name} Weight</div>'
                f'<div class="metric-value" style="color:{color}">{w_norm:.0%}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ─── TAB 3: PORTFOLIO HOLDINGS ────────────────────────────────────────
    with tab_port:
        if not holdings.empty:
            hold_df = (
                holdings.reset_index()
                .merge(universe[["ticker", "name", "sector", "exchange"]], on="ticker", how="left")
                .sort_values("composite_score", ascending=False)
            )
            for col in ["value_score", "momentum_score", "carry_score", "composite_score"]:
                hold_df[col] = hold_df[col].round(3)

            col_long, col_short = st.columns(2)
            with col_long:
                st.markdown(
                    '<div class="section-header" style="color:#3dd68c">Long Book — Q1 (Top Quintile)</div>',
                    unsafe_allow_html=True,
                )
                longs_df = hold_df[hold_df["quintile"] == 1][
                    ["ticker", "name", "sector", "exchange",
                     "value_score", "momentum_score", "carry_score", "composite_score"]
                ]
                st.dataframe(longs_df, use_container_width=True, hide_index=True)

            with col_short:
                st.markdown(
                    '<div class="section-header" style="color:#f56565">Short Book — Q5 (Bottom Quintile)</div>',
                    unsafe_allow_html=True,
                )
                shorts_df = hold_df[hold_df["quintile"] == 5][
                    ["ticker", "name", "sector", "exchange",
                     "value_score", "momentum_score", "carry_score", "composite_score"]
                ]
                st.dataframe(shorts_df, use_container_width=True, hide_index=True)

            # Sector breakdown
            st.markdown('<div class="section-header">Long Book Sector Breakdown</div>', unsafe_allow_html=True)
            sector_counts = (
                hold_df[hold_df["quintile"] == 1]
                .groupby("sector").size().reset_index(name="count")
            )
            fig_pie = px.pie(
                sector_counts, values="count", names="sector",
                color_discrete_sequence=[C_BLUE, C_GREEN, C_AMBER, C_CORAL, C_PURPLE, C_MUTED],
                hole=0.45,
            )
            fig_pie.update_layout(**PLOTLY_BASE, height=300, showlegend=True)
            fig_pie.update_traces(textinfo="label+percent", textfont_size=11)
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No holdings data. Try widening the date range.")

    # ─── TAB 4: RISK ──────────────────────────────────────────────────────
    with tab_risk:
        st.plotly_chart(chart_drawdown(port_ret), use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(chart_rolling_sharpe(port_ret), use_container_width=True)
        with col_r:
            st.plotly_chart(chart_turnover(results["turnover"]), use_container_width=True)

        # Full comparison table
        st.markdown('<div class="section-header">Full Risk & Return Summary</div>', unsafe_allow_html=True)
        comparison_df = compare_metrics(pm, bm)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
"""
utils/metrics.py
================
Performance and risk metric calculations for CommodityAlpha.

All functions operate on a pd.Series of monthly returns and return
clean, well-labelled dictionaries or DataFrames.

Metrics Computed
----------------
  Annualised return       — geometric CAGR from monthly returns
  Annualised volatility   — monthly std × √12
  Sharpe ratio            — annualised return ÷ annualised vol
  Maximum drawdown        — largest peak-to-trough decline
  Calmar ratio            — annualised return ÷ |max drawdown|
  Win rate                — fraction of months with positive return
  Skewness                — third moment of monthly return distribution
  Kurtosis (excess)       — fourth moment (kurtosis - 3)
  VaR 95%                 — 5th percentile monthly return (historical)
  CVaR 95%                — average of returns below the 5th percentile

Usage
-----
    from utils.metrics import compute_metrics, compare_metrics, compute_drawdown_series

    pm = compute_metrics(portfolio_returns)
    bm = compute_metrics(benchmark_returns)
    comparison = compare_metrics(pm, bm)
"""

import numpy as np
import pandas as pd
from scipy import stats


def compute_metrics(returns: pd.Series, freq: int = 12) -> dict:
    """
    Compute a full set of risk/return metrics from a return series.

    Parameters
    ----------
    returns : pd.Series
        Periodic return series (e.g. monthly returns as decimals: 0.03 = +3%).

    freq : int, default 12
        Number of periods per year.
        Use 12 for monthly, 252 for daily, 4 for quarterly.

    Returns
    -------
    dict with the following keys (all floats unless noted):
        ann_return   — annualised geometric return (decimal)
        ann_vol      — annualised standard deviation (decimal)
        sharpe       — Sharpe ratio (assumes risk-free rate = 0)
        max_dd       — maximum drawdown (decimal, negative)
        calmar       — Calmar ratio = ann_return / |max_dd|
        win_rate     — fraction of periods with positive return
        skewness     — skewness of the return distribution
        kurtosis     — excess kurtosis (normal distribution = 0)
        var_95       — Value at Risk at 95% confidence (decimal, negative)
        cvar_95      — Conditional VaR at 95% confidence (decimal, negative)
        n_periods    — number of periods in the series (int)
        best_month   — best single period return
        worst_month  — worst single period return
    """
    r = returns.dropna()
    n = len(r)

    if n < 2:
        return {k: np.nan for k in [
            "ann_return", "ann_vol", "sharpe", "max_dd", "calmar",
            "win_rate", "skewness", "kurtosis", "var_95", "cvar_95",
            "n_periods", "best_month", "worst_month",
        ]}

    # ── Return metrics ────────────────────────────────────────────────────
    ann_return = (1 + r).prod() ** (freq / n) - 1
    ann_vol    = r.std() * np.sqrt(freq)
    sharpe     = ann_return / (ann_vol + 1e-12)

    # ── Drawdown metrics ──────────────────────────────────────────────────
    cumulative  = (1 + r).cumprod()
    rolling_max = cumulative.cummax()
    drawdown    = (cumulative - rolling_max) / rolling_max
    max_dd      = drawdown.min()
    calmar      = ann_return / (abs(max_dd) + 1e-12)

    # ── Distribution metrics ──────────────────────────────────────────────
    win_rate = (r > 0).mean()
    skewness = stats.skew(r)
    kurtosis = stats.kurtosis(r)  # excess kurtosis (Fisher definition)

    var_95  = float(np.percentile(r, 5))
    cvar_95 = float(r[r <= var_95].mean()) if (r <= var_95).any() else var_95

    return {
        "ann_return":  float(ann_return),
        "ann_vol":     float(ann_vol),
        "sharpe":      float(sharpe),
        "max_dd":      float(max_dd),
        "calmar":      float(calmar),
        "win_rate":    float(win_rate),
        "skewness":    float(skewness),
        "kurtosis":    float(kurtosis),
        "var_95":      float(var_95),
        "cvar_95":     float(cvar_95),
        "n_periods":   int(n),
        "best_month":  float(r.max()),
        "worst_month": float(r.min()),
    }


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """
    Compute the full drawdown time series (underwater equity curve).

    Parameters
    ----------
    returns : pd.Series — periodic return series (monthly, etc.)

    Returns
    -------
    pd.Series of drawdown values (0.0 = at new high, negative = underwater)
    """
    cumulative  = (1 + returns).cumprod()
    rolling_max = cumulative.cummax()
    return (cumulative - rolling_max) / rolling_max


def compute_rolling_sharpe(
    returns: pd.Series,
    window: int = 12,
    freq: int   = 12,
) -> pd.Series:
    """
    Compute the rolling annualised Sharpe ratio over a sliding window.

    Parameters
    ----------
    returns : pd.Series — periodic return series
    window  : int       — rolling window length (default: 12 months)
    freq    : int       — periods per year (default: 12 for monthly)

    Returns
    -------
    pd.Series of rolling Sharpe ratios.
    """
    def _sharpe(x: pd.Series) -> float:
        ann_ret = x.mean() * freq
        ann_vol = x.std()  * np.sqrt(freq)
        return ann_ret / (ann_vol + 1e-12)

    return returns.rolling(window).apply(_sharpe, raw=False)


def compare_metrics(
    portfolio_metrics: dict,
    benchmark_metrics: dict,
) -> pd.DataFrame:
    """
    Format a side-by-side comparison table of portfolio vs benchmark metrics.

    Parameters
    ----------
    portfolio_metrics : dict — output of compute_metrics() for portfolio
    benchmark_metrics : dict — output of compute_metrics() for benchmark

    Returns
    -------
    pd.DataFrame with columns: Metric, Portfolio, Benchmark, vs Benchmark
    """
    metric_labels = {
        "ann_return":  "Annualised Return",
        "ann_vol":     "Annualised Volatility",
        "sharpe":      "Sharpe Ratio",
        "max_dd":      "Max Drawdown",
        "calmar":      "Calmar Ratio",
        "win_rate":    "Win Rate",
        "skewness":    "Skewness",
        "kurtosis":    "Excess Kurtosis",
        "var_95":      "VaR 95%",
        "cvar_95":     "CVaR 95%",
        "n_periods":   "Number of Periods",
        "best_month":  "Best Month",
        "worst_month": "Worst Month",
    }

    pct_keys = {"ann_return", "ann_vol", "max_dd", "win_rate",
                "var_95", "cvar_95", "best_month", "worst_month"}

    rows = []
    for key, label in metric_labels.items():
        p_val = portfolio_metrics.get(key, np.nan)
        b_val = benchmark_metrics.get(key, np.nan)

        if key in pct_keys:
            p_fmt = f"{p_val*100:.2f}%" if not np.isnan(p_val) else "—"
            b_fmt = f"{b_val*100:.2f}%" if not np.isnan(b_val) else "—"
        elif key == "n_periods":
            p_fmt = str(int(p_val)) if not np.isnan(p_val) else "—"
            b_fmt = str(int(b_val)) if not np.isnan(b_val) else "—"
        else:
            p_fmt = f"{p_val:.3f}" if not np.isnan(p_val) else "—"
            b_fmt = f"{b_val:.3f}" if not np.isnan(b_val) else "—"

        # Directional flag (higher is better for most metrics)
        better_if_higher = {"ann_return", "sharpe", "calmar", "win_rate", "best_month"}
        better_if_lower  = {"ann_vol", "max_dd", "var_95", "cvar_95", "worst_month"}
        if key in better_if_higher and not np.isnan(p_val) and not np.isnan(b_val):
            flag = "▲" if p_val > b_val else ("▼" if p_val < b_val else "=")
        elif key in better_if_lower and not np.isnan(p_val) and not np.isnan(b_val):
            flag = "▲" if p_val > b_val else ("▼" if p_val < b_val else "=")
        else:
            flag = ""

        rows.append({"Metric": label, "Portfolio": p_fmt, "Benchmark": b_fmt, "vs Benchmark": flag})

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(99)
    mock_port  = pd.Series(np.random.normal(0.008, 0.04, 72))
    mock_bench = pd.Series(np.random.normal(0.005, 0.05, 72))

    pm = compute_metrics(mock_port)
    bm = compute_metrics(mock_bench)

    print("Portfolio metrics:")
    for k, v in pm.items():
        print(f"  {k:<18}: {v:.4f}")

    print("\nComparison table:")
    print(compare_metrics(pm, bm).to_string(index=False))
"""
engine/backtest.py
==================
Monthly-rebalancing backtest engine for CommodityAlpha.

How It Works
------------
Each month in the backtest:

  1. Look up composite alpha scores for the current date.
  2. Construct a portfolio (long-only or long-short) from Q1/Q5 stocks.
  3. Compute turnover vs previous portfolio and deduct transaction costs.
  4. Realise the equal-weighted return of the long (and short) leg(s) over
     the next month using actual (simulated) price returns.
  5. Record the portfolio return, benchmark return, IC, and turnover.

Transaction Costs
-----------------
A flat one-way transaction cost is applied to the fraction of the portfolio
that changes each rebalance:

    net_return = gross_return - turnover × tc_bps / 10_000

where tc_bps is configurable (default: 20 bps = 0.20%).

Information Coefficient (IC)
-----------------------------
On each date we compute the Spearman rank correlation between the composite
alpha scores and the *realised* next-month returns. This is the IC:

  - IC > 0.05: strong predictive power
  - IC > 0.03: moderate predictive power
  - IC ≈ 0:    no predictive power

Benchmark
----------
The benchmark is a monthly-rebalanced equal-weight portfolio of all stocks
in the current filtered universe — a simple universe return that the model
should beat.

Usage
-----
    from engine.backtest import run_backtest

    results = run_backtest(scores, prices, portfolio_type="long_short", tc_bps=20)

    results["returns"]    # pd.Series — monthly portfolio returns
    results["benchmark"]  # pd.Series — monthly benchmark returns
    results["ic_series"]  # pd.Series — monthly IC values
    results["turnover"]   # pd.Series — monthly turnover fractions
    results["holdings"]   # pd.DataFrame — latest period's score snapshot
"""

import numpy as np
import pandas as pd
from scipy import stats

from engine.portfolio import construct_portfolio, compute_turnover


def run_backtest(
    scores: pd.DataFrame,
    prices: pd.DataFrame,
    portfolio_type: str       = "long_only",
    transaction_cost_bps: float = 20.0,
) -> dict:
    """
    Run a monthly-rebalanced backtest over the full scores history.

    Parameters
    ----------
    scores : pd.DataFrame
        Output of engine.scorer.build_composite_scores().
        Must have columns: date, ticker, composite_score, quintile.

    prices : pd.DataFrame
        Monthly price index (DatetimeIndex × tickers).
        Output of data.generate_data.generate_price_data().

    portfolio_type : str, {"long_only", "long_short"}
        Type of portfolio to construct each month.

    transaction_cost_bps : float
        One-way transaction cost in basis points (default 20 bps = 0.20%).

    Returns
    -------
    dict with keys:
        "returns"    : pd.Series — monthly net portfolio returns
        "benchmark"  : pd.Series — monthly equal-weight benchmark returns
        "ic_series"  : pd.Series — monthly information coefficient
        "turnover"   : pd.Series — monthly one-way turnover fraction
        "holdings"   : pd.DataFrame — score snapshot for the last rebalance date
        "quintile_returns" : pd.DataFrame — average monthly return by quintile
    """
    tc_decimal    = transaction_cost_bps / 10_000.0
    monthly_rets  = prices.pct_change()

    # Output containers
    port_returns   = []
    bench_returns  = []
    ic_values      = []
    turnover_list  = []
    dates_used     = []
    quintile_rets  = {q: [] for q in range(1, 6)}
    last_holdings  = pd.DataFrame()

    prev_weights: dict[str, float] = {}

    rebalance_dates = sorted(scores["date"].unique())

    for date in rebalance_dates:
        # Check that we have return data for this date
        if date not in monthly_rets.index:
            continue

        # ── Scores and returns for this period ────────────────────────────
        month_scores = scores[scores["date"] == date]
        available    = month_scores["ticker"][
            month_scores["ticker"].isin(monthly_rets.columns)
        ].tolist()

        if len(available) < 10:
            # Skip dates with too few stocks (e.g. early warm-up period)
            continue

        ms       = month_scores.set_index("ticker").loc[available]
        ret_row  = monthly_rets.loc[date, available]

        # ── Information Coefficient ───────────────────────────────────────
        # Spearman correlation between composite scores and realised returns
        ic_result = stats.spearmanr(ms["composite_score"], ret_row)
        ic = ic_result.correlation if not np.isnan(ic_result.correlation) else 0.0
        ic_values.append(ic)

        # ── Quintile returns (for the monotonicity chart) ─────────────────
        for q in range(1, 6):
            q_tickers = ms[ms["quintile"] == q].index.intersection(ret_row.index)
            if len(q_tickers) > 0:
                quintile_rets[q].append(ret_row[q_tickers].mean())

        # ── Construct portfolio weights ───────────────────────────────────
        portfolio = construct_portfolio(ms.reset_index(), portfolio_type=portfolio_type)
        if portfolio.empty:
            continue

        curr_weights = dict(zip(portfolio["ticker"], portfolio["weight"]))

        # ── Benchmark return (equal-weight all available stocks) ──────────
        bench_ret = ret_row.mean()

        # ── Gross portfolio return ────────────────────────────────────────
        gross_ret = sum(
            w * ret_row.get(t, 0.0)
            for t, w in curr_weights.items()
        )

        # ── Transaction cost deduction ────────────────────────────────────
        turn = compute_turnover(prev_weights, curr_weights)
        net_ret = gross_ret - turn * tc_decimal

        # ── Record ────────────────────────────────────────────────────────
        port_returns.append(net_ret)
        bench_returns.append(bench_ret)
        turnover_list.append(turn)
        dates_used.append(date)

        prev_weights  = curr_weights
        last_holdings = ms.copy()

    # ── Package results ───────────────────────────────────────────────────
    port_series  = pd.Series(port_returns,  index=dates_used, name="Portfolio")
    bench_series = pd.Series(bench_returns, index=dates_used, name="Benchmark")
    turn_series  = pd.Series(turnover_list, index=dates_used, name="Turnover")
    ic_series    = pd.Series(ic_values,     index=dates_used, name="IC")

    # Annualised return per quintile
    q_ann_returns = {}
    for q, rets in quintile_rets.items():
        if rets:
            r = pd.Series(rets)
            q_ann_returns[q] = (1 + r).prod() ** (12 / len(r)) - 1

    quintile_df = pd.DataFrame.from_dict(
        q_ann_returns, orient="index", columns=["ann_return"]
    ).rename_axis("quintile").reset_index()

    return {
        "returns":          port_series,
        "benchmark":        bench_series,
        "ic_series":        ic_series,
        "turnover":         turn_series,
        "holdings":         last_holdings,
        "quintile_returns": quintile_df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.generate_data import generate_universe, generate_all_data
    from factors.value      import compute_value_factor
    from factors.momentum   import compute_momentum_factor
    from factors.carry      import compute_carry_factor
    from engine.scorer      import build_composite_scores

    universe = generate_universe()
    prices, fundamentals, carry_raw = generate_all_data(universe)

    value_df    = compute_value_factor(fundamentals)
    momentum_df = compute_momentum_factor(prices)
    carry_df    = compute_carry_factor(carry_raw)
    scores      = build_composite_scores(value_df, momentum_df, carry_df)

    results = run_backtest(scores, prices, portfolio_type="long_only", transaction_cost_bps=20)

    print("Backtest complete.")
    print(f"Months simulated : {len(results['returns'])}")
    print(f"Mean monthly ret : {results['returns'].mean()*100:.3f}%")
    print(f"Mean IC          : {results['ic_series'].mean():.4f}")
    print(f"Avg turnover     : {results['turnover'].mean()*100:.1f}%")

    print("\nQuintile annualised returns:")
    print(results["quintile_returns"].to_string(index=False))
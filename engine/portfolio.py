"""
engine/portfolio.py
===================
Constructs portfolio weights from quintile scores.

Two portfolio types are supported:

Long-Only Portfolio (default)
------------------------------
    - Holds Q1 stocks (top quintile by composite score) only.
    - Two weighting schemes:
        * Equal weight: each Q1 stock receives 1/N weight.
        * Market-cap weight: stocks weighted by market cap within Q1.
    - Suitable for long-only mandates and pension fund models.

Long-Short Portfolio
---------------------
    - Long Q1 stocks (top quintile), short Q5 stocks (bottom quintile).
    - Dollar-neutral: sum of long weights = 1.0, sum of short weights = -1.0.
    - Both legs are equal-weighted within their respective quintile.
    - Net market exposure is approximately zero (market-neutral).
    - More suitable for hedge fund or absolute return analysis.

Design Choice: Equal Weighting
--------------------------------
Equal weighting is the default for both legs because:
  1. It avoids concentration in large-cap stocks that happen to score well.
  2. It produces a cleaner factor signal by treating all Q1 stocks equally.
  3. Market-cap weighting often dilutes the factor signal since large caps
     tend to have more muted factor exposures.

Usage
-----
    from engine.portfolio import construct_portfolio

    weights = construct_portfolio(
        scores_on_date,
        portfolio_type="long_short",
        weighting="equal",
    )
    # Returns pd.DataFrame with columns: ticker, weight, quintile
"""

import pandas as pd
import numpy as np


def construct_portfolio(
    scores: pd.DataFrame,
    portfolio_type: str = "long_only",
    weighting: str      = "equal",
    fundamentals_slice: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Construct a portfolio from a single cross-sectional score snapshot.

    Typically called inside the backtest loop for each rebalance date.

    Parameters
    ----------
    scores : pd.DataFrame
        Cross-sectional scores for one date. Must have columns:
        ticker, composite_score, quintile.

    portfolio_type : str, {"long_only", "long_short"}
        "long_only"   → hold Q1 stocks only (long book)
        "long_short"  → long Q1, short Q5 (dollar-neutral)

    weighting : str, {"equal", "market_cap"}
        "equal"      → equal-weight all stocks in each leg
        "market_cap" → weight proportional to mktcap_m (requires
                       fundamentals_slice to be provided)

    fundamentals_slice : pd.DataFrame or None
        Required only when weighting="market_cap". Single-date slice of
        fundamentals with columns: ticker, mktcap_m.

    Returns
    -------
    pd.DataFrame with columns:
        ticker    : str
        weight    : float — positive = long, negative = short
        quintile  : int   — 1 or 5
        side      : str   — "long" or "short"
    """
    if portfolio_type not in ("long_only", "long_short"):
        raise ValueError(f"Unknown portfolio_type: '{portfolio_type}'")
    if weighting not in ("equal", "market_cap"):
        raise ValueError(f"Unknown weighting: '{weighting}'")

    # ── Select long and short legs ────────────────────────────────────────
    longs  = scores[scores["quintile"] == 1].copy()
    shorts = scores[scores["quintile"] == 5].copy()

    if longs.empty:
        return pd.DataFrame(columns=["ticker", "weight", "quintile", "side"])

    # ── Compute weights ───────────────────────────────────────────────────
    def _weights(leg_df: pd.DataFrame, sign: float) -> pd.Series:
        """Return a weight series for one leg (sign = +1 for long, -1 for short)."""
        if weighting == "equal":
            w = pd.Series(1.0 / len(leg_df), index=leg_df["ticker"])
        else:
            if fundamentals_slice is None:
                raise ValueError("fundamentals_slice is required for market_cap weighting.")
            mktcap = (
                fundamentals_slice.set_index("ticker")["mktcap_m"]
                .reindex(leg_df["ticker"].values)
                .fillna(1.0)
            )
            w = mktcap / mktcap.sum()
        return w * sign

    long_weights  = _weights(longs,  sign=+1.0)
    result_rows   = [
        {"ticker": t, "weight": w, "quintile": 1, "side": "long"}
        for t, w in long_weights.items()
    ]

    if portfolio_type == "long_short" and not shorts.empty:
        short_weights = _weights(shorts, sign=-1.0)
        result_rows  += [
            {"ticker": t, "weight": w, "quintile": 5, "side": "short"}
            for t, w in short_weights.items()
        ]

    return pd.DataFrame(result_rows)


def compute_turnover(
    prev_weights: dict[str, float],
    curr_weights: dict[str, float],
) -> float:
    """
    Compute portfolio one-way turnover between two rebalances.

    Turnover is defined as the sum of absolute weight changes divided by 2
    (to avoid double-counting buys and sells), expressed as a fraction.

    Parameters
    ----------
    prev_weights : dict — {ticker: weight} before rebalance
    curr_weights : dict — {ticker: weight} after rebalance

    Returns
    -------
    float : one-way turnover (0 = no change, 1 = complete portfolio replacement)
    """
    all_tickers = set(prev_weights) | set(curr_weights)
    turnover = sum(
        abs(curr_weights.get(t, 0.0) - prev_weights.get(t, 0.0))
        for t in all_tickers
    ) / 2.0
    return turnover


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

    # Snapshot on the latest date
    latest_date = scores["date"].max()
    snapshot    = scores[scores["date"] == latest_date]

    port_lo = construct_portfolio(snapshot, portfolio_type="long_only")
    port_ls = construct_portfolio(snapshot, portfolio_type="long_short")

    print("Long-only portfolio (top 10):")
    print(port_lo.sort_values("weight", ascending=False).head(10).to_string(index=False))

    print("\nLong-short portfolio summary:")
    print(port_ls.groupby("side")["weight"].agg(["count", "sum"]).round(4))
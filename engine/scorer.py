"""
engine/scorer.py
================
Merges individual factor scores into a single composite alpha score
and assigns stocks to performance quintiles.

Role in the Pipeline
--------------------
    Value score   ─┐
    Momentum score ─┼─► Composite α score ─► Quintile rank (Q1–Q5)
    Carry score   ─┘

Composite Score Construction
-----------------------------
The composite score is a weighted average of the three factor Z-scores:

    α_i = w_v × value_i + w_m × momentum_i + w_c × carry_i

where w_v + w_m + w_c = 1.0.

The weights are configurable so the user can tilt the model:
  - Equal weight (0.33 / 0.33 / 0.34) → balanced multi-factor model
  - Value-heavy → deeper value tilt, lower turnover
  - Momentum-heavy → higher turnover, trend-following character

Quintile Assignment
-------------------
On each rebalance date, stocks are ranked cross-sectionally and split
into five equal buckets (quintiles):
  - Q1: top 20% composite score → candidates for the long book
  - Q5: bottom 20% composite score → candidates for the short book

Quintile monotonicity (Q1 > Q2 > Q3 > Q4 > Q5 in forward returns) is
the primary validation metric for factor model quality.

Usage
-----
    from engine.scorer import build_composite_scores

    scores = build_composite_scores(
        value_df, momentum_df, carry_df,
        w_value=0.40, w_momentum=0.35, w_carry=0.25
    )
"""

import pandas as pd


def build_composite_scores(
    value_df: pd.DataFrame,
    momentum_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    w_value: float    = 0.33,
    w_momentum: float = 0.33,
    w_carry: float    = 0.34,
) -> pd.DataFrame:
    """
    Merge three factor DataFrames and compute a weighted composite alpha score.

    Parameters
    ----------
    value_df : pd.DataFrame
        Output of factors.value.compute_value_factor().
        Must have columns: date, ticker, value_score.

    momentum_df : pd.DataFrame
        Output of factors.momentum.compute_momentum_factor().
        Must have columns: date, ticker, momentum_score.

    carry_df : pd.DataFrame
        Output of factors.carry.compute_carry_factor().
        Must have columns: date, ticker, carry_score.

    w_value, w_momentum, w_carry : float
        Factor weights. Must sum to 1.0 (enforced internally via normalisation).

    Returns
    -------
    pd.DataFrame with columns:
        date              : pd.Timestamp
        ticker            : str
        value_score       : individual value Z-score
        momentum_score    : individual momentum Z-score
        carry_score       : individual carry Z-score
        composite_score   : weighted average of the three Z-scores
        quintile          : int, 1 (best) to 5 (worst)
    """
    # ── Normalise weights to sum to 1 ────────────────────────────────────
    total = w_value + w_momentum + w_carry
    if total <= 0:
        raise ValueError("Factor weights must be positive and sum to > 0.")
    w_value    /= total
    w_momentum /= total
    w_carry    /= total

    # ── Merge all three factor frames on (date, ticker) ──────────────────
    df = (
        value_df[["date", "ticker", "value_score"]]
        .merge(momentum_df[["date", "ticker", "momentum_score"]], on=["date", "ticker"], how="inner")
        .merge(carry_df[["date", "ticker", "carry_score"]],       on=["date", "ticker"], how="inner")
    )

    if df.empty:
        raise ValueError(
            "Merged scores DataFrame is empty. Check that all three factor "
            "DataFrames share overlapping (date, ticker) pairs."
        )

    # ── Composite alpha score ─────────────────────────────────────────────
    df["composite_score"] = (
        w_value    * df["value_score"]    +
        w_momentum * df["momentum_score"] +
        w_carry    * df["carry_score"]
    )

    # ── Quintile assignment (cross-sectional, per date) ───────────────────
    # Q1 = highest composite score (most attractive stocks)
    # Q5 = lowest composite score  (least attractive stocks)
    def assign_quintiles(group: pd.Series) -> pd.Series:
        return pd.qcut(group, q=5, labels=[5, 4, 3, 2, 1]).astype(int)

    df["quintile"] = df.groupby("date")["composite_score"].transform(assign_quintiles)

    return df.sort_values(["date", "quintile", "composite_score"],
                          ascending=[True, True, False]).reset_index(drop=True)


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

    universe = generate_universe()
    prices, fundamentals, carry_raw = generate_all_data(universe)

    value_df    = compute_value_factor(fundamentals)
    momentum_df = compute_momentum_factor(prices)
    carry_df    = compute_carry_factor(carry_raw)

    scores = build_composite_scores(value_df, momentum_df, carry_df)

    print("Composite scores — head:")
    print(scores.head(10).round(3).to_string())
    print(f"\nShape: {scores.shape}")
    print(f"\nQuintile distribution (should be ~equal):")
    print(scores.groupby("quintile").size())
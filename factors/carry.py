"""
factors/carry.py
================
Computes the Commodity Carry factor for the CommodityAlpha model.

Theory
------
Carry is defined as the return earned from holding an asset assuming prices
stay unchanged — essentially the "yield" of holding the position.

In commodity futures markets, carry manifests as the roll yield:
    - Backwardation  (futures price < spot): positive carry, producer hedging demand
    - Contango       (futures price > spot): negative carry, storage cost dominates

Why Carry Works as an Equity Factor
------------------------------------
For commodity-related equities, a high carry environment has several
positive implications:

  1. Revenue uplift: producers locked into rolling futures positions benefit
     directly from backwardation premiums.

  2. Supply signal: backwardation typically reflects tight near-term supply,
     which supports commodity prices and company profitability.

  3. Allocation signal: when commodity carry is positive, institutional
     investors increase commodity exposure, creating buying pressure in
     commodity equities.

The carry signal is particularly differentiated in this model because it
captures commodity market structure (backwardation vs contango), which is
orthogonal to both the value (stock-level cheapness) and momentum
(past price trend) signals.

Implementation
--------------
We use a simulated roll-yield proxy because actual futures data requires
a premium subscription. The proxy captures the same economic intuition:
positive carry → backwardated market → bullish for producers.

Usage
-----
    from factors.carry import compute_carry_factor

    carry_df = compute_carry_factor(carry_raw)
    # Returns pd.DataFrame with columns: date, ticker, carry_raw, carry_score
"""

import pandas as pd


def _cross_section_zscore(series: pd.Series) -> pd.Series:
    """Standardise a cross-sectional slice to mean=0, std=1."""
    mu    = series.mean()
    sigma = series.std()
    return (series - mu) / (sigma + 1e-9)


def compute_carry_factor(carry_data: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Carry factor score for each (date, ticker).

    The raw carry value is cross-sectionally Z-scored on each rebalance date.
    Higher carry (more backwardation) → higher carry score → positive signal.

    Parameters
    ----------
    carry_data : pd.DataFrame
        Must contain columns: date, ticker, carry.
        Typically the output of data.generate_data.generate_carry_data().

    Returns
    -------
    pd.DataFrame with columns:
        date         : pd.Timestamp
        ticker       : str
        carry_raw    : raw roll-yield proxy value
        carry_score  : cross-sectionally Z-scored carry signal
    """
    df = carry_data[["date", "ticker", "carry"]].copy()
    df = df.rename(columns={"carry": "carry_raw"})

    # Cross-sectional Z-score: each stock's carry relative to peers on same date
    df["carry_score"] = df.groupby("date")["carry_raw"].transform(_cross_section_zscore)

    return df[["date", "ticker", "carry_raw", "carry_score"]]


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.generate_data import generate_universe, generate_all_data

    universe = generate_universe()
    prices, _, carry_raw = generate_all_data(universe)
    carry_df = compute_carry_factor(carry_raw)

    print("Carry factor — head:")
    print(carry_df.head(10).round(3).to_string())
    print(f"\nShape: {carry_df.shape}")
    print(f"\nCross-sectional mean of carry_score (should ≈ 0):")
    print(carry_df.groupby("date")["carry_score"].mean().describe().round(4))
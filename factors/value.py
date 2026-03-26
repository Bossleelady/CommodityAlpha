"""
factors/value.py
================
Computes the Value factor for the CommodityAlpha multi-factor model.

Theory
------
Value investing identifies stocks that trade cheaply relative to their
intrinsic worth. For commodity equities, three valuation signals are combined:

  1. Book yield (1 / P/B)
       - Cheaper book value relative to price is a positive signal.
       - Low P/B stocks have historically outperformed in commodity sectors,
         especially during commodity downturns when book values hold up
         better than earnings-based multiples.

  2. Earnings yield (1 / EV/EBITDA)
       - EV/EBITDA is preferred over P/E for commodity companies because
         it is capital-structure neutral and unaffected by D&A policy
         (relevant for mines with large asset bases).

  3. Dividend yield
       - High dividend payers in commodity sectors tend to be mature, cash-
         generative businesses; the yield acts as a quality filter as well
         as a value signal.

Each signal is cross-sectionally Z-scored (mean = 0, std = 1) on each
rebalance date before averaging, so no single signal dominates due to scale.

Usage
-----
    from factors.value import compute_value_factor

    value_df = compute_value_factor(fundamentals)
    # Returns pd.DataFrame with columns: date, ticker, value_score
"""

import numpy as np
import pandas as pd


def _cross_section_zscore(series: pd.Series) -> pd.Series:
    """
    Standardise a cross-sectional slice to mean=0, std=1.

    A small epsilon (1e-9) prevents division by zero when all values
    in a cross-section happen to be identical.
    """
    mu    = series.mean()
    sigma = series.std()
    return (series - mu) / (sigma + 1e-9)


def compute_value_factor(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the composite Value factor score for each (date, ticker) pair.

    Parameters
    ----------
    fundamentals : pd.DataFrame
        Must contain columns: date, ticker, pb, ev_ebitda, div_yield.
        Typically the output of data.generate_data.generate_fundamentals().

    Returns
    -------
    pd.DataFrame with columns:
        date         : pd.Timestamp
        ticker       : str
        val_pb       : Z-scored book yield component
        val_ev       : Z-scored earnings yield component
        val_dy       : Z-scored dividend yield component
        value_score  : equal-weighted composite of the three components
    """
    df = fundamentals[["date", "ticker", "pb", "ev_ebitda", "div_yield"]].copy()

    # ── Raw signals (higher = cheaper / more attractive) ──────────────────
    # We invert P/B and EV/EBITDA so that a lower multiple = higher score.
    df["raw_pb"] = 1.0 / df["pb"].clip(lower=0.1)           # book yield
    df["raw_ev"] = 1.0 / df["ev_ebitda"].clip(lower=0.5)    # earnings yield
    df["raw_dy"] = df["div_yield"]                           # dividend yield (already a yield)

    # ── Cross-sectional Z-score each signal on every date ─────────────────
    for raw_col, z_col in [("raw_pb", "val_pb"), ("raw_ev", "val_ev"), ("raw_dy", "val_dy")]:
        df[z_col] = df.groupby("date")[raw_col].transform(_cross_section_zscore)

    # ── Composite: equal-weight average of three Z-scores ─────────────────
    df["value_score"] = df[["val_pb", "val_ev", "val_dy"]].mean(axis=1)

    return df[["date", "ticker", "val_pb", "val_ev", "val_dy", "value_score"]]


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.generate_data import generate_universe, generate_all_data

    universe = generate_universe()
    prices, fundamentals, _ = generate_all_data(universe)
    value_df = compute_value_factor(fundamentals)

    print("Value factor — head:")
    print(value_df.head(10).round(3).to_string())
    print(f"\nShape: {value_df.shape}")
    print(f"\nCross-sectional mean of value_score (should ≈ 0 each date):")
    print(value_df.groupby("date")["value_score"].mean().describe().round(4))
"""
factors/momentum.py
===================
Computes the Price Momentum factor for the CommodityAlpha model.

Theory
------
The momentum anomaly (Jegadeesh & Titman, 1993) documents that stocks with
strong past returns continue to outperform over the medium term (3–12 months).
It is one of the most robust and widely replicated factors in finance, and has
been shown to work particularly well in commodity equity markets where price
trends are driven by multi-year commodity cycles.

Specification: 12-1 Month Momentum
-----------------------------------
The standard academic specification skips the most recent month:

    momentum(t) = cumulative_return(t-12, t-1)

Rationale for the 1-month skip:
    - The most recent month exhibits strong short-term reversal in equity
      markets (bid-ask bounce, microstructure effects).
    - Including it would dilute and sometimes reverse the momentum signal.
    - This specification is used by Fama-French (2012) and most institutional
      factor models.

Volatility Adjustment (optional, applied here)
-----------------------------------------------
Raw momentum is divided by the stock's trailing 12-month realised volatility.
This produces a "volatility-adjusted momentum" (sometimes called IDMOM or
risk-adjusted momentum) that:
    - Penalises high-vol stocks that happen to have drifted upward
    - Rewards steady, consistent uptrend outperformers
    - Reduces the extreme tail behaviour of raw momentum

The adjusted score is then cross-sectionally Z-scored.

Usage
-----
    from factors.momentum import compute_momentum_factor

    momentum_df = compute_momentum_factor(prices)
    # Returns pd.DataFrame with columns: date, ticker, mom_raw,
    #         mom_vol, momentum_score
"""

import numpy as np
import pandas as pd


def _cross_section_zscore(series: pd.Series) -> pd.Series:
    """Standardise a cross-sectional slice to mean=0, std=1."""
    mu    = series.mean()
    sigma = series.std()
    return (series - mu) / (sigma + 1e-9)


def compute_momentum_factor(
    prices: pd.DataFrame,
    lookback_months: int = 12,
    skip_months: int     = 1,
) -> pd.DataFrame:
    """
    Compute the Momentum factor score for each (date, ticker).

    Parameters
    ----------
    prices : pd.DataFrame
        Monthly price index. Index = dates (DatetimeIndex), columns = tickers.
        Typically the output of data.generate_data.generate_price_data().

    lookback_months : int, default 12
        Formation period for cumulative return. Standard is 12 months.

    skip_months : int, default 1
        Number of most-recent months to skip (avoids short-term reversal).
        Standard is 1 month.

    Returns
    -------
    pd.DataFrame with columns:
        date             : pd.Timestamp
        ticker           : str
        mom_raw          : 12-1 month raw return
        mom_vol          : trailing 12-month realised volatility (annualised)
        momentum_score   : volatility-adjusted, cross-sectionally Z-scored momentum
    """
    monthly_ret = prices.pct_change()   # simple monthly returns

    # ── 12-1 month cumulative return ──────────────────────────────────────
    # Shift by skip_months so that the most recent 'skip_months' are excluded.
    # pct_change(lookback_months) gives the return over the lookback window.
    raw_momentum = monthly_ret.pct_change(lookback_months - skip_months).shift(skip_months)

    # ── Trailing 12-month realised volatility (annualised) ────────────────
    trailing_vol = monthly_ret.rolling(lookback_months).std() * np.sqrt(12)

    # ── Volatility-adjusted momentum ──────────────────────────────────────
    # Divide raw momentum by trailing vol; clip vol floor to 1e-6
    vol_adj_momentum = raw_momentum / trailing_vol.clip(lower=1e-6)

    # ── Reshape to long format and Z-score cross-sectionally ──────────────
    records = []
    for date in prices.index:
        if date not in raw_momentum.index:
            continue
        raw_row = raw_momentum.loc[date]
        vol_row = trailing_vol.loc[date]
        adj_row = vol_adj_momentum.loc[date]

        # Drop NaN rows (early dates without enough history)
        valid = raw_row.dropna().index
        if len(valid) < 5:
            continue

        adj_z = _cross_section_zscore(adj_row[valid])

        for ticker in valid:
            records.append({
                "date":           date,
                "ticker":         ticker,
                "mom_raw":        raw_row[ticker],
                "mom_vol":        vol_row.get(ticker, np.nan),
                "momentum_score": adj_z[ticker],
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.generate_data import generate_universe, generate_all_data

    universe = generate_universe()
    prices, _, _ = generate_all_data(universe)
    mom_df = compute_momentum_factor(prices)

    print("Momentum factor — head:")
    print(mom_df.head(10).round(3).to_string())
    print(f"\nShape: {mom_df.shape}")
    print(f"\nCross-sectional mean of momentum_score (should ≈ 0):")
    print(mom_df.groupby("date")["momentum_score"].mean().describe().round(4))
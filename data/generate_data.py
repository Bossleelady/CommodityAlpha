"""
data/generate_data.py
=====================
Generates all synthetic data used by CommodityAlpha.

Produces three datasets:
  1. Price data       — monthly total-return price index (base = 100) per stock
  2. Fundamental data — monthly P/B, EV/EBITDA, dividend yield, market cap
  3. Carry data       — monthly commodity roll-yield proxy per stock

All data is seeded for reproducibility. No real market data is used.

Usage
-----
    from data.generate_data import generate_universe, generate_all_data

    universe = generate_universe()
    prices, fundamentals, carry = generate_all_data(universe)
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# UNIVERSE DEFINITION
# 50 stocks: 25 JSE-listed + 25 US-listed across 6 commodity-related sectors
# ─────────────────────────────────────────────────────────────────────────────

def generate_universe() -> pd.DataFrame:
    """
    Return a DataFrame of 50 commodity-related stocks.

    Columns
    -------
    ticker    : str  — unique stock identifier
    name      : str  — company name
    sector    : str  — one of six commodity sectors
    exchange  : str  — "JSE" or "US"

    Returns
    -------
    pd.DataFrame with 50 rows, one per stock.
    """
    jse_stocks = [
        ("AGL SJ",  "Anglo American",        "Diversified Mining", "JSE"),
        ("BHP SJ",  "BHP Group",             "Diversified Mining", "JSE"),
        ("SOL SJ",  "Sasol",                 "Oil & Gas",          "JSE"),
        ("IMP SJ",  "Impala Platinum",        "Platinum/PGMs",      "JSE"),
        ("AMS SJ",  "Anglo American Plat",   "Platinum/PGMs",      "JSE"),
        ("GFI SJ",  "Gold Fields",           "Gold",               "JSE"),
        ("HAR SJ",  "Harmony Gold",          "Gold",               "JSE"),
        ("SSW SJ",  "Sibanye Stillwater",    "Gold",               "JSE"),
        ("EXX SJ",  "Exxaro Resources",      "Coal",               "JSE"),
        ("TGA SJ",  "Thungela Resources",    "Coal",               "JSE"),
        ("KIO SJ",  "Kumba Iron Ore",        "Diversified Mining", "JSE"),
        ("NPH SJ",  "Northam Platinum",      "Platinum/PGMs",      "JSE"),
        ("GLN SJ",  "Glencore",              "Diversified Mining", "JSE"),
        ("CRD SJ",  "Coral Resources",       "Oil & Gas",          "JSE"),
        ("MNR SJ",  "Mineral Resources",     "Coal",               "JSE"),
        ("PAN SJ",  "Pan African Resources", "Gold",               "JSE"),
        ("DRD SJ",  "DRDGold",               "Gold",               "JSE"),
        ("AFT SJ",  "Afrimat",               "Diversified Mining", "JSE"),
        ("ARH SJ",  "ARB Holdings",          "Energy",             "JSE"),
        ("SRE SJ",  "Sirius Energy",         "Energy",             "JSE"),
        ("HMN SJ",  "Hammerson Minerals",    "Platinum/PGMs",      "JSE"),
        ("VLE SJ",  "Vale JSE",              "Diversified Mining", "JSE"),
        ("RPM SJ",  "Rustenburg Platinum",   "Platinum/PGMs",      "JSE"),
        ("BSR SJ",  "Bushveld Minerals",     "Coal",               "JSE"),
        ("MCG SJ",  "Murray & Roberts",      "Energy",             "JSE"),
    ]

    us_stocks = [
        ("XOM",   "ExxonMobil",            "Oil & Gas",          "US"),
        ("CVX",   "Chevron",               "Oil & Gas",          "US"),
        ("COP",   "ConocoPhillips",        "Oil & Gas",          "US"),
        ("OXY",   "Occidental Petroleum",  "Oil & Gas",          "US"),
        ("EOG",   "EOG Resources",         "Oil & Gas",          "US"),
        ("FCX",   "Freeport-McMoRan",      "Diversified Mining", "US"),
        ("NEM",   "Newmont",               "Gold",               "US"),
        ("GOLD",  "Barrick Gold",          "Gold",               "US"),
        ("AEM",   "Agnico Eagle",          "Gold",               "US"),
        ("KGC",   "Kinross Gold",          "Gold",               "US"),
        ("RIO",   "Rio Tinto ADR",         "Diversified Mining", "US"),
        ("VALE",  "Vale ADR",              "Diversified Mining", "US"),
        ("CLF",   "Cleveland-Cliffs",      "Diversified Mining", "US"),
        ("AA",    "Alcoa",                 "Diversified Mining", "US"),
        ("DVN",   "Devon Energy",          "Oil & Gas",          "US"),
        ("HAL",   "Halliburton",           "Oil & Gas",          "US"),
        ("SLB",   "SLB",                   "Oil & Gas",          "US"),
        ("MRO",   "Marathon Oil",          "Oil & Gas",          "US"),
        ("PSX",   "Phillips 66",           "Oil & Gas",          "US"),
        ("APA",   "APA Corp",              "Oil & Gas",          "US"),
        ("BTU",   "Peabody Energy",        "Coal",               "US"),
        ("ARCH",  "Arch Resources",        "Coal",               "US"),
        ("MP",    "MP Materials",          "Diversified Mining", "US"),
        ("CTRA",  "Coterra Energy",        "Oil & Gas",          "US"),
        ("NEX",   "NexTier Oilfield",      "Energy",             "US"),
    ]

    all_stocks = jse_stocks + us_stocks
    universe = pd.DataFrame(all_stocks, columns=["ticker", "name", "sector", "exchange"])
    return universe


# ─────────────────────────────────────────────────────────────────────────────
# PRICE DATA
# ─────────────────────────────────────────────────────────────────────────────

def generate_price_data(
    universe: pd.DataFrame,
    start: str = "2018-01-01",
    end: str   = "2024-12-31",
    seed: int  = 42,
) -> pd.DataFrame:
    """
    Simulate monthly total-return price indices for all stocks.

    Methodology
    -----------
    Each stock's return has two components:
      - Sector return (60% weight): a shared sector drift + noise
      - Idiosyncratic return (40% weight): stock-specific noise

    Sector drifts are calibrated to approximate realistic commodity equity
    annualised returns. Monthly volatility is set at ~5% for sector and ~4%
    for idiosyncratic components, giving realistic total stock vols of ~25–35%.

    Parameters
    ----------
    universe : pd.DataFrame  — output of generate_universe()
    start    : str           — first date (inclusive), format "YYYY-MM-DD"
    end      : str           — last date (inclusive), format "YYYY-MM-DD"
    seed     : int           — random seed for reproducibility

    Returns
    -------
    pd.DataFrame with:
        index   : monthly dates (pd.DatetimeIndex, freq="MS")
        columns : one per ticker (50 columns)
        values  : price index, base = 100 at start date
    """
    np.random.seed(seed)
    dates    = pd.date_range(start, end, freq="MS")
    n_dates  = len(dates)
    n_stocks = len(universe)

    # Annualised expected returns by sector
    sector_drift = {
        "Oil & Gas":          0.08,
        "Gold":               0.10,
        "Diversified Mining": 0.07,
        "Platinum/PGMs":      0.09,
        "Coal":               0.06,
        "Energy":             0.07,
    }

    sector_names = list(sector_drift.keys())

    # Sector-level monthly log-returns (shared across stocks in same sector)
    sector_log_rets = np.zeros((n_dates, len(sector_names)))
    for i, sname in enumerate(sector_names):
        mu    = sector_drift[sname] / 12       # monthly mean
        sigma = 0.05                            # monthly sector vol
        sector_log_rets[:, i] = np.random.normal(mu, sigma, n_dates)

    # Stock-level log-returns
    log_rets = np.zeros((n_dates, n_stocks))
    for j, row in universe.iterrows():
        s_idx = sector_names.index(row["sector"])
        idio  = np.random.normal(0, 0.04, n_dates)   # idiosyncratic monthly vol
        log_rets[:, j] = 0.6 * sector_log_rets[:, s_idx] + 0.4 * idio

    # Convert cumulative log-returns to price index (base = 100)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(log_rets, axis=0)),
        index=dates,
        columns=universe["ticker"].values,
    )
    return prices


# ─────────────────────────────────────────────────────────────────────────────
# FUNDAMENTAL DATA
# ─────────────────────────────────────────────────────────────────────────────

def generate_fundamentals(
    universe: pd.DataFrame,
    prices: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate monthly fundamental data for each stock.

    Signals produced
    ----------------
    pb          : Price-to-Book ratio          (used by Value factor)
    ev_ebitda   : EV/EBITDA multiple           (used by Value factor)
    div_yield   : Trailing dividend yield (%)  (used by Value factor)
    mktcap_m    : Market capitalisation, USD millions (for weighting)

    Design notes
    ------------
    - Base ratios are drawn once at inception and mean-revert slowly over time.
    - Each month a small multiplicative noise is applied (cross-sectional dispersion).
    - P/B is log-normal so it stays positive; div_yield is bounded 1–6%.

    Parameters
    ----------
    universe : pd.DataFrame — output of generate_universe()
    prices   : pd.DataFrame — output of generate_price_data()
    seed     : int          — random seed

    Returns
    -------
    pd.DataFrame with columns:
        date, ticker, exchange, sector,
        pb, ev_ebitda, div_yield, mktcap_m
    """
    np.random.seed(seed + 1)
    dates    = prices.index
    n_stocks = len(universe)

    # Sample base ratios once per stock (persistent across time)
    pb_base       = np.random.lognormal(mean=0.7, sigma=0.5, size=n_stocks)   # ~2–4×
    ev_ebitda_base = np.random.lognormal(mean=2.2, sigma=0.4, size=n_stocks)  # ~9–12×
    div_yield_base = np.random.uniform(0.01, 0.06, size=n_stocks)             # 1–6%

    records = []
    for t, date in enumerate(dates):
        # Small monthly noise around base ratios (mean-reverting)
        pb_noise  = np.random.normal(1.0, 0.05, n_stocks)
        ev_noise  = np.random.normal(1.0, 0.05, n_stocks)
        dy_noise  = np.random.normal(1.0, 0.03, n_stocks)

        # Market cap = current price × random share-count scalar (in millions)
        mktcap = prices.iloc[t].values * np.random.uniform(50, 500, n_stocks)

        pb       = pb_base       * pb_noise
        ev_ebit  = ev_ebitda_base * ev_noise
        div_yld  = div_yield_base * dy_noise

        for j, row in universe.iterrows():
            records.append({
                "date":      date,
                "ticker":    row["ticker"],
                "exchange":  row["exchange"],
                "sector":    row["sector"],
                "pb":        max(pb[j], 0.1),          # floor at 0.1×
                "ev_ebitda": max(ev_ebit[j], 0.5),     # floor at 0.5×
                "div_yield": max(div_yld[j], 0.0),     # floor at 0
                "mktcap_m":  mktcap[j],
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# CARRY DATA
# ─────────────────────────────────────────────────────────────────────────────

def generate_carry_data(
    universe: pd.DataFrame,
    prices: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a commodity carry signal (roll-yield proxy) for each stock.

    Background
    ----------
    Carry in commodity factor models proxies the futures roll yield — the
    return earned from rolling a futures contract as it moves from front-month
    to spot. Backwardation (futures < spot) produces positive carry.

    For equity models, we approximate carry as:
        carry_i = sector_carry_t + epsilon_i

    where sector_carry reflects the structural backwardation/contango tendency
    of each commodity sector, and epsilon is idiosyncratic noise.

    Sector calibration
    ------------------
    Oil & Gas      →  positive carry (often backwardated due to convenience yield)
    Gold           →  slightly negative carry (storage cost, typically contango)
    Coal           →  positive carry (high convenience yield)
    Platinum/PGMs  →  mildly positive carry
    Diversified    →  near-zero carry
    Energy         →  mildly positive carry

    Parameters
    ----------
    universe : pd.DataFrame — output of generate_universe()
    prices   : pd.DataFrame — output of generate_price_data()
    seed     : int          — random seed

    Returns
    -------
    pd.DataFrame with columns: date, ticker, carry (raw, not yet Z-scored)
    """
    np.random.seed(seed + 2)
    dates = prices.index

    # Structural carry tendency by sector (monthly, annualised ~= ×12)
    sector_carry_mu = {
        "Oil & Gas":          0.020,
        "Gold":              -0.010,
        "Diversified Mining":  0.005,
        "Platinum/PGMs":       0.015,
        "Coal":                0.025,
        "Energy":              0.010,
    }

    records = []
    for date in dates:
        for _, row in universe.iterrows():
            mu    = sector_carry_mu[row["sector"]]
            carry = np.random.normal(mu, 0.03)   # idiosyncratic noise σ = 3%
            records.append({
                "date":   date,
                "ticker": row["ticker"],
                "carry":  carry,
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_data(
    universe: pd.DataFrame,
    start: str = "2018-01-01",
    end: str   = "2024-12-31",
    seed: int  = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate all three data sources in one call.

    Returns
    -------
    tuple of (prices, fundamentals, carry)
        prices       : pd.DataFrame — shape (n_months, n_stocks)
        fundamentals : pd.DataFrame — long format, one row per (date, ticker)
        carry        : pd.DataFrame — long format, one row per (date, ticker)

    Example
    -------
        universe = generate_universe()
        prices, fundamentals, carry = generate_all_data(universe)
    """
    prices       = generate_price_data(universe, start, end, seed)
    fundamentals = generate_fundamentals(universe, prices, seed)
    carry        = generate_carry_data(universe, prices, seed)
    return prices, fundamentals, carry


# ─────────────────────────────────────────────────────────────────────────────
# QUICK SANITY CHECK  (run as a script: python -m data.generate_data)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    universe = generate_universe()
    prices, fundamentals, carry = generate_all_data(universe)

    print("=== Universe ===")
    print(universe.groupby(["exchange", "sector"]).size().to_string())

    print("\n=== Prices ===")
    print(f"Shape : {prices.shape}")
    print(f"Range : {prices.index[0].date()} → {prices.index[-1].date()}")
    print(prices.iloc[:3, :5].round(2))

    print("\n=== Fundamentals ===")
    print(f"Shape : {fundamentals.shape}")
    print(fundamentals.head(3).to_string())

    print("\n=== Carry ===")
    print(f"Shape : {carry.shape}")
    print(carry.head(3).to_string())
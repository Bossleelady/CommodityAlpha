# ⚡ CommodityAlpha

**A multi-factor equity model for commodity stocks** — built with Python and Streamlit.

This project implements an end-to-end quantitative factor model that scores, ranks, and
backtests a universe of 50 JSE-listed and US-listed commodity equities using three
independent alpha signals: **Value**, **Momentum**, and **Carry**.

---

## What This Project Demonstrates

| Skill | Where |
|---|---|
| Financial data modelling | `data/generate_data.py` |
| Factor model construction | `factors/` |
| Cross-sectional Z-scoring | `factors/*.py` |
| Portfolio construction (long-only & long-short) | `engine/portfolio.py` |
| Backtesting with transaction costs | `engine/backtest.py` |
| Performance analytics (Sharpe, IC, drawdown, VaR) | `utils/metrics.py` |
| Interactive Streamlit dashboard | `dashboard/app.py` |
| Exploratory data analysis (Jupyter) | `notebooks/exploration.ipynb` |

---

## Project Structure

```
CommodityAlpha/
├── data/
│   └── generate_data.py        # Synthetic universe + price/fundamental/carry data
├── factors/
│   ├── __init__.py
│   ├── value.py                # P/B, EV/EBITDA, dividend yield signals
│   ├── momentum.py             # 12-1 month vol-adjusted price momentum
│   └── carry.py                # Commodity roll-yield proxy
├── engine/
│   ├── __init__.py
│   ├── scorer.py               # Composite alpha score + quintile ranking
│   ├── portfolio.py            # Long-only and long-short construction
│   └── backtest.py             # Monthly rebalancing loop + IC computation
├── utils/
│   ├── __init__.py
│   └── metrics.py              # Sharpe, drawdown, Calmar, VaR, CVaR, IC
├── dashboard/
│   └── app.py                  # Streamlit interactive dashboard
├── notebooks/
│   └── exploration.ipynb       # EDA and factor diagnostics
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/CommodityAlpha.git
cd CommodityAlpha
pip install -r requirements.txt
```

### 2. Run the dashboard

```bash
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 3. Explore the notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

### 4. Run individual modules

Each module can be run as a script for a quick sanity check:

```bash
# Test data generation
python -m data.generate_data

# Test individual factors
python -m factors.value
python -m factors.momentum
python -m factors.carry

# Test backtest engine
python -m engine.backtest

# Test metrics
python -m utils.metrics
```

---

## The Model

### Universe

50 commodity-related equities — 25 JSE-listed and 25 US-listed — spanning:

| Sector | # Stocks |
|---|---|
| Oil & Gas | 16 |
| Diversified Mining | 13 |
| Gold | 10 |
| Platinum/PGMs | 6 |
| Coal | 6 |
| Energy | 4 |

---

### Factor 1: Value

Identifies stocks trading cheaply relative to their intrinsic worth.

Three signals are combined with equal weight after cross-sectional Z-scoring:

| Signal | Formula | Rationale |
|---|---|---|
| Book Yield | 1 / P/B | Low P/B → undervalued relative to asset base |
| Earnings Yield | 1 / EV/EBITDA | EV/EBITDA is capital-structure neutral — preferred for miners |
| Dividend Yield | Div / Price | High yield = cash generative, mature producer |

**Composite Value Score:**

```
value_score = mean(Z(book_yield), Z(earnings_yield), Z(div_yield))
```

---

### Factor 2: Momentum

Captures the tendency of recent outperformers to continue outperforming.

Specification: **12-1 month Jegadeesh-Titman momentum** with volatility adjustment.

```
raw_momentum = cumulative_return(t-12, t-1)    # skip most recent month
vol_adj_mom  = raw_momentum / trailing_12m_vol  # penalise high-vol drifters
momentum_score = Z(vol_adj_mom)                 # cross-sectional Z-score
```

The 1-month skip avoids short-term mean-reversion (bid-ask bounce).
Volatility adjustment rewards consistent trends over noisy upward drifts.

---

### Factor 3: Carry

The unique signal in this model — commodity carry captures market structure.

**Carry = roll yield proxy** from commodity futures markets:
- **Backwardation** (futures < spot): positive carry → tight supply → bullish for producers
- **Contango** (futures > spot): negative carry → oversupply → bearish for producers

Sector carry calibration:

| Sector | Structural Carry | Reason |
|---|---|---|
| Oil & Gas | Positive | High convenience yield; producer hedging demand |
| Gold | Slightly negative | Storage cost dominant; typically in contango |
| Coal | Strongly positive | High convenience yield due to short-term supply constraints |
| Platinum/PGMs | Mildly positive | Supply-driven backwardation from mine disruptions |
| Diversified Mining | Near zero | Mixed commodity exposures cancel out |

This factor is largely orthogonal to both Value and Momentum, providing genuine
diversification within the composite score.

---

### Composite Alpha Score

Weighted average of the three factor Z-scores:

```
α_i = w_value × value_i + w_momentum × momentum_i + w_carry × carry_i
```

Default weights: `0.33 / 0.33 / 0.34` (equal weight). Weights are adjustable via
the dashboard sidebar — the model re-runs instantly on every slider change.

Stocks are ranked cross-sectionally into **quintiles**:
- **Q1** (top 20%): long book candidates
- **Q5** (bottom 20%): short book candidates

---

### Backtest

| Parameter | Default |
|---|---|
| Rebalance frequency | Monthly |
| Long book | Q1 stocks (equal-weight) |
| Short book | Q5 stocks (equal-weight, dollar-neutral) |
| Transaction cost | 20 bps one-way |
| Benchmark | Equal-weight all-stock universe |

**Performance metrics computed:**

| Metric | Formula |
|---|---|
| Annualised return | Geometric CAGR |
| Sharpe ratio | Ann. return ÷ Ann. vol (risk-free = 0) |
| Max drawdown | Peak-to-trough decline |
| Calmar ratio | Ann. return ÷ \|Max drawdown\| |
| Win rate | Fraction of months with positive return |
| IC (Information Coefficient) | Spearman ρ(scores, next-month returns) |
| VaR 95% | 5th percentile monthly return |
| CVaR 95% | Mean of returns below VaR threshold |

---

### Dashboard Features

| Tab | Contents |
|---|---|
| Performance | Cumulative NAV vs benchmark, quintile return chart, return distribution |
| Factor Analysis | Alpha score bar chart, factor correlation heatmap, monthly IC bars |
| Portfolio Holdings | Long and short book tables with all factor scores, sector breakdown |
| Risk | Drawdown curve, rolling Sharpe, monthly turnover, full stats table |

**Interactive controls:**
- Factor weight sliders (real-time recomputation)
- Exchange filter: All / JSE / US
- Sector filter: All / Oil & Gas / Gold / Diversified Mining / Platinum / Coal / Energy
- Portfolio type: Long Only or Long-Short
- Transaction cost slider
- Date range picker (2018–2024)

---

## Data

All data is synthetically generated for portfolio demonstration purposes.
No real market data is used.

The simulation is designed to be **economically realistic**:
- Sector-level return drifts match historical commodity equity return profiles
- Cross-sectional return dispersion matches realistic stock-level volatility
- Fundamental ratios are calibrated to typical ranges for commodity companies
- Carry signals reflect observed backwardation/contango tendencies by sector

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11+ | Core language |
| Pandas | Data manipulation and time-series handling |
| NumPy | Numerical computation |
| SciPy | Spearman IC computation, statistical tests |
| Streamlit | Interactive dashboard |
| Plotly | All charts and visualisations |
| Jupyter | Exploratory data analysis notebook |

---

## Potential Extensions

- Replace synthetic data with real data via `yfinance` or Bloomberg API
- Add a fourth factor (e.g. Quality: ROE, debt/equity)
- Implement market-cap weighted portfolio construction
- Add walk-forward optimisation of factor weights
- Integrate with Streamlit Cloud for live public deployment
- Add Monte Carlo simulation for out-of-sample robustness testing

---

## Author

Built as a data science portfolio project combining quantitative finance and
applied data science techniques.

---

## Licence

MIT
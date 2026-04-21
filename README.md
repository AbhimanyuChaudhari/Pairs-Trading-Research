# Pairs Trading Research

A research-grade statistical arbitrage system — from cointegration testing to Kalman filter hedge ratios to walk-forward backtesting with full statistical significance analysis.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square)
![Statsmodels](https://img.shields.io/badge/statsmodels-cointegration-orange?style=flat-square)
![Kalman](https://img.shields.io/badge/Kalman%20Filter-dynamic%20hedge-green?style=flat-square)

---

## Research Question

*Do cointegrated equity pairs exhibit statistically significant mean reversion, and can a Kalman filter-based strategy generate risk-adjusted returns above a random baseline?*

---

## What Makes This Research-Grade

Most pairs trading implementations use static OLS hedge ratios and basic z-score signals. This project goes further:

**Cointegration testing with three methods:**
- Engle-Granger two-step test (standard)
- ADF test on spread residuals
- Hurst exponent (H < 0.5 = mean reverting)
- Universe scan across 25+ tickers with p-value heatmap

**Ornstein-Uhlenbeck process:**
- Fits the OU model `dX = θ(μ-X)dt + σdW` to each spread
- Estimates mean reversion speed (θ) and half-life
- Half-life informs optimal z-score window and holding period

**Kalman filter for dynamic hedge ratio:**
- Treats hedge ratio as a latent state that evolves over time
- Adapts to changing market relationships without look-ahead
- Compared against static OLS and rolling OLS with diagnostics

**Rigorous backtesting:**
- Walk-forward validation (no look-ahead bias)
- Realistic transaction costs
- Dollar-neutral position sizing

**Statistical significance tests:**
- Sharpe ratio t-test (Lo & MacKinlay 1990)
- Bootstrap confidence intervals (2000 samples)
- Monte Carlo permutation test (500 simulations)
- Rolling cointegration stability analysis

---

## Project Structure

```
Pairs-Trading-Research/
├── src/
│   ├── cointegration.py   # EG test, Johansen, Hurst, universe scan
│   ├── spread.py          # Spread construction, OU process, z-score
│   ├── kalman.py          # Kalman filter hedge ratio (from scratch)
│   └── backtest.py        # Walk-forward engine, portfolio backtest
├── notebooks/
│   ├── 01_pair_selection.ipynb  # Universe scan + cointegration heatmap
│   ├── 02_spread_analysis.ipynb # OU process + half-life + z-score
│   ├── 03_kalman_filter.ipynb   # Dynamic hedge ratio + diagnostics
│   ├── 04_backtest.ipynb        # Full backtest + walk-forward
│   └── 05_research.ipynb        # Statistical significance + regime analysis
├── data/                         # Generated pair data
├── requirements.txt
└── README.md
```

---

## Key Concepts

### Ornstein-Uhlenbeck Process
The spread between two cointegrated assets follows:
```
dX = θ(μ - X)dt + σdW
```
Where half-life = ln(2)/θ. A half-life of 20 days means the spread reverts halfway to its mean in 20 days — this is the optimal holding period for the strategy.

### Kalman Filter Hedge Ratio
Unlike static OLS, the Kalman filter treats the hedge ratio β as a time-varying state:
- **Observation equation:** y_t = β_t × x_t + ε_t  
- **Transition equation:** β_t = β_{t-1} + η_t

The `delta` parameter controls adaptation speed. Lower delta = slower but smoother.

### Walk-Forward Validation
Prevents overfitting by training on past data and testing on unseen future data:
- Train: 252 days (1 year)
- Test: 63 days (1 quarter)  
- Roll forward and repeat

---

## Getting Started

```bash
git clone https://github.com/AbhimanyuChaudhari/Pairs-Trading-Research.git
cd Pairs-Trading-Research
pip install -r requirements.txt
jupyter lab
```

Run notebooks in order: **01 → 02 → 03 → 04 → 05**

---

## Disclaimer

For educational and research purposes only. Not financial advice.

---

## Contact

**Abhimanyu Chaudhari** — MS Financial Technologies, NJIT  
[LinkedIn](http://www.linkedin.com/in/abhimanyu-chaudhari16) · [GitHub](https://github.com/AbhimanyuChaudhari) · abhimanyuchaudhari16@gmail.com

"""
spread.py
---------
Spread construction, Ornstein-Uhlenbeck process fitting,
half-life estimation, and z-score signal generation.

The Ornstein-Uhlenbeck (OU) process is the mathematical foundation
of pairs trading. It models mean-reverting behavior:
    dX = θ(μ - X)dt + σdW

Where:
    θ = mean reversion speed (half-life = ln(2)/θ)
    μ = long-run mean
    σ = volatility
    W = Wiener process (Brownian motion)
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import norm


# ── Spread Construction ───────────────────────────────────────────────────────

def compute_spread(s1: pd.Series, s2: pd.Series,
                    hedge_ratio: float = None,
                    method: str = 'ols') -> tuple:
    """
    Compute the spread between two price series.

    Methods:
        'ols'     : static OLS hedge ratio
        'rolling' : rolling OLS (window-based)
        'fixed'   : use provided hedge_ratio

    Returns (spread Series, hedge_ratio)
    """
    df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()

    if method == 'fixed' and hedge_ratio is not None:
        spread = df['s2'] - hedge_ratio * df['s1']
        return spread, hedge_ratio

    if method == 'ols' or hedge_ratio is None:
        X = sm.add_constant(df['s1'])
        model = sm.OLS(df['s2'], X).fit()
        hedge_ratio = model.params.iloc[1]
        spread = df['s2'] - hedge_ratio * df['s1']
        return spread, hedge_ratio

    if method == 'rolling':
        # Return rolling hedge ratio series instead
        raise NotImplementedError('Use rolling_hedge_ratio() for rolling method')

    return df['s2'] - hedge_ratio * df['s1'], hedge_ratio


def rolling_hedge_ratio(s1: pd.Series, s2: pd.Series,
                         window: int = 60) -> pd.Series:
    """
    Rolling OLS hedge ratio — adapts to changing relationships.
    Returns Series of hedge ratios of same length as inputs.
    """
    df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()
    ratios = pd.Series(np.nan, index=df.index)

    for i in range(window, len(df)):
        sub = df.iloc[i - window: i]
        X   = sm.add_constant(sub['s1'])
        res = sm.OLS(sub['s2'], X).fit()
        ratios.iloc[i] = res.params.iloc[1]

    return ratios


# ── Ornstein-Uhlenbeck Process ────────────────────────────────────────────────

def fit_ou_process(spread: pd.Series) -> dict:
    """
    Fit the Ornstein-Uhlenbeck process to a spread series using OLS.

    Discretized OU: ΔX_t = α + β*X_{t-1} + ε
    Where:
        θ = -β / dt  (mean reversion speed)
        μ = -α / β   (long-run mean)
        σ = std(ε) / sqrt(dt)

    Half-life = ln(2) / θ  (days to revert halfway to mean)
    """
    spread = spread.dropna()
    x_lag  = spread.shift(1).dropna()
    dx     = spread.diff().dropna()

    # Align
    idx    = x_lag.index.intersection(dx.index)
    x_lag  = x_lag.loc[idx]
    dx     = dx.loc[idx]

    # OLS: dx = alpha + beta * x_lag
    X   = sm.add_constant(x_lag)
    res = sm.OLS(dx, X).fit()

    alpha = res.params.iloc[0]
    beta  = res.params.iloc[1]

    # OU parameters
    theta     = -beta           # mean reversion speed
    mu        = -alpha / beta   # long-run mean
    sigma_eps = res.resid.std()
    sigma_ou  = sigma_eps * np.sqrt(2 * theta / (1 - np.exp(-2 * theta)))

    half_life = np.log(2) / theta if theta > 0 else np.inf

    return {
        'theta':      theta,       # mean reversion speed
        'mu':         mu,          # long-run mean
        'sigma':      sigma_ou,    # OU volatility
        'half_life':  half_life,   # days to half mean reversion
        'alpha':      alpha,
        'beta':       beta,
        'r_squared':  res.rsquared,
        'mean_reverting': theta > 0 and half_life < 252,
    }


def half_life_from_spread(spread: pd.Series) -> float:
    """Quick half-life estimate — convenience wrapper."""
    ou = fit_ou_process(spread)
    return ou['half_life']


# ── Z-Score Signal Generation ─────────────────────────────────────────────────

def compute_zscore(spread: pd.Series,
                    window: int = None,
                    use_rolling: bool = True) -> pd.Series:
    """
    Compute z-score of the spread for signal generation.

    If use_rolling=True: rolling mean and std (adapts over time)
    If use_rolling=False: global mean and std (simpler)
    """
    if use_rolling and window is not None:
        mu    = spread.rolling(window=window).mean()
        sigma = spread.rolling(window=window).std()
    else:
        mu    = spread.mean()
        sigma = spread.std()

    return (spread - mu) / (sigma + 1e-10)


def generate_signals(zscore: pd.Series,
                      entry_z: float = 2.0,
                      exit_z:  float = 0.5,
                      stop_z:  float = 3.5) -> pd.Series:
    """
    Generate trading signals from z-score.

    Signal values:
         1 = long spread (s2 cheap, s1 expensive: buy s2, sell s1)
        -1 = short spread (s2 expensive, s1 cheap: sell s2, buy s1)
         0 = flat / exit

    Entry: |z| > entry_z
    Exit:  |z| < exit_z
    Stop:  |z| > stop_z (risk management)
    """
    signals = pd.Series(0, index=zscore.index)
    position = 0

    for i in range(1, len(zscore)):
        z = zscore.iloc[i]

        if np.isnan(z):
            signals.iloc[i] = 0
            continue

        # Stop loss
        if abs(z) > stop_z:
            position = 0

        # Entry
        if position == 0:
            if z < -entry_z:
                position = 1    # spread below mean → long
            elif z > entry_z:
                position = -1   # spread above mean → short

        # Exit
        elif position == 1 and z > -exit_z:
            position = 0
        elif position == -1 and z < exit_z:
            position = 0

        signals.iloc[i] = position

    return signals


# ── Spread Statistics ──────────────────────────────────────────────────────────

def spread_statistics(spread: pd.Series) -> dict:
    """Comprehensive spread statistics for research reporting."""
    ou     = fit_ou_process(spread)
    adf_p  = None
    try:
        from statsmodels.tsa.stattools import adfuller
        adf_p = adfuller(spread.dropna())[1]
    except Exception:
        pass

    returns = spread.diff().dropna()

    return {
        'mean':         round(spread.mean(), 6),
        'std':          round(spread.std(), 6),
        'skewness':     round(float(spread.skew()), 4),
        'kurtosis':     round(float(spread.kurtosis()), 4),
        'half_life':    round(ou['half_life'], 2),
        'theta':        round(ou['theta'], 6),
        'mu_ou':        round(ou['mu'], 6),
        'r_squared':    round(ou['r_squared'], 4),
        'mean_reverting': ou['mean_reverting'],
        'adf_p_value':  round(adf_p, 4) if adf_p else None,
        'stationary':   (adf_p < 0.05) if adf_p else None,
        'n_obs':        len(spread.dropna()),
    }

"""
cointegration.py
----------------
Pair selection via cointegration testing.

Methods:
  - Engle-Granger two-step test
  - Johansen multivariate test
  - ADF stationarity test
  - Hurst exponent (mean reversion strength)
  - Full universe scan with p-value matrix
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')


# ── ADF Stationarity Test ─────────────────────────────────────────────────────

def adf_test(series: pd.Series, significance: float = 0.05) -> dict:
    """
    Augmented Dickey-Fuller test for stationarity.
    H0: Series has a unit root (non-stationary)
    H1: Series is stationary (mean-reverting)
    """
    result = adfuller(series.dropna(), autolag='AIC')
    return {
        'adf_stat':    result[0],
        'p_value':     result[1],
        'n_lags':      result[2],
        'critical_1%': result[4]['1%'],
        'critical_5%': result[4]['5%'],
        'stationary':  result[1] < significance,
    }


# ── Hurst Exponent ─────────────────────────────────────────────────────────────

def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """
    Hurst exponent measures mean reversion strength.
    H < 0.5 → mean reverting (good for pairs trading)
    H = 0.5 → random walk
    H > 0.5 → trending

    Uses R/S analysis (rescaled range).
    """
    series = series.dropna().values
    lags   = range(2, min(max_lag, len(series) // 2))
    tau    = []

    for lag in lags:
        # Standard deviation of differences at each lag
        tau.append(np.std(series[lag:] - series[:-lag]))

    tau = np.array(tau)
    lags_arr = np.array(list(lags))

    # Fit log-log relationship: log(tau) = H * log(lag) + const
    poly = np.polyfit(np.log(lags_arr), np.log(tau + 1e-10), 1)
    return poly[0]


# ── Engle-Granger Test ────────────────────────────────────────────────────────

def engle_granger_test(s1: pd.Series, s2: pd.Series,
                        significance: float = 0.05) -> dict:
    """
    Engle-Granger two-step cointegration test.

    Step 1: Regress s2 on s1 → get residuals
    Step 2: ADF test on residuals

    Returns detailed result including hedge ratio from step 1.
    """
    # Align series
    df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()
    if len(df) < 30:
        return {'cointegrated': False, 'p_value': 1.0, 'error': 'Not enough data'}

    score, p_value, crit_values = coint(df['s1'], df['s2'])

    # OLS hedge ratio
    import statsmodels.api as sm
    X = sm.add_constant(df['s1'])
    model = sm.OLS(df['s2'], X).fit()
    hedge_ratio = model.params.iloc[1]
    spread = df['s2'] - hedge_ratio * df['s1']

    spread_adf = adf_test(spread)
    hurst      = hurst_exponent(spread)

    return {
        'cointegrated':  p_value < significance,
        'p_value':       p_value,
        'eg_stat':       score,
        'crit_1%':       crit_values[0],
        'crit_5%':       crit_values[1],
        'hedge_ratio':   hedge_ratio,
        'spread_adf_p':  spread_adf['p_value'],
        'spread_stationary': spread_adf['stationary'],
        'hurst':         hurst,
        'n_obs':         len(df),
    }


# ── Johansen Test ──────────────────────────────────────────────────────────────

def johansen_test(df: pd.DataFrame, significance: float = 0.05) -> dict:
    """
    Johansen multivariate cointegration test.
    More powerful than Engle-Granger for multiple series.
    Tests number of cointegrating vectors.
    """
    try:
        result = coint_johansen(df.dropna(), det_order=0, k_ar_diff=1)
        # Trace statistic vs critical values (95%)
        trace_stats = result.lr1
        crit_vals   = result.cvt[:, 1]  # 95% critical values
        n_cointegrating = (trace_stats > crit_vals).sum()

        return {
            'n_cointegrating_vectors': int(n_cointegrating),
            'cointegrated': n_cointegrating >= 1,
            'trace_stats':  trace_stats.tolist(),
            'crit_vals_95': crit_vals.tolist(),
            'eigenvectors': result.evec.tolist(),
        }
    except Exception as e:
        return {'cointegrated': False, 'error': str(e)}


# ── Universe Scan ─────────────────────────────────────────────────────────────

def scan_universe(prices: pd.DataFrame,
                   significance: float = 0.05,
                   verbose: bool = True) -> pd.DataFrame:
    """
    Test all pairs in a universe for cointegration.

    Parameters
    ----------
    prices      : DataFrame of price series, columns = tickers
    significance: p-value threshold

    Returns DataFrame ranked by cointegration strength.
    """
    tickers = prices.columns.tolist()
    results = []

    total_pairs = len(list(combinations(tickers, 2)))
    if verbose:
        print(f'Testing {total_pairs} pairs...')

    for i, (t1, t2) in enumerate(combinations(tickers, 2)):
        s1 = prices[t1].dropna()
        s2 = prices[t2].dropna()

        # Align
        common = s1.index.intersection(s2.index)
        if len(common) < 60:
            continue

        eg = engle_granger_test(s1.loc[common], s2.loc[common], significance)

        results.append({
            'Ticker 1':        t1,
            'Ticker 2':        t2,
            'p_value':         round(eg['p_value'], 4),
            'Cointegrated':    eg['cointegrated'],
            'Hedge Ratio':     round(eg.get('hedge_ratio', np.nan), 4),
            'Spread ADF p':    round(eg.get('spread_adf_p', np.nan), 4),
            'Hurst':           round(eg.get('hurst', np.nan), 4),
            'N Obs':           eg.get('n_obs', 0),
        })

        if verbose and (i + 1) % 10 == 0:
            print(f'  {i+1}/{total_pairs} pairs tested...')

    df_results = pd.DataFrame(results)
    if len(df_results) == 0:
        return df_results

    df_results = df_results.sort_values('p_value').reset_index(drop=True)
    if verbose:
        n_coint = df_results['Cointegrated'].sum()
        print(f'\nFound {n_coint} cointegrated pairs out of {len(df_results)} tested')

    return df_results

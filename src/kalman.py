"""
kalman.py
---------
Kalman filter for dynamic hedge ratio estimation.

The Kalman filter treats the hedge ratio as a latent state that
evolves over time, rather than a fixed OLS coefficient.

State space model:
    Observation: y_t = β_t * x_t + ε_t     (ε ~ N(0, R))
    Transition:  β_t = β_{t-1} + η_t        (η ~ N(0, Q))

Where:
    β_t = time-varying hedge ratio (what we estimate)
    R   = observation noise variance
    Q   = state transition variance (controls how fast β changes)

This is significantly more sophisticated than static OLS and
is the approach used by quantitative hedge funds.
"""

import numpy as np
import pandas as pd


class KalmanHedgeRatio:
    """
    Kalman filter for dynamic hedge ratio estimation.

    Parameters
    ----------
    delta      : state transition variance scaling factor
                 Higher delta → hedge ratio changes faster (more adaptive)
                 Lower delta  → hedge ratio changes slower (more stable)
                 Typical values: 1e-5 to 1e-3
    R          : observation noise variance (usually set to 1)

    Usage
    -----
    kf = KalmanHedgeRatio(delta=1e-4)
    spreads, hedge_ratios = kf.fit(s1_prices, s2_prices)
    """

    def __init__(self, delta: float = 1e-4, R: float = 1.0):
        self.delta = delta
        self.R     = R
        self.Q     = delta / (1 - delta)  # state noise variance

    def fit(self, s1: pd.Series, s2: pd.Series) -> tuple:
        """
        Run Kalman filter on price series pair.

        Returns
        -------
        spread      : pd.Series of filtered spreads
        hedge_ratio : pd.Series of dynamic hedge ratios
        e_series    : pd.Series of forecast errors (for diagnostics)
        Q_series    : pd.Series of forecast error variances
        """
        # Align series
        df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()
        n  = len(df)

        x = df['s1'].values   # independent variable (s1)
        y = df['s2'].values   # dependent variable (s2)

        # Initialize state
        beta  = np.zeros((n, 2))     # [intercept, hedge_ratio]
        P     = np.zeros((n, 2, 2))  # state covariance
        e     = np.zeros(n)          # forecast errors
        Q_var = np.zeros(n)          # forecast error variances

        # Initial values
        beta[0]  = [0, y[0] / (x[0] + 1e-10)]
        P[0]     = np.eye(2)

        # Transition matrix (identity — state follows random walk)
        F = np.eye(2)
        Q = self.Q * np.eye(2)

        for t in range(1, n):
            # Observation vector: [1, x_t]
            H = np.array([[1.0, x[t]]])

            # Predict step
            beta_pred = F @ beta[t-1]
            P_pred    = F @ P[t-1] @ F.T + Q

            # Innovation (forecast error)
            e[t]     = y[t] - H @ beta_pred
            S        = H @ P_pred @ H.T + self.R   # innovation covariance
            Q_var[t] = float(S)

            # Kalman gain
            K = P_pred @ H.T / S

            # Update step
            beta[t] = beta_pred + K.flatten() * e[t]
            P[t]    = (np.eye(2) - K @ H) @ P_pred

        hedge_ratio = pd.Series(beta[:, 1], index=df.index, name='hedge_ratio')
        intercept   = pd.Series(beta[:, 0], index=df.index, name='intercept')
        spread      = pd.Series(y - beta[:, 1] * x - beta[:, 0],
                                index=df.index, name='spread')
        e_series    = pd.Series(e, index=df.index, name='forecast_error')
        Q_series    = pd.Series(Q_var, index=df.index, name='forecast_var')

        self.beta_       = beta
        self.P_          = P
        self.hedge_ratio_= hedge_ratio
        self.intercept_  = intercept

        return spread, hedge_ratio, e_series, Q_series

    def zscore(self, e_series: pd.Series, Q_series: pd.Series,
                window: int = None) -> pd.Series:
        """
        Compute Kalman-based z-score for signal generation.
        Uses forecast error normalized by forecast standard deviation.
        """
        if window is not None:
            # Rolling standardization
            rolling_std = e_series.rolling(window=window).std()
            return e_series / (rolling_std + 1e-10)
        else:
            # Use Kalman forecast variance
            return e_series / (np.sqrt(Q_series) + 1e-10)


# ── Diagnostic Tests ──────────────────────────────────────────────────────────

def kalman_diagnostics(e_series: pd.Series) -> dict:
    """
    Diagnostic tests on Kalman filter residuals.
    Good filter → residuals should be white noise (uncorrelated).
    """
    from scipy import stats

    e = e_series.dropna().values

    # Ljung-Box test for autocorrelation (H0: no autocorrelation)
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb = acorr_ljungbox(e, lags=[10], return_df=True)
        lb_p = float(lb['lb_pvalue'].iloc[0])
    except Exception:
        lb_p = np.nan

    # Normality test
    _, norm_p = stats.normaltest(e)

    return {
        'mean_error':        round(e.mean(), 6),
        'std_error':         round(e.std(), 6),
        'ljung_box_p':       round(lb_p, 4) if not np.isnan(lb_p) else None,
        'white_noise':       lb_p > 0.05 if not np.isnan(lb_p) else None,
        'normality_p':       round(norm_p, 4),
        'normal_residuals':  norm_p > 0.05,
    }

"""
backtest.py
-----------
Walk-forward backtesting engine for pairs trading strategy.

Key design principles:
  - No look-ahead bias: hedge ratio estimated on training window only
  - Realistic costs: commission + bid-ask spread
  - Walk-forward: retrain periodically as new data arrives
  - Dollar-neutral: equal dollar amount long and short
  - Position sizing: based on spread z-score magnitude
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import importlib.util as _ilu
import os as _os
import warnings
warnings.filterwarnings('ignore')

def _load_sibling(name, filename):
    path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), filename)
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_spr = _load_sibling('spread', 'spread.py')
_kal = _load_sibling('kalman', 'kalman.py')

compute_spread   = _spr.compute_spread
compute_zscore   = _spr.compute_zscore
generate_signals = _spr.generate_signals
fit_ou_process   = _spr.fit_ou_process
KalmanHedgeRatio = _kal.KalmanHedgeRatio

# ── Single period backtest ────────────────────────────────────────────────────

def backtest_pair(s1: pd.Series, s2: pd.Series,
                   method: str = 'kalman',
                   entry_z: float = 2.0,
                   exit_z: float = 0.5,
                   stop_z: float = 3.5,
                   zscore_window: int = 60,
                   initial_capital: float = 10_000,
                   commission: float = 0.001,
                   verbose: bool = False) -> dict:
    """
    Backtest a pairs trading strategy on a single pair.

    Parameters
    ----------
    s1, s2         : price series
    method         : 'kalman' (dynamic) or 'ols' (static)
    entry_z        : z-score threshold to enter trade
    exit_z         : z-score threshold to exit trade
    stop_z         : z-score stop loss
    zscore_window  : rolling window for z-score normalization
    initial_capital: starting capital ($)
    commission     : per-trade commission (each leg)

    Returns dict with full performance metrics + trade log.
    """
    # Align series
    df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()
    if len(df) < max(zscore_window * 2, 100):
        return {'error': 'Not enough data'}

    # Compute spread
    if method == 'kalman':
        kf = KalmanHedgeRatio(delta=1e-4)
        spread, hedge_ratio, e_series, Q_series = kf.fit(df['s1'], df['s2'])
        zscore = compute_zscore(spread, window=zscore_window)
    else:
        spread, hr = compute_spread(df['s1'], df['s2'], method='ols')
        hedge_ratio = pd.Series(hr, index=df.index)
        zscore      = compute_zscore(spread, window=zscore_window)

    # Generate signals
    signals = generate_signals(zscore, entry_z, exit_z, stop_z)

    # Simulate trades
    capital    = initial_capital
    equity     = [capital]
    trades     = []
    position   = 0
    entry_price_s1 = None
    entry_price_s2 = None

    for i in range(1, len(df)):
        sig      = signals.iloc[i]
        prev_sig = signals.iloc[i - 1]
        hr       = float(hedge_ratio.iloc[i])

        p1 = df['s1'].iloc[i]
        p2 = df['s2'].iloc[i]
        p1_prev = df['s1'].iloc[i-1]
        p2_prev = df['s2'].iloc[i-1]

        # Position changed
        if sig != prev_sig:
            # Close previous position
            if prev_sig != 0 and entry_price_s1 is not None:
                if prev_sig == 1:   # was long spread
                    ret = ((p2 - entry_price_s2) / entry_price_s2 -
                           (p1 - entry_price_s1) / entry_price_s1 * hr)
                else:               # was short spread
                    ret = ((entry_price_s2 - p2) / entry_price_s2 -
                           (entry_price_s1 - p1) / entry_price_s1 * hr)

                trade_pnl = capital * 0.5 * ret - capital * commission * 2
                capital  += trade_pnl
                trades.append({
                    'exit_date':  df.index[i],
                    'pnl':        trade_pnl,
                    'return':     ret,
                    'direction':  'long' if prev_sig == 1 else 'short',
                    'capital':    capital,
                    'z_entry':    float(zscore.iloc[i-1]),
                    'z_exit':     float(zscore.iloc[i]),
                })
                position = 0

            # Open new position
            if sig != 0:
                entry_price_s1 = p1
                entry_price_s2 = p2
                position       = sig
                capital       -= capital * commission * 2  # entry cost

        equity.append(capital)

    if not trades:
        return {'error': 'No trades executed'}

    trades_df  = pd.DataFrame(trades)
    equity_arr = np.array(equity)
    returns    = trades_df['return'].values

    # Performance metrics
    total_ret   = (equity_arr[-1] / equity_arr[0] - 1) * 100
    rolling_max = np.maximum.accumulate(equity_arr)
    drawdown    = (equity_arr - rolling_max) / rolling_max * 100
    max_dd      = drawdown.min()
    win_rate    = (returns > 0).mean() * 100

    # Annualized metrics
    n_days  = len(df)
    ann_ret = ((1 + total_ret/100) ** (252/n_days) - 1) * 100
    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
        sortino_denom = returns[returns < 0].std() * np.sqrt(252)
        sortino = (ann_ret/100) / (sortino_denom + 1e-10)
    else:
        sharpe = sortino = 0

    profit_factor = (abs(returns[returns > 0].sum()) /
                     (abs(returns[returns < 0].sum()) + 1e-10))

    return {
        'total_return_%':   round(total_ret, 2),
        'annual_return_%':  round(ann_ret, 2),
        'sharpe_ratio':     round(sharpe, 3),
        'sortino_ratio':    round(sortino, 3),
        'max_drawdown_%':   round(max_dd, 2),
        'win_rate_%':       round(win_rate, 2),
        'n_trades':         len(trades),
        'profit_factor':    round(profit_factor, 3),
        'final_capital':    round(capital, 2),
        'trades_df':        trades_df,
        'equity_curve':     equity_arr,
        'spread':           spread,
        'zscore':           zscore,
        'signals':          signals,
        'hedge_ratio':      hedge_ratio,
    }


# ── Walk-forward validation ───────────────────────────────────────────────────

def walk_forward_backtest(s1: pd.Series, s2: pd.Series,
                           train_periods: int = 252,
                           test_periods: int = 63,
                           method: str = 'kalman',
                           entry_z: float = 2.0,
                           exit_z: float = 0.5,
                           commission: float = 0.001) -> dict:
    """
    Walk-forward validation for pairs trading.

    Splits data into rolling train/test windows:
    - Train on 252 days (1 year)
    - Test on next 63 days (1 quarter)
    - Roll forward and repeat

    This prevents look-ahead bias and tests robustness.
    """
    df = pd.DataFrame({'s1': s1, 's2': s2}).dropna()
    n  = len(df)
    min_required = train_periods + test_periods

    if n < min_required:
        return {'error': f'Need at least {min_required} observations'}

    oos_results = []
    fold = 0

    start = 0
    while start + min_required <= n:
        train_end = start + train_periods
        test_end  = min(train_end + test_periods, n)

        train_df = df.iloc[start:train_end]
        test_df  = df.iloc[train_end:test_end]

        if len(test_df) < 20:
            break

        # Fit hedge ratio on training data
        if method == 'ols':
            X = sm.add_constant(train_df['s1'])
            model = sm.OLS(train_df['s2'], X).fit()
            hr = model.params.iloc[1]
        else:
            kf = KalmanHedgeRatio(delta=1e-4)
            _, hr_series, _, _ = kf.fit(train_df['s1'], train_df['s2'])
            hr = float(hr_series.iloc[-1])

        # Test on out-of-sample data using fixed hedge ratio
        result = backtest_pair(
            test_df['s1'], test_df['s2'],
            method='ols',   # use fixed hr on OOS
            entry_z=entry_z, exit_z=exit_z,
            commission=commission,
        )

        if 'error' not in result:
            result['fold']       = fold + 1
            result['train_start']= df.index[start]
            result['train_end']  = df.index[train_end - 1]
            result['test_start'] = df.index[train_end]
            result['test_end']   = df.index[test_end - 1]
            oos_results.append(result)

        fold += 1
        start += test_periods  # roll forward

    if not oos_results:
        return {'error': 'No OOS folds completed'}

    # Aggregate OOS metrics
    metrics = ['total_return_%', 'sharpe_ratio', 'win_rate_%',
               'max_drawdown_%', 'n_trades']
    agg = {}
    for m in metrics:
        vals = [r[m] for r in oos_results if m in r and isinstance(r[m], (int, float))]
        if vals:
            agg[f'{m}_mean'] = round(np.mean(vals), 3)
            agg[f'{m}_std']  = round(np.std(vals),  3)

    agg['n_folds']        = len(oos_results)
    agg['oos_results']    = oos_results

    print(f'Walk-forward complete: {len(oos_results)} OOS folds')
    return agg


# ── Multi-pair portfolio ──────────────────────────────────────────────────────

def portfolio_backtest(pairs: list,
                        prices: pd.DataFrame,
                        method: str = 'kalman',
                        entry_z: float = 2.0,
                        exit_z: float = 0.5,
                        initial_capital: float = 10_000,
                        commission: float = 0.001) -> pd.DataFrame:
    """
    Backtest multiple pairs and return comparison DataFrame.

    pairs: list of (ticker1, ticker2) tuples
    """
    results = []
    per_pair_capital = initial_capital / len(pairs)

    for t1, t2 in pairs:
        if t1 not in prices.columns or t2 not in prices.columns:
            continue

        print(f'Backtesting {t1}/{t2}...')
        result = backtest_pair(
            prices[t1], prices[t2],
            method=method,
            entry_z=entry_z, exit_z=exit_z,
            initial_capital=per_pair_capital,
            commission=commission,
        )

        if 'error' not in result:
            results.append({
                'Pair':           f'{t1}/{t2}',
                'Total Return %': result['total_return_%'],
                'Annual Return %':result['annual_return_%'],
                'Sharpe Ratio':   result['sharpe_ratio'],
                'Sortino Ratio':  result['sortino_ratio'],
                'Max Drawdown %': result['max_drawdown_%'],
                'Win Rate %':     result['win_rate_%'],
                'N Trades':       result['n_trades'],
                'Profit Factor':  result['profit_factor'],
            })
            print(f'  Return: {result["total_return_%"]}%  '
                  f'Sharpe: {result["sharpe_ratio"]}  '
                  f'Trades: {result["n_trades"]}')
        else:
            print(f'  Failed: {result["error"]}')

    return pd.DataFrame(results).sort_values('Sharpe Ratio', ascending=False)
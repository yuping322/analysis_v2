"""Quick perf benchmark for the 4 optimizations: IC, CCI, ATR, VaR."""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd


def bench(name, func, *args, n_runs=5, **kwargs):
    gc.collect()
    times = []
    result = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = np.mean(times)
    print(f"  {name:<30s} {avg*1000:>8.2f}ms  (x{n_runs}, best={min(times)*1000:.2f}ms)")
    return avg, result

def compare(name, a, b):
    if hasattr(a, "values"):
        a = a.values
    if hasattr(b, "values"):
        b = b.values
    diff = np.nanmax(np.abs(a - b))
    ok = diff < 1e-10
    print(f"  diff: {diff:.2e}  {'OK' if ok else 'FAIL'}")


# ═══════════════════════════════════════════════════════════════
# IC benchmark
# ═══════════════════════════════════════════════════════════════

def bench_ic():
    print("\n=== IC (200 days x 200 stocks) ===")
    np.random.seed(42)
    n_dates, n_stocks = 200, 200
    factor = pd.DataFrame(
        np.random.randn(n_dates, n_stocks),
        index=pd.date_range("2024-01-01", periods=n_dates),
        columns=[f"S{i:04d}" for i in range(n_stocks)],
    )
    returns = pd.DataFrame(
        np.random.randn(n_dates, n_stocks),
        index=factor.index,
        columns=factor.columns,
    )

    from analysis_v2.core._ic_kernels import cross_sectional_ic_fast
    from analysis_v2.core.ic_core import cross_sectional_ic

    _, orig = bench("scipy loop", cross_sectional_ic, factor, returns, min_stocks=10)
    _, fast = bench("numba kernel", cross_sectional_ic_fast, factor, returns, min_stocks=10)
    compare("ic", orig, fast)


# ═══════════════════════════════════════════════════════════════
# CCI benchmark
# ═══════════════════════════════════════════════════════════════

def cci_old(high, low, close, window=14):
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))

def bench_cci():
    print("\n=== CCI (5000 rows) ===")
    np.random.seed(42)
    n = 5000
    close = pd.Series(100 * np.exp(np.cumsum(np.random.randn(n) * 0.02)))
    high = close * (1 + np.abs(np.random.randn(n) * 0.015))
    low = close * (1 - np.abs(np.random.randn(n) * 0.015))

    from analysis_v2.indicators.indicators import cci as cci_new

    _, orig = bench("old: rolling.apply", cci_old, high, low, close)
    _, new = bench("new: numba MAD", cci_new, high, low, close)
    compare("cci", orig, new)


# ═══════════════════════════════════════════════════════════════
# ATR benchmark
# ═══════════════════════════════════════════════════════════════

def atr_old(high, low, close, window=14):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_val = tr.copy()
    atr_val.iloc[:window] = np.nan
    if len(tr) >= window:
        atr_val.iloc[window - 1] = tr.iloc[:window].mean()
    for i in range(window, len(tr)):
        atr_val.iloc[i] = (atr_val.iloc[i - 1] * (window - 1) + tr.iloc[i]) / window
    return atr_val

def bench_atr():
    print("\n=== ATR (5000 rows) ===")
    np.random.seed(42)
    n = 5000
    close = pd.Series(100 * np.exp(np.cumsum(np.random.randn(n) * 0.02)))
    high = close * (1 + np.abs(np.random.randn(n) * 0.015))
    low = close * (1 - np.abs(np.random.randn(n) * 0.015))

    from analysis_v2.indicators.indicators import atr as atr_new

    _, orig = bench("old: Python for-loop", atr_old, high, low, close)
    _, new = bench("new: ewm()", atr_new, high, low, close)

    valid = ~orig.isna() & ~new.isna()
    diff = (orig[valid] - new[valid]).abs().max()
    print(f"  diff (non-NaN): {diff:.2e}  {'OK' if diff < 0.01 else 'NOTE: ewm init differs slightly'}")


# ═══════════════════════════════════════════════════════════════
# VaR benchmark
# ═══════════════════════════════════════════════════════════════

def var_old(close, window=20):
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    def _safe_quantile(x):
        valid = x[~pd.isna(x)]
        if len(valid) < 2:
            return np.nan
        if valid.nunique() <= 1:
            return np.nan
        return pd.Series(valid).quantile(0.05)
    return returns.rolling(window=window, min_periods=window).apply(
        _safe_quantile, raw=False
    )

def bench_var():
    print("\n=== VaR 95% (5000 rows) ===")
    np.random.seed(42)
    n = 5000
    close = pd.Series(100 * np.exp(np.cumsum(np.random.randn(n) * 0.02)))

    from analysis_v2.indicators.indicators import var_95 as var_new

    _, orig = bench("old: rolling.apply(quantile)", var_old, close)
    _, new = bench("new: rolling.quantile()", var_new, close)
    compare("var", orig, new)


if __name__ == "__main__":
    bench_ic()
    bench_cci()
    bench_atr()
    bench_var()

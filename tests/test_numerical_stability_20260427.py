"""
Numerical Stability Audit Test Script
Run date: 2026-04-27

Tests 8 factors for numerical instability:
1. bias_5          - division by MA (can be 0)
2. boll_width      - division by mid band (can be 0)
3. vwap            - division by volume rolling sum (can be 0)
4. trix_5          - division by shifted triple-EMA (can be 0)
5. bear_power      - division by close (can be 0)
6. downside_risk   - rolling std of negative-only returns
7. cube_of_size    - log(market_cap)^3 - potential overflow for large caps
8. intermittency   - division by r4_sum (can be 0)

Test scenarios per factor:
  - normal: synthetic OHLCV / price data
  - zero_denominator: denominator component set to 0
  - near_zero: denominator at 1e-15
  - all_same: all values identical (std=0)
  - nan_input: one NaN in input
  - extreme_large: values at 1e100
  - inf_input: one inf in input
"""

import sys
import warnings
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

# Ensure deterministic results
np.random.seed(42)

results = []

# ── Helper: synthetic data ────────────────────────────────────────
def make_ohlcv(n=300, base_price=100.0, vol=0.02):
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    returns = np.random.normal(0, vol, n)
    prices = base_price * np.exp(np.cumsum(returns))
    highs = prices * (1 + np.abs(np.random.normal(0, vol * 0.5, n)))
    lows = prices * (1 - np.abs(np.random.normal(0, vol * 0.5, n)))
    opens = prices * (1 + np.random.normal(0, vol * 0.3, n))
    volumes = np.random.uniform(1e6, 1e8, n)
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows,
        "close": prices, "volume": volumes
    }, index=dates)


def make_minute_data(n=48, base_price=100.0, vol=0.001):
    dates = pd.date_range("2024-01-01", periods=n, freq="5min")
    returns = np.random.normal(0, vol, n)
    prices = base_price * np.exp(np.cumsum(returns))
    volumes = np.random.uniform(1e4, 1e6, n)
    return pd.DataFrame({
        "close": prices, "volume": volumes,
        "open": prices * 0.999, "high": prices * 1.001, "low": prices * 0.999
    }, index=dates)


# ── Indicator implementations (replicated from analysis_v2.indicators) ──
def _ma(series, window):
    return series.rolling(window=window).mean()


def _boll(close, window=20, std_dev=2):
    mid = _ma(close, window)
    std = close.rolling(window=window).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


# ── Result analysis ───────────────────────────────────────────────
def analyze_result(name, result, scenario):
    if isinstance(result, pd.DataFrame):
        values = result.values.ravel()
    elif isinstance(result, pd.Series):
        values = result.values
    else:
        values = np.array([result]) if not isinstance(result, (list, tuple)) else np.array(result)

    values = np.asarray(values, dtype=float)
    total = len(values)
    finite = np.isfinite(values)
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    finite_count = int(finite.sum())

    issues = []

    # Check for unexpected inf
    if inf_count > 0:
        pos_inf = int((values == np.inf).sum())
        neg_inf = int((values == -np.inf).sum())
        issues.append(f"inf: {inf_count} (pos={pos_inf}, neg={neg_inf})")

    # Check for NaN spread
    if nan_count > 0 and nan_count == total:
        issues.append("all-NaN output")
    elif nan_count > 0:
        pct = nan_count / total * 100
        if pct > 50:
            issues.append(f"high NaN ratio: {nan_count}/{total} ({pct:.1f}%)")

    # Check for extremely large values
    finite_vals = values[finite]
    if len(finite_vals) > 0:
        max_abs = np.abs(finite_vals).max()
        if max_abs > 1e15:
            issues.append(f"extremely large value: {max_abs:.2e}")

    status = "FAIL" if any("inf" in i for i in issues) else ("WARN" if issues else "PASS")
    return status, {
        "name": name,
        "scenario": scenario,
        "total": total,
        "finite": finite_count,
        "nan": nan_count,
        "inf": inf_count,
        "issues": "; ".join(issues) if issues else "clean"
    }


def test_factor(name, compute_fn, scenarios):
    factor_results = []
    for scenario_name, build_data_fn in scenarios:
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                data = build_data_fn()
                result = compute_fn(data)
                status, detail = analyze_result(name, result, scenario_name)
                detail["warnings"] = len(w)
                detail["status"] = status
                if w:
                    detail["warning_msgs"] = [str(x.message) for x in w[:3]]
                results.append(detail)
                factor_results.append((scenario_name, status, detail))
        except Exception as e:
            exc_type = type(e).__name__
            exc_msg = str(e)[:200]
            results.append({
                "name": name,
                "scenario": scenario_name,
                "total": 0, "finite": 0, "nan": 0, "inf": 0,
                "issues": f"EXCEPTION: {exc_type}: {exc_msg}",
                "status": "FAIL"
            })
            factor_results.append((scenario_name, "FAIL", {"exception": f"{exc_type}: {exc_msg}"}))
    return factor_results


# ═══════════════════════════════════════════════════════════════════
# Factor implementations (replicated from factor modules)
# ═══════════════════════════════════════════════════════════════════

# ── Factor 1: bias_5 (factors/technical.py) ───────────────────────
def bias_5_compute(df):
    ma_val = _ma(df['close'], 5)
    return (df['close'] - ma_val) / ma_val * 100

# ── Factor 2: boll_width (factors/technical.py) ───────────────────
def boll_width_compute(df):
    upper, mid, lower = _boll(df['close'])
    mid_safe = mid.replace(0, np.nan)
    return (upper - lower) / mid_safe

# ── Factor 3: vwap (factors/technical.py) ─────────────────────────
def vwap_compute(df):
    window = 20
    cv = df['close'] * df['volume']
    vol_sum = df['volume'].rolling(window=window).sum()
    vol_sum_safe = vol_sum.replace(0, np.nan)
    return cv.rolling(window=window).sum() / vol_sum_safe

# ── Factor 4: trix_5 (factors/momentum.py) ────────────────────────
def trix_5_compute(df):
    tr1 = df['close'].ewm(span=5, adjust=False).mean()
    tr2 = tr1.ewm(span=5, adjust=False).mean()
    tr3 = tr2.ewm(span=5, adjust=False).mean()
    return (tr3 - tr3.shift(1)) / tr3.shift(1) * 100

# ── Factor 5: bear_power (factors/momentum.py) ────────────────────
def bear_power_compute(df):
    ema13 = df['close'].ewm(span=13, adjust=False).mean()
    return (df['low'] - ema13) / df['close']

# ── Factor 6: downside_risk (factors/volatility_extended.py) ──────
def downside_risk_compute(df):
    returns = np.log(df['close'] / df['close'].shift(1))
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return np.nan
        return negative.std()
    return returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)

# ── Factor 7: cube_of_size (factors/style_value.py) ───────────────
def cube_of_size_compute(mc_series):
    valid = mc_series > 0
    result = pd.Series(dtype=float, index=mc_series.index)
    ln_mc = np.log(mc_series[valid])
    result[valid] = ln_mc ** 3
    result[~valid] = np.nan
    return result

# ── Factor 8: intermittency (factors/intraday_volatility.py) ──────
def intermittency_compute(df):
    returns = df["close"].pct_change().dropna()
    if len(returns) < 2:
        return pd.Series(dtype=float)
    r2_sum = float(np.sum(returns**2))
    r4_sum = float(np.sum(returns**4))
    if r4_sum == 0.0:
        return pd.Series(dtype=float)
    intermittency = (r2_sum**2) / r4_sum
    return pd.Series([intermittency])


# ═══════════════════════════════════════════════════════════════════
# Test scenarios
# ═══════════════════════════════════════════════════════════════════

# ── bias_5 scenarios ──────────────────────────────────────────────
bias_5_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("all_same_close", lambda: make_ohlcv().assign(close=100.0)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("extreme_prices", lambda: make_ohlcv(base_price=1e100)),
]

# ── boll_width scenarios ──────────────────────────────────────────
boll_width_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("all_same", lambda: make_ohlcv().assign(close=100.0)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("extreme_prices", lambda: make_ohlcv(base_price=1e100)),
]

# ── vwap scenarios ────────────────────────────────────────────────
vwap_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("zero_volume", lambda: make_ohlcv().assign(volume=0.0)),
    ("near_zero_volume", lambda: make_ohlcv().assign(volume=1e-15)),
    ("all_zero_close_vol", lambda: make_ohlcv().assign(close=0.0, volume=0.0)),
    ("nan_in_volume", lambda: (lambda d: d.assign(volume=d['volume'].where(d.index != d.index[5], np.nan)))(make_ohlcv())),
]

# ── trix_5 scenarios ──────────────────────────────────────────────
trix_5_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same", lambda: make_ohlcv().assign(close=100.0)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero", lambda: make_ohlcv(base_price=1e-15)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
]

# ── bear_power scenarios ──────────────────────────────────────────
bear_power_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("all_same", lambda: make_ohlcv().assign(close=100.0, low=100.0)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
]

# ── downside_risk scenarios ───────────────────────────────────────
downside_risk_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same", lambda: make_ohlcv().assign(close=100.0)),
    ("always_up", lambda: make_ohlcv().assign(close=np.linspace(100, 200, 300))),
    ("always_down", lambda: make_ohlcv().assign(close=np.linspace(200, 100, 300))),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("zero_price", lambda: make_ohlcv().assign(close=0.0)),
]

# ── cube_of_size scenarios ────────────────────────────────────────
cube_of_size_scenarios = [
    ("normal", lambda: pd.Series(np.random.lognormal(20, 1, 300))),
    ("zero_market_cap", lambda: pd.Series(np.random.lognormal(20, 1, 300)).where(
        np.random.RandomState(42).random(300) > 0.05, 0.0
    )),
    ("tiny_market_cap", lambda: pd.Series(np.ones(300) * 1e-10)),
    ("huge_market_cap", lambda: pd.Series(np.ones(300) * 1e100)),
    ("negative_market_cap", lambda: pd.Series(np.random.lognormal(20, 1, 300)).where(
        np.random.RandomState(43).random(300) > 0.05, -1.0
    )),
    ("nan_market_cap", lambda: (lambda s: s.where(np.random.RandomState(44).random(300) > 0.05, np.nan))(
        pd.Series(np.random.lognormal(20, 1, 300))
    )),
]

# ── intermittency scenarios ───────────────────────────────────────
intermittency_scenarios = [
    ("normal", lambda: make_minute_data()),
    ("all_same", lambda: make_minute_data().assign(close=100.0)),
    ("extreme_returns", lambda: make_minute_data().assign(
        close=np.array([100.0] + [1e50] + [100.0] * 46)
    )),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[5], np.nan)))(make_minute_data())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[5], np.inf)))(make_minute_data())),
    ("tiny_moves", lambda: make_minute_data().assign(close=100.0 + np.arange(48) * 1e-15)),
]


# ═══════════════════════════════════════════════════════════════════
# Run all tests
# ═══════════════════════════════════════════════════════════════════
print("=" * 80)
print("NUMERICAL STABILITY AUDIT - 2026-04-27")
print("=" * 80)

all_factors = [
    ("bias_5 (division by MA=0)", bias_5_compute, bias_5_scenarios),
    ("boll_width (division by mid=0)", boll_width_compute, boll_width_scenarios),
    ("vwap (division by vol_sum=0)", vwap_compute, vwap_scenarios),
    ("trix_5 (division by shifted EMA=0)", trix_5_compute, trix_5_scenarios),
    ("bear_power (division by close=0)", bear_power_compute, bear_power_scenarios),
    ("downside_risk (rolling std of negatives)", downside_risk_compute, downside_risk_scenarios),
    ("cube_of_size (log^3 overflow)", cube_of_size_compute, cube_of_size_scenarios),
    ("intermittency (division by r4_sum=0)", intermittency_compute, intermittency_scenarios),
]

for factor_name, compute_fn, scenarios in all_factors:
    print(f"\n--- Testing: {factor_name} ---")
    factor_results = test_factor(factor_name, compute_fn, scenarios)
    for scen, status, detail in factor_results:
        issues = detail.get("issues", "clean")
        print(f"  {scen:30s}  {status:5s}  {issues}")

# ── Summary ───────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

status_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
for r in results:
    s = r.get("status", "PASS")
    status_counts[s] = status_counts.get(s, 0) + 1

total = sum(status_counts.values())
for s, c in sorted(status_counts.items()):
    print(f"  {s}: {c}/{total} ({c/total*100:.1f}%)")

print(f"\nTotal tests: {total}")

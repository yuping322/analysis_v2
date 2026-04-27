"""
Numerical Stability Audit Test Script - Round 3
Date: 2026-04-27 23:00

Tests 10 factors for numerical instability across 10 edge-case scenarios.

Audited factors (10):
  1. kama_ratio_20          - division by KAMA (numba-accelerated, recursive computation)
  2. efficiency_ratio_20    - division with epsilon, rolling abs-sum (overflow risk)
  3. cube_of_size           - log(market_cap)^3 (overflow for extreme caps)
  4. davol_5                - division by 120-day MA volume (can be 0 for long windows)
  5. vosc                   - division by VEMA26 (volume EMA, can be 0)
  6. bias_60                - division by 60-day MA (can be 0 if all prices 0)
  7. capitalization         - division by close price (safe_divide)
  8. intermittency          - (r2_sum^2)/r4_sum, exact float comparison for zero
  9. boll_width             - division by mid band of Bollinger Bands
 10. natural_log_of_market_cap - log of market cap (zero/negative handling)

Test scenarios per factor:
  - normal:        synthetic OHLCV / price data
  - all_same:      all values identical (std=0, flat series)
  - zero_close:    close price = 0
  - near_zero:     close price = 1e-15
  - extreme_large: values at 1e308 (float64 max boundary)
  - extreme_neg:   values at -1e308
  - nan_input:     one NaN injected
  - inf_input:     one inf injected
  - tiny_moves:    price changes at 1e-14 level (precision)
  - all_nan:       all inputs NaN
"""

import sys
import warnings
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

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
    if total == 0:
        return "WARN", {
            "name": name, "scenario": scenario,
            "total": 0, "finite": 0, "nan": 0, "inf": 0,
            "issues": "empty output", "status": "WARN"
        }

    finite = np.isfinite(values)
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    finite_count = int(finite.sum())

    issues = []

    if inf_count > 0:
        pos_inf = int((values == np.inf).sum())
        neg_inf = int((values == -np.inf).sum())
        issues.append(f"inf: {inf_count} (pos={pos_inf}, neg={neg_inf})")

    if nan_count > 0 and nan_count == total:
        issues.append("all-NaN output")
    elif nan_count > 0:
        pct = nan_count / total * 100
        if pct > 50:
            issues.append(f"high NaN ratio: {nan_count}/{total} ({pct:.1f}%)")

    finite_vals = values[finite]
    if len(finite_vals) > 0:
        max_abs = np.abs(finite_vals).max()
        if max_abs > 1e15:
            issues.append(f"extremely large value: {max_abs:.2e}")

    status = "FAIL" if any("inf" in i for i in issues) else ("WARN" if issues else "PASS")
    return status, {
        "name": name, "scenario": scenario,
        "total": total, "finite": finite_count, "nan": nan_count, "inf": inf_count,
        "issues": "; ".join(issues) if issues else "clean", "status": status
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
                "name": name, "scenario": scenario_name,
                "total": 0, "finite": 0, "nan": 0, "inf": 0,
                "issues": f"EXCEPTION: {exc_type}: {exc_msg}", "status": "FAIL"
            })
            factor_results.append((scenario_name, "FAIL", {"exception": f"{exc_type}: {exc_msg}"}))
    return factor_results


# ═══════════════════════════════════════════════════════════════════
# Factor implementations (replicated from source)
# ═══════════════════════════════════════════════════════════════════

# ── Helper functions ──────────────────────────────────────────────
def _ma(series, window):
    return series.rolling(window=window).mean()


def _ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def _boll(close, window=20, std_dev=2):
    mid = _ma(close, window)
    std = close.rolling(window=window).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result


# ── Factor 1: kama_ratio_20 (trend_efficiency.py) ─────────────────
def kama_ratio_20_compute(df):
    """Replicates KAMARatio20Factor.compute()"""
    def _kama_python(close, period=20):
        n = len(close)
        kama = np.full(n, np.nan)
        change = np.abs(close[period:] - close[:n - period])
        volatility = np.zeros(n)
        for i in range(1, n):
            volatility[i] = volatility[i - 1] + np.abs(close[i] - close[i - 1])
        vol_diff = volatility[period:] - volatility[:n - period]
        er = change / (vol_diff + 1e-12)
        fast_sc = 2.0 / 3.0
        slow_sc = 2.0 / 31.0
        smoothing = er * (fast_sc - slow_sc) + slow_sc
        smoothing_sq = smoothing * smoothing
        kama[period - 1] = close[period - 1]
        for i in range(period, n):
            kama[i] = kama[i - 1] + smoothing_sq[i - period] * (close[i] - kama[i - 1])
        return kama

    close = df['close'].values.astype(float)
    kama = _kama_python(close, 20)
    kama_series = pd.Series(kama, index=df.index)
    return df['close'] / kama_series - 1


# ── Factor 2: efficiency_ratio_20 (trend_efficiency.py) ───────────
def efficiency_ratio_20_compute(df):
    """Replicates EfficiencyRatio20Factor.compute()"""
    price_change = (df['close'] - df['close'].shift(20)).abs()
    total_movement = df['close'].diff().abs().rolling(window=20).sum()
    return price_change / (total_movement + 1e-12)


# ── Factor 3: cube_of_size (style_value.py) ───────────────────────
def cube_of_size_compute(mc_series):
    """Replicates CubeOfSizeFactor.compute()"""
    valid = mc_series > 0
    result = pd.Series(dtype=float, index=mc_series.index)
    ln_mc = np.log(mc_series[valid])
    result[valid] = ln_mc ** 3
    result[~valid] = np.nan
    return result


# ── Factor 4: davol_5 (volume.py) ─────────────────────────────────
def davol_5_compute(df):
    """Replicates DAVOL5Factor.compute()"""
    vol_ma_long = _ma(df['volume'], 120).replace(0, np.nan)
    return _ma(df['volume'], 5) / vol_ma_long


# ── Factor 5: vosc (volume.py) ────────────────────────────────────
def vosc_compute(df):
    """Replicates VOSCFactor.compute()"""
    vema12 = _ema(df['volume'], 12)
    vema26 = _ema(df['volume'], 26)
    vema26_safe = vema26.replace(0, np.nan)
    return (vema12 - vema26) / vema26_safe * 100


# ── Factor 6: bias_60 (technical.py) ──────────────────────────────
def bias_60_compute(df):
    """Replicates BIAS60Factor.compute()"""
    ma_val = _ma(df['close'], 60)
    return (df['close'] - ma_val) / ma_val * 100


# ── Factor 7: capitalization (style_value.py) ─────────────────────
def capitalization_compute(df):
    """Replicates CapitalizationFactor.compute()
    capitalization = market_cap / close
    We simulate market_cap as close * volume (proxy)
    """
    market_cap = df['close'] * df['volume']
    return safe_divide(market_cap, df['close'])


# ── Factor 8: intermittency (intraday_volatility.py) ──────────────
def intermittency_compute(df):
    """Replicates IntermittencyFactor.compute()"""
    returns = df["close"].pct_change().dropna()
    if len(returns) < 2:
        return pd.Series(dtype=float)
    r2_sum = float(np.sum(returns ** 2))
    r4_sum = float(np.sum(returns ** 4))
    if r4_sum == 0.0:
        return pd.Series(dtype=float)
    intermittency = (r2_sum ** 2) / r4_sum
    return pd.Series([intermittency])


# ── Factor 9: boll_width (technical.py) ───────────────────────────
def boll_width_compute(df):
    """Replicates BollWidthFactor.compute()"""
    upper, mid, lower = _boll(df['close'])
    mid_safe = mid.replace(0, np.nan)
    return (upper - lower) / mid_safe


# ── Factor 10: natural_log_of_market_cap (style_value.py) ─────────
def natural_log_of_market_cap_compute(mc_series):
    """Replicates NaturalLogOfMarketCapFactor.compute()"""
    valid = mc_series > 0
    result = pd.Series(dtype=float, index=mc_series.index)
    result[valid] = np.log(mc_series[valid])
    result[~valid] = np.nan
    return result


# ═══════════════════════════════════════════════════════════════════
# Test scenarios
# ═══════════════════════════════════════════════════════════════════

# ── kama_ratio_20 ────────────────────────────────────────────────
kama_ratio_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_close", lambda: make_ohlcv().assign(close=100.0)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("extreme_large", lambda: make_ohlcv(base_price=1e300)),
    ("extreme_negative", lambda: make_ohlcv().assign(close=-1e308)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("tiny_moves", lambda: make_ohlcv().assign(close=100.0 + np.arange(300) * 1e-14)),
    ("all_nan", lambda: make_ohlcv().assign(close=np.nan)),
]

# ── efficiency_ratio_20 ──────────────────────────────────────────
efficiency_ratio_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_close", lambda: make_ohlcv().assign(close=100.0)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("extreme_large", lambda: make_ohlcv(base_price=1e300)),
    ("extreme_negative", lambda: make_ohlcv().assign(close=-1e308)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("tiny_moves", lambda: make_ohlcv().assign(close=100.0 + np.arange(300) * 1e-14)),
    ("all_nan", lambda: make_ohlcv().assign(close=np.nan)),
]

# ── cube_of_size ─────────────────────────────────────────────────
cube_of_size_scenarios = [
    ("normal", lambda: pd.Series(np.random.lognormal(20, 1, 300))),
    ("all_same", lambda: pd.Series(np.ones(300) * 1e10)),
    ("zero_market_cap", lambda: pd.Series(np.zeros(300))),
    ("near_zero", lambda: pd.Series(np.ones(300) * 1e-15)),
    ("extreme_large", lambda: pd.Series(np.ones(300) * 1e308)),
    ("extreme_negative", lambda: pd.Series(np.ones(300) * -1e308)),
    ("nan_input", lambda: (lambda s: s.where(np.random.RandomState(44).random(300) > 0.05, np.nan))(pd.Series(np.random.lognormal(20, 1, 300)))),
    ("mixed_sign", lambda: pd.Series(np.random.lognormal(20, 1, 300)).where(np.random.RandomState(43).random(300) > 0.05, -1.0)),
    ("tiny_values", lambda: pd.Series(np.ones(300) * 1e-100)),
    ("all_nan", lambda: pd.Series(np.ones(300) * np.nan)),
]

# ── davol_5 ──────────────────────────────────────────────────────
davol_5_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_vol", lambda: make_ohlcv().assign(volume=1e7)),
    ("zero_volume", lambda: make_ohlcv().assign(volume=0.0)),
    ("near_zero_vol", lambda: make_ohlcv().assign(volume=1e-15)),
    ("extreme_large", lambda: make_ohlcv().assign(volume=1e308)),
    ("nan_in_vol", lambda: (lambda d: d.assign(volume=d['volume'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_vol", lambda: (lambda d: d.assign(volume=d['volume'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("all_zero_120", lambda: make_ohlcv().assign(volume=0.0)),
    ("tiny_vol", lambda: make_ohlcv().assign(volume=1e-10)),
    ("all_nan", lambda: make_ohlcv().assign(volume=np.nan)),
]

# ── vosc ─────────────────────────────────────────────────────────
vosc_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_vol", lambda: make_ohlcv().assign(volume=1e7)),
    ("zero_volume", lambda: make_ohlcv().assign(volume=0.0)),
    ("near_zero_vol", lambda: make_ohlcv().assign(volume=1e-15)),
    ("extreme_large", lambda: make_ohlcv().assign(volume=1e308)),
    ("nan_in_vol", lambda: (lambda d: d.assign(volume=d['volume'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_vol", lambda: (lambda d: d.assign(volume=d['volume'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("tiny_vol", lambda: make_ohlcv().assign(volume=1e-10)),
    ("zero_then_large", lambda: make_ohlcv().assign(volume=np.concatenate([np.zeros(30), np.ones(270) * 1e7]))),
    ("all_nan", lambda: make_ohlcv().assign(volume=np.nan)),
]

# ── bias_60 ──────────────────────────────────────────────────────
bias_60_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_close", lambda: make_ohlcv().assign(close=100.0)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("extreme_large", lambda: make_ohlcv(base_price=1e300)),
    ("extreme_negative", lambda: make_ohlcv().assign(close=-1e308)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("tiny_moves", lambda: make_ohlcv().assign(close=100.0 + np.arange(300) * 1e-14)),
    ("all_nan", lambda: make_ohlcv().assign(close=np.nan)),
]

# ── capitalization ───────────────────────────────────────────────
capitalization_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same", lambda: make_ohlcv().assign(close=100.0, volume=1e7)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("extreme_large", lambda: make_ohlcv(base_price=1e300)),
    ("extreme_negative", lambda: make_ohlcv().assign(close=-1e308)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("zero_volume", lambda: make_ohlcv().assign(volume=0.0)),
    ("all_nan", lambda: make_ohlcv().assign(close=np.nan, volume=np.nan)),
]

# ── intermittency ────────────────────────────────────────────────
intermittency_scenarios = [
    ("normal", lambda: make_minute_data()),
    ("all_same", lambda: make_minute_data().assign(close=100.0)),
    ("zero_close", lambda: make_minute_data().assign(close=0.0)),
    ("extreme_returns", lambda: make_minute_data().assign(close=np.array([100.0] + [1e50] + [100.0] * 46))),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[5], np.nan)))(make_minute_data())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[5], np.inf)))(make_minute_data())),
    ("tiny_moves", lambda: make_minute_data().assign(close=100.0 + np.arange(48) * 1e-15)),
    ("all_nan", lambda: make_minute_data().assign(close=np.nan)),
    ("single_jump", lambda: make_minute_data().assign(close=np.array([100.0] * 24 + [100.01] * 24))),
    ("all_zero_return", lambda: make_minute_data().assign(close=np.ones(48) * 100.0)),
]

# ── boll_width ───────────────────────────────────────────────────
boll_width_scenarios = [
    ("normal", lambda: make_ohlcv()),
    ("all_same_close", lambda: make_ohlcv().assign(close=100.0)),
    ("zero_close", lambda: make_ohlcv().assign(close=0.0)),
    ("near_zero_close", lambda: make_ohlcv(base_price=1e-15)),
    ("extreme_large", lambda: make_ohlcv(base_price=1e300)),
    ("extreme_negative", lambda: make_ohlcv().assign(close=-1e308)),
    ("nan_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.nan)))(make_ohlcv())),
    ("inf_in_close", lambda: (lambda d: d.assign(close=d['close'].where(d.index != d.index[10], np.inf)))(make_ohlcv())),
    ("tiny_moves", lambda: make_ohlcv().assign(close=100.0 + np.arange(300) * 1e-14)),
    ("all_nan", lambda: make_ohlcv().assign(close=np.nan)),
]

# ── natural_log_of_market_cap ────────────────────────────────────
natural_log_scenarios = [
    ("normal", lambda: pd.Series(np.random.lognormal(20, 1, 300))),
    ("all_same", lambda: pd.Series(np.ones(300) * 1e10)),
    ("zero_market_cap", lambda: pd.Series(np.zeros(300))),
    ("near_zero", lambda: pd.Series(np.ones(300) * 1e-15)),
    ("extreme_large", lambda: pd.Series(np.ones(300) * 1e308)),
    ("extreme_negative", lambda: pd.Series(np.ones(300) * -1e308)),
    ("nan_input", lambda: (lambda s: s.where(np.random.RandomState(44).random(300) > 0.05, np.nan))(pd.Series(np.random.lognormal(20, 1, 300)))),
    ("mixed_sign", lambda: pd.Series(np.random.lognormal(20, 1, 300)).where(np.random.RandomState(43).random(300) > 0.05, -1.0)),
    ("tiny_values", lambda: pd.Series(np.ones(300) * 1e-100)),
    ("all_nan", lambda: pd.Series(np.ones(300) * np.nan)),
]


# ═══════════════════════════════════════════════════════════════════
# Run all tests
# ═══════════════════════════════════════════════════════════════════
print("=" * 80)
print("NUMERICAL STABILITY AUDIT - 2026-04-27 23:00")
print("=" * 80)

all_factors = [
    ("kama_ratio_20 (division by KAMA, numba recursive)", kama_ratio_20_compute, kama_ratio_scenarios),
    ("efficiency_ratio_20 (epsilon division, rolling abs-sum)", efficiency_ratio_20_compute, efficiency_ratio_scenarios),
    ("cube_of_size (log^3 overflow)", cube_of_size_compute, cube_of_size_scenarios),
    ("davol_5 (division by 120-day MA volume)", davol_5_compute, davol_5_scenarios),
    ("vosc (division by VEMA26)", vosc_compute, vosc_scenarios),
    ("bias_60 (division by 60-day MA)", bias_60_compute, bias_60_scenarios),
    ("capitalization (safe_divide market_cap/close)", capitalization_compute, capitalization_scenarios),
    ("intermittency (r2^2/r4, exact zero comparison)", intermittency_compute, intermittency_scenarios),
    ("boll_width (division by mid band)", boll_width_compute, boll_width_scenarios),
    ("natural_log_of_market_cap (log of zero/negative)", natural_log_of_market_cap_compute, natural_log_scenarios),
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

# ── Per-factor summary table ─────────────────────────────────────
print("\n" + "=" * 80)
print("PER-FACTOR RESULT MATRIX")
print("=" * 80)

scenarios_per_factor = 10
scenario_names = ["normal", "all_same", "zero", "near_zero", "extreme_large",
                   "extreme_neg", "nan", "inf", "tiny", "all_nan"]

header = f"{'Factor':<35s}"
for sn in scenario_names:
    header += f" {sn[:6]:>7s}"
print(header)
print("-" * len(header))

for i, (factor_name, _, _) in enumerate(all_factors):
    row = f"{factor_name.split('(')[0].strip():<35s}"
    for j in range(scenarios_per_factor):
        idx = i * scenarios_per_factor + j
        if idx < len(results):
            status = results[idx].get("status", "?")
        else:
            status = "?"
        row += f" {status:>7s}"
    print(row)

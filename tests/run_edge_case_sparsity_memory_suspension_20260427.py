"""Test runner for edge case tests (when pytest is unavailable).

This runs all test classes from test_edge_case_sparsity_memory_suspension_20260427.py
and reports results.
"""
from __future__ import annotations

import sys
import os
import gc
import tracemalloc
import traceback
import numpy as np
import pandas as pd

# ── Mock optional dependencies ──────────────────────────────────────
class _FakeModule:
    def __getattr__(self, name: str):
        if name == "njit":
            return lambda x=None: (lambda f: f if x is None else x)
        return _FakeModule()
    def __call__(self, *args, **kwargs):
        return _FakeModule()

for _mod in ["akshare", "duckdb", "numba", "scipy", "sklearn",
             "tushare", "baostock"]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _FakeModule()
        sys.modules[f"{_mod}.stats"] = _FakeModule()
        sys.modules[f"{_mod}.linear_model"] = _FakeModule()
        sys.modules[f"{_mod}.ta"] = _FakeModule()

# For talib, we need the import to FAIL so _TALIB_AVAILABLE = False
# Don't mock talib at all — let the ImportError happen naturally.
# (The talib_wrapper.py uses try/except ImportError around the talib import.)

# ── Add project root to path ────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ── Import target modules ───────────────────────────────────────────
from analysis_v2.factors.batch_compute import compute_all_technical, compute_vol_ratio
from analysis_v2.indicators.indicators import rsi, volatility, macd
from analysis_v2.factors.preprocess import (
    winsorize_cross_section, standardize_cross_section,
    cross_sectional_rank, neutralize_cross_section
)

# ── Helpers ─────────────────────────────────────────────────────────
def _make_normal_ohlcv(symbol, n=100, base_price=20.0, seed=42):
    np.random.seed(seed)
    dates = pd.bdate_range("2024-06-01", periods=n)
    prices = [base_price]
    for _ in range(n - 1):
        ret = np.random.normal(0.0005, 0.02)
        prices.append(max(1.0, prices[-1] * (1 + ret)))
    prices = np.array(prices)
    return pd.DataFrame({
        "date": dates, "symbol": [symbol] * n,
        "open": prices * 0.99, "high": prices * 1.01,
        "low": prices * 0.98, "close": prices,
        "volume": np.random.uniform(1e6, 5e7, n),
        "amount": prices * np.random.uniform(1e6, 5e7, n),
    })

def _make_suspension_ohlcv(symbol, pre=30, susp=20, post=30, seed=42):
    np.random.seed(seed)
    pre_dates = pd.bdate_range("2024-01-01", periods=pre)
    pre_prices = [20.0]
    for _ in range(pre - 1):
        ret = np.random.normal(0.0005, 0.02)
        pre_prices.append(max(1.0, pre_prices[-1] * (1 + ret)))

    gap_factor = 1.15
    post_start = pre_prices[-1] * gap_factor
    post_dates = pd.bdate_range(
        pre_dates[-1] + pd.Timedelta(days=susp + 5), periods=post,
    )
    post_prices = [post_start]
    for _ in range(post - 1):
        ret = np.random.normal(0.0005, 0.02)
        post_prices.append(max(1.0, post_prices[-1] * (1 + ret)))

    gap_dates = pd.bdate_range(pre_dates[-1] + pd.Timedelta(days=1), periods=susp)
    gap_rows = pd.DataFrame({
        "date": gap_dates, "symbol": [symbol] * susp,
        "open": [np.nan]*susp, "high": [np.nan]*susp,
        "low": [np.nan]*susp, "close": [np.nan]*susp,
        "volume": [np.nan]*susp, "amount": [np.nan]*susp,
    })
    pre_df = pd.DataFrame({
        "date": pre_dates, "symbol": [symbol] * pre,
        "open": pre_prices, "high": [p*1.01 for p in pre_prices],
        "low": [p*0.99 for p in pre_prices], "close": pre_prices,
        "volume": [np.random.uniform(1e6, 5e7) for _ in pre_prices],
        "amount": [p*np.random.uniform(1e6, 5e7) for p in pre_prices],
    })
    post_df = pd.DataFrame({
        "date": post_dates, "symbol": [symbol] * post,
        "open": post_prices, "high": [p*1.01 for p in post_prices],
        "low": [p*0.99 for p in post_prices], "close": post_prices,
        "volume": [np.random.uniform(1e6, 5e7) for _ in post_prices],
        "amount": [p*np.random.uniform(1e6, 5e7) for p in post_prices],
    })
    return pd.concat([pre_df, gap_rows, post_df], ignore_index=True)

# ── Test runner ─────────────────────────────────────────────────────
results = {"PASS": 0, "FAIL": 0, "ERROR": 0}

def run_test(name, fn):
    try:
        fn()
        results["PASS"] += 1
        print(f"  PASS  {name}")
    except AssertionError as e:
        results["FAIL"] += 1
        print(f"  FAIL  {name}: {e}")
    except Exception as e:
        results["ERROR"] += 1
        print(f"  ERROR {name}: {e}")
        traceback.print_exc()

print("=" * 70)
print("Edge Case Tests: Data Sparsity / Memory Growth / Suspension-Relist")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────
# Angle 1: Data Sparsity / Heterogeneity
# ─────────────────────────────────────────────────────────────────────
print("\n[Angle 1] Data Sparsity / Heterogeneity\n")

def test_compute_all_technical_heterogeneous():
    np.random.seed(42)
    df_a = _make_normal_ohlcv("SYM_A", n=100, base_price=20.0, seed=42)
    np.random.seed(43)
    dates_b = pd.bdate_range("2024-06-01", periods=100)
    prices_b = np.cumsum(np.random.normal(0.0005, 0.02, 100)) + 30.0
    df_b = pd.DataFrame({
        "date": dates_b, "symbol": ["SYM_B"] * 100,
        "open": prices_b * 0.99, "high": prices_b * 1.01,
        "low": prices_b * 0.98, "close": prices_b,
    })
    np.random.seed(44)
    dates_c = pd.bdate_range("2024-06-01", periods=100)
    prices_c = np.full(100, np.nan)
    valid_idx = np.random.choice(100, size=20, replace=False)
    prices_c[valid_idx] = np.cumsum(np.random.normal(0.0005, 0.02, 20)) + 15.0
    df_c = pd.DataFrame({
        "date": dates_c, "symbol": ["SYM_C"] * 100,
        "open": prices_c, "high": prices_c, "low": prices_c,
        "close": prices_c,
        "volume": [1e6 if not np.isnan(p) else np.nan for p in prices_c],
        "amount": [p*1e6 if not np.isnan(p) else np.nan for p in prices_c],
    })
    df_d = pd.DataFrame({
        "date": [pd.Timestamp("2024-06-01")], "symbol": ["SYM_D"],
        "open": [10.0], "high": [10.5], "low": [9.5], "close": [10.2],
        "volume": [5e6], "amount": [5.1e7],
    })
    dates_e = pd.bdate_range("2024-06-01", periods=50)
    df_e = pd.DataFrame({
        "date": dates_e, "symbol": ["SYM_E"] * 50,
        "open": [np.nan]*50, "high": [np.nan]*50, "low": [np.nan]*50,
        "close": [np.nan]*50, "volume": [np.nan]*50, "amount": [np.nan]*50,
    })
    df = pd.concat([df_a, df_b, df_c, df_d, df_e], ignore_index=True)

    result = compute_all_technical(df)
    assert isinstance(result, pd.DataFrame)
    assert "date" in result.columns and "symbol" in result.columns
    sym_a = result[result["symbol"] == "SYM_A"]
    assert not sym_a.empty, "SYM_A should appear in results"
    # SYM_D (1-row IPO) may or may not appear depending on whether its date
    # matches the target_date (which defaults to max date). The important
    # thing is that it doesn't crash.


run_test("compute_all_technical_heterogeneous_data_no_crash", test_compute_all_technical_heterogeneous)

def test_compute_vol_ratio_missing_volume():
    df = _make_normal_ohlcv("SYM_A", n=30, base_price=20.0, seed=42)
    df = df.drop(columns=["volume"])
    try:
        compute_vol_ratio(df)
        raise AssertionError("compute_vol_ratio should raise ValueError when volume is missing")
    except ValueError as e:
        assert "volume" in str(e).lower(), f"Error message should mention 'volume', got: {e}"

run_test("compute_vol_ratio_missing_volume_raises", test_compute_vol_ratio_missing_volume)

def test_winsorize_cross_section_high_nan():
    np.random.seed(42)
    n_dates, n_symbols = 10, 50
    data = np.full((n_dates, n_symbols), np.nan)
    n_valid = int(n_dates * n_symbols * 0.2)
    valid_rows = np.random.randint(0, n_dates, n_valid)
    valid_cols = np.random.randint(0, n_symbols, n_valid)
    data[valid_rows, valid_cols] = np.random.randn(n_valid) * 100
    data[0, 0] = 1e10
    data[1, 1] = -1e10
    df = pd.DataFrame(data, columns=[f"SYM_{i:03d}" for i in range(n_symbols)])
    df.index = pd.bdate_range("2024-01-01", periods=n_dates)
    result = winsorize_cross_section(df, n=3.0)
    assert result.shape == df.shape
    assert not np.isinf(result.iloc[0, 0]), "Winsorization should clip 1e10 to finite"

run_test("winsorize_cross_section_high_nan_density", test_winsorize_cross_section_high_nan)

def test_standardize_cross_section_single_valid():
    from analysis_v2.factors.preprocess import standardize_cross_section
    np.random.seed(42)
    n_dates, n_symbols = 20, 30
    data = np.full((n_dates, n_symbols), np.nan)
    for i in range(n_dates):
        col = i % n_symbols
        data[i, col] = np.random.randn() * 100 + 500
    df = pd.DataFrame(data, columns=[f"S{i}" for i in range(n_symbols)])
    df.index = pd.bdate_range("2024-01-01", periods=n_dates)
    result = standardize_cross_section(df)  # Function doesn't have winsorize_first param
    assert result.shape == df.shape
    for i in range(n_dates):
        col = i % n_symbols
        orig = df.iloc[i, col]
        res = result.iloc[i, col]
        if not np.isnan(orig):
            assert res == orig, f"Single valid value should remain unchanged: got {res} vs {orig}"

run_test("standardize_cross_section_single_valid_symbol", test_standardize_cross_section_single_valid)

def test_rank_cs_all_nan_rows():
    df = pd.DataFrame({
        "A": [1.0, np.nan, 3.0],
        "B": [2.0, np.nan, 1.0],
        "C": [3.0, np.nan, 2.0],
    })
    result = cross_sectional_rank(df)
    assert result.iloc[1].isna().all(), "All-NaN row should produce all-NaN ranks"
    assert not result.iloc[0].isna().any()
    assert not result.iloc[2].isna().any()

run_test("rank_cs_all_nan_rows", test_rank_cs_all_nan_rows)

# ─────────────────────────────────────────────────────────────────────
# Angle 2: Memory Growth / Repeated Compute
# ─────────────────────────────────────────────────────────────────────
print("\n[Angle 2] Memory Growth / Repeated Compute\n")

def test_compute_all_technical_no_unbounded_memory_growth():
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-01", periods=60)
    symbols = [f"SYM_{i:03d}" for i in range(10)]
    rows = []
    for sym in symbols:
        base = 20.0 + np.random.uniform(-5, 5)
        price = base
        for d in dates:
            ret = np.random.normal(0.0005, 0.02)
            price = max(1.0, price * (1 + ret))
            rows.append({
                "date": d, "symbol": sym,
                "open": price * (1 + np.random.uniform(-0.01, 0.01)),
                "high": price * (1 + np.abs(np.random.normal(0, 0.01))),
                "low": price * (1 - np.abs(np.random.normal(0, 0.01))),
                "close": price,
                "volume": np.random.uniform(1e6, 5e7),
                "amount": price * np.random.uniform(1e6, 5e7),
            })
    df = pd.DataFrame(rows)

    gc.collect()
    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    for _ in range(100):
        _ = compute_all_technical(df)

    snapshot_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    stats_after = snapshot_after.compare_to(snapshot_before, "lineno")
    total_growth = sum(s.size_diff for s in stats_after if s.size_diff > 0)
    max_allowed = 50 * 1024 * 1024  # 50 MB
    assert total_growth < max_allowed, (
        f"Memory grew by {total_growth / 1024 / 1024:.1f} MB, "
        f"exceeding {max_allowed / 1024 / 1024:.1f} MB threshold"
    )

run_test("compute_all_technical_no_unbounded_memory_growth", test_compute_all_technical_no_unbounded_memory_growth)

def _get_python_object_count(type_name):
    gc.collect()
    return sum(1 for obj in gc.get_objects() if type(obj).__name__ == type_name)

def test_standardize_cs_no_object_leak():
    np.random.seed(42)
    n_dates, n_symbols = 50, 100
    data = np.random.randn(n_dates, n_symbols) * 100
    data[0, 0] = 1e8
    df = pd.DataFrame(data, columns=[f"S{i}" for i in range(n_symbols)])
    df.index = pd.bdate_range("2024-01-01", periods=n_dates)

    gc.collect()
    df_count_before = _get_python_object_count("DataFrame")

    for _ in range(200):
        _ = standardize_cross_section(df)

    gc.collect()
    df_count_after = _get_python_object_count("DataFrame")

    growth = df_count_after - df_count_before
    assert growth < 50, (
        f"DataFrame count grew by {growth} after 200 iterations "
        f"(before={df_count_before}, after={df_count_after})"
    )

run_test("standardize_cross_section_no_object_leak", test_standardize_cs_no_object_leak)

def test_neutralize_extreme_market_caps():
    np.random.seed(42)
    n_dates, n_symbols = 10, 200
    factor_data = np.random.randn(n_dates, n_symbols)
    factor_df = pd.DataFrame(
        factor_data,
        columns=[f"S{i}" for i in range(n_symbols)],
        index=pd.bdate_range("2024-01-01", periods=n_dates),
    )
    market_caps = np.logspace(8, 12, n_symbols)
    size_df = pd.DataFrame(
        np.tile(market_caps, (n_dates, 1)),
        columns=[f"S{i}" for i in range(n_symbols)],
        index=pd.bdate_range("2024-01-01", periods=n_dates),
    )
    industry = pd.Series(
        [f"IND_{i % 10}" for i in range(n_symbols)],
        index=[f"S{i}" for i in range(n_symbols)],
    )
    result = neutralize_cross_section(factor_df, industry, size_df)
    assert result.shape == factor_df.shape
    assert np.isfinite(result.values).sum() > 0, (
        "Should produce finite values with extreme market caps"
    )

run_test("neutralize_cross_section_extreme_market_caps", test_neutralize_extreme_market_caps)

# ─────────────────────────────────────────────────────────────────────
# Angle 3: Suspension-Relist Pattern
# ─────────────────────────────────────────────────────────────────────
print("\n[Angle 3] Suspension-Relist Pattern\n")

def test_compute_all_technical_suspension_gap():
    df = _make_suspension_ohlcv("SYM_SUSPENDED", susp=20, seed=42)
    result = compute_all_technical(df)
    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    sym_result = result[result["symbol"] == "SYM_SUSPENDED"]
    assert not sym_result.empty
    factor_cols = [c for c in sym_result.columns if c not in ("date", "symbol")]
    assert len(factor_cols) > 0
    pre_rows = sym_result.iloc[:30]
    ma_col = [c for c in factor_cols if c.startswith("ma_20")]
    if ma_col:
        valid_count = pre_rows[ma_col[0]].notna().sum()
        assert valid_count > 0, "ma_20 should have valid values after warm-up"

run_test("compute_all_technical_suspension_gap_rolling_windows", test_compute_all_technical_suspension_gap)

def test_rsi_across_suspension_gap():
    df = _make_suspension_ohlcv("SYM_SUSPENDED", susp=20, seed=42)
    close = df["close"]
    rsi_values = rsi(close, window=14)
    assert isinstance(rsi_values, pd.Series)
    assert len(rsi_values) == len(close)
    gap_start = 30
    gap_end = 50
    gap_rsi = rsi_values.iloc[gap_start:gap_end]
    # During the gap, RSI values should be clipped to [0, 100]
    assert gap_rsi.min() >= 0 and gap_rsi.max() <= 100, (
        "RSI should be clipped to [0, 100] even during gap"
    )
    # After enough post-suspension rows, RSI should have valid non-100 values
    post_rsi = rsi_values.iloc[gap_end + 15:]
    valid_post = post_rsi[~post_rsi.isna() & (post_rsi != 100)]
    assert len(valid_post) > 0, "RSI should recover after suspension gap"

run_test("rsi_across_suspension_gap_nan_cascade", test_rsi_across_suspension_gap)

def test_volatility_across_suspension_gap():
    df = _make_suspension_ohlcv("SYM_SUSPENDED", susp=20, seed=42)
    close = df["close"]
    vol_values = volatility(close, window=20, annualize=True)
    assert isinstance(vol_values, pd.Series)
    assert len(vol_values) == len(close)
    gap_start = 30
    recovery_point = gap_start + 20 + 20
    post_vol = vol_values.iloc[recovery_point:]
    valid_vol = post_vol[~post_vol.isna()]
    assert len(valid_vol) > 0, "Volatility should recover after gap+warm-up"

run_test("volatility_across_suspension_gap_pct_change_boundary", test_volatility_across_suspension_gap)

def test_macd_suspension_ema_cascade():
    df = _make_suspension_ohlcv("SYM_SUSPENDED", susp=20, seed=42)
    close = df["close"]
    dif, dea, macd_hist = macd(close, fast=12, slow=26, signal=9)
    for name, series in [("DIF", dif), ("DEA", dea), ("MACD_HIST", macd_hist)]:
        assert isinstance(series, pd.Series), f"{name} should be a Series"
        assert len(series) == len(close), f"{name} should match input length"
    gap_start = 30
    recovery_point = gap_start + 20 + 15  # 65
    post_dif = dif.iloc[recovery_point:]
    valid_dif = post_dif[~post_dif.isna()]
    assert len(valid_dif) > 0, f"DIF should recover after suspension gap"

run_test("macd_suspension_ema_cascade_recovery", test_macd_suspension_ema_cascade)

def test_compute_all_technical_mixed_suspended_symbols():
    dates = pd.bdate_range("2024-01-01", periods=60)
    np.random.seed(42)
    prices_n = [20.0]
    for _ in range(59):
        ret = np.random.normal(0.0005, 0.02)
        prices_n.append(max(1.0, prices_n[-1] * (1 + ret)))
    prices_n = np.array(prices_n)
    df_normal = pd.DataFrame({
        "date": dates, "symbol": ["SYM_NORMAL"] * 60,
        "open": prices_n, "high": prices_n * 1.01,
        "low": prices_n * 0.99, "close": prices_n,
        "volume": np.random.uniform(1e6, 5e7, 60),
        "amount": prices_n * np.random.uniform(1e6, 5e7, 60),
    })
    np.random.seed(43)
    prices_s = [20.0]
    for _ in range(19):
        ret = np.random.normal(0.0005, 0.02)
        prices_s.append(max(1.0, prices_s[-1] * (1 + ret)))
    gap_len = 16
    prices_s.extend([np.nan] * gap_len)
    post_start = prices_s[19] * 1.15
    prices_s.append(post_start)
    for _ in range(60 - len(prices_s)):
        ret = np.random.normal(0.0005, 0.02)
        prices_s.append(max(1.0, prices_s[-1] * (1 + ret)))
    prices_s = np.array(prices_s)
    df_suspended = pd.DataFrame({
        "date": dates, "symbol": ["SYM_SUSPENDED"] * 60,
        "open": prices_s, "high": prices_s * 1.01,
        "low": prices_s * 0.99, "close": prices_s,
        "volume": [np.random.uniform(1e6, 5e7) if not np.isnan(p) else np.nan for p in prices_s],
        "amount": [p * np.random.uniform(1e6, 5e7) if not np.isnan(p) else np.nan for p in prices_s],
    })
    combined = pd.concat([df_normal, df_suspended], ignore_index=True)
    result = compute_all_technical(combined)
    assert isinstance(result, pd.DataFrame)
    symbols_in_result = result["symbol"].unique()
    assert "SYM_NORMAL" in symbols_in_result
    assert "SYM_SUSPENDED" in symbols_in_result
    normal_factors = result[result["symbol"] == "SYM_NORMAL"].select_dtypes(include=[np.number])
    suspended_factors = result[result["symbol"] == "SYM_SUSPENDED"].select_dtypes(include=[np.number])
    normal_non_nan = normal_factors.notna().sum().sum()
    suspended_non_nan = suspended_factors.notna().sum().sum()
    assert normal_non_nan >= suspended_non_nan, (
        f"Normal ({normal_non_nan}) should have >= valid values than suspended ({suspended_non_nan})"
    )

run_test("compute_all_technical_multiple_suspended_symbols", test_compute_all_technical_mixed_suspended_symbols)

# ─────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print(f"Results: {results['PASS']} PASS, {results['FAIL']} FAIL, {results['ERROR']} ERROR")
print(f"{'=' * 70}")
sys.exit(0 if results["FAIL"] == 0 and results["ERROR"] == 0 else 1)

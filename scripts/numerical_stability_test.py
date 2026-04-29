"""
数值稳定性与精度审计测试脚本
"""
import sys
import warnings
import numpy as np
import pandas as pd
import importlib.util
import os
from contextlib import contextmanager
import traceback

# 直接加载 indicators.py 模块，绕过 package __init__
spec = importlib.util.spec_from_file_location(
    "indicators", "/tmp/wt-audit/analysis_v2/indicators/indicators.py")
indicators = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indicators)

rsi = indicators.rsi
kdj = indicators.kdj
wr = indicators.wr
cci = indicators.cci
macd = indicators.macd
boll = indicators.boll
atr = indicators.atr
volatility = indicators.volatility
bias = indicators.bias
roc = indicators.roc
vwma = indicators.vwma
mfi = indicators.mfi
adx = indicators.adx
obv = indicators.obv

# 直接从源文件中复制 compute_drawdown (因为模块有相对导入依赖)
def compute_drawdown(prices: pd.Series) -> pd.Series:
    """计算回撤序列"""
    cummax = prices.cummax()
    drawdown = (cummax - prices) / cummax
    return drawdown

def kelly_criterion(win_rate, win_loss_ratio, fraction=1.0):
    if win_rate <= 0 or win_rate >= 1:
        return 0.0
    if win_loss_ratio <= 0:
        return 0.0
    q = 1 - win_rate
    kelly = (win_rate * win_loss_ratio - q) / win_loss_ratio
    kelly = kelly * fraction
    kelly = max(0.0, min(kelly, 1.0))
    return float(kelly)

def risk_parity_position(volatilities, target_volatility=0.1):
    if not volatilities:
        return {}
    valid_vols = {k: v for k, v in volatilities.items() if v > 0}
    if not valid_vols:
        return {k: 0.0 for k in volatilities}
    inv_vols = {k: 1/v for k, v in valid_vols.items()}
    total_inv_vol = sum(inv_vols.values())
    weights = {k: v / total_inv_vol for k, v in inv_vols.items()}
    for k in volatilities:
        if k not in weights:
            weights[k] = 0.0
    return weights


# ============================================================
# 测试基础设施
# ============================================================

class TestResult:
    def __init__(self, name, test_case, status, detail="", exception=None):
        self.name = name
        self.test_case = test_case
        self.status = status
        self.detail = detail
        self.exception = exception

    def __repr__(self):
        return f"[{self.status}] {self.name}: {self.test_case} - {self.detail}"


def make_series(values, name="close"):
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=dates, name=name)


def check_no_unexpected_exception(func, args, kwargs=None):
    try:
        if kwargs:
            result = func(*args, **kwargs)
        else:
            result = func(*args)
        return "NO_EXCEPTION", result
    except Exception as e:
        return f"EXCEPTION: {type(e).__name__}: {e}", None


def check_nan_inf(result):
    if isinstance(result, pd.Series):
        nan_count = result.isna().sum()
        inf_count = np.isinf(result.astype(float)).sum()
        return nan_count, inf_count
    elif isinstance(result, pd.DataFrame):
        nan_count = result.isna().sum().sum()
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        inf_count = np.isinf(result[numeric_cols].astype(float)).sum().sum() if len(numeric_cols) > 0 else 0
        return nan_count, inf_count
    elif isinstance(result, (float, np.floating)):
        return (1 if np.isnan(result) else 0), (1 if np.isinf(result) else 0)
    elif isinstance(result, dict):
        nan_count = sum(1 for v in result.values() if isinstance(v, (float, np.floating)) and np.isnan(v))
        inf_count = sum(1 for v in result.values() if isinstance(v, (float, np.floating)) and np.isinf(v))
        return nan_count, inf_count
    elif isinstance(result, tuple):
        total_nan, total_inf = 0, 0
        for item in result:
            if isinstance(item, pd.Series):
                total_nan += item.isna().sum()
                total_inf += np.isinf(item.astype(float)).sum()
        return total_nan, total_inf
    return 0, 0


all_results = []

def run_test(name, func, *args, expected_behavior="", **kwargs):
    status, result = check_no_unexpected_exception(func, args, kwargs)
    
    if status.startswith("EXCEPTION"):
        all_results.append(TestResult(name, expected_behavior, "FAIL", status))
        return result
    
    nan_count, inf_count = check_nan_inf(result)
    
    if inf_count > 0:
        all_results.append(TestResult(name, expected_behavior, "WARN",
            f"Contains {inf_count} inf values"))
    elif nan_count > 0:
        all_results.append(TestResult(name, expected_behavior, "PASS",
            f"Contains {nan_count} NaN (may be expected)"))
    else:
        all_results.append(TestResult(name, expected_behavior, "PASS", "Clean result"))
    
    return result


# ============================================================
# Test 1: RSI
# ============================================================
print("=" * 60)
print("Test 1: RSI Numerical Stability")
print("=" * 60)

prices_only_up = make_series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115])
result = run_test("RSI-1", rsi, prices_only_up, 14, expected_behavior="Only rising (loss=0)")

prices_only_down = make_series([115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100])
result = run_test("RSI-2", rsi, prices_only_down, 14, expected_behavior="Only falling (gain=0)")

prices_constant = make_series([100.0] * 30)
result = run_test("RSI-3", rsi, prices_constant, 14, expected_behavior="Constant (gain=0, loss=0, 0/0)")
if isinstance(result, pd.Series):
    last_val = result.iloc[-1]
    print(f"  RSI for constant prices = {last_val}")
    if last_val == 100:
        all_results[-1].detail += " | ISSUE: Maps zero-vol to RSI=100 (extreme overbought)"
        all_results[-1].status = "FAIL"

prices_tiny = make_series([100 + 1e-15 * i for i in range(30)])
result = run_test("RSI-4", rsi, prices_tiny, 14, expected_behavior="Tiny changes (1e-15)")

prices_huge = make_series([1e300 * (1 + 0.01 * i) for i in range(30)])
result = run_test("RSI-5", rsi, prices_huge, 14, expected_behavior="Huge (1e300)")

prices_nan = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, np.nan, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113])
result = run_test("RSI-6", rsi, prices_nan, 14, expected_behavior="With NaN")

prices_near_zero = make_series([1e-10 * (1 + 0.01 * i) for i in range(30)])
result = run_test("RSI-7", rsi, prices_near_zero, 14, expected_behavior="Near-zero (1e-10)")

# ============================================================
# Test 2: KDJ
# ============================================================
print("\n" + "=" * 60)
print("Test 2: KDJ Numerical Stability")
print("=" * 60)

h = make_series([100.0] * 30, "high")
l = make_series([100.0] * 30, "low")
c = make_series([100.0] * 30, "close")
result = run_test("KDJ-1", kdj, h, l, c, 9, expected_behavior="High=Low=Close (denom=0)")

h2 = make_series([100 + 1e-15] * 30, "high")
l2 = make_series([100.0] * 30, "low")
c2 = make_series([100 + 0.5e-15] * 30, "close")
result = run_test("KDJ-2", kdj, h2, l2, c2, 9, expected_behavior="High-Low=1e-15")

h3 = make_series([100 + i * 2 for i in range(30)], "high")
l3 = make_series([98 + i * 2 for i in range(30)], "low")
c3 = make_series([99 + i * 2 for i in range(30)], "close")
result = run_test("KDJ-3", kdj, h3, l3, c3, 9, expected_behavior="Normal (baseline)")

# ============================================================
# Test 3: CCI
# ============================================================
print("\n" + "=" * 60)
print("Test 3: CCI Numerical Stability")
print("=" * 60)

h_c = make_series([101.0] * 30, "high")
l_c = make_series([99.0] * 30, "low")
c_c = make_series([100.0] * 30, "close")
result = run_test("CCI-1", cci, h_c, l_c, c_c, 14, expected_behavior="Constant (mean dev=0)")

h_c2 = make_series([100 + 1e-15] * 30, "high")
l_c2 = make_series([100 - 1e-15] * 30, "low")
c_c2 = make_series([100.0] * 30, "close")
result = run_test("CCI-2", cci, h_c2, l_c2, c_c2, 14, expected_behavior="Near-constant (dev~1e-15)")

h_nan = make_series([101, 102, np.nan, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130], "high")
l_nan = make_series([99, 100, np.nan, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128], "low")
c_nan = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129], "close")
result = run_test("CCI-3", cci, h_nan, l_nan, c_nan, 14, expected_behavior="With NaN")

# ============================================================
# Test 4: Bollinger Bands
# ============================================================
print("\n" + "=" * 60)
print("Test 4: Bollinger Bands Numerical Stability")
print("=" * 60)

c_boll = make_series([100.0] * 30)
result = run_test("BOLL-1", boll, c_boll, 20, 2.0, expected_behavior="Constant (std=0)")

c_boll2 = make_series([1e300 + i for i in range(30)])
result = run_test("BOLL-2", boll, c_boll2, 20, 2.0, expected_behavior="Huge (1e300)")

c_boll3 = make_series([1e-300 + i * 1e-310 for i in range(30)])
result = run_test("BOLL-3", boll, c_boll3, 20, 2.0, expected_behavior="Tiny (1e-300)")

c_boll4 = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129])
result = run_test("BOLL-4", boll, c_boll4, 20, 2.0, expected_behavior="With NaN")

# ============================================================
# Test 5: ATR
# ============================================================
print("\n" + "=" * 60)
print("Test 5: ATR Numerical Stability")
print("=" * 60)

h_atr = make_series([100.0] * 30, "high")
l_atr = make_series([100.0] * 30, "low")
c_atr = make_series([100.0] * 30, "close")
result = run_test("ATR-1", atr, h_atr, l_atr, c_atr, 14, expected_behavior="Constant OHLC (TR=0)")

h_atr2 = make_series([1e300 + i for i in range(30)], "high")
l_atr2 = make_series([1e300 - i for i in range(30)], "low")
c_atr2 = make_series([1e300 for i in range(30)], "close")
result = run_test("ATR-2", atr, h_atr2, l_atr2, c_atr2, 14, expected_behavior="Huge (1e300)")

h_atr3 = make_series([101, 102, np.nan, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130], "high")
l_atr3 = make_series([99, 100, np.nan, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128], "low")
c_atr3 = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129], "close")
result = run_test("ATR-3", atr, h_atr3, l_atr3, c_atr3, 14, expected_behavior="With NaN")

# ============================================================
# Test 6: Volatility
# ============================================================
print("\n" + "=" * 60)
print("Test 6: Volatility Numerical Stability")
print("=" * 60)

c_vol = make_series([100.0] * 30)
result = run_test("VOL-1", volatility, c_vol, 20, True, expected_behavior="Constant (std=0)")
if isinstance(result, pd.Series):
    print(f"  Volatility for constant prices = {result.iloc[-1]}")

c_vol2 = make_series([1e300 * (1 + 0.001 * (i % 2 - 0.5)) for i in range(30)])
result = run_test("VOL-2", volatility, c_vol2, 20, True, expected_behavior="Huge with tiny returns (1e300)")

c_vol3 = make_series([1e-300 * (1 + 0.001 * (i % 2 - 0.5)) for i in range(30)])
result = run_test("VOL-3", volatility, c_vol3, 20, True, expected_behavior="Tiny (1e-300)")

# ============================================================
# Test 7: BIAS
# ============================================================
print("\n" + "=" * 60)
print("Test 7: BIAS Numerical Stability")
print("=" * 60)

c_bias = make_series([0.0] * 30)
result = run_test("BIAS-1", bias, c_bias, 20, expected_behavior="Zero prices (MA=0, div by 0)")

c_bias2 = make_series([1e-15] * 30)
result = run_test("BIAS-2", bias, c_bias2, 20, expected_behavior="Near-zero (MA~1e-15)")

c_bias3 = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129])
result = run_test("BIAS-3", bias, c_bias3, 20, expected_behavior="With NaN")

# ============================================================
# Test 8: ROC
# ============================================================
print("\n" + "=" * 60)
print("Test 8: ROC Numerical Stability")
print("=" * 60)

c_roc = make_series([0.0] * 20 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
result = run_test("ROC-1", roc, c_roc, 12, expected_behavior="Zero at shift(window) (div by 0)")

c_roc2 = make_series([1e-15] * 20 + [2e-15, 3e-15, 4e-15, 5e-15, 6e-15, 7e-15, 8e-15, 9e-15, 1e-14, 1.1e-14, 1.2e-14, 1.3e-14])
result = run_test("ROC-2", roc, c_roc2, 12, expected_behavior="Near-zero denom (1e-15)")

# ============================================================
# Test 9: VWMA
# ============================================================
print("\n" + "=" * 60)
print("Test 9: VWMA Numerical Stability")
print("=" * 60)

c_vwma = make_series([100 + i for i in range(30)])
v_vwma = make_series([0.0] * 30, "volume")
result = run_test("VWMA-1", vwma, c_vwma, v_vwma, 20, expected_behavior="Zero volume (div by 0)")

v_vwma2 = make_series([1e-15] * 30, "volume")
result = run_test("VWMA-2", vwma, c_vwma, v_vwma2, 20, expected_behavior="Near-zero volume (1e-15)")

c_vwma3 = make_series([1e300 + i for i in range(30)])
v_vwma3 = make_series([1e300] * 30, "volume")
result = run_test("VWMA-3", vwma, c_vwma3, v_vwma3, 20, expected_behavior="Huge (1e300)")

# ============================================================
# Test 10: MFI
# ============================================================
print("\n" + "=" * 60)
print("Test 10: MFI Numerical Stability")
print("=" * 60)

h_mfi = make_series([101 + i * 0.5 for i in range(30)], "high")
l_mfi = make_series([99 + i * 0.5 for i in range(30)], "low")
c_mfi = make_series([100 + i * 0.5 for i in range(30)], "close")
v_mfi = make_series([0.0] * 30, "volume")
result = run_test("MFI-1", mfi, h_mfi, l_mfi, c_mfi, v_mfi, 14, expected_behavior="Zero volume")

h_mfi2 = make_series([101.0] * 30, "high")
l_mfi2 = make_series([99.0] * 30, "low")
c_mfi2 = make_series([100.0] * 30, "close")
v_mfi2 = make_series([1e6] * 30, "volume")
result = run_test("MFI-2", mfi, h_mfi2, l_mfi2, c_mfi2, v_mfi2, 14, expected_behavior="Constant prices")

# ============================================================
# Test 11: ADX
# ============================================================
print("\n" + "=" * 60)
print("Test 11: ADX Numerical Stability")
print("=" * 60)

h_adx = make_series([100.0] * 30, "high")
l_adx = make_series([100.0] * 30, "low")
c_adx = make_series([100.0] * 30, "close")
result = run_test("ADX-1", adx, h_adx, l_adx, c_adx, 14, expected_behavior="Constant (TR=0, DI div 0)")

# ============================================================
# Test 12: Drawdown
# ============================================================
print("\n" + "=" * 60)
print("Test 12: Drawdown Numerical Stability")
print("=" * 60)

prices_zero = make_series([0.0] * 30)
result = run_test("DD-1", compute_drawdown, prices_zero, expected_behavior="Zero prices (cummax=0, div 0)")

prices_neg = make_series([-100 - i for i in range(30)])
result = run_test("DD-2", compute_drawdown, prices_neg, expected_behavior="Negative prices")

prices_const = make_series([100.0] * 30)
result = run_test("DD-3", compute_drawdown, prices_const, expected_behavior="Constant prices")

prices_nan_dd = make_series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129])
result = run_test("DD-4", compute_drawdown, prices_nan_dd, expected_behavior="With NaN")

# ============================================================
# Test 13: Kelly Criterion
# ============================================================
print("\n" + "=" * 60)
print("Test 13: Kelly Criterion Numerical Stability")
print("=" * 60)

result = run_test("KELLY-1", kelly_criterion, 0.0, 2.0, expected_behavior="Win rate = 0")
result = run_test("KELLY-2", kelly_criterion, 1.0, 2.0, expected_behavior="Win rate = 1")
result = run_test("KELLY-3", kelly_criterion, 0.5, 0.0, expected_behavior="Win/loss ratio = 0")
result = run_test("KELLY-4", kelly_criterion, 0.6, 1e308, expected_behavior="Huge ratio (1e308)")

# ============================================================
# Test 14: Risk Parity
# ============================================================
print("\n" + "=" * 60)
print("Test 14: Risk Parity Position Numerical Stability")
print("=" * 60)

result = run_test("RP-1", risk_parity_position, {"A": 0.0, "B": 0.0}, expected_behavior="All vol=0")
result = run_test("RP-2", risk_parity_position, {"A": 1e-15, "B": 2e-15}, expected_behavior="Near-zero vol")
result = run_test("RP-3", risk_parity_position, {"A": 1e300, "B": 2e300}, expected_behavior="Huge vol (1e300)")
result = run_test("RP-4", risk_parity_position, {"A": 0.1, "B": 0.0, "C": -0.05, "D": 0.2}, expected_behavior="Mixed valid/invalid")

# ============================================================
# Test 15: OBV
# ============================================================
print("\n" + "=" * 60)
print("Test 15: OBV Numerical Stability")
print("=" * 60)

c_obv = make_series([100.0] * 30)
v_obv = make_series([1e6] * 30, "volume")
result = run_test("OBV-1", obv, c_obv, v_obv, expected_behavior="Constant prices")

c_obv2 = make_series([100.0])
v_obv2 = make_series([1e6])
result = run_test("OBV-2", obv, c_obv2, v_obv2, expected_behavior="Single element")

c_obv3 = make_series([1e300 + i for i in range(30)])
v_obv3 = make_series([1e300] * 30, "volume")
result = run_test("OBV-3", obv, c_obv3, v_obv3, expected_behavior="Huge (1e300)")

# ============================================================
# Test 16: Williams %R
# ============================================================
print("\n" + "=" * 60)
print("Test 16: WR (Williams %R) Numerical Stability")
print("=" * 60)

h_wr = make_series([100.0] * 30, "high")
l_wr = make_series([100.0] * 30, "low")
c_wr = make_series([100.0] * 30, "close")
result = run_test("WR-1", wr, h_wr, l_wr, c_wr, 14, expected_behavior="High=Low (denom=0)")

# ============================================================
# Test 17: MACD
# ============================================================
print("\n" + "=" * 60)
print("Test 17: MACD Numerical Stability")
print("=" * 60)

c_macd = make_series([100.0] * 50)
result = run_test("MACD-1", macd, c_macd, 12, 26, 9, expected_behavior="Constant prices")

c_macd2 = make_series([1e300 + i * 0.001 * 1e300 for i in range(50)])
result = run_test("MACD-2", macd, c_macd2, 12, 26, 9, expected_behavior="Huge (1e300)")

c_macd3 = make_series([100 + i for i in range(50)])
c_macd3.iloc[10] = np.nan
c_macd3.iloc[30] = np.nan
result = run_test("MACD-3", macd, c_macd3, 12, 26, 9, expected_behavior="With NaN")

# ============================================================
# 汇总结果
# ============================================================
print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)

pass_count = sum(1 for r in all_results if r.status == "PASS")
fail_count = sum(1 for r in all_results if r.status == "FAIL")
warn_count = sum(1 for r in all_results if r.status == "WARN")

print(f"\nTotal tests: {len(all_results)}")
print(f"  PASS: {pass_count}")
print(f"  FAIL: {fail_count}")
print(f"  WARN: {warn_count}")

print("\n--- FAILURES ---")
for r in all_results:
    if r.status == "FAIL":
        print(f"  {r}")

print("\n--- WARNINGS ---")
for r in all_results:
    if r.status == "WARN":
        print(f"  {r}")

print("\n--- DETAILED FAILURES ---")
for r in all_results:
    if r.status == "FAIL":
        print(f"\n{r.name}: {r.test_case}")
        print(f"  Issue: {r.detail}")

import json
results_dict = []
for r in all_results:
    results_dict.append({
        "name": r.name,
        "test_case": r.test_case,
        "status": r.status,
        "detail": r.detail
    })

with open("/tmp/wt-audit/numerical_test_results.json", "w") as f:
    json.dump(results_dict, f, indent=2)

print("\nTest results saved to /tmp/wt-audit/numerical_test_results.json")

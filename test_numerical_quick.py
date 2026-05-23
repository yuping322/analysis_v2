#!/usr/bin/env python
"""数值稳定性快速测试脚本"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from analysis_v2.indicators.indicators import (
    atr, volatility, variance, rolling_std, rolling_var,
    rsi, macd, parkinson_volatility, garman_klass_volatility,
    downside_risk, var_95, efficiency_ratio, boll_width, sortino_ratio, mfi, vwma
)

print('=' * 60)
print('数值稳定性测试 - 因子函数')
print('=' * 60)

results = {"passed": 0, "exceptions": 0, "details": []}

def test(name, func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        print(f"[PASS] {name}: {result.dropna().values[:3] if hasattr(result, 'dropna') else result}")
        results["passed"] += 1
        return result
    except Exception as e:
        print(f"[EXCEPTION] {name}: {type(e).__name__}: {e}")
        results["exceptions"] += 1
        return None

# Test 1: 除零场景
print('\n--- 除零场景测试 ---')
test("atr(zero_range)", atr, pd.Series([100.0] * 30), pd.Series([100.0] * 30), pd.Series([100.0] * 30), 14)
test("volatility(all_zero)", volatility, pd.Series([0.0] * 30), 20)
test("rolling_std(identical)", rolling_std, pd.Series([100.0] * 30), 20)
test("parkinson(zero_range)", parkinson_volatility, pd.Series([100.0] * 30), pd.Series([100.0] * 30), 20)
test("variance(identical)", variance, pd.Series([100.0] * 50), 20)

# Test 2: 溢出场景
print('\n--- 溢出场景测试 ---')
test("volatility(1e10)", volatility, pd.Series([1e10, 1e10+1, 1e10+2] * 10), 20)
test("garman_klass(extreme_range)", garman_klass_volatility,
     pd.Series([101.0, 1e10, 102.0] * 10), pd.Series([1e10, 99.0, 100.0] * 10),
     pd.Series([99.0, 98.0, 99.0] * 10), pd.Series([100.0, 99.5, 100.5] * 10), 20)
print(f"log(1e10): {np.log(1e10)}")
print(f"log(1e308): {np.log(1e308)}")
print(f"log(1e310) [should inf]: {np.log(1e310)}")

# Test 3: NaN传播
print('\n--- NaN传播测试 ---')
test("volatility(with_nan)", volatility, pd.Series([100.0, np.nan, 101.0, 100.0, np.nan] * 6), 20)
test("rsi(with_nan)", rsi, pd.Series([100.0, np.nan, 105.0, 100.0, 95.0] * 6), 14)

# Test 4: 无穷值
print('\n--- 无穷值测试 ---')
test("volatility(with_inf)", volatility, pd.Series([100.0, np.inf, 101.0, 100.0, -np.inf] * 6), 20)
test("parkinson(with_inf)", parkinson_volatility, pd.Series([101.0, np.inf, 102.0] * 10), pd.Series([99.0, 99.0, 100.0] * 10), 20)

# Test 5: 精度场景
print('\n--- 精度场景测试 ---')
vol1 = test("vol(1.0000000001)", volatility, pd.Series([100.0000000001] * 25), 20)
vol2 = test("vol(1.0000000002)", volatility, pd.Series([100.0000000002] * 25), 20)
if vol1 is not None and vol2 is not None:
    print(f"  Precision diff: {abs(vol1.dropna().values[0] - vol2.dropna().values[0])}")

# Test 6: RSI edge cases
print('\n--- RSI 特殊场景 ---')
test("rsi(all_up)", rsi, pd.Series(np.linspace(100, 120, 30)), 14)
test("rsi(all_down)", rsi, pd.Series(np.linspace(120, 100, 30)), 14)
test("rsi(no_change)", rsi, pd.Series([100.0] * 30), 14)

# Test 7: Sortino edge cases
print('\n--- Sortino 特殊场景 ---')
test("sortino(no_downside)", sortino_ratio, pd.Series(np.linspace(100, 120, 30)), 20)
test("sortino(all_down)", sortino_ratio, pd.Series(np.linspace(120, 100, 30)), 20)
test("sortino(flat)", sortino_ratio, pd.Series([100.0] * 30), 20)

# Test 8: VaR edge cases
print('\n--- VaR 特殊场景 ---')
test("var_95(single_value)", var_95, pd.Series([100.0] * 25), 20)
test("var_95(negative)", var_95, pd.Series(np.linspace(120, 80, 30)), 20)

print('\n' + '=' * 60)
print("测试摘要")
print(f"通过: {results['passed']}")
print(f"异常: {results['exceptions']}")

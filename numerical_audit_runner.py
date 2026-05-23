"""
数值稳定性与精度审计 — 独立运行版
测试 8 个关键因子的数值行为
"""

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.indicators.indicators import (
    volatility, atr_norm, parkinson_volatility, garman_klass_volatility,
    rsi, sortino_ratio, roc, bias,
)

SCENARIOS = []

def make_series(values, n=100):
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    flat = (values * (n // len(values) + 1))[:n]
    return pd.Series(flat, index=idx, dtype=float)

def record(name, scenario, passed, details):
    SCENARIOS.append({"factor": name, "scenario": scenario, "passed": passed, "details": details})
    sym = "PASS" if passed else "FAIL"
    print(f"  [{sym}] {scenario}: {details[:90]}")

def check(result):
    if result.dropna().empty:
        return True, "全部NaN(可接受)"
    bad = result[~(np.isfinite(result) | result.isna())]
    if not bad.empty:
        return False, f"含非法值: {list(bad.unique()[:3])}"
    return True, "正常"

def t_volatility():
    name = "volatility"
    print(f"\n--- [{name}] ---")
    close = make_series([100.0 + i * 0.3 + np.sin(i/5)*2 for i in range(100)])

    close0 = make_series([0.0]*50 + [100.0]*50)
    r = volatility(close0, 20, True)
    ok, msg = check(r); record(name, "分母=0", ok, msg)

    close0b = make_series([1e-15]*50 + [100.0]*50)
    r = volatility(close0b, 20, True)
    ok, msg = check(r); record(name, "分母~=0(1e-15)", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = volatility(close_big, 20, True)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = volatility(c, 20, True)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.inf
    r = volatility(c, 20, True)
    ok, msg = check(r); record(name, "inf输入", ok, msg)

    close_const = make_series([100.0]*100)
    r = volatility(close_const, 20, True)
    ok, msg = check(r); record(name, "常量输入", ok, msg)

    close1 = make_series([100.0 + i*0.5 for i in range(100)])
    close2 = make_series([100.0000000001 + i*0.5 for i in range(100)])
    r1 = volatility(close1, 20, True)
    r2 = volatility(close2, 20, True)
    diff = np.abs(r1 - r2).dropna()
    ok = diff.max() < 1e-6
    record(name, "精度微小差", ok, f"max_diff={diff.max():.2e}")

def t_atr_norm():
    name = "atr_norm"
    print(f"\n--- [{name}] ---")
    high = make_series([110.0 + i*0.5 for i in range(100)])
    low = make_series([90.0 + i*0.5 for i in range(100)])
    close = make_series([100.0 + i*0.5 for i in range(100)])

    close0 = make_series([0.0]*50 + [100.0]*50)
    r = atr_norm(high, low, close0, 14)
    ok, msg = check(r); record(name, "分母=0", ok, msg)

    close0b = make_series([1e-15]*50 + [100.0]*50)
    r = atr_norm(high, low, close0b, 14)
    ok, msg = check(r); record(name, "分母~=0(1e-15)", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = atr_norm(high, low, close_big, 14)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = atr_norm(high, low, c, 14)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.inf
    r = atr_norm(high, low, c, 14)
    ok, msg = check(r); record(name, "inf输入", ok, msg)

    h = make_series([100.0]*100)
    l = make_series([100.0]*100)
    c = make_series([100.0]*100)
    r = atr_norm(h, l, c, 14)
    ok, msg = check(r); record(name, "high=low常量", ok, msg)

def t_parkinson():
    name = "parkinson_volatility"
    print(f"\n--- [{name}] ---")
    high = make_series([110.0 + i*0.5 for i in range(100)])
    low = make_series([90.0 + i*0.5 for i in range(100)])

    low0 = make_series([0.0]*50 + [90.0]*50)
    r = parkinson_volatility(high, low0, 20, True)
    ok, msg = check(r); record(name, "low=0", ok, msg)

    low0b = make_series([1e-15]*50 + [90.0]*50)
    r = parkinson_volatility(high, low0b, 20, True)
    ok, msg = check(r); record(name, "low~=0(1e-15)", ok, msg)

    high_big = make_series([1e308]*50 + [110.0]*50)
    r = parkinson_volatility(high_big, low, 20, True)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    l = low.copy(); l.iloc[30:35] = np.nan
    r = parkinson_volatility(high, l, 20, True)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    l = low.copy(); l.iloc[30:35] = np.inf
    r = parkinson_volatility(high, l, 20, True)
    ok, msg = check(r); record(name, "inf输入", ok, msg)

    h = make_series([100.0]*100)
    l2 = make_series([100.0]*100)
    r = parkinson_volatility(h, l2, 20, True)
    ok, msg = check(r); record(name, "high=low常量", ok, msg)

def t_garman_klass():
    name = "garman_klass_volatility"
    print(f"\n--- [{name}] ---")
    o = make_series([100.0 + i*0.5 for i in range(100)])
    h = make_series([110.0 + i*0.5 for i in range(100)])
    l = make_series([90.0 + i*0.5 for i in range(100)])
    c = make_series([100.0 + i*0.5 for i in range(100)])

    l0 = make_series([0.0]*50 + [90.0]*50)
    r = garman_klass_volatility(o, h, l0, c, 20, True)
    ok, msg = check(r); record(name, "low=0", ok, msg)

    l0b = make_series([1e-15]*50 + [90.0]*50)
    r = garman_klass_volatility(o, h, l0b, c, 20, True)
    ok, msg = check(r); record(name, "low~=0(1e-15)", ok, msg)

    o0 = make_series([0.0]*50 + [100.0]*50)
    r = garman_klass_volatility(o0, h, l, c, 20, True)
    ok, msg = check(r); record(name, "open=0", ok, msg)

    h_big = make_series([1e308]*50 + [110.0]*50)
    r = garman_klass_volatility(o, h_big, l, c, 20, True)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    l_nan = l.copy(); l_nan.iloc[30:35] = np.nan
    r = garman_klass_volatility(o, h, l_nan, c, 20, True)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    l_inf = l.copy(); l_inf.iloc[30:35] = np.inf
    r = garman_klass_volatility(o, h, l_inf, c, 20, True)
    ok, msg = check(r); record(name, "inf输入", ok, msg)

def t_rsi():
    name = "rsi"
    print(f"\n--- [{name}] ---")
    close = make_series([100.0 + i*0.5 + np.sin(i/5)*3 for i in range(100)])

    close_const = make_series([100.0]*100)
    r = rsi(close_const, 14)
    ok, msg = check(r); record(name, "常量输入", ok, msg)

    close_up = make_series([100.0 + i*0.5 for i in range(100)])
    r = rsi(close_up, 14)
    ok, msg = check(r); record(name, "单调上涨", ok, msg)

    close_dn = make_series([100.0 - i*0.5 for i in range(100)])
    r = rsi(close_dn, 14)
    ok, msg = check(r); record(name, "单调下跌", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = rsi(c, 14)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = rsi(close_big, 14)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

def t_sortino():
    name = "sortino_ratio"
    print(f"\n--- [{name}] ---")
    close = make_series([100.0 + i*0.3 + np.sin(i/5)*2 for i in range(100)])

    close_const = make_series([100.0]*100)
    r = sortino_ratio(close_const, 20, True)
    ok, msg = check(r); record(name, "常量输入", ok, msg)

    close_up = make_series([100.0 + i*0.5 for i in range(100)])
    r = sortino_ratio(close_up, 20, True)
    ok, msg = check(r); record(name, "全正收益", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = sortino_ratio(c, 20, True)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = sortino_ratio(close_big, 20, True)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

def t_roc():
    name = "roc"
    print(f"\n--- [{name}] ---")
    close = make_series([100.0 + i*0.5 for i in range(100)])

    close0 = make_series([0.0]*50 + [100.0]*50)
    r = roc(close0, 12)
    ok, msg = check(r); record(name, "分母=0(shift)", ok, msg)

    close0b = make_series([1e-15]*50 + [100.0]*50)
    r = roc(close0b, 12)
    ok, msg = check(r); record(name, "分母~=0(1e-15)", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = roc(close_big, 12)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = roc(c, 12)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

def t_bias():
    name = "bias"
    print(f"\n--- [{name}] ---")
    close = make_series([100.0 + i*0.5 for i in range(100)])

    close0 = make_series([0.0]*50 + [100.0]*50)
    r = bias(close0, 20)
    ok, msg = check(r); record(name, "MA=0", ok, msg)

    close0b = make_series([1e-15]*50 + [100.0]*50)
    r = bias(close0b, 20)
    ok, msg = check(r); record(name, "MA~=0(1e-15)", ok, msg)

    close_big = make_series([1e308]*50 + [100.0]*50)
    r = bias(close_big, 20)
    ok, msg = check(r); record(name, "正溢出(1e308)", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.nan
    r = bias(c, 20)
    ok, msg = check(r); record(name, "NaN传播", ok, msg)

    c = close.copy(); c.iloc[30:35] = np.inf
    r = bias(c, 20)
    ok, msg = check(r); record(name, "inf输入", ok, msg)

# Run all tests
t_volatility()
t_atr_norm()
t_parkinson()
t_garman_klass()
t_rsi()
t_sortino()
t_roc()
t_bias()

# Summary
print(f"\n{'='*60}")
print("  汇总结果")
print(f"{'='*60}")

df = pd.DataFrame(SCENARIOS)
passed = df["passed"].sum()
total = len(df)
failed = df[~df["passed"]]

print(f"\n通过: {passed}/{total}")
if not failed.empty:
    print(f"\n失败 ({len(failed)} 项):")
    for _, row in failed.iterrows():
        print(f"  FAIL {row['factor']} | {row['scenario']} | {row['details'][:100]}")

print(f"\n按因子汇总:")
summary = df.groupby("factor")["passed"].agg(passed="sum", total="count")
summary["rate"] = (summary["passed"] / summary["total"] * 100).round(1).astype(str) + "%"
print(summary.to_string())

df.to_csv("/Users/fengzhi/Downloads/git2/analysis_v2/docs/numerical_audit_results.csv", index=False)
print("\n详细结果已保存到 docs/numerical_audit_results.csv")
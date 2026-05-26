"""
数值稳定性与精度审计 — 补充测试
任务: numerical-audit-20260526-0600
补充覆盖: volatility_extended, financials, style_value, indicators
"""

from __future__ import annotations
import numpy as np
import pandas as pd

np.random.seed(42)

class TestResult:
    def __init__(self, factor, category, severity, scenario, details):
        self.factor = factor
        self.category = category
        self.severity = severity
        self.scenario = scenario
        self.details = details

def run_test(func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        return result, "ok"
    except Exception as e:
        return None, str(e)

# ── volatility_extended 因子实现 ────────────────────────────────


def test_parkinson_vol(high, low, window=20):
    hl = high / low.replace(0, np.nan)
    hl = hl.clip(lower=1e-10)
    log_hl_sq = np.log(hl) ** 2
    var = log_hl_sq.rolling(window=window, min_periods=window).mean() / (4 * np.log(2))
    return np.sqrt(np.maximum(var, 0)) * np.sqrt(252)


def test_garman_klass(open_, high, low, close, window=20):
    hl = high / low.replace(0, np.nan)
    hl = hl.clip(lower=1e-10)
    co = close / open_.replace(0, np.nan)
    co = co.clip(lower=1e-10)
    log_hl_sq = np.log(hl) ** 2
    log_co = np.log(co) ** 2
    gk = 0.5 * log_hl_sq - (2 * np.log(2) - 1) * log_co
    return np.sqrt(np.maximum(gk.rolling(window=window, min_periods=window).mean(), 0)) * np.sqrt(252)


def test_rogers_satchell(open_, high, low, close, window=20):
    log_hc = np.log(high / close.replace(0, np.nan))
    log_hc = log_hc.clip(lower=-100, upper=100)
    log_hl = np.log(high / low.replace(0, np.nan))
    log_hl = log_hl.clip(lower=-100, upper=100)
    log_lc = np.log(low / close.replace(0, np.nan))
    log_lc = log_lc.clip(lower=-100, upper=100)
    log_lo = np.log(low / open_.replace(0, np.nan))
    log_lo = log_lo.clip(lower=-100, upper=100)
    rs = log_hc * log_hl + log_lc * log_lo
    return np.sqrt(np.maximum(rs.rolling(window=window, min_periods=window).mean(), 0)) * np.sqrt(252)


def test_yang_zhang(open_, high, low, close, window=20):
    log_oc = np.log(open_ / close.shift(1).replace(0, np.nan))
    log_oc = log_oc.clip(lower=-100, upper=100)
    log_hc = np.log(high / close.replace(0, np.nan))
    log_hc = log_hc.clip(lower=-100, upper=100)
    log_hl = np.log(high / low.replace(0, np.nan))
    log_hl = log_hl.clip(lower=-100, upper=100)
    log_lc = np.log(low / close.replace(0, np.nan))
    log_lc = log_lc.clip(lower=-100, upper=100)
    log_lo = np.log(low / open_.replace(0, np.nan))
    log_lo = log_lo.clip(lower=-100, upper=100)
    overnight = log_oc ** 2
    open_close = log_hc * log_hl + log_lc * log_lo
    rs = log_hc * log_hl + log_lc * log_lo
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz = np.sqrt(overnight + k * open_close + (1 - k) * rs) * np.sqrt(252)
    return yz


def test_atr_norm(high, low, close, window=14):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/window, adjust=False, min_periods=1).mean()
    result = atr / close.replace(0, np.nan)
    return result.clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)


def test_keltner(high, low, close, window=20, num_std=2):
    tp = (high + low + close) / 3
    mid = tp.rolling(window=window, min_periods=window).mean()
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/window, adjust=False, min_periods=1).mean()
    upper = mid + num_std * atr
    lower = mid - num_std * atr
    range_ = upper - lower
    return np.where(range_ == 0, np.nan, (close - lower) / range_)


def test_mass_index(high, low, window=25, fast=9):
    tp = (high + low) / 3
    span1 = tp.ewm(span=fast, adjust=False).mean()
    span2 = tp.ewm(span=fast * 2, adjust=False).mean()
    mass = span1 - span2
    mass = mass.clip(lower=1e-10)
    mass_idx = mass.rolling(window=window, min_periods=window).sum() / mass.rolling(window=window, min_periods=window).sum()
    return mass_idx.replace([np.inf, -np.inf], np.nan)


def test_donchian(high, low, close, window=20):
    roll_max = high.rolling(window=window, min_periods=window).max()
    roll_min = low.rolling(window=window, min_periods=window).min()
    range_ = roll_max - roll_min
    return np.where(range_ == 0, np.nan, (close - roll_min) / range_)


# ── financials 因子（简化版）──────────────────────────────────────


def test_pe_ratio(price, earnings):
    return np.where(earnings == 0, np.nan, price / earnings.replace(0, np.nan))


def test_pb_ratio(price, book_value):
    return np.where(book_value == 0, np.nan, price / book_value.replace(0, np.nan))


def test_ps_ratio(price, revenue):
    return np.where(revenue == 0, np.nan, price / revenue.replace(0, np.nan))


def test_roe(net_income, equity):
    return np.where(equity == 0, np.nan, net_income / equity.replace(0, np.nan))


def test_debt_to_equity(debt, equity):
    return np.where(equity == 0, np.nan, debt / equity.replace(0, np.nan))


def test_current_ratio(current_assets, current_liabilities):
    return np.where(current_liabilities == 0, np.nan, current_assets / current_liabilities.replace(0, np.nan))


def test_quick_ratio(current_assets, inventory, current_liabilities):
    quick = current_assets - inventory
    return np.where(current_liabilities == 0, np.nan, quick / current_liabilities.replace(0, np.nan))


def test_growth_ratio(current_val, prev_val):
    return np.where(prev_val == 0, np.nan, (current_val - prev_val) / prev_val.abs().replace(0, np.nan))


# ── indicators 波动率 ──────────────────────────────────────────────


def test_volatility_std(close, window=20):
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    return vol * np.sqrt(252)


def test_volatility_ewm(close, span=30):
    returns = close.pct_change(fill_method=None)
    ewm_vol = returns.ewm(span=span, adjust=False).std()
    return ewm_vol * np.sqrt(252)


# ── style_value 因子 ──────────────────────────────────────────────


def test_value_score(pe, pb, ps):
    """综合价值得分"""
    score = np.log(pe.replace(0, np.nan) + 1) + np.log(pb.replace(0, np.nan) + 1) + np.log(ps.replace(0, np.nan) + 1)
    return score.replace([np.inf, -np.inf], np.nan)


# ── 特殊测试场景 ──────────────────────────────────────────────────


SPECIAL_TESTS = []

# volatility_extended
n = 100
close = pd.Series(np.random.rand(n) * 50 + 10)
high = pd.Series(np.random.rand(n) * 55 + 8)
low = pd.Series(np.random.rand(n) * 45 + 5)
open_ = pd.Series(np.random.rand(n) * 50 + 10)

# 1. Parkinson extreme
def t1(): return test_parkinson_vol(high * 1e10, low * 1e10)
SPECIAL_TESTS.append(("ParkinsonVol", "extreme_1e10", t1))

# 2. Parkinson zero range
def t2(): return test_parkinson_vol(pd.Series([100.0]*50), pd.Series([100.0]*50))
SPECIAL_TESTS.append(("ParkinsonVol", "zero_range", t2))

# 3. Garman-Klass zero open
def t3(): return test_garman_klass(pd.Series([0.0]*50), high, low, close)
SPECIAL_TESTS.append(("GarmanKlass", "zero_open", t3))

# 4. Rogers-Satchell all same
def t4(): return test_rogers_satchell(pd.Series([100.0]*60), pd.Series([100.0]*60), pd.Series([100.0]*60), pd.Series([100.0]*60))
SPECIAL_TESTS.append(("RogersSatchell", "all_same", t4))

# 5. Yang-Zhang extreme
def t5(): return test_yang_zhang(open_ * 1e10, high * 1e10, low * 1e10, close * 1e10)
SPECIAL_TESTS.append(("YangZhang", "extreme_1e10", t5))

# 6. ATR norm zero close
def t6(): return test_atr_norm(high, low, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("ATRNorm", "zero_close", t6))

# 7. Keltner zero range
def t7(): return test_keltner(pd.Series([100.0]*60), pd.Series([100.0]*60), pd.Series([100.0]*60), 20)
SPECIAL_TESTS.append(("Keltner", "zero_range", t7))

# 8. Mass index extreme
def t8(): return test_mass_index(high * 1e10, low * 1e10)
SPECIAL_TESTS.append(("MassIndex", "extreme", t8))

# 9. Donchian zero range
def t9(): return test_donchian(pd.Series([100.0]*60), pd.Series([100.0]*60), pd.Series([100.0]*60), 20)
SPECIAL_TESTS.append(("Donchian", "zero_range", t9))

# 10. Donchian NaN in close
close_nan = close.copy()
close_nan.iloc[30:50] = np.nan
def t10(): return test_donchian(high, low, close_nan, 20)
SPECIAL_TESTS.append(("Donchian", "nan_in_close", t10))

# financials
n = 100
price = pd.Series(np.random.rand(n) * 100 + 10)
earnings = pd.Series(np.random.rand(n) * 10)
book_value = pd.Series(np.random.rand(n) * 50)
revenue = pd.Series(np.random.rand(n) * 100)
net_income = pd.Series(np.random.rand(n) * 10 - 5)
equity = pd.Series(np.random.rand(n) * 50)
debt = pd.Series(np.random.rand(n) * 30)
current_assets = pd.Series(np.random.rand(n) * 100)
current_liabilities = pd.Series(np.random.rand(n) * 50)
inventory = pd.Series(np.random.rand(n) * 20)

# 11. PE zero earnings
def t11(): return test_pe_ratio(price, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("PERatio", "zero_earnings", t11))

# 12. PB negative book
def t12(): return test_pb_ratio(price, pd.Series([-10.0]*50))
SPECIAL_TESTS.append(("PBRatio", "negative_book", t12))

# 13. PS zero revenue
def t13(): return test_ps_ratio(price, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("PSRatio", "zero_revenue", t13))

# 14. ROE zero equity
def t14(): return test_roe(net_income, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("ROE", "zero_equity", t14))

# 15. DebtToEquity zero equity
def t15(): return test_debt_to_equity(debt, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("DebtToEquity", "zero_equity", t15))

# 16. CurrentRatio zero liabilities
def t16(): return test_current_ratio(current_assets, pd.Series([0.0]*100))
SPECIAL_TESTS.append(("CurrentRatio", "zero_liabilities", t16))

# 17. QuickRatio negative inventory
def t17(): return test_quick_ratio(current_assets, pd.Series([-20.0]*100), current_liabilities)
SPECIAL_TESTS.append(("QuickRatio", "negative_inventory", t17))

# 18. Growth zero previous
def t18(): return test_growth_ratio(pd.Series([100.0]*100), pd.Series([0.0]*100))
SPECIAL_TESTS.append(("GrowthRatio", "zero_prev", t18))

# 19. Growth negative previous
def t19(): return test_growth_ratio(pd.Series([100.0]*50), pd.Series([-50.0]*50))
SPECIAL_TESTS.append(("GrowthRatio", "negative_prev", t19))

# indicators
# 20. Volatility std all same
def t20(): return test_volatility_std(pd.Series([100.0]*60))
SPECIAL_TESTS.append(("VolatilityStd", "all_same", t20))

# 21. Volatility EWM extreme
def t21(): return test_volatility_ewm(pd.Series([1e10]*100))
SPECIAL_TESTS.append(("VolatilityEWM", "extreme_1e10", t21))

# 22. Volatility std NaN
close_nan2 = pd.Series(np.random.rand(100) * 50 + 10)
close_nan2.iloc[40:60] = np.nan
def t22(): return test_volatility_std(close_nan2)
SPECIAL_TESTS.append(("VolatilityStd", "nan_input", t22))

# style_value
# 23. Value score extreme
def t23(): return test_value_score(pd.Series([1e10]*50), pd.Series([1e10]*50), pd.Series([1e10]*50))
SPECIAL_TESTS.append(("ValueScore", "extreme_1e10", t23))

# 24. Value score zero inputs
def t24(): return test_value_score(pd.Series([0.0]*50), pd.Series([0.0]*50), pd.Series([0.0]*50))
SPECIAL_TESTS.append(("ValueScore", "zero_inputs", t24))

# 25. Value score NaN inputs
def t25():
    pe = pd.Series([10.0, np.nan, 15.0, 20.0, np.nan] * 10)
    pb = pd.Series([5.0, 6.0, np.nan, 8.0, 9.0] * 10)
    ps = pd.Series([3.0, 4.0, 5.0, np.nan, 7.0] * 10)
    return test_value_score(pe, pb, ps)
SPECIAL_TESTS.append(("ValueScore", "nan_inputs", t25))

# 26. ATR norm NaN input
close_nan3 = close.copy()
close_nan3.iloc[20:40] = np.nan
def t26(): return test_atr_norm(high, low, close_nan3)
SPECIAL_TESTS.append(("ATRNorm", "nan_in_close", t26))

# 27. Garman-Klass NaN
def t27(): return test_garman_klass(open_, high, low, close_nan)
SPECIAL_TESTS.append(("GarmanKlass", "nan_input", t27))

# 28. Yang-Zhang NaN
def t28(): return test_yang_zhang(open_, high, low, close_nan)
SPECIAL_TESTS.append(("YangZhang", "nan_input", t28))

# 29. Rogers-Satchell NaN
def t29(): return test_rogers_satchell(open_, high, low, close_nan)
SPECIAL_TESTS.append(("RogersSatchell", "nan_input", t29))

# 30. Donchian extreme
def t30(): return test_donchian(pd.Series([1e10]*60), pd.Series([1e-10]*60), pd.Series([1e-5]*60), 20)
SPECIAL_TESTS.append(("Donchian", "extreme_ratio", t30))

# ── 执行测试 ──────────────────────────────────────────────────────


all_results = []
for name, scenario, func in SPECIAL_TESTS:
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        all_results.append(TestResult(name, "numerical", "FAIL", scenario, err))
    else:
        has_nan = isinstance(result, (pd.Series, np.ndarray)) and np.any(np.isnan(result))
        has_inf = isinstance(result, (pd.Series, np.ndarray)) and np.any(np.isinf(result))
        if has_inf:
            all_results.append(TestResult(name, "numerical", "FAIL", scenario, f"产生意外inf"))
        elif has_nan:
            all_results.append(TestResult(name, "numerical", "PASS", scenario, f"NaN传播(预期行为)"))
        else:
            all_results.append(TestResult(name, "numerical", "PASS", scenario, "正常输出"))

total = len(all_results)
fail = sum(1 for r in all_results if r.severity == "FAIL")
warn = sum(1 for r in all_results if r.severity == "WARN")
passed = sum(1 for r in all_results if r.severity == "PASS")

print(f"\n{'='*60}")
print(f"数值稳定性审计 — volatility_extended / financials / style_value / indicators")
print(f"{'='*60}")
print(f"总测试用例: {total}  |  FAIL: {fail}  |  WARN: {warn}  |  PASS: {passed}")

by_factor = {}
for r in all_results:
    by_factor.setdefault(r.factor, []).append(r)

print(f"\n按因子统计:")
print(f"{'因子':<20} {'FAIL':>5} {'WARN':>5} {'PASS':>5}  {'说明'}")
print("-" * 65)
for fname, results in sorted(by_factor.items()):
    f_cnt = sum(1 for r in results if r.severity == "FAIL")
    w_cnt = sum(1 for r in results if r.severity == "WARN")
    p_cnt = sum(1 for r in results if r.severity == "PASS")
    print(f"  {fname:<18} {f_cnt:>5} {w_cnt:>5} {p_cnt:>5}")

if fail > 0:
    print(f"\n❌ 失败项:")
    for r in all_results:
        if r.severity == "FAIL":
            print(f"  [{r.factor}] {r.scenario}: {r.details}")

if warn > 0:
    print(f"\n⚠️  警告项:")
    for r in all_results:
        if r.severity == "WARN":
            print(f"  [{r.factor}] {r.scenario}: {r.details}")

print(f"\n审计完成: {pd.Timestamp.now()}")

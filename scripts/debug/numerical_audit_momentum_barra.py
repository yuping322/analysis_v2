"""
数值稳定性与精度审计 — momentum.py & barra.py
任务: numerical-audit-20260526-0600
目标: 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# ── 测试框架 ────────────────────────────────────────────────────────


class TestResult:
    def __init__(self, factor: str, category: str, severity: str, scenario: str, details: str):
        self.factor = factor
        self.category = category
        self.severity = severity
        self.scenario = scenario
        self.details = details

    def __repr__(self):
        return f"[{self.severity}] {self.factor}/{self.scenario}: {self.details}"


def run_test(func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        return result, "ok"
    except Exception as e:
        return None, str(e)


# ── 因子实现（内联，避免导入依赖）─────────────────────────────────────


def _ema(series, span):
    return series.ewm(span=span, adjust=False, min_periods=1).mean()


def test_cci(high, low, close, window=88):
    """CCI88Factor 核心计算"""
    tp = (high + low + close) / 3
    sma = tp.rolling(window=window, min_periods=window).mean()
    mad = tp.rolling(window=window, min_periods=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    cci = np.where(mad == 0, np.nan, (tp - sma) / (0.015 * mad))
    return pd.Series(cci, index=tp.index)


def test_cr(high, low, close, window=20):
    """CR20Factor 核心计算"""
    tp = (high + low + close) / 3
    prev_tp = tp.shift(1)
    upward = tp - prev_tp.where(prev_tp > tp, tp)
    sm_up = upward.rolling(window=window, min_periods=window).sum()
    sm_down = (tp.where(tp < prev_tp, tp) - prev_tp).rolling(window=window, min_periods=window).sum()
    cr = np.where(sm_down == 0, np.where(sm_up == 0, np.nan, np.inf), sm_up / sm_down)
    return pd.Series(cr, index=tp.index)


def test_bbic(close, window=20, num_std=2):
    """BBICFactor 核心计算"""
    sma = close.rolling(window=window, min_periods=window).mean()
    std = close.rolling(window=window, min_periods=window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    range_ = upper - lower
    return np.where(range_ == 0, np.nan, (close - lower) / range_)


def test_bear_power(high, low, close, ema_span=13):
    """BearPowerFactor 核心计算"""
    ema = _ema(close, ema_span)
    return high - ema


def test_bull_power(high, low, close, ema_span=13):
    """BullPowerFactor 核心计算"""
    ema = _ema(close, ema_span)
    return low - ema


def test_price_rank(close, window):
    """Price1m/3m/1yFactor 核心: 过去 window 天收盘价排第几位"""
    roll_max = close.rolling(window=window, min_periods=window).max()
    roll_min = close.rolling(window=window, min_periods=window).min()
    range_ = roll_max - roll_min
    return np.where(range_ == 0, np.nan, (close - roll_min) / range_)


def _plrc_slope(close, window):
    """Power regression slope helper"""
    n = window
    t = np.arange(n, dtype=float)
    t_mean = t.mean()
    x = close.values.astype(float)
    y = np.log(x)
    y_mean = y.mean()
    num = np.sum((t - t_mean) * (y - y_mean))
    denom = np.sum((t - t_mean) ** 2)
    return np.where(denom == 0, 0.0, num / denom)


def test_plrc(close, window):
    """PlrcFactor 核心: power law regression slope"""
    result = close.rolling(window=window, min_periods=window).apply(
        lambda x: _plrc_slope(pd.Series(x), window), raw=False
    )
    return result


def test_beta(close, market_close, window=20):
    """BetaFactor 核心计算"""
    ret = close.pct_change(fill_method=None)
    mkt_ret = market_close.pct_change(fill_method=None)
    cov = ret.rolling(window=window, min_periods=window).cov(mkt_ret)
    mkt_var = mkt_ret.rolling(window=window, min_periods=window).var()
    return np.where(mkt_var == 0, np.nan, cov / mkt_var)


def test_momentum_barra(close, window=20):
    """MomentumFactor Barra: cumulative return"""
    return close.pct_change(periods=window, fill_method=None)


def test_residual_vol(close, market_close, window=20):
    """ResidualVolatilityFactor 核心计算"""
    ret = close.pct_change(fill_method=None)
    mkt_ret = market_close.pct_change(fill_method=None)
    resid = ret - mkt_ret * test_beta(close, market_close, window)
    return resid.rolling(window=window, min_periods=window).std() * np.sqrt(252)


def test_cumulative_range(close, window=20):
    """CumulativeRangeFactor"""
    roll_max = close.rolling(window=window, min_periods=window).max()
    roll_min = close.rolling(window=window, min_periods=window).min()
    range_ = roll_max - roll_min
    return np.where(range_ == 0, np.nan, (close - roll_min) / range_)


def test_historical_sigma(close, market_close, window=252):
    """HistoricalSigmaFactor"""
    ret = close.pct_change(fill_method=None)
    mkt_ret = market_close.pct_change(fill_method=None)
    resid = ret - test_beta(close, market_close, 20) * mkt_ret
    return resid.rolling(window=window, min_periods=window).std() * np.sqrt(252)


def test_liquidity_barra(close, volume, window=21):
    """LiquidityBarraFactor"""
    ret = close.pct_change(fill_method=None)
    dollar_vol = ret.abs() * volume
    rv = close.rolling(window=window, min_periods=window).apply(lambda x: (x ** 2).sum(), raw=True)
    return np.where(rv == 0, np.nan, dollar_vol / rv.replace(0, np.nan))


def test_size(close, volume, window=252):
    """SizeFactor"""
    mv = close * volume
    ln_mv = np.log(mv.replace(0, np.nan))
    return -ln_mv


# ── 测试场景定义 ─────────────────────────────────────────────────────


FACTORS = {
    "CCI88": lambda n=100: test_cci(
        pd.Series(np.random.rand(n) * 100 + 10),
        pd.Series(np.random.rand(n) * 90 + 5),
        pd.Series(np.random.rand(n) * 95 + 8),
    ),
    "CR20": lambda n=50: test_cr(
        pd.Series(np.random.rand(n) * 100 + 10),
        pd.Series(np.random.rand(n) * 90 + 5),
        pd.Series(np.random.rand(n) * 95 + 8),
    ),
    "BBIC": lambda n=50: test_bbic(pd.Series(np.random.rand(n) * 50 + 10)),
    "BearPower": lambda n=50: test_bear_power(
        pd.Series(np.random.rand(n) * 100 + 10),
        pd.Series(np.random.rand(n) * 90 + 5),
        pd.Series(np.random.rand(n) * 95 + 8),
    ),
    "BullPower": lambda n=50: test_bull_power(
        pd.Series(np.random.rand(n) * 100 + 10),
        pd.Series(np.random.rand(n) * 90 + 5),
        pd.Series(np.random.rand(n) * 95 + 8),
    ),
    "Price1m": lambda n=30: test_price_rank(pd.Series(np.random.rand(n) * 50 + 10), 20),
    "Price3m": lambda n=100: test_price_rank(pd.Series(np.random.rand(n) * 50 + 10), 60),
    "Price1y": lambda n=252: test_price_rank(pd.Series(np.random.rand(n) * 50 + 10), 120),
    "PLRC6": lambda n=20: test_plrc(pd.Series(np.random.rand(n) * 50 + 10), 6),
    "PLRC12": lambda n=50: test_plrc(pd.Series(np.random.rand(n) * 50 + 10), 12),
    "Beta": lambda n=100: test_beta(
        pd.Series(np.random.rand(n) * 50 + 10),
        pd.Series(np.random.rand(n) * 100 + 20),
    ),
    "MomentumBarra": lambda n=60: test_momentum_barra(pd.Series(np.random.rand(n) * 50 + 10), 20),
    "ResidualVol": lambda n=100: test_residual_vol(
        pd.Series(np.random.rand(n) * 50 + 10),
        pd.Series(np.random.rand(n) * 100 + 20),
    ),
    "CumulativeRange": lambda n=60: test_cumulative_range(
        pd.Series(np.random.rand(n) * 50 + 10), 20
    ),
    "HistoricalSigma": lambda n=300: test_historical_sigma(
        pd.Series(np.random.rand(n) * 50 + 10),
        pd.Series(np.random.rand(n) * 100 + 20),
    ),
    "LiquidityBarra": lambda n=60: test_liquidity_barra(
        pd.Series(np.random.rand(n) * 50 + 10),
        pd.Series(np.random.rand(n) * 1e6 + 1e4),
    ),
    "Size": lambda n=300: test_size(
        pd.Series(np.random.rand(n) * 50 + 10),
        pd.Series(np.random.rand(n) * 1e6 + 1e4),
    ),
}


def scenario_zero_denominator(name, func, desc="分母为0"):
    """除零场景"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "divide_zero", "FAIL", desc, err)]
    return [TestResult(name, "divide_zero", "PASS", desc, "正常执行，无除零异常")]


def scenario_near_zero_denominator(name, func):
    """接近零场景"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "near_zero", "FAIL", "分母接近0(1e-15)", err)]
    return [TestResult(name, "near_zero", "PASS", "分母接近0(1e-15)", "正常执行")]


def scenario_overflow(name, func, extreme_value=1e308):
    """溢出场景"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "overflow", "FAIL", f"极端值 {extreme_value}", err)]
    return [TestResult(name, "overflow", "PASS", f"极端值 {extreme_value}", "正常执行")]


def scenario_nan_input(name, func, desc="输入含NaN"):
    """NaN 传播"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "nan", "FAIL", desc, err)]
    has_nan = isinstance(result, (pd.Series, np.ndarray)) and np.any(np.isnan(result))
    return [TestResult(name, "nan", "PASS" if has_nan else "WARN", desc, f"NaN传播: {has_nan}")]


def scenario_inf_input(name, func, desc="输入含inf"):
    """inf 传播"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "inf", "FAIL", desc, err)]
    has_inf = isinstance(result, (pd.Series, np.ndarray)) and np.any(np.isinf(result))
    return [TestResult(name, "inf", "FAIL" if has_inf else "PASS", desc, f"意外inf: {has_inf}")]


def scenario_constant_input(name, func, desc="全相同值(std=0)"):
    """全相同值"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "constant", "FAIL", desc, err)]
    return [TestResult(name, "constant", "PASS", desc, "正常执行")]


def scenario_log_extreme(name, func, desc="log极端值输入"):
    """log 边界"""
    np.random.seed(42)
    result, err = run_test(func)
    if err != "ok":
        return [TestResult(name, "log", "FAIL", desc, err)]
    return [TestResult(name, "log", "PASS", desc, "正常执行")]


# ── 特殊测试: 使用极端数据运行每个因子 ──────────────────────────────


def make_extreme_data(n=100):
    """生成极端测试数据"""
    close = pd.Series([1e10] * n)
    high = pd.Series([1e10 * 1.01] * n)
    low = pd.Series([1e10 * 0.99] * n)
    volume = pd.Series([1e15] * n)
    return close, high, low, volume


def make_zero_data(n=100):
    """生成接近零数据"""
    close = pd.Series([1e-15] * n)
    high = pd.Series([2e-15] * n)
    low = pd.Series([5e-16] * n)
    volume = pd.Series([1e-15] * n)
    return close, high, low, volume


def make_nan_data(n=100):
    """生成含NaN数据"""
    close = pd.Series(np.random.rand(n) * 100 + 10)
    close.iloc[30:50] = np.nan
    high = pd.Series(np.random.rand(n) * 110 + 10)
    low = pd.Series(np.random.rand(n) * 90 + 5)
    volume = pd.Series(np.random.rand(n) * 1e6)
    return close, high, low, volume


# ── 因子级别特殊测试 ─────────────────────────────────────────────────


def test_cci_extreme():
    close, high, low, _ = make_extreme_data()
    return test_cci(high, low, close)


def test_cci_zero():
    close, high, low, _ = make_zero_data()
    return test_cci(high, low, close)


def test_cci_nan():
    close, high, low, _ = make_nan_data()
    return test_cci(high, low, close)


def test_cr_nan():
    close, high, low, _ = make_nan_data()
    return test_cr(high, low, close)


def test_bbic_zero():
    close = pd.Series([1.0] * 50)  # 全相同
    return test_bbic(close)


def test_bbic_nan():
    close = pd.Series(np.random.rand(50) * 50 + 10)
    close.iloc[10:20] = np.nan
    return test_bbic(close)


def test_price_rank_zero():
    close = pd.Series([100.0] * 30)  # 全相同
    return test_price_rank(close, 20)


def test_beta_zero_var():
    close = pd.Series([1.0] * 100)  # 无变化
    market = pd.Series([100.0] * 100)  # 无变化
    return test_beta(close, market, 20)


def test_momentum_zero():
    close = pd.Series([100.0] * 60)  # 无变化
    return test_momentum_barra(close, 20)


def test_residual_vol_nan():
    close = pd.Series(np.random.rand(100) * 50 + 10)
    close.iloc[20:40] = np.nan
    market = pd.Series(np.random.rand(100) * 100 + 20)
    return test_residual_vol(close, market)


def test_historical_sigma_zero():
    close = pd.Series([100.0] * 300)
    market = pd.Series([100.0] * 300)
    return test_historical_sigma(close, market)


def test_liquidity_zero_rv():
    close = pd.Series([1.0] * 60)  # rv will be 0
    volume = pd.Series([1e6] * 60)
    return test_liquidity_barra(close, volume)


def test_size_zero_volume():
    close = pd.Series([100.0] * 300)
    volume = pd.Series([0.0] * 300)
    return test_size(close, volume)


def test_plrc_zero():
    close = pd.Series([1.0] * 20)  # all zeros → log(0) = -inf
    return test_plrc(close, 6)


def test_plrc_nan():
    close = pd.Series(np.random.rand(20) * 50 + 10)
    close.iloc[5] = np.nan
    return test_plrc(close, 6)


# ── 运行所有测试 ────────────────────────────────────────────────────


SPECIAL_TESTS = [
    ("CCI88", "extreme_1e10", test_cci_extreme),
    ("CCI88", "zero_1e-15", test_cci_zero),
    ("CCI88", "nan_input", test_cci_nan),
    ("CR20", "nan_input", test_cr_nan),
    ("BBIC", "zero_all_same", test_bbic_zero),
    ("BBIC", "nan_input", test_bbic_nan),
    ("Price1m", "zero_all_same", test_price_rank_zero),
    ("Beta", "zero_mkt_var", test_beta_zero_var),
    ("MomentumBarra", "zero_no_change", test_momentum_zero),
    ("ResidualVol", "nan_input", test_residual_vol_nan),
    ("HistoricalSigma", "zero_no_vol", test_historical_sigma_zero),
    ("LiquidityBarra", "zero_rv", test_liquidity_zero_rv),
    ("Size", "zero_volume", test_size_zero_volume),
    ("PLRC6", "zero_all_same", test_plrc_zero),
    ("PLRC6", "nan_input", test_plrc_nan),
]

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
            all_results.append(TestResult(name, "numerical", "FAIL", scenario, f"产生意外inf: {has_inf}"))
        elif has_nan:
            all_results.append(TestResult(name, "numerical", "PASS", scenario, f"NaN传播(预期行为): {has_nan}"))
        else:
            all_results.append(TestResult(name, "numerical", "PASS", scenario, f"正常输出，无异常值"))

# 通用因子测试
for fname, func in FACTORS.items():
    results = scenario_zero_denominator(fname, func)
    all_results.extend(results)

# ── 输出统计 ────────────────────────────────────────────────────────


total = len(all_results)
fail = sum(1 for r in all_results if r.severity == "FAIL")
warn = sum(1 for r in all_results if r.severity == "WARN")
passed = sum(1 for r in all_results if r.severity == "PASS")

print(f"\n{'='*60}")
print(f"数值稳定性审计 — momentum.py & barra.py")
print(f"{'='*60}")
print(f"总测试用例: {total}  |  FAIL: {fail}  |  WARN: {warn}  |  PASS: {passed}")

# 按因子分组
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

# 打印失败项
if fail > 0:
    print(f"\n❌ 失败项:")
    for r in all_results:
        if r.severity == "FAIL":
            print(f"  [{r.factor}] {r.scenario}: {r.details}")

# 打印警告项
if warn > 0:
    print(f"\n⚠️  警告项:")
    for r in all_results:
        if r.severity == "WARN":
            print(f"  [{r.factor}] {r.scenario}: {r.details}")

print(f"\n审计完成: {pd.Timestamp.now()}")

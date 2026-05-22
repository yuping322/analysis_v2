"""
Numba 性能基准测试

用于验证和分析将 momentum.py 中的计算密集型函数迁移到 Numba 的性能收益。

测试场景:
1. Aroon 指标 (rolling.apply with argmax/argmin)
2. CCI 顺势指标 (rolling.apply with mean + MAD)
3. 百分位排名 (rolling.apply with custom percentile)
4. 线性回归斜率 (rolling.apply with polyfit)

数据规模:
- 小规模: 1000 个数据点 (快速验证)
- 中规模: 10000 个数据点 (典型单股票)
- 大规模: 100000 个数据点 (多股票/长周期)
"""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

# numba mock for environments without numba
try:
    from numba import njit, prange
except ImportError:

    class _NumbaMock:
        def njit(self, *args, **kwargs):
            def decorator(func):
                return func

            return decorator

        @property
        def prange(self):
            return range

    sys.modules["numba"] = _NumbaMock()
    from numba import njit, prange


# =============================================================================
# 测试数据生成
# =============================================================================


def generate_test_data(n: int, seed: int = 42) -> pd.DataFrame:
    """生成模拟 OHLCV 数据"""
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    base_price = 100.0
    returns = np.random.randn(n) * 0.02
    close = base_price * np.exp(np.cumsum(returns))
    high = close * (1 + np.abs(np.random.randn(n) * 0.01))
    low = close * (1 - np.abs(np.random.randn(n) * 0.01))
    open_ = close * (1 + np.random.randn(n) * 0.005)
    volume = np.random.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


# =============================================================================
# 原始 Python 实现 (基准)
# =============================================================================


def aroon_python(high: np.ndarray, window: int) -> np.ndarray:
    """Aroon Up - 原始 Python 实现"""
    n = len(high)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_data = high[i - window + 1 : i + 1]
        argmax_idx = np.argmax(window_data)
        days_since_high = window - 1 - argmax_idx
        result[i] = (window - days_since_high) / window * 100
    return result


def cci_python(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    """CCI - 原始 Python 实现"""
    n = len(high)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        tp = (high[i] + low[i] + close[i]) / 3
        window_tp = np.array(
            [(high[j] + low[j] + close[j]) / 3 for j in range(i - window + 1, i + 1)]
        )
        sma = np.mean(window_tp)
        mad = np.mean(np.abs(window_tp - sma))
        if mad > 1e-12:
            result[i] = (tp - sma) / (0.015 * mad)
    return result


def percentile_rank_python(data: np.ndarray, window: int) -> np.ndarray:
    """百分位排名 - 原始 Python 实现"""
    n = len(data)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_data = data[i - window + 1 : i + 1]
        current = data[i]
        count = np.sum(window_data <= current)
        result[i] = count / window * 100
    return result


def slope_python(close: np.ndarray, window: int) -> np.ndarray:
    """线性回归斜率 - 原始 Python 实现"""
    n = len(close)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        window_data = close[i - window + 1 : i + 1]
        mean_close = np.mean(window_data)
        if np.abs(mean_close) < 1e-10:
            continue
        y = window_data / mean_close
        t = np.arange(len(y))
        mean_t = np.mean(t)
        numerator = np.sum((t - mean_t) * (y - 1))
        denominator = np.sum((t - mean_t) ** 2)
        if denominator > 1e-12:
            result[i] = numerator / denominator
    return result


def mass_python(
    high: np.ndarray, low: np.ndarray, n1: int, n2: int, m: int
) -> np.ndarray:
    """MASS 指标 - 原始 Python 实现"""
    n = len(high)
    # 计算 EMA1
    ema1 = np.full(n, np.nan)
    alpha1 = 2 / (n1 + 1)
    for i in range(n):
        if i == 0:
            ema1[i] = high[i] - low[i]
        elif not np.isnan(ema1[i - 1]):
            ema1[i] = alpha1 * (high[i] - low[i]) + (1 - alpha1) * ema1[i - 1]
    # 计算 EMA2
    ema2 = np.full(n, np.nan)
    alpha2 = 2 / (n2 + 1)
    for i in range(n):
        if i == 0:
            ema2[i] = ema1[i]
        elif not np.isnan(ema1[i]) and not np.isnan(ema2[i - 1]):
            ema2[i] = alpha2 * ema1[i] + (1 - alpha2) * ema2[i - 1]
    # 计算比值
    ratio = np.divide(ema1, ema2, out=np.zeros_like(ema1), where=(ema2 != 0))
    # 计算 MASS
    result = np.full(n, np.nan)
    for i in range(m - 1, n):
        result[i] = np.nansum(ratio[i - m + 1 : i + 1])
    return result


# =============================================================================
# Numba 加速实现
# =============================================================================


@njit(cache=True)
def _aroon_numba_impl(high: np.ndarray, window: int) -> np.ndarray:
    """Aroon Up - Numba 加速实现"""
    n = len(high)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        max_val = high[i - window + 1]
        max_idx = 0
        for j in range(1, window):
            if high[i - window + 1 + j] > max_val:
                max_val = high[i - window + 1 + j]
                max_idx = j
        days_since_high = window - 1 - max_idx
        result[i] = (window - days_since_high) / window * 100.0
    return result


def aroon_numba(high: np.ndarray, window: int) -> np.ndarray:
    """Aroon Up - Numba 包装器"""
    return _aroon_numba_impl(high.astype(np.float64), window)


@njit(cache=True)
def _cci_numba_impl(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    """CCI - Numba 加速实现"""
    n = len(high)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        tp = (high[i] + low[i] + close[i]) / 3.0
        # 计算窗口内 TP 的 SMA
        tp_sum = 0.0
        for j in range(i - window + 1, i + 1):
            tp_sum += (high[j] + low[j] + close[j]) / 3.0
        sma = tp_sum / window
        # 计算 MAD
        mad_sum = 0.0
        for j in range(i - window + 1, i + 1):
            tp_j = (high[j] + low[j] + close[j]) / 3.0
            mad_sum += abs(tp_j - sma)
        mad = mad_sum / window
        if mad > 1e-12:
            result[i] = (tp - sma) / (0.015 * mad)
    return result


def cci_numba(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int
) -> np.ndarray:
    """CCI - Numba 包装器"""
    return _cci_numba_impl(
        high.astype(np.float64),
        low.astype(np.float64),
        close.astype(np.float64),
        window,
    )


@njit(cache=True)
def _percentile_rank_numba_impl(data: np.ndarray, window: int) -> np.ndarray:
    """百分位排名 - Numba 加速实现"""
    n = len(data)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        count = 0.0
        current = data[i]
        for j in range(i - window + 1, i + 1):
            if data[j] <= current:
                count += 1.0
        result[i] = count / window * 100.0
    return result


def percentile_rank_numba(data: np.ndarray, window: int) -> np.ndarray:
    """百分位排名 - Numba 包装器"""
    return _percentile_rank_numba_impl(data.astype(np.float64), window)


@njit(cache=True)
def _slope_numba_impl(close: np.ndarray, window: int) -> np.ndarray:
    """线性回归斜率 - Numba 加速实现"""
    n = len(close)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        mean_close = 0.0
        for j in range(i - window + 1, i + 1):
            mean_close += close[j]
        mean_close /= window
        if abs(mean_close) < 1e-10:
            continue
        numerator = 0.0
        denominator = 0.0
        t_mean = (window - 1) / 2.0
        for j in range(window):
            t = j
            y = close[i - window + 1 + j] / mean_close
            numerator += (t - t_mean) * (y - 1.0)
            denominator += (t - t_mean) ** 2
        if denominator > 1e-12:
            result[i] = numerator / denominator
    return result


def slope_numba(close: np.ndarray, window: int) -> np.ndarray:
    """线性回归斜率 - Numba 包装器"""
    return _slope_numba_impl(close.astype(np.float64), window)


@njit(cache=True)
def _mass_numba_impl(
    high: np.ndarray, low: np.ndarray, n1: int, n2: int, m: int
) -> np.ndarray:
    """MASS 指标 - Numba 加速实现"""
    n = len(high)
    ema1 = np.full(n, np.nan)
    alpha1 = 2.0 / (n1 + 1)
    if not np.isnan(high[0]):
        ema1[0] = high[0] - low[0]
    for i in range(1, n):
        if np.isnan(ema1[i - 1]):
            ema1[i] = high[i] - low[i]
        else:
            ema1[i] = alpha1 * (high[i] - low[i]) + (1.0 - alpha1) * ema1[i - 1]
    ema2 = np.full(n, np.nan)
    alpha2 = 2.0 / (n2 + 1)
    for i in range(n):
        if np.isnan(ema2[i - 1]) if i > 0 else True:
            ema2[i] = ema1[i]
        else:
            ema2[i] = alpha2 * ema1[i] + (1.0 - alpha2) * ema2[i - 1]
    result = np.full(n, np.nan)
    for i in range(m - 1, n):
        mass_sum = 0.0
        for j in range(i - m + 1, i + 1):
            if not np.isnan(ema1[j]) and not np.isnan(ema2[j]) and ema2[j] != 0:
                mass_sum += ema1[j] / ema2[j]
        result[i] = mass_sum
    return result


def mass_numba(
    high: np.ndarray, low: np.ndarray, n1: int, n2: int, m: int
) -> np.ndarray:
    """MASS 指标 - Numba 包装器"""
    return _mass_numba_impl(high.astype(np.float64), low.astype(np.float64), n1, n2, m)


# =============================================================================
# Pandas rolling.apply 参考实现 (现有代码模式)
# =============================================================================


def aroon_pandas(high: pd.Series, window: int) -> pd.Series:
    """Aroon - pandas rolling.apply 模式 (现有代码)"""
    return (
        (
            window
            - high.rolling(window).apply(
                lambda x: (window - 1) - np.argmax(x), raw=True
            )
        )
        / window
        * 100
    )


def cci_pandas(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int
) -> pd.Series:
    """CCI - pandas rolling.apply 模式 (现有代码)"""
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))


def percentile_rank_pandas(data: pd.Series, window: int) -> pd.Series:
    """百分位排名 - pandas rolling.apply 模式"""

    def _pr(x):
        if len(x) < 2:
            return np.nan
        current = x[-1]
        past = x[:-1]
        return (past <= current).sum() / len(past) * 100

    return data.rolling(window).apply(_pr, raw=True)


def slope_pandas(close: pd.Series, window: int) -> pd.Series:
    """线性回归斜率 - pandas rolling.apply 模式"""

    def _slope(x):
        if len(x) < 2:
            return np.nan
        mean_x = np.mean(x)
        if np.abs(mean_x) < 1e-10:
            return np.nan
        y = x / mean_x
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]

    return close.rolling(window).apply(_slope, raw=True)


# =============================================================================
# 性能测试工具
# =============================================================================


class BenchmarkResult:
    """基准测试结果"""

    def __init__(self, name: str, times: list[float], result: np.ndarray | None = None):
        self.name = name
        self.times = times
        self.result = result
        self.avg_time = sum(times) / len(times) if times else 0
        self.min_time = min(times) if times else 0
        self.max_time = max(times) if times else 0

    def __repr__(self) -> str:
        return f"BenchmarkResult({self.name}, avg={self.avg_time:.4f}s, min={self.min_time:.4f}s, max={self.max_time:.4f}s)"


def run_benchmark(
    func: Callable,
    args: tuple,
    n_runs: int = 5,
    warmup: int = 1,
    name: str | None = None,
) -> BenchmarkResult:
    """运行基准测试"""
    func_name = name or func.__name__

    # Warmup
    for _ in range(warmup):
        _ = func(*args)
    gc.collect()

    # Timed runs
    times = []
    result = None
    for _ in range(n_runs):
        gc.disable()
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        gc.enable()
        times.append(end - start)

    return BenchmarkResult(func_name, times, result)


def compare_results(
    result1: np.ndarray, result2: np.ndarray, rtol: float = 1e-5, atol: float = 1e-8
) -> bool:
    """比较两个结果数组是否相等"""
    # 处理 NaN
    mask1 = np.isnan(result1)
    mask2 = np.isnan(result2)
    if not np.array_equal(mask1, mask2):
        return False
    # 比较非 NaN 值
    valid_mask = ~mask1
    if not np.any(valid_mask):
        return True
    return np.allclose(result1[valid_mask], result2[valid_mask], rtol=rtol, atol=atol)


# =============================================================================
# 测试用例
# =============================================================================


def test_aroon(data_sizes: list[int] = [1000, 10000]) -> dict:
    """测试 Aroon 指标"""
    results = {}
    for n in data_sizes:
        df = generate_test_data(n)
        print(f"\n{'=' * 60}")
        print(f"Aroon 指标测试 - 数据规模: {n}")
        print(f"{'=' * 60}")

        # Pandas 实现
        bench_pandas = run_benchmark(
            aroon_pandas, (df["high"], 25), n_runs=3, name="aroon_pandas"
        )
        print(f"Pandas rolling.apply: {bench_pandas.avg_time * 1000:.2f}ms")

        # 纯 Python 实现
        bench_python = run_benchmark(
            aroon_python, (df["high"].values, 25), n_runs=3, name="aroon_python"
        )
        print(f"纯 Python loop:     {bench_python.avg_time * 1000:.2f}ms")

        # Numba 实现
        bench_numba = run_benchmark(
            aroon_numba, (df["high"].values, 25), n_runs=3, name="aroon_numba"
        )
        print(f"Numba @njit:        {bench_numba.avg_time * 1000:.2f}ms")

        # 正确性验证
        valid = compare_results(bench_python.result, bench_numba.result)
        print(f"\n正确性验证 (Python vs Numba): {'PASS' if valid else 'FAIL'}")

        # 加速比
        speedup_vs_python = (
            bench_python.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        speedup_vs_pandas = (
            bench_pandas.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        print(f"加速比 vs Python:   {speedup_vs_python:.1f}x")
        print(f"加速比 vs Pandas:   {speedup_vs_pandas:.1f}x")

        results[n] = {
            "pandas_ms": bench_pandas.avg_time * 1000,
            "python_ms": bench_python.avg_time * 1000,
            "numba_ms": bench_numba.avg_time * 1000,
            "speedup_vs_python": speedup_vs_python,
            "speedup_vs_pandas": speedup_vs_pandas,
            "correct": valid,
        }

    return results


def test_cci(data_sizes: list[int] = [1000, 10000]) -> dict:
    """测试 CCI 指标"""
    results = {}
    for n in data_sizes:
        df = generate_test_data(n)
        print(f"\n{'=' * 60}")
        print(f"CCI 指标测试 - 数据规模: {n}")
        print(f"{'=' * 60}")

        # Pandas 实现
        bench_pandas = run_benchmark(
            cci_pandas,
            (df["high"], df["low"], df["close"], 14),
            n_runs=3,
            name="cci_pandas",
        )
        print(f"Pandas rolling.apply: {bench_pandas.avg_time * 1000:.2f}ms")

        # 纯 Python 实现
        bench_python = run_benchmark(
            cci_python,
            (df["high"].values, df["low"].values, df["close"].values, 14),
            n_runs=3,
            name="cci_python",
        )
        print(f"纯 Python loop:     {bench_python.avg_time * 1000:.2f}ms")

        # Numba 实现
        bench_numba = run_benchmark(
            cci_numba,
            (df["high"].values, df["low"].values, df["close"].values, 14),
            n_runs=3,
            name="cci_numba",
        )
        print(f"Numba @njit:        {bench_numba.avg_time * 1000:.2f}ms")

        # 正确性验证
        valid = compare_results(bench_python.result, bench_numba.result)
        print(f"\n正确性验证 (Python vs Numba): {'PASS' if valid else 'FAIL'}")

        # 加速比
        speedup_vs_python = (
            bench_python.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        speedup_vs_pandas = (
            bench_pandas.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        print(f"加速比 vs Python:   {speedup_vs_python:.1f}x")
        print(f"加速比 vs Pandas:   {speedup_vs_pandas:.1f}x")

        results[n] = {
            "pandas_ms": bench_pandas.avg_time * 1000,
            "python_ms": bench_python.avg_time * 1000,
            "numba_ms": bench_numba.avg_time * 1000,
            "speedup_vs_python": speedup_vs_python,
            "speedup_vs_pandas": speedup_vs_pandas,
            "correct": valid,
        }

    return results


def test_percentile_rank(data_sizes: list[int] = [1000, 10000]) -> dict:
    """测试百分位排名"""
    results = {}
    for n in data_sizes:
        df = generate_test_data(n)
        print(f"\n{'=' * 60}")
        print(f"百分位排名测试 - 数据规模: {n}")
        print(f"{'=' * 60}")

        # Pandas 实现
        bench_pandas = run_benchmark(
            percentile_rank_pandas, (df["close"], 250), n_runs=3, name="pr_pandas"
        )
        print(f"Pandas rolling.apply: {bench_pandas.avg_time * 1000:.2f}ms")

        # 纯 Python 实现
        bench_python = run_benchmark(
            percentile_rank_python,
            (df["close"].values, 250),
            n_runs=3,
            name="pr_python",
        )
        print(f"纯 Python loop:     {bench_python.avg_time * 1000:.2f}ms")

        # Numba 实现
        bench_numba = run_benchmark(
            percentile_rank_numba, (df["close"].values, 250), n_runs=3, name="pr_numba"
        )
        print(f"Numba @njit:        {bench_numba.avg_time * 1000:.2f}ms")

        # 正确性验证
        valid = compare_results(bench_python.result, bench_numba.result)
        print(f"\n正确性验证 (Python vs Numba): {'PASS' if valid else 'FAIL'}")

        # 加速比
        speedup_vs_python = (
            bench_python.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        speedup_vs_pandas = (
            bench_pandas.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        print(f"加速比 vs Python:   {speedup_vs_python:.1f}x")
        print(f"加速比 vs Pandas:   {speedup_vs_pandas:.1f}x")

        results[n] = {
            "pandas_ms": bench_pandas.avg_time * 1000,
            "python_ms": bench_python.avg_time * 1000,
            "numba_ms": bench_numba.avg_time * 1000,
            "speedup_vs_python": speedup_vs_python,
            "speedup_vs_pandas": speedup_vs_pandas,
            "correct": valid,
        }

    return results


def test_slope(data_sizes: list[int] = [1000, 10000]) -> dict:
    """测试线性回归斜率"""
    results = {}
    for n in data_sizes:
        df = generate_test_data(n)
        print(f"\n{'=' * 60}")
        print(f"线性回归斜率测试 - 数据规模: {n}")
        print(f"{'=' * 60}")

        # Pandas 实现
        bench_pandas = run_benchmark(
            slope_pandas, (df["close"], 12), n_runs=3, name="slope_pandas"
        )
        print(f"Pandas rolling.apply: {bench_pandas.avg_time * 1000:.2f}ms")

        # 纯 Python 实现
        bench_python = run_benchmark(
            slope_python, (df["close"].values, 12), n_runs=3, name="slope_python"
        )
        print(f"纯 Python loop:     {bench_python.avg_time * 1000:.2f}ms")

        # Numba 实现
        bench_numba = run_benchmark(
            slope_numba, (df["close"].values, 12), n_runs=3, name="slope_numba"
        )
        print(f"Numba @njit:        {bench_numba.avg_time * 1000:.2f}ms")

        # 正确性验证
        valid = compare_results(bench_python.result, bench_numba.result)
        print(f"\n正确性验证 (Python vs Numba): {'PASS' if valid else 'FAIL'}")

        # 加速比
        speedup_vs_python = (
            bench_python.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        speedup_vs_pandas = (
            bench_pandas.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        print(f"加速比 vs Python:   {speedup_vs_python:.1f}x")
        print(f"加速比 vs Pandas:   {speedup_vs_pandas:.1f}x")

        results[n] = {
            "pandas_ms": bench_pandas.avg_time * 1000,
            "python_ms": bench_python.avg_time * 1000,
            "numba_ms": bench_numba.avg_time * 1000,
            "speedup_vs_python": speedup_vs_python,
            "speedup_vs_pandas": speedup_vs_pandas,
            "correct": valid,
        }

    return results


def test_mass(data_sizes: list[int] = [1000, 10000]) -> dict:
    """测试 MASS 指标"""
    results = {}
    for n in data_sizes:
        df = generate_test_data(n)
        print(f"\n{'=' * 60}")
        print(f"MASS 指标测试 - 数据规模: {n}")
        print(f"{'=' * 60}")

        # 纯 Python 实现
        bench_python = run_benchmark(
            mass_python,
            (df["high"].values, df["low"].values, 9, 9, 25),
            n_runs=3,
            name="mass_python",
        )
        print(f"纯 Python loop:     {bench_python.avg_time * 1000:.2f}ms")

        # Numba 实现
        bench_numba = run_benchmark(
            mass_numba,
            (df["high"].values, df["low"].values, 9, 9, 25),
            n_runs=3,
            name="mass_numba",
        )
        print(f"Numba @njit:        {bench_numba.avg_time * 1000:.2f}ms")

        # 正确性验证
        valid = compare_results(bench_python.result, bench_numba.result)
        print(f"\n正确性验证 (Python vs Numba): {'PASS' if valid else 'FAIL'}")

        # 加速比
        speedup_vs_python = (
            bench_python.avg_time / bench_numba.avg_time
            if bench_numba.avg_time > 0
            else 0
        )
        print(f"加速比 vs Python:   {speedup_vs_python:.1f}x")

        results[n] = {
            "python_ms": bench_python.avg_time * 1000,
            "numba_ms": bench_numba.avg_time * 1000,
            "speedup_vs_python": speedup_vs_python,
            "correct": valid,
        }

    return results


# =============================================================================
# 主测试入口
# =============================================================================


def run_all_benchmarks(data_sizes: list[int] = None) -> dict:
    """运行所有基准测试"""
    if data_sizes is None:
        data_sizes = [1000, 10000]

    print("=" * 70)
    print("Numba 性能基准测试")
    print("=" * 70)
    print(f"数据规模: {data_sizes}")
    print(
        f"Numba 可用: {'Yes' if 'numba' in sys.modules and hasattr(sys.modules['numba'], 'njit') else 'No'}"
    )

    all_results = {}

    # 运行所有测试
    all_results["aroon"] = test_aroon(data_sizes)
    all_results["cci"] = test_cci(data_sizes)
    all_results["percentile_rank"] = test_percentile_rank(data_sizes)
    all_results["slope"] = test_slope(data_sizes)
    all_results["mass"] = test_mass(data_sizes)

    # 汇总
    print("\n" + "=" * 70)
    print("测试汇总")
    print("=" * 70)
    print(
        f"{'函数':<20} {'数据量':>8} {'Pandas':>10} {'Python':>10} {'Numba':>10} {'加速比':>8}"
    )
    print("-" * 70)

    for func_name, func_results in all_results.items():
        for n, r in func_results.items():
            pandas_ms = r.get("pandas_ms", 0)
            python_ms = r.get("python_ms", 0)
            numba_ms = r.get("numba_ms", 0)
            speedup = r.get("speedup_vs_python", 0)
            if pandas_ms > 0:
                print(
                    f"{func_name:<20} {n:>8} {pandas_ms:>9.2f}ms {python_ms:>9.2f}ms {numba_ms:>9.2f}ms {speedup:>7.1f}x"
                )
            else:
                print(
                    f"{func_name:<20} {n:>8} {'N/A':>10} {python_ms:>9.2f}ms {numba_ms:>9.2f}ms {speedup:>7.1f}x"
                )

    return all_results


if __name__ == "__main__":
    results = run_all_benchmarks([1000, 10000])

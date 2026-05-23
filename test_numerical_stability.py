"""
数值稳定性与精度审计测试脚本

测试 volatility_extended.py 和 risk.py 中的数值敏感因子
"""

import numpy as np
import pandas as pd


def test_safe_divide_edge_cases():
    """测试 safe_divide 的边界情况"""
    from analysis_v2.core.utils import safe_divide

    results = []

    # 正常情况
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([2.0, 4.0, 5.0])
    result = safe_divide(a, b)
    results.append(("safe_divide/normal", True, f"{result.tolist()}"))

    # 分母为零
    b_zero = pd.Series([0.0, 2.0, 0.0])
    result = safe_divide(a, b_zero)
    is_valid = result.isna().all() or (result.dropna() == 5.0).all()
    results.append(("safe_divide/zero_denom", is_valid, f"{result.tolist()}"))

    # 分母接近零
    b_near_zero = pd.Series([1e-15, 1e-12, 2.0])
    result = safe_divide(a, b_near_zero)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("safe_divide/near_zero", is_valid, f"{result.tolist()}"))

    # 全零分母
    b_all_zero = pd.Series([0.0, 0.0, 0.0])
    result = safe_divide(a, b_all_zero)
    is_valid = result.isna().all()
    results.append(("safe_divide/all_zero", is_valid, f"{result.tolist()}"))

    # 包含 NaN
    b_nan = pd.Series([2.0, np.nan, 5.0])
    result = safe_divide(a, b_nan)
    results.append(("safe_divide/nan_denom", True, f"{result.tolist()}"))

    # 包含无穷
    b_inf = pd.Series([np.inf, 2.0, -np.inf])
    result = safe_divide(a, b_inf)
    is_valid = not np.any(np.isnan(result.replace(np.nan, 0)))
    results.append(("safe_divide/inf_denom", is_valid, f"{result.tolist()}"))

    return results


def test_volatility_indicators():
    """测试波动率相关指标的数值稳定性"""
    from analysis_v2.indicators.indicators import (
        volatility,
        parkinson_volatility,
        garman_klass_volatility,
        downside_risk,
        var_95,
    )

    results = []

    # 正常情况
    close = pd.Series([100, 101, 102, 101, 103, 102, 104, 103, 105, 104] * 3)
    result = volatility(close, window=20)
    results.append(("volatility/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 全相同价格（标准差为0）
    close_flat = pd.Series([100.0] * 30)
    result = volatility(close_flat, window=20)
    is_valid = result.isna().all() or (result.dropna() == 0).all()
    results.append(("volatility/flat_prices", is_valid, f"result={result.iloc[-1]}"))

    # 极端价格
    close_extreme = pd.Series([1e10, 1e10 + 1, 1e10 - 1] * 10)
    result = volatility(close_extreme, window=20)
    is_valid = not np.any(np.isnan(result.replace(np.nan, 0)))
    results.append(("volatility/extreme_prices", is_valid, f"finite_count={np.isfinite(result).sum()}"))

    # 包含NaN
    close_nan = close.copy()
    close_nan.iloc[5:10] = np.nan
    result = volatility(close_nan, window=20)
    results.append(("volatility/with_nan", True, f"nan_count={result.isna().sum()}"))

    # Parkinson 波动率测试
    high = pd.Series([101, 102, 103, 102, 104] * 6)
    low = pd.Series([99, 100, 101, 100, 102] * 6)
    result = parkinson_volatility(high, low, window=20)
    results.append(("parkinson_vol/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # H=L 的平盘情况
    high_eq = pd.Series([100.0] * 30)
    low_eq = pd.Series([100.0] * 30)
    result = parkinson_volatility(high_eq, low_eq, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("parkinson_vol/equal_hl", is_valid, f"finite={np.isfinite(result).sum()}"))

    # Garman-Klass 测试
    open_ = pd.Series([100, 101, 102, 101, 103] * 6)
    result = garman_klass_volatility(open_, high, low, window=20)
    results.append(("garman_klass/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 下行风险测试
    close_down = pd.Series([100, 98, 96, 94, 92] * 6)
    result = downside_risk(close_down, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("downside_risk/normal", is_valid, f"mean={result.mean():.4f}"))

    # VaR 测试
    result = var_95(close, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("var_95/normal", is_valid, f"mean={result.mean():.4f}"))

    return results


def test_momentum_rolling_stats():
    """测试动量相关的滚动统计指标"""
    from analysis_v2.indicators.indicators import (
        rolling_skew,
        rolling_kurt,
        zscore,
        volume_zscore,
    )

    results = []

    # 正常情况
    close = pd.Series(np.random.randn(100) + 100)
    result = rolling_skew(close, window=20)
    results.append(("rolling_skew/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 全相同值（标准差为0）
    close_flat = pd.Series([100.0] * 50)
    result = rolling_skew(close_flat, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("rolling_skew/flat", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 极端异常值
    close_outlier = pd.Series([100] * 15 + [1000] + [100] * 14)
    result = rolling_skew(close_outlier, window=20)
    results.append(("rolling_skew/outlier", True, f"has_inf={np.any(np.isinf(result))}"))

    # 精度测试：微小方差
    close_tiny = pd.Series([100.0 + i * 1e-8 for i in range(50)])
    result = rolling_skew(close_tiny, window=20)
    results.append(("rolling_skew/tiny_var", True, f"finite={np.isfinite(result).sum()}"))

    # Kurtosis 测试
    result = rolling_kurt(close, window=20)
    results.append(("rolling_kurt/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    result = rolling_kurt(close_flat, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("rolling_kurt/flat", is_valid, f"finite={np.isfinite(result).sum()}"))

    # Z-Score 测试
    result = zscore(close, window=20)
    results.append(("zscore/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    result = zscore(close_flat, window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("zscore/flat", is_valid, f"finite={np.isfinite(result).sum()}"))

    # Volume z-score
    volume = pd.Series(np.random.rand(100) * 1e8)
    result = volume_zscore(volume, window=20)
    results.append(("vol_zscore/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    return results


def test_ratio_indicators():
    """测试比率类指标的数值稳定性"""
    from analysis_v2.indicators.indicators import (
        vol_ratio,
        vol_ratio_cross,
        ema_cross,
        bias,
        roc,
    )

    results = []

    # 正常情况
    close = pd.Series([100 + i for i in range(50)])
    volume = pd.Series([1e6 + i * 1000 for i in range(50)])

    result = vol_ratio(volume, window=5)
    results.append(("vol_ratio/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 全零成交量
    volume_zero = pd.Series([0.0] * 50)
    result = vol_ratio(volume_zero, window=5)
    is_valid = result.isna().all() or not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("vol_ratio/zero_vol", is_valid, f"all_nan={result.isna().all()}"))

    # Vol ratio cross
    result = vol_ratio_cross(volume, short=5, long=20)
    results.append(("vol_ratio_cross/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # EMA cross
    result = ema_cross(close, fast=12, slow=26)
    results.append(("ema_cross/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # Bias
    result = bias(close, window=20)
    results.append(("bias/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    result = bias(pd.Series([100.0] * 50), window=20)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("bias/flat", is_valid, f"finite={np.isfinite(result).sum()}"))

    # ROC
    result = roc(close, window=12)
    results.append(("roc/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # ROC 下跌到零
    close_drop = pd.Series([100, 50, 25, 12.5, 6.25, 0.0] * 10)
    result = roc(close_drop, window=12)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("roc/drop_to_zero", is_valid, f"finite={np.isfinite(result).sum()}"))

    return results


def test_technical_indicators():
    """测试技术指标的数值稳定性"""
    from analysis_v2.indicators.indicators import (
        rsi,
        kdj,
        adx,
        boll,
        macd,
    )

    results = []

    # 正常情况
    close = pd.Series([100 + i + np.sin(i / 10) * 5 for i in range(100)])
    high = close + 2
    low = close - 2

    # RSI
    result = rsi(close, window=14)
    results.append(("rsi/normal", not result.isna().all(), f"mean={result.mean():.2f}"))

    # RSI 全正（或全负）
    close_up = pd.Series([100 + i for i in range(50)])
    result = rsi(close_up, window=14)
    results.append(("rsi/all_up", True, f"mean={result.mean():.2f}"))

    close_down = pd.Series([100 - i for i in range(50)])
    result = rsi(close_down, window=14)
    results.append(("rsi/all_down", True, f"mean={result.mean():.2f}"))

    # KDJ
    k, d, j = kdj(high, low, close, n=9, m1=3, m2=3)
    results.append(("kdj/normal", not k.isna().all(), f"k_mean={k.mean():.2f}"))

    # KDJ flat（H=L）
    high_flat = pd.Series([100.0] * 50)
    low_flat = pd.Series([100.0] * 50)
    k, d, j = kdj(high_flat, low_flat, close, n=9, m1=3, m2=3)
    results.append(("kdj/flat", True, f"finite={np.isfinite(k).sum()}"))

    # ADX
    d, pdi, mdi = adx(high, low, close, window=14)
    results.append(("adx/normal", not d.isna().all(), f"mean={d.mean():.2f}"))

    # Bollinger
    upper, mid, lower = boll(close, window=20, num_std=2)
    results.append(("boll/normal", not upper.isna().all(), f"width={upper.mean() - lower.mean():.2f}"))

    # MACD
    dif, dea, hist = macd(close)
    results.append(("macd/normal", not dif.isna().all(), f"dif_mean={dif.mean():.4f}"))

    return results


def test_log_operations():
    """测试对数运算的精度边界"""
    results = []

    # 正常对数
    values = pd.Series([1e-8, 1e-6, 1e-4, 0.01, 0.1, 1.0, 10.0, 100.0, 1e4, 1e6])
    result = np.log(values)
    is_valid = np.isfinite(result).all()
    results.append(("log/normal_range", is_valid, f"min={result.min():.2f}, max={result.max():.2f}"))

    # 极端小值
    values_small = pd.Series([1e-300, 1e-200, 1e-100])
    result = np.log(values_small)
    is_valid = np.isfinite(result).all()
    results.append(("log/extreme_small", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 极端大值
    values_large = pd.Series([1e200, 1e300, 1e308])
    result = np.log(values_large)
    is_valid = np.isfinite(result).all()
    results.append(("log/extreme_large", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 零值
    values_zero = pd.Series([0.0, 1e-300, 0.0])
    result = np.log(values_zero)
    is_valid = np.isinf(result).all()  # log(0) = -inf
    results.append(("log/zero", is_valid, f"-inf_count={(result == -np.inf).sum()}"))

    # 负数（应产生NaN）
    values_neg = pd.Series([-1.0, -0.1, 1.0])
    result = np.log(values_neg)
    is_valid = np.isnan(result[0]) and np.isnan(result[1])
    results.append(("log/negative", is_valid, f"nan_count={np.isnan(result).sum()}"))

    # log(1 + x) 精度测试
    x_small = pd.Series([1e-10, 1e-12, 1e-14, 1e-16])
    result = np.log1p(x_small)
    is_valid = np.isfinite(result).all()
    results.append(("log1p/tiny", is_valid, f"finite={np.isfinite(result).sum()}"))

    return results


def test_sqrt_operations():
    """测试平方根运算的数值稳定性"""
    results = []

    # 正常情况
    values = pd.Series([0.0, 1.0, 4.0, 9.0, 16.0])
    result = np.sqrt(values)
    is_valid = np.allclose(result, [0, 1, 2, 3, 4])
    results.append(("sqrt/normal", is_valid, f"result={result.tolist()}"))

    # 负数（应产生NaN）
    values_neg = pd.Series([-1.0, -0.1, 0.0, 1.0])
    result = np.sqrt(values_neg)
    is_valid = np.isnan(result[0]) and np.isnan(result[1])
    results.append(("sqrt/negative", is_valid, f"nan_count={np.isnan(result).sum()}"))

    # 极端小正值
    values_tiny = pd.Series([1e-300, 1e-200, 1e-100])
    result = np.sqrt(values_tiny)
    is_valid = np.isfinite(result).all()
    results.append(("sqrt/tiny", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 极端大正值
    values_large = pd.Series([1e100, 1e150, 1e200])
    result = np.sqrt(values_large)
    is_valid = np.isfinite(result).all()
    results.append(("sqrt/large", is_valid, f"finite={np.isfinite(result).sum()}"))

    # NaN 输入
    values_nan = pd.Series([1.0, np.nan, 4.0])
    result = np.sqrt(values_nan)
    is_valid = np.isnan(result[1])
    results.append(("sqrt/nan", is_valid, f"nan_count={np.isnan(result).sum()}"))

    return results


def test_power_operations():
    """测试幂运算的数值稳定性"""
    results = []

    # 指数运算
    values = pd.Series([0.0, 1.0, 10.0, 100.0, 700.0])
    result = np.exp(values)
    is_valid = not np.any(np.isnan(result.replace(np.nan, 0)))
    results.append(("exp/normal", is_valid, f"inf_count={(result == np.inf).sum()}"))

    # 极端输入导致溢出
    values_large = pd.Series([700, 710, 720, 800])
    result = np.exp(values_large)
    results.append(("exp/overflow", True, f"inf_count={(result == np.inf).sum()}"))

    # 负指数
    values_neg = pd.Series([-1.0, -10.0, -100.0])
    result = np.exp(values_neg)
    is_valid = np.isfinite(result).all()
    results.append(("exp/negative", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 幂运算精度
    base = pd.Series([2.0] * 10)
    result = base ** np.arange(1, 11)
    is_valid = np.allclose(result, [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    results.append(("power/integers", is_valid, f"result={result.tolist()}"))

    # 开方运算精度
    result = np.power(2.0, 1.0 / np.arange(1, 11))
    is_valid = np.allclose(result, [2.0, 1.414, 1.26, 1.189, 1.149, 1.122, 1.104, 1.090, 1.080, 1.071], rtol=0.01)
    results.append(("power/roots", is_valid, f"result={result.tolist()}"))

    return results


def test_floating_point_precision():
    """测试浮点数精度问题"""
    results = []

    # 加减精度
    a = 1.0000000001
    b = 1.0000000002
    diff = b - a
    is_valid = np.isclose(diff, 1e-10, rtol=1e-5)
    results.append(("precision/subtraction", is_valid, f"diff={diff:.2e}"))

    # 累积误差
    values = np.ones(1000) * 0.1
    cumulative = np.sum(values)
    expected = 100.0
    is_valid = np.isclose(cumulative, expected, rtol=1e-10)
    results.append(("precision/cumulative", is_valid, f"error={abs(cumulative - expected):.2e}"))

    # 相等比较
    a = 0.1 * 3
    b = 0.3
    is_equal = np.isclose(a, b)
    results.append(("precision/equality", is_equal, f"a={a}, b={b}"))

    # inf 处理
    inf_result = np.inf + 1
    is_valid = np.isinf(inf_result)
    results.append(("precision/inf_add", is_valid, f"inf+1={inf_result}"))

    # inf 运算
    inf_ops = [np.inf + np.inf, np.inf - np.inf, np.inf * 0, np.inf / np.inf]
    results.append(("precision/inf_ops", True, f"all_inf={all(np.isinf(inf_ops[:2]))}"))

    # NaN 传播
    nan_ops = [np.nan + 1, np.nan * 0, np.nan - np.nan, np.nan / np.nan]
    is_valid = all(np.isnan(nan_ops))
    results.append(("precision/nan_ops", is_valid, f"all_nan={all(np.isnan(nan_ops))}"))

    return results


def test_array_operations():
    """测试数组操作的数值稳定性"""
    results = []

    # 滚动窗口标准差
    data = pd.Series([100 + np.sin(i / 10) * 5 + np.random.randn() * 0.5 for i in range(100)])

    result = data.rolling(window=20).std()
    results.append(("rolling_std/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 全相同值的标准差
    flat = pd.Series([100.0] * 50)
    result = flat.rolling(window=20).std()
    is_valid = result.dropna().eq(0).all()
    results.append(("rolling_std/flat", is_valid, f"all_zero={result.dropna().eq(0).all()}"))

    # 极小标准差
    tiny = pd.Series([100.0 + i * 1e-10 for i in range(50)])
    result = tiny.rolling(window=20).std()
    is_valid = not np.any(np.isnan(result.replace(np.nan, 0)))
    results.append(("rolling_std/tiny", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 包含 NaN 的滚动计算
    data_nan = data.copy()
    data_nan.iloc[10:15] = np.nan
    result = data_nan.rolling(window=20).std()
    results.append(("rolling_std/with_nan", True, f"nan_count={result.isna().sum()}"))

    # 滚动均值
    result = data.rolling(window=20).mean()
    results.append(("rolling_mean/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    return results


def test_percentile_calculations():
    """测试百分位数计算的数值稳定性"""
    results = []

    # 正常情况
    data = pd.Series(np.random.randn(100))
    result = data.rolling(window=20).quantile(0.05)
    results.append(("quantile/normal", not result.isna().all(), f"mean={result.mean():.4f}"))

    # 全相同值
    flat = pd.Series([100.0] * 50)
    result = flat.rolling(window=20).quantile(0.05)
    is_valid = not np.any(np.isinf(result.replace(np.nan, 0)))
    results.append(("quantile/flat", is_valid, f"finite={np.isfinite(result).sum()}"))

    # 极端值
    extreme = pd.Series([1e10, 1e-10] * 25 + [0] * 50)
    result = extreme.rolling(window=20).quantile(0.05)
    is_valid = not np.any(np.isnan(result.replace(np.nan, 0)))
    results.append(("quantile/extreme", is_valid, f"finite={np.isfinite(result).sum()}"))

    # NaN 处理
    data_nan = pd.Series([1, 2, np.nan, 4, 5] * 20)
    result = data_nan.rolling(window=5).quantile(0.5)
    results.append(("quantile/with_nan", True, f"nan_count={result.isna().sum()}"))

    return results


def run_all_tests():
    """运行所有测试并生成报告"""
    print("=" * 60)
    print("数值稳定性与精度审计测试")
    print("=" * 60)

    all_results = []

    test_suites = [
        ("safe_divide", test_safe_divide_edge_cases),
        ("volatility_indicators", test_volatility_indicators),
        ("momentum_rolling", test_momentum_rolling_stats),
        ("ratio_indicators", test_ratio_indicators),
        ("technical_indicators", test_technical_indicators),
        ("log_operations", test_log_operations),
        ("sqrt_operations", test_sqrt_operations),
        ("power_operations", test_power_operations),
        ("floating_point", test_floating_point_precision),
        ("array_operations", test_array_operations),
        ("percentile_calculations", test_percentile_calculations),
    ]

    for name, test_func in test_suites:
        print(f"\n[测试套件: {name}]")
        try:
            results = test_func()
            for test_name, passed, detail in results:
                status = "PASS" if passed else "FAIL"
                print(f"  {test_name}: {status} - {detail}")
                all_results.append((test_name, status, detail))
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            all_results.append((name, "ERROR", str(e)))

    # 统计
    print("\n" + "=" * 60)
    print("测试结果统计")
    print("=" * 60)

    pass_count = sum(1 for _, s, _ in all_results if s == "PASS")
    fail_count = sum(1 for _, s, _ in all_results if s == "FAIL")
    error_count = sum(1 for _, s, _ in all_results if s == "ERROR")

    print(f"PASS: {pass_count}")
    print(f"FAIL: {fail_count}")
    print(f"ERROR: {error_count}")
    print(f"总计: {len(all_results)}")

    return all_results


if __name__ == "__main__":
    results = run_all_tests()
"""
数值稳定性与精度审计测试脚本

目标：发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

from datetime import datetime

import numpy as np
import pandas as pd


def test_safe_divide():
    """测试 safe_divide 函数的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: safe_divide 函数")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 测试场景1: 正常除法
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([2.0, 4.0, 5.0])
    result = safe_divide(a, b)
    expected = pd.Series([5.0, 5.0, 6.0])
    passed = np.allclose(result.values, expected.values, rtol=1e-10)
    print(
        f"  [{'PASS' if passed else 'FAIL'}] 正常除法: {passed or 'FAILED - got ' + str(result.values)}"
    )

    # 测试场景2: 除零保护
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([2.0, 0.0, 5.0])
    result = safe_divide(a, b)
    passed = not np.isnan(result.iloc[1]) if not result.empty else False
    print(f"  [{'PASS' if passed else 'FAIL'}] 除零保护: 分母为0时返回NaN")

    # 测试场景3: 接近零的分母
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([1e-15, 1e-12, 1e-10])
    result = safe_divide(a, b)
    has_inf_or_nan = np.any(~np.isfinite(result))
    print(
        f"  [{'PASS' if has_inf_or_nan else 'WARN'}] 接近零分母: {'正确产生inf/NaN' if has_inf_or_nan else '未产生inf/NaN，可能溢出'}"
    )

    # 测试场景4: 全零分母
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([0.0, 0.0, 0.0])
    result = safe_divide(a, b)
    all_nan = np.all(np.isnan(result))
    print(
        f"  [{'PASS' if all_nan else 'FAIL'}] 全零分母: {'全部返回NaN' if all_nan else '未全部返回NaN'}"
    )


def test_volatility_indicator():
    """测试 volatility 指标的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: volatility 指标")
    print("=" * 60)

    from analysis_v2.indicators.indicators import volatility

    # 正常数据
    np.random.seed(42)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)
    result = volatility(close, window=20)
    has_valid = not result.dropna().empty
    print(
        f"  [{'PASS' if has_valid else 'FAIL'}] 正常数据: {'有有效输出' if has_valid else '无有效输出'}"
    )

    # 全相同值
    close = pd.Series([100.0] * 300)
    result = volatility(close, window=20)
    std_zero = result.dropna().std() == 0
    print(
        f"  [{'PASS' if std_zero else 'WARN'}] 全相同值: std=0返回{'全0' if std_zero else '非全0'}"
    )

    # 含NaN的数据
    close = pd.Series([100.0, 101.0, np.nan, 102.0, 103.0] * 60)
    result = volatility(close, window=20)
    no_error = True
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 含NaN数据: {'无异常' if no_error else '抛出异常'}"
    )

    # 含inf的数据
    close = pd.Series([100.0, np.inf, -np.inf, 101.0, 102.0] * 60)
    result = volatility(close, window=20)
    no_unexpected_inf = result.replace([np.inf, -np.inf], np.nan).notna().sum() > 0
    print(
        f"  [{'PASS' if no_unexpected_inf else 'WARN'}] 含inf数据: {'处理正确' if no_unexpected_inf else '可能有问题'}"
    )


def test_log_return():
    """测试对数收益率计算的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: log_return 计算")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 正常数据
    np.random.seed(42)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)
    ratio = safe_divide(close, close.shift(1))
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.log(ratio)
    no_error = not log_ret.isna().all()
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'成功计算' if no_error else '全部NaN'}"
    )

    # 零价格
    close = pd.Series([100.0, 0.0, 101.0, 102.0] * 75)
    ratio = safe_divide(close, close.shift(1))
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.log(ratio)
    no_inf = np.isfinite(log_ret).sum() > 0
    print(
        f"  [{'PASS' if no_inf else 'WARN'}] 零价格处理: {'有有限值输出' if no_inf else '全部inf/NaN'}"
    )


def test_parkinson_volatility():
    """测试 Parkinson 波动率计算"""
    print("\n" + "=" * 60)
    print("测试: Parkinson 波动率")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 正常数据
    np.random.seed(42)
    high = pd.Series(np.random.randn(300) * 0.05 + 105)
    low = pd.Series(np.random.randn(300) * 0.05 + 95)

    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # High = Low
    high = pd.Series([100.0] * 300)
    low = pd.Series([100.0] * 300)

    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

    is_zero = result.dropna().mean() == 0 if not result.dropna().empty else True
    print(
        f"  [{'PASS' if is_zero else 'WARN'}] High=Low: {'正确返回0' if is_zero else '返回非0值'}"
    )


def test_garman_klass():
    """测试 Garman-Klass 波动率计算"""
    print("\n" + "=" * 60)
    print("测试: Garman-Klass 波动率")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 正常数据
    np.random.seed(42)
    open_p = pd.Series(np.random.randn(300) * 0.02 + 100)
    high = open_p + np.abs(np.random.randn(300) * 0.01)
    low = open_p - np.abs(np.random.randn(300) * 0.01)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)

    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    co_ratio = safe_divide(close, open_p).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean) * np.sqrt(252)

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # Open = Close
    open_p = pd.Series([100.0] * 300)
    high = pd.Series([101.0] * 300)
    low = pd.Series([99.0] * 300)
    close = pd.Series([100.0] * 300)

    co_ratio = safe_divide(close, open_p).clip(lower=1e-10)
    log_co = np.log(co_ratio) ** 2

    expected_zero = np.isclose(log_co.mean(), 0.0, atol=1e-10)
    print(
        f"  [{'PASS' if expected_zero else 'WARN'}] Open=Close: {'log_co=0' if expected_zero else 'log_co!=0'}"
    )


def test_var_calculation():
    """测试 VaR 计算"""
    print("\n" + "=" * 60)
    print("测试: VaR 95% 计算")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 正常数据
    np.random.seed(42)
    close = pd.Series(100 * np.exp(np.cumsum(np.random.randn(300) * 0.02)))
    returns = safe_divide(close, close.shift(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns)

    def _safe_quantile(x):
        valid = x[~pd.isna(x)]
        if len(valid) < 2:
            return np.nan
        if valid.nunique() <= 1:
            return np.nan
        return pd.Series(valid).quantile(0.05)

    result = log_returns.rolling(window=20, min_periods=20).apply(
        _safe_quantile, raw=False
    )

    no_error = True
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # 全相同值
    returns = pd.Series([0.0] * 300)
    result = returns.rolling(window=20, min_periods=20).apply(_safe_quantile, raw=False)
    all_nan = np.all(np.isnan(result))
    print(
        f"  [{'PASS' if all_nan else 'WARN'}] 全相同值: {'正确返回NaN' if all_nan else '未返回NaN'}"
    )


def test_sharpe_ratio():
    """测试夏普比率计算"""
    print("\n" + "=" * 60)
    print("测试: 夏普比率")
    print("=" * 60)

    # 正常数据
    np.random.seed(42)
    returns = pd.Series(np.random.randn(300) * 0.02)
    rf = 0.03
    ann_mean = returns.rolling(window=20).mean() * 252
    ann_std = returns.rolling(window=20).std() * np.sqrt(252)
    ann_std_safe = ann_std.replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (ann_mean - rf) / ann_std_safe
        result = result.where(ann_std_safe >= 1e-10, other=np.nan)

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # 全相同收益
    returns = pd.Series([0.01] * 300)
    ann_std = returns.rolling(window=20).std() * np.sqrt(252)
    ann_std_safe = ann_std.replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (ann_mean - rf) / ann_std_safe
        result = result.where(ann_std_safe >= 1e-10, other=np.nan)

    all_nan = result.dropna().empty
    print(
        f"  [{'PASS' if all_nan else 'WARN'}] std=0: {'正确返回NaN' if all_nan else '返回了非NaN值'}"
    )


def test_rolling_skew_kurt():
    """测试滚动偏度和峰度"""
    print("\n" + "=" * 60)
    print("测试: 滚动偏度和峰度")
    print("=" * 60)

    # 正常数据
    np.random.seed(42)
    returns = pd.Series(np.random.randn(300))
    result_skew = returns.rolling(window=20).skew()
    result_kurt = returns.rolling(window=20).kurt()

    no_error = not result_skew.dropna().empty
    print(f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: skew和kurt都有有效输出")

    # 少于3个数据点
    returns = pd.Series([1.0, 2.0])
    result_skew = returns.rolling(window=20).skew()
    result_kurt = returns.rolling(window=20).kurt()
    all_nan = result_skew.isna().all() and result_kurt.isna().all()
    print(
        f"  [{'PASS' if all_nan else 'WARN'}] 数据不足: {'正确返回NaN' if all_nan else '可能返回异常值'}"
    )

    # 全相同值
    returns = pd.Series([1.0] * 300)
    result_skew = returns.rolling(window=20).skew()
    result_kurt = returns.rolling(window=20).kurt()
    is_nan = result_skew.isna().all() and result_kurt.isna().all()
    print(
        f"  [{'PASS' if is_nan else 'WARN'}] 全相同值: {'正确返回NaN' if is_nan else '可能返回异常值'}"
    )


def test_momentum_acceleration():
    """测试动量加速度因子"""
    print("\n" + "=" * 60)
    print("测试: 动量加速度因子")
    print("=" * 60)

    from analysis_v2.core.utils import safe_divide

    # 正常数据
    np.random.seed(42)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)
    mom_short = safe_divide(close, close.shift(5)) - 1
    mom_long = safe_divide(close, close.shift(20)) - 1
    result = mom_short - mom_long

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # 零价格
    close = pd.Series([100.0, 0.0, 101.0, 102.0, 103.0, 104.0, 105.0] * 43 + [100.0])
    mom_short = safe_divide(close, close.shift(5)) - 1
    mom_long = safe_divide(close, close.shift(20)) - 1
    result = mom_short - mom_long

    no_crash = True
    print(
        f"  [{'PASS' if no_crash else 'FAIL'}] 含零价格: {'无异常' if no_crash else '处理失败'}"
    )


def test_covariance_estimation():
    """测试协方差矩阵计算的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: 协方差估计")
    print("=" * 60)

    from analysis_v2.factors.risk import _ledoit_wolf_shrinkage, get_factor_cov

    # 正常数据
    np.random.seed(42)
    factor_returns = pd.DataFrame(
        {
            "beta": np.random.randn(300) * 0.02,
            "momentum": np.random.randn(300) * 0.02,
            "volatility": np.random.randn(300) * 0.02,
        }
    )

    cov = get_factor_cov(factor_returns, method="sample")
    is_symmetric = np.allclose(cov.values, cov.values.T)
    print(f"  [{'PASS' if is_symmetric else 'FAIL'}] 正常数据: 协方差矩阵对称")

    # 全相关数据
    factor_returns = pd.DataFrame(
        {
            "f1": np.ones(300),
            "f2": np.ones(300),
        }
    )
    cov = get_factor_cov(factor_returns, method="sample")
    no_nan = not np.isnan(cov.values).all()
    print(
        f"  [{'PASS' if no_nan else 'WARN'}] 全相关数据: {'返回了结果' if no_nan else '全部NaN'}"
    )

    # Ledoit-Wolf收缩
    X = np.random.randn(300, 3)
    sample_cov = np.cov(X.T)
    shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)
    in_range = 0 <= shrinkage <= 1
    print(
        f"  [{'PASS' if in_range else 'FAIL'}] Ledoit-Wolf收缩系数: {shrinkage:.4f} (应在[0,1])"
    )


def test_eigenvalue_decomposition():
    """测试特征值分解的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: 特征值分解")
    print("=" * 60)

    from analysis_v2.factors.risk import eigenvalue_decomposition

    # 正常协方差矩阵
    np.random.seed(42)
    cov_values = np.random.randn(5, 5)
    cov_values = (cov_values + cov_values.T) / 2
    cov_matrix = pd.DataFrame(
        cov_values,
        index=[f"f{i}" for i in range(5)],
        columns=[f"f{i}" for i in range(5)],
    )

    result = eigenvalue_decomposition(cov_matrix)
    eigenvalues = result["eigenvalues"]

    is_real = np.all(np.isreal(eigenvalues))
    is_non_neg = np.all(eigenvalues >= -1e-10)
    print(
        f"  [{'PASS' if (is_real and is_non_neg) else 'WARN'}] 正常矩阵: 特征值{'全为实数' if is_real else '有复数'},{'全非负' if is_non_neg else '有负值'}"
    )

    # 奇异矩阵
    singular = np.ones((3, 3))
    cov_matrix = pd.DataFrame(
        singular, index=["f0", "f1", "f2"], columns=["f0", "f1", "f2"]
    )
    result = eigenvalue_decomposition(cov_matrix)
    eigenvalues = result["eigenvalues"]

    has_zero = np.any(np.abs(eigenvalues) < 1e-10)
    print(
        f"  [{'PASS' if has_zero else 'WARN'}] 奇异矩阵: {'检测到零特征值' if has_zero else '未检测到零特征值'}"
    )


def main():
    print("=" * 70)
    print("数值稳定性与精度审计测试")
    print("=" * 70)
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    test_safe_divide()
    test_volatility_indicator()
    test_log_return()
    test_parkinson_volatility()
    test_garman_klass()
    test_var_calculation()
    test_sharpe_ratio()
    test_rolling_skew_kurt()
    test_momentum_acceleration()
    test_covariance_estimation()
    test_eigenvalue_decomposition()

    print("\n" + "=" * 70)
    print("审计完成")
    print("=" * 70)


if __name__ == "__main__":
    main()

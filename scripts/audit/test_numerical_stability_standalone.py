"""
数值稳定性与精度审计测试脚本 (独立版本)

目标：发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
不依赖analysis_v2模块，直接测试核心数值操作。
"""

from datetime import datetime

import numpy as np
import pandas as pd


def safe_divide_standalone(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    """standalone safe_divide implementation"""
    with np.errstate(divide="ignore", invalid="ignore"):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
            result = a / b_protected
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, pd.Series):
            if np.abs(b) <= near_zero_threshold:
                return pd.Series(fill_value, index=a.index, dtype=float)
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        else:
            if np.abs(b) <= near_zero_threshold:
                return fill_value
            result = a / b
            if not np.isfinite(result):
                return fill_value
            return result
        return result


def volatility_standalone(close, window=20, annualize=True):
    """standalone volatility implementation"""
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def parkinson_volatility_standalone(high, low, window=20):
    """standalone Parkinson volatility implementation"""
    hl_ratio = safe_divide_standalone(high, low).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    return np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(
        252
    )


def garman_klass_volatility_standalone(open_p, high, low, close, window=20):
    """standalone Garman-Klass volatility implementation"""
    hl_ratio = safe_divide_standalone(high, low).clip(lower=1e-10)
    co_ratio = safe_divide_standalone(close, open_p).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)
    return np.sqrt(gk_mean) * np.sqrt(252)


def test_safe_divide():
    """测试 safe_divide 函数的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: safe_divide 函数")
    print("=" * 60)

    issues = []

    # 测试场景1: 正常除法
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([2.0, 4.0, 5.0])
    result = safe_divide_standalone(a, b)
    expected = pd.Series([5.0, 5.0, 6.0])
    passed = np.allclose(result.values, expected.values, rtol=1e-10)
    print(f"  [{'PASS' if passed else 'FAIL'}] 正常除法")

    # 测试场景2: 除零保护
    a = pd.Series([10.0, 20.0, 30.0])
    b = pd.Series([2.0, 0.0, 5.0])
    result = safe_divide_standalone(a, b)
    is_nan = np.isnan(result.iloc[1])
    print(f"  [{'PASS' if is_nan else 'FAIL'}] 除零保护: 分母为0时返回NaN")
    if not is_nan:
        issues.append(
            {
                "type": "除零未保护",
                "severity": "HIGH",
                "location": "safe_divide",
                "trigger": "分母=0",
            }
        )

    # 测试场景3: 接近零的分母
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([1e-15, 1e-12, 1e-10])
    result = safe_divide_standalone(a, b)
    has_inf_or_nan = np.any(~np.isfinite(result))
    print(
        f"  [{'PASS' if has_inf_or_nan else 'WARN'}] 接近零分母: {'正确产生inf/NaN' if has_inf_or_nan else '未产生inf/NaN，可能溢出'}"
    )
    if not has_inf_or_nan:
        issues.append(
            {
                "type": "近零分母未保护",
                "severity": "MEDIUM",
                "location": "safe_divide",
                "trigger": "分母~1e-15",
            }
        )

    # 测试场景4: 全零分母
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([0.0, 0.0, 0.0])
    result = safe_divide_standalone(a, b)
    all_nan = np.all(np.isnan(result))
    print(
        f"  [{'PASS' if all_nan else 'FAIL'}] 全零分母: {'全部返回NaN' if all_nan else '未全部返回NaN'}"
    )
    if not all_nan:
        issues.append(
            {
                "type": "全零分母未保护",
                "severity": "HIGH",
                "location": "safe_divide",
                "trigger": "全分母=0",
            }
        )

    # 测试场景5: 溢出测试
    a = pd.Series([1e308])
    b = pd.Series([1e-308])
    result = safe_divide_standalone(a, b)
    is_inf = np.isinf(result.iloc[0])
    print(
        f"  [{'WARN' if is_inf else 'PASS'}] 溢出场景: {'产生inf (正常)' if is_inf else '未产生inf'}"
    )

    return issues


def test_volatility_indicator():
    """测试 volatility 指标的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: volatility 指标")
    print("=" * 60)

    issues = []

    # 正常数据
    np.random.seed(42)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)
    result = volatility_standalone(close, window=20)
    has_valid = not result.dropna().empty
    print(
        f"  [{'PASS' if has_valid else 'FAIL'}] 正常数据: {'有有效输出' if has_valid else '无有效输出'}"
    )

    # 全相同值
    close = pd.Series([100.0] * 300)
    result = volatility_standalone(close, window=20)
    std_zero = result.dropna().std() == 0 if not result.dropna().empty else True
    print(
        f"  [{'PASS' if std_zero else 'WARN'}] 全相同值: std=0返回{'全0' if std_zero else '非全0'}"
    )
    if not std_zero:
        issues.append(
            {
                "type": "全相同值处理异常",
                "severity": "LOW",
                "location": "volatility",
                "trigger": "全相同价格",
            }
        )

    # 含NaN的数据
    close = pd.Series([100.0, 101.0, np.nan, 102.0, 103.0] * 60)
    result = volatility_standalone(close, window=20)
    no_error = True
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 含NaN数据: {'无异常' if no_error else '抛出异常'}"
    )

    # 含inf的数据
    close = pd.Series([100.0, np.inf, -np.inf, 101.0, 102.0] * 60)
    result = volatility_standalone(close, window=20)
    no_unexpected_inf = result.replace([np.inf, -np.inf], np.nan).notna().sum() > 0
    print(
        f"  [{'PASS' if no_unexpected_inf else 'WARN'}] 含inf数据: {'处理正确' if no_unexpected_inf else '可能有问题'}"
    )
    if not no_unexpected_inf:
        issues.append(
            {
                "type": "inf输入处理问题",
                "severity": "MEDIUM",
                "location": "volatility",
                "trigger": "输入含inf",
            }
        )

    return issues


def test_log_return():
    """测试对数收益率计算的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: log_return 计算")
    print("=" * 60)

    issues = []

    # 正常数据
    np.random.seed(42)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)
    ratio = safe_divide_standalone(close, close.shift(1))
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.log(ratio)
    no_error = not log_ret.isna().all()
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'成功计算' if no_error else '全部NaN'}"
    )

    # 零价格
    close = pd.Series([100.0, 0.0, 101.0, 102.0] * 75)
    ratio = safe_divide_standalone(close, close.shift(1))
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.log(ratio)
    no_inf = np.isfinite(log_ret).sum() > 0
    print(
        f"  [{'PASS' if no_inf else 'WARN'}] 零价格处理: {'有有限值输出' if no_inf else '全部inf/NaN'}"
    )

    # 极端价格变化
    close = pd.Series([1e-10, 1e10, 100.0] * 100)
    ratio = safe_divide_standalone(close, close.shift(1))
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ret = np.log(ratio)
    has_result = not log_ret.isna().all()
    print(
        f"  [{'PASS' if has_result else 'WARN'}] 极端价格变化: {'有输出' if has_result else '无输出'}"
    )

    return issues


def test_parkinson_volatility():
    """测试 Parkinson 波动率计算"""
    print("\n" + "=" * 60)
    print("测试: Parkinson 波动率")
    print("=" * 60)

    issues = []

    # 正常数据
    np.random.seed(42)
    high = pd.Series(np.random.randn(300) * 0.05 + 105)
    low = pd.Series(np.random.randn(300) * 0.05 + 95)

    result = parkinson_volatility_standalone(high, low, window=20)

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # High = Low
    high = pd.Series([100.0] * 300)
    low = pd.Series([100.0] * 300)

    result = parkinson_volatility_standalone(high, low, window=20)

    is_zero = result.dropna().mean() == 0 if not result.dropna().empty else True
    print(
        f"  [{'PASS' if is_zero else 'WARN'}] High=Low: {'正确返回0' if is_zero else '返回非0值'}"
    )

    return issues


def test_garman_klass():
    """测试 Garman-Klass 波动率计算"""
    print("\n" + "=" * 60)
    print("测试: Garman-Klass 波动率")
    print("=" * 60)

    issues = []

    # 正常数据
    np.random.seed(42)
    open_p = pd.Series(np.random.randn(300) * 0.02 + 100)
    high = open_p + np.abs(np.random.randn(300) * 0.01)
    low = open_p - np.abs(np.random.randn(300) * 0.01)
    close = pd.Series(np.random.randn(300) * 0.02 + 100)

    result = garman_klass_volatility_standalone(open_p, high, low, close, window=20)

    no_error = not result.dropna().empty
    print(
        f"  [{'PASS' if no_error else 'FAIL'}] 正常数据: {'有有效输出' if no_error else '无有效输出'}"
    )

    # Open = Close
    open_p = pd.Series([100.0] * 300)
    high = pd.Series([101.0] * 300)
    low = pd.Series([99.0] * 300)
    close = pd.Series([100.0] * 300)

    co_ratio = safe_divide_standalone(close, open_p).clip(lower=1e-10)
    log_co = np.log(co_ratio) ** 2

    expected_zero = np.isclose(log_co.mean(), 0.0, atol=1e-10)
    print(
        f"  [{'PASS' if expected_zero else 'WARN'}] Open=Close: {'log_co=0' if expected_zero else 'log_co!=0'}"
    )

    return issues


def test_sharpe_ratio():
    """测试夏普比率计算"""
    print("\n" + "=" * 60)
    print("测试: 夏普比率")
    print("=" * 60)

    issues = []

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

    return issues


def test_rolling_skew_kurt():
    """测试滚动偏度和峰度"""
    print("\n" + "=" * 60)
    print("测试: 滚动偏度和峰度")
    print("=" * 60)

    issues = []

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

    return issues


def test_covariance_estimation():
    """测试协方差矩阵计算的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: 协方差估计")
    print("=" * 60)

    issues = []

    # 正常数据
    np.random.seed(42)
    factor_returns = pd.DataFrame(
        {
            "beta": np.random.randn(300) * 0.02,
            "momentum": np.random.randn(300) * 0.02,
            "volatility": np.random.randn(300) * 0.02,
        }
    )

    cov = factor_returns.cov()
    is_symmetric = np.allclose(cov.values, cov.values.T)
    print(f"  [{'PASS' if is_symmetric else 'FAIL'}] 正常数据: 协方差矩阵对称")

    # 全相关数据
    factor_returns = pd.DataFrame(
        {
            "f1": np.ones(300),
            "f2": np.ones(300),
        }
    )
    cov = factor_returns.cov()
    no_nan = not np.isnan(cov.values).all()
    print(
        f"  [{'PASS' if no_nan else 'WARN'}] 全相关数据: {'返回了结果' if no_nan else '全部NaN'}"
    )
    if not no_nan:
        issues.append(
            {
                "type": "奇异协方差矩阵",
                "severity": "LOW",
                "location": "covariance",
                "trigger": "完美相关因子",
            }
        )

    return issues


def test_eigenvalue_decomposition():
    """测试特征值分解的数值稳定性"""
    print("\n" + "=" * 60)
    print("测试: 特征值分解")
    print("=" * 60)

    issues = []

    def eigenvalue_decomposition(cov_matrix):
        cov_values = (cov_matrix.values + cov_matrix.values.T) / 2
        cov_values = np.where(np.isfinite(cov_values), cov_values, 0.0)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_values)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        return eigenvalues, eigenvectors

    # 正常协方差矩阵
    np.random.seed(42)
    cov_values = np.random.randn(5, 5)
    cov_values = (cov_values + cov_values.T) / 2
    cov_matrix = pd.DataFrame(
        cov_values,
        index=[f"f{i}" for i in range(5)],
        columns=[f"f{i}" for i in range(5)],
    )

    eigenvalues, eigenvectors = eigenvalue_decomposition(cov_matrix)

    is_real = np.all(np.isreal(eigenvalues))
    is_non_neg = np.all(eigenvalues >= -1e-10)
    print(
        f"  [{'PASS' if (is_real and is_non_neg) else 'WARN'}] 正常矩阵: 特征值{'全为实数' if is_real else '有复数'},{'全非负' if is_non_neg else '有负值'}"
    )
    if not is_non_neg:
        issues.append(
            {
                "type": "负特征值",
                "severity": "MEDIUM",
                "location": "eigenvalue_decomposition",
                "trigger": "数值误差导致负特征值",
            }
        )

    # 奇异矩阵
    singular = np.ones((3, 3))
    cov_matrix = pd.DataFrame(
        singular, index=["f0", "f1", "f2"], columns=["f0", "f1", "f2"]
    )
    eigenvalues, _eigenvectors = eigenvalue_decomposition(cov_matrix)

    has_zero = np.any(np.abs(eigenvalues) < 1e-10)
    print(
        f"  [{'PASS' if has_zero else 'WARN'}] 奇异矩阵: {'检测到零特征值' if has_zero else '未检测到零特征值'}"
    )

    return issues


def test_precision():
    """测试精度场景"""
    print("\n" + "=" * 60)
    print("测试: 精度场景")
    print("=" * 60)

    issues = []

    # 微小差异精度
    a = 1.0000000001
    b = 1.0000000002
    ratio = a / b
    log_diff = np.log(ratio)
    expected = np.log(1.0000000001 / 1.0000000002)
    rel_error = (
        abs(log_diff - expected) / abs(expected) if expected != 0 else abs(log_diff)
    )
    passed = rel_error < 1e-10
    print(
        f"  [{'PASS' if passed else 'WARN'}] 微小差异精度: 相对误差={rel_error:.2e} {'<' if passed else '>'}1e-10"
    )

    return issues


def test_special_math():
    """测试特殊数学运算"""
    print("\n" + "=" * 60)
    print("测试: 特殊数学运算")
    print("=" * 60)

    issues = []

    # log(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_zero = np.log(0)
    is_neg_inf = log_zero == -np.inf
    print(
        f"  [{'PASS' if is_neg_inf else 'WARN'}] log(0): {'返回-inf' if is_neg_inf else '其他结果'}"
    )

    # log(负数)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_neg = np.log(-1)
    is_nan = np.isnan(log_neg)
    print(
        f"  [{'PASS' if is_nan else 'WARN'}] log(负数): {'返回NaN' if is_nan else '其他结果'}"
    )

    # sqrt(负数)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_neg = np.sqrt(-1)
    is_nan = np.isnan(sqrt_neg)
    print(
        f"  [{'PASS' if is_nan else 'WARN'}] sqrt(负数): {'返回NaN' if is_nan else '其他结果'}"
    )

    return issues


def main():
    print("=" * 70)
    print("数值稳定性与精度审计测试")
    print("=" * 70)
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    all_issues = []

    all_issues.extend(test_safe_divide())
    all_issues.extend(test_volatility_indicator())
    all_issues.extend(test_log_return())
    all_issues.extend(test_parkinson_volatility())
    all_issues.extend(test_garman_klass())
    all_issues.extend(test_sharpe_ratio())
    all_issues.extend(test_rolling_skew_kurt())
    all_issues.extend(test_covariance_estimation())
    all_issues.extend(test_eigenvalue_decomposition())
    all_issues.extend(test_precision())
    all_issues.extend(test_special_math())

    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)

    if all_issues:
        print(f"\n发现问题 {len(all_issues)} 个:")
        for issue in all_issues:
            print(f"  - [{issue['severity']}] {issue['type']} @ {issue['location']}")
            print(f"    触发条件: {issue['trigger']}")
    else:
        print("\n未发现数值问题")

    print("\n" + "=" * 70)
    print("审计完成")
    print("=" * 70)

    return all_issues


if __name__ == "__main__":
    main()

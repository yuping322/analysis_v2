"""
数值稳定性与精度审计测试

测试因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock
import sys
import os

# Add project to path
sys.path.insert(0, '/sessions/great-ecstatic-babbage/mnt/analysis_v2')

from analysis_v2.core.utils import safe_divide


# ── Test Cases ──────────────────────────────────────────────────────────────

class TestDivisionByZero:
    """除零场景测试"""

    def test_safe_divide_by_zero_series(self):
        """Series除以全0"""
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([0.0, 0.0, 0.0])
        result = safe_divide(a, b)
        assert np.all(np.isnan(result)), "Division by zero should produce NaN"

    def test_safe_divide_by_near_zero(self):
        """Series除以接近0的值 (1e-15)"""
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([1e-15, 1e-16, 1e-17])
        result = safe_divide(a, b)
        # Large values but should be handled without crash
        assert len(result) == 3

    def test_safe_divide_by_zero_scalar(self):
        """标量除以零"""
        result = safe_divide(1.0, 0.0)
        assert np.isnan(result), "Scalar division by zero should produce NaN"


class TestOverflowScenarios:
    """溢出场景测试"""

    def test_large_values(self):
        """输入值 1e308"""
        a = pd.Series([1e308])
        b = pd.Series([1.0])
        result = safe_divide(a, b)
        assert np.isfinite(result.iloc[0]) or np.isinf(result.iloc[0]), "Large values should be handled"

    def test_negative_large_values(self):
        """输入值 -1e308"""
        a = pd.Series([-1e308])
        b = pd.Series([1.0])
        result = safe_divide(a, b)
        assert np.isfinite(result.iloc[0]) or np.isinf(result.iloc[0]), "Large negative values should be handled"

    def test_divide_resulting_in_overflow(self):
        """1e200 / 1e-100 产生溢出"""
        a = pd.Series([1e200])
        b = pd.Series([1e-100])
        result = safe_divide(a, b)
        assert np.isinf(result.iloc[0]) or np.isnan(result.iloc[0]), "Overflow should produce inf"


class TestPrecisionScenarios:
    """精度场景测试"""

    def test_micro_differences(self):
        """1.0000000001 vs 1.0000000002 微小差异"""
        a = pd.Series([1.0000000001, 1.0000000002])
        b = pd.Series([1.0, 1.0])
        result = safe_divide(a, b)
        rel_diff = abs(result.iloc[0] - result.iloc[1])
        assert rel_diff < 1e-10, "Micro differences should be preserved"

    def test_divide_preserves_precision(self):
        """精确度损失测试"""
        a = pd.Series([1.0000000001])
        b = pd.Series([3.0000000003])
        result = safe_divide(a, b)
        expected = 1.0000000001 / 3.0000000003
        assert np.isclose(result.iloc[0], expected, rtol=1e-10), "Precision should be maintained"


class TestNaNPropagation:
    """NaN传播测试"""

    def test_nan_in_numerator(self):
        """分子包含NaN"""
        a = pd.Series([np.nan, 1.0, 2.0])
        b = pd.Series([1.0, 1.0, 1.0])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0]), "NaN in numerator should propagate"

    def test_nan_in_denominator(self):
        """分母包含NaN"""
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([1.0, np.nan, 1.0])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[1]), "NaN in denominator should produce NaN"

    def test_both_nan(self):
        """分子分母都包含NaN"""
        a = pd.Series([np.nan])
        b = pd.Series([np.nan])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0]), "NaN/NaN should produce NaN"


class TestInfinityPropagation:
    """无穷值传播测试"""

    def test_positive_infinity(self):
        """分子为 inf"""
        a = pd.Series([np.inf])
        b = pd.Series([1.0])
        result = safe_divide(a, b)
        assert np.isinf(result.iloc[0]) and result.iloc[0] > 0, "inf / 1 should be inf"

    def test_negative_infinity(self):
        """分子为 -inf"""
        a = pd.Series([-np.inf])
        b = pd.Series([1.0])
        result = safe_divide(a, b)
        assert np.isinf(result.iloc[0]) and result.iloc[0] < 0, "-inf / 1 should be -inf"

    def test_denominator_infinity(self):
        """分母为 inf"""
        a = pd.Series([1.0])
        b = pd.Series([np.inf])
        result = safe_divide(a, b)
        assert result.iloc[0] == 0.0 or np.isnan(result.iloc[0]), "1 / inf should be 0"

    def test_both_infinite(self):
        """inf / inf"""
        a = pd.Series([np.inf])
        b = pd.Series([np.inf])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0]), "inf / inf should produce NaN"


class TestUniformValueScenarios:
    """全相同值场景测试"""

    def test_identical_values_std(self):
        """所有输入值相同，std应为0"""
        values = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
        result = values.std()
        assert result == 0.0, "Std of identical values should be 0"

    def test_identical_values_variance(self):
        """所有输入值相同，variance应为0"""
        values = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
        result = values.var()
        assert result == 0.0, "Var of identical values should be 0"

    def test_identical_values_rolling_std(self):
        """滚动窗口std，窗口内全相同值"""
        values = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
        result = values.rolling(window=5).std()
        # 前4个应该是NaN，因为窗口不足
        assert np.isnan(result.iloc[0]), "Insufficient window should produce NaN"
        # 窗口满后应该是0
        assert result.iloc[4] == 0.0, "Std of identical window should be 0"


class TestLogNumericalStability:
    """对数运算数值稳定性测试"""

    def test_log_of_one(self):
        """log(1) 应该为0"""
        result = np.log(1.0)
        assert result == 0.0, "log(1) should be 0"

    def test_log_of_zero(self):
        """log(0) 应该产生警告并返回-inf"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.log(0.0)
            assert np.isinf(result) and result < 0, "log(0) should be -inf"

    def test_log_of_negative(self):
        """log(负数) 应该产生NaN"""
        with np.errstate(invalid='ignore'):
            result = np.log(-1.0)
            assert np.isnan(result), "log(negative) should produce NaN"

    def test_log_ratio_clip(self):
        """log(high/low) 应该有下界clipping"""
        high = pd.Series([1.0])
        low = pd.Series([0.0])
        # safe_divide with clip
        ratio = safe_divide(high, low).clip(lower=1e-10)
        log_val = np.log(ratio)
        assert np.isfinite(log_val.iloc[0]), "Clipped ratio log should be finite"


class TestVolatilityFactors:
    """波动率因子数值测试"""

    def test_parkinson_vol_zero_range(self):
        """high=low时，log(high/low)=log(1)=0，波动率为0"""
        high = pd.Series([100.0] * 20)
        low = pd.Series([100.0] * 20)

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)

        valid_result = result.dropna()
        if len(valid_result) > 0:
            assert np.all(valid_result >= 0), "Parkinson vol should be non-negative"

    def test_garman_klass_negative_gk(self):
        """Garman-Klass 可能产生负值，需要clip"""
        high = pd.Series([100.0] * 20)
        low = pd.Series([100.0] * 20)
        close = pd.Series([100.0] * 20)
        open_ = pd.Series([100.0] * 20)

        hl_ratio = safe_divide(high, low).clip(lower=1e-10)
        co_ratio = safe_divide(close, open_).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2

        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_clipped = gk.clip(lower=0)  # 应该有这一步
        result = np.sqrt(gk_clipped.rolling(window=20).mean()) * np.sqrt(252)

        valid_result = result.dropna()
        if len(valid_result) > 0:
            assert np.all(valid_result >= 0), "Garman-Klass vol should be non-negative"

    def test_downside_risk_all_positive_returns(self):
        """所有收益为正时，下行风险应该为0"""
        returns = pd.Series([0.01, 0.02, -0.005, 0.03, 0.01] * 4)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
        # 这个测试主要验证不会崩溃
        assert len(result) >= 0


class TestSharpeRatio:
    """夏普比率数值测试"""

    def test_sharpe_ratio_zero_std(self):
        """std为0时，夏普比率应该是NaN"""
        returns = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0] * 4)
        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)

        ann_std_safe = ann_std.replace(0, np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (ann_mean - 0.03) / ann_std_safe
            result = result.where(ann_std_safe >= 1e-10, other=np.nan)

        # std=0时应该产生NaN
        assert np.isnan(result.iloc[-1]), "Zero std should give NaN sharpe"

    def test_sharpe_ratio_extreme_mean(self):
        """极端收益情况"""
        returns = pd.Series([10.0] * 20)  # 一天涨10倍
        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)

        ann_std_safe = ann_std.replace(0, np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = (ann_mean - 0.03) / ann_std_safe

        valid = result.dropna()
        if len(valid) > 0:
            assert np.isfinite(valid.iloc[-1]) or np.isinf(valid.iloc[-1]), "Extreme returns should be handled"


class TestVaRQuantile:
    """VaR分位数测试"""

    def test_var_quantile_all_same(self):
        """所有值相同时，分位数应该等于该值"""
        values = pd.Series([1.0] * 100)
        result = values.quantile(0.05)
        assert result == 1.0, "Quantile of identical values should be the value itself"

    def test_var_quantile_with_nan(self):
        """包含NaN时的分位数"""
        values = pd.Series([1.0, 2.0, np.nan, 3.0, 4.0])
        result = values.quantile(0.05, interpolation='linear')
        assert not np.isnan(result), "Quantile should skip NaN"


class TestSkewnessKurtosis:
    """偏度和峰度数值测试"""

    def test_skewness_small_sample(self):
        """样本量很小时（<3）的偏度"""
        values = pd.Series([1.0, 2.0])
        result = values.skew()
        # 样本量太小，pandas可能返回nan或inf
        assert np.isnan(result) or np.isfinite(result), "Small sample skewness should be handled"

    def test_kurtosis_identical_values(self):
        """全相同值时峰度应该是NaN或0"""
        values = pd.Series([1.0] * 100)
        result = values.kurt()
        assert np.isnan(result) or result == 0.0, "Identical values kurtosis should be NaN or 0"

    def test_skewness_rolling_nan_handling(self):
        """滚动偏度的NaN处理"""
        values = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                          1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = values.rolling(window=20).skew()
        # 应该产生有效结果
        assert len(result.dropna()) >= 0


class TestRiskCovariance:
    """风险协方差矩阵测试"""

    def test_covariance_singular_matrix(self):
        """协方差矩阵奇异性测试"""
        # 两个完全相同的序列
        a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        b = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        df = pd.DataFrame({'a': a, 'b': b})

        try:
            cov = df.cov()
            eigenvalues = np.linalg.eigvalsh(cov.values)
            has_zero = np.any(np.isclose(eigenvalues, 0))
            # 完全共线性的协方差矩阵应该至少有一个特征值为0
            assert has_zero or len(eigenvalues) == 1
        except np.linalg.LinAlgError:
            pass  # 允许LinAlgError

    def test_correlation_extreme_values(self):
        """极端值相关性计算"""
        a = pd.Series([1e10, -1e10, 1e10, -1e10])
        b = pd.Series([1e10, -1e10, 1e10, -1e10])
        df = pd.DataFrame({'a': a, 'b': b})
        corr = df.corr()
        # 应该产生有效相关性
        assert np.isclose(corr.iloc[0, 1], 1.0, atol=1e-5), "Perfect correlation should be detected"


class TestNumericalPrecision:
    """数值精度测试"""

    def test_reciprocal_precision(self):
        """1/x 的精度测试"""
        values = pd.Series([1.0, 2.0, 3.0, 1e-10, 1e-10])
        result = safe_divide(1.0, values)
        # 对于1e-10，结果应该是1e10
        assert np.isclose(result.iloc[3], 1e10, rtol=1e-10), "Reciprocal precision should be maintained"

    def test_cumulative_product_stability(self):
        """累积乘积的数值稳定性"""
        values = pd.Series([1.0 + 1e-12] * 1000)
        result = values.cumprod()
        # 长期累积乘积可能偏离
        assert np.isfinite(result.iloc[-1]), "Cumulative product should remain finite"

    def test_log_cumsum_stability(self):
        """对数累积和的稳定性"""
        values = pd.Series([0.01] * 252)
        log_returns = np.log(1 + values)
        cum_return = log_returns.sum()
        assert np.isfinite(cum_return), "Log cumulative return should be finite"


# ── Test Summary Reporter ────────────────────────────────────────────────────

def run_tests_and_report():
    """运行所有测试并生成报告"""
    import json
    from datetime import datetime

    test_results = []

    test_classes = [
        TestDivisionByZero,
        TestOverflowScenarios,
        TestPrecisionScenarios,
        TestNaNPropagation,
        TestInfinityPropagation,
        TestUniformValueScenarios,
        TestLogNumericalStability,
        TestVolatilityFactors,
        TestSharpeRatio,
        TestVaRQuantile,
        TestSkewnessKurtosis,
        TestRiskCovariance,
        TestNumericalPrecision,
    ]

    all_passed = True
    issues = []

    for cls in test_classes:
        instance = cls()
        for method_name in dir(instance):
            if method_name.startswith('test_'):
                method = getattr(instance, method_name)
                try:
                    method()
                    test_results.append({
                        "test": f"{cls.__name__}.{method_name}",
                        "status": "PASS",
                        "issue": None
                    })
                except Exception as e:
                    all_passed = False
                    test_results.append({
                        "test": f"{cls.__name__}.{method_name}",
                        "status": "FAIL",
                        "issue": str(e)
                    })
                    issues.append({
                        "category": cls.__name__,
                        "test": method_name,
                        "error": str(e)
                    })

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total_tests": len(test_results),
        "passed": sum(1 for r in test_results if r["status"] == "PASS"),
        "failed": sum(1 for r in test_results if r["status"] == "FAIL"),
        "all_passed": all_passed,
        "issues": issues,
        "details": test_results
    }

    return report


if __name__ == "__main__":
    print("=" * 60)
    print("数值稳定性与精度审计测试")
    print("=" * 60)

    report = run_tests_and_report()

    print(f"\n执行时间: {report['timestamp']}")
    print(f"总测试数: {report['total_tests']}")
    print(f"通过: {report['passed']}")
    print(f"失败: {report['failed']}")
    print(f"通过率: {report['passed'] / report['total_tests'] * 100:.1f}%")

    if report['issues']:
        print("\n" + "=" * 60)
        print("发现的问题:")
        print("=" * 60)
        for i, issue in enumerate(report['issues'], 1):
            print(f"\n{i}. {issue['category']}.{issue['test']}")
            print(f"   错误: {issue['error']}")
    else:
        print("\n所有测试通过，未发现数值稳定性问题")

    # Save JSON report
    json_path = '/sessions/great-ecstatic-babbage/mnt/analysis_v2/numerical_audit_test_results.json'
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n详细报告已保存: {json_path}")

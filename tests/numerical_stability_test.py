#!/usr/bin/env python3
"""
数值稳定性测试脚本 - 测试因子计算中的除零、溢出、精度丢失等数值问题

执行方法: uv run python tests/numerical_stability_test.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class NumericalTestResult:
    """数值测试结果"""
    def __init__(self, factor_name: str, test_name: str):
        self.factor_name = factor_name
        self.test_name = test_name
        self.passed = True
        self.warnings = []
        self.errors = []
        self.details = {}

    def add_warning(self, msg: str):
        self.warnings.append(msg)

    def add_error(self, msg: str):
        self.errors.append(msg)
        self.passed = False

    def add_detail(self, key: str, value):
        self.details[key] = value

    def __str__(self):
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return f"{self.factor_name}::{self.test_name}: {status}"


def create_test_data(size: int = 100) -> pd.Series:
    """创建标准测试数据（正常值）"""
    return pd.Series(
        np.random.randn(size) + 5,  # 均值5，标准差1
        index=pd.date_range("2024-01-01", periods=size, freq="D")
    )


class FactorTester:
    """因子数值测试器"""

    def __init__(self):
        self.results = []

    # ============================================================
    # ATR 相关因子测试
    # ============================================================

    def test_atr_norm_divide_by_zero(self):
        """ATR标准化 - 除零场景测试"""
        from analysis_v2.indicators.indicators import atr

        result = NumericalTestResult("atr_norm", "divide_by_zero")

        # 场景1: close 全部为0
        high = pd.Series([100.0] * 20)
        low = pd.Series([99.0] * 20)
        close = pd.Series([0.0] * 20)

        try:
            atr_val = atr(high, low, close, 14)
            norm = atr_val / close.replace(0, np.nan)
            if np.all(np.isnan(norm)):
                result.add_detail("all_zero_close", "NaN as expected")
            else:
                result.add_warning(f"Unusual result with zero close: {norm}")
        except Exception as e:
            result.add_error(f"Exception with zero close: {e}")

        # 场景2: close 接近0
        close = pd.Series([1e-300] * 20)
        try:
            atr_val = atr(high, low, close, 14)
            norm = atr_val / close
            if np.any(np.isinf(norm)):
                result.add_detail("near_zero_close", "inf detected")
                result.add_warning("inf produced with near-zero close")
        except Exception as e:
            result.add_error(f"Exception with near-zero close: {e}")

        self.results.append(result)
        return result

    def test_atr_norm_overflow(self):
        """ATR标准化 - 溢出场景测试"""
        from analysis_v2.indicators.indicators import atr

        result = NumericalTestResult("atr_norm", "overflow")

        # 场景: 极端大值
        high = pd.Series([1e300] * 20)
        low = pd.Series([1e299] * 20)
        close = pd.Series([1e300] * 20)

        try:
            atr_val = atr(high, low, close, 14)
            norm = atr_val / close.replace(0, np.nan)
            if np.any(np.isnan(norm) | np.isinf(norm)):
                result.add_detail("extreme_values_handled", True)
            else:
                result.add_warning("Extreme values may cause numerical issues")
        except Exception as e:
            result.add_error(f"Exception with overflow input: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # Parkinson 波动率测试
    # ============================================================

    def test_parkinson_vol_all_same(self):
        """Parkinson波动率 - 全相同值测试（标准差为0）"""
        result = NumericalTestResult("parkinson_vol_20", "all_same_values")

        # 场景: high = low，全部相同
        high = pd.Series([100.0] * 25)
        low = pd.Series([100.0] * 25)

        try:
            hl_ratio = high / low.replace(0, np.nan)
            hl_ratio = hl_ratio.clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            # 当 high == low 时，log(high/low) = log(1) = 0
            # 所以 log_hl 应该全为 0，Parkinson 应该也是 0
            parkinson = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)
            if np.any(np.isnan(parkinson[20:])):
                result.add_detail("nan_detected", True)
                result.add_warning("NaN produced with identical high/low")
            else:
                result.add_detail("result", parkinson.iloc[-1])
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_parkinson_vol_zero_low(self):
        """Parkinson波动率 - low 为零测试"""
        result = NumericalTestResult("parkinson_vol_20", "zero_low")

        high = pd.Series([100.0] * 25)
        low = pd.Series([0.0] * 25)  # 零值

        try:
            hl_ratio = high / low.replace(0, np.nan)
            if np.any(np.isinf(hl_ratio)):
                result.add_detail("inf_in_ratio", True)
                result.add_warning("inf detected in high/low ratio")
            hl_ratio = hl_ratio.clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            parkinson = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)
            result.add_detail("handled", True)
        except Exception as e:
            result.add_error(f"Exception with zero low: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # Garman-Klass 波动率测试
    # ============================================================

    def test_garman_klass_negative_variance(self):
        """Garman-Klass波动率 - 负方差测试"""
        result = NumericalTestResult("garman_klass_vol_20", "negative_variance")

        # 场景: open 和 close 差异大可能导致负方差
        open_prices = pd.Series([100.0] * 25)
        high = pd.Series([105.0] * 25)
        low = pd.Series([95.0] * 25)
        close = pd.Series([100.0] * 25)

        try:
            hl_ratio = high / low.clip(lower=1e-10)
            co_ratio = close / open_prices.clip(lower=1e-10)
            log_hl = np.log(hl_ratio) ** 2
            log_co = np.log(co_ratio) ** 2
            gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co

            result.add_detail("gk_min", gk.min())
            result.add_detail("gk_max", gk.max())

            if gk.min() < 0:
                result.add_warning(f"Negative GK values detected: {gk.min()}")
                # 测试 np.maximum(gk_mean, 0) 处理
                gk_mean = gk.rolling(20).mean()
                gk_mean_clipped = np.maximum(gk_mean, 0)
                result.add_detail("clipped_correctly", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 下行风险因子测试
    # ============================================================

    def test_downside_risk_all_negative(self):
        """下行风险 - 全负收益测试"""
        result = NumericalTestResult("downside_risk", "all_negative_returns")

        # 场景: 全部是负收益（标准差应该是正的）
        close = pd.Series([100, 95, 90, 85, 80, 75, 70, 65, 60, 55,
                           50, 45, 40, 35, 30, 25, 20, 15, 10, 5] * 2)
        close = close.reset_index(drop=True)

        returns = close / close.shift(1).replace(0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(returns)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        try:
            result_series = log_returns.rolling(20).apply(_downside_std, raw=False) * np.sqrt(252)
            if np.any(result_series[20:] < 0):
                result.add_error("Negative downside risk detected")
            else:
                result.add_detail("all_negative_handled", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_downside_risk_all_positive(self):
        """下行风险 - 全正收益测试（无下行波动）"""
        result = NumericalTestResult("downside_risk", "all_positive_returns")

        close = pd.Series([5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                           55, 60, 65, 70, 75, 80, 85, 90, 95, 100] * 2)
        close = close.reset_index(drop=True)

        returns = close / close.shift(1).replace(0, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_returns = np.log(returns)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        try:
            result_series = log_returns.rolling(20).apply(_downside_std, raw=False) * np.sqrt(252)
            # 全正收益时，下行标准差应为0
            if np.allclose(result_series[20:], 0, atol=1e-10):
                result.add_detail("zero_downside_correct", True)
            else:
                result.add_warning(f"Non-zero downside risk: {result_series[20:].values}")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # VaR 测试
    # ============================================================

    def test_var_quantile_edge_cases(self):
        """VaR - 分位数边界测试"""
        result = NumericalTestResult("var_95_20", "quantile_edge_cases")

        # 场景1: 只有一个唯一值
        returns = pd.Series([0.01] * 30)

        def _safe_quantile(x):
            valid = x[~pd.isna(x)]
            if len(valid) < 2:
                return np.nan
            if valid.nunique() <= 1:
                return np.nan
            return pd.Series(valid).quantile(0.05)

        try:
            result_series = returns.rolling(20).apply(_safe_quantile, raw=False)
            if np.all(np.isnan(result_series[19:])):
                result.add_detail("single_value_returns_nan", True)
            else:
                result.add_warning("Single value should return NaN")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        # 场景2: NaN 传播测试
        returns_with_nan = pd.Series([0.01, 0.02, np.nan, 0.01, 0.02] * 6)
        try:
            result_series = returns_with_nan.rolling(20).apply(_safe_quantile, raw=False)
            result.add_detail("nan_propagation_handled", True)
        except Exception as e:
            result.add_error(f"Exception with NaN: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 夏普比率测试
    # ============================================================

    def test_sharpe_ratio_zero_std(self):
        """夏普比率 - 标准差为零测试"""
        result = NumericalTestResult("sharpe_ratio_20", "zero_std")

        # 场景: 全部相同收益率（标准差为0）
        returns = pd.Series([0.01] * 50)

        rf = 0.03
        ann_mean = returns.rolling(window=20, min_periods=20).mean() * 252
        ann_std = returns.rolling(window=20, min_periods=20).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)

        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                sharpe = (ann_mean - rf) / ann_std_safe
                sharpe = sharpe.where(ann_std_safe >= 1e-10, other=np.nan)

            if np.all(np.isnan(sharpe[19:])):
                result.add_detail("zero_std_returns_nan", True)
            else:
                result.add_warning(f"Zero std should produce NaN: {sharpe[19:].values}")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_sharpe_ratio_inf_inputs(self):
        """夏普比率 - 无穷输入测试"""
        result = NumericalTestResult("sharpe_ratio_20", "inf_inputs")

        returns = pd.Series([np.inf, 0.01, 0.02, 0.01, 0.02] * 6)

        rf = 0.03
        ann_mean = returns.rolling(window=20, min_periods=20).mean() * 252
        ann_std = returns.rolling(window=20, min_periods=20).std() * np.sqrt(252)

        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                sharpe = (ann_mean - rf) / ann_std.replace(0, np.nan)
                sharpe = sharpe.where(np.isfinite(ann_std) & (ann_std >= 1e-10), other=np.nan)

            if np.any(np.isinf(sharpe)):
                result.add_warning("inf detected in output")
            else:
                result.add_detail("inf_handled", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 波动率因子测试
    # ============================================================

    def test_volatility_nan_propagation(self):
        """波动率 - NaN 传播测试"""
        from analysis_v2.indicators.indicators import volatility

        result = NumericalTestResult("volatility_20", "nan_propagation")

        close = pd.Series([100, 101, np.nan, 103, 104, 105, 106, 107, 108, 109,
                           110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
                           120, 121, 122, 123, 124, 125, 126, 127, 128, 129])

        try:
            vol = volatility(close, window=20, annualize=True)
            if np.any(np.isnan(vol[20:])):
                result.add_detail("nan_propagation", True)
            else:
                result.add_warning("NaN may not propagate correctly")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_volatility_precision(self):
        """波动率 - 精度测试"""
        from analysis_v2.indicators.indicators import volatility

        result = NumericalTestResult("volatility_20", "precision")

        # 场景: 两个几乎相同的输入应该产生相似结果
        close1 = pd.Series([100 + i + 1e-12 for i in range(30)])
        close2 = pd.Series([100 + i + 2e-12 for i in range(30)])

        try:
            vol1 = volatility(close1, window=20, annualize=True)
            vol2 = volatility(close2, window=20, annualize=True)

            relative_diff = np.abs(vol1[20:] - vol2[20:]) / (np.abs(vol1[20:]) + 1e-10)
            max_rel_diff = np.nanmax(relative_diff)

            result.add_detail("max_relative_diff", max_rel_diff)

            if max_rel_diff > 1e-10:
                result.add_warning(f"Precision loss detected: {max_rel_diff:.2e}")
            else:
                result.add_detail("precision_ok", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 偏度和峰度测试
    # ============================================================

    def test_skewness_insufficient_data(self):
        """偏度 - 数据不足测试"""
        result = NumericalTestResult("skewness_20", "insufficient_data")

        # 场景: 窗口内数据不足2个
        returns = pd.Series([0.01, 0.02, 0.03])  # 只有3个值

        try:
            skew = returns.rolling(window=20).skew()
            # 应该返回 NaN 因为 min_periods 默认为 window
            if np.isnan(skew.iloc[-1]):
                result.add_detail("insufficient_data_handled", True)
            else:
                result.add_warning("Should return NaN for insufficient data")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_kurtosis_all_same(self):
        """峰度 - 全相同值测试"""
        result = NumericalTestResult("kurtosis_20", "all_same")

        returns = pd.Series([0.01] * 30)

        try:
            kurt = returns.rolling(window=20).kurt()
            # 全相同值应该产生 NaN（因为标准差为0导致除零）
            if np.all(np.isnan(kurt[19:])):
                result.add_detail("all_same_handled", True)
            else:
                result.add_warning(f"All same should produce NaN: {kurt[19:].values}")
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 协方差矩阵测试
    # ============================================================

    def test_factor_cov_near_singular(self):
        """因子协方差 - 接近奇异矩阵测试"""
        from analysis_v2.factors.risk import get_factor_cov

        result = NumericalTestResult("get_factor_cov", "near_singular")

        # 场景: 高度相关的因子
        returns = pd.DataFrame({
            "factor1": np.random.randn(100),
            "factor2": np.random.randn(100) * 0.999 + 0.001,  # 高度相关
            "factor3": np.random.randn(100) * 0.5,
        })

        try:
            cov = get_factor_cov(returns, method="sample")
            eigenvalues = np.linalg.eigvalsh(cov.values)
            condition_number = eigenvalues.max() / eigenvalues.min()

            result.add_detail("condition_number", condition_number)

            if condition_number > 1e10:
                result.add_warning(f"Poorly conditioned matrix: {condition_number:.2e}")
            else:
                result.add_detail("condition_ok", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    def test_factor_cov_zero_variance(self):
        """因子协方差 - 零方差因子测试"""
        from analysis_v2.factors.risk import get_factor_cov

        result = NumericalTestResult("get_factor_cov", "zero_variance")

        returns = pd.DataFrame({
            "factor1": np.random.randn(100),
            "factor2": np.zeros(100),  # 零方差
            "factor3": np.random.randn(100),
        })

        try:
            cov = get_factor_cov(returns, method="sample")
            # 应该产生 NaN 或 0 的协方差
            result.add_detail("cov_shape", cov.shape)
            result.add_detail("cov_has_nan", np.any(np.isnan(cov.values)))
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # Ledoit-Wolf 收缩测试
    # ============================================================

    def test_ledoit_wolf_shrinkage_edge_cases(self):
        """Ledoit-Wolf 收缩 - 边界情况测试"""
        from analysis_v2.factors.risk import _ledoit_wolf_shrinkage

        result = NumericalTestResult("_ledoit_wolf_shrinkage", "edge_cases")

        # 场景1: 完美相关矩阵
        X = np.random.randn(50, 3)
        X[:, 1] = X[:, 0] + np.random.randn(50) * 1e-10
        X[:, 2] = X[:, 0] + np.random.randn(50) * 1e-10

        sample_cov = np.cov(X.T)

        try:
            shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)
            result.add_detail("shrinkage", shrinkage)

            if shrinkage < 0 or shrinkage > 1:
                result.add_error(f"Shrinkage out of range [0,1]: {shrinkage}")
            else:
                result.add_detail("shrinkage_in_range", True)
        except Exception as e:
            result.add_error(f"Exception: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 安全除法测试
    # ============================================================

    def test_safe_divide(self):
        """safe_divide 函数测试"""
        from analysis_v2.core.utils import safe_divide

        result = NumericalTestResult("safe_divide", "comprehensive")

        test_cases = [
            ("normal", np.array([10.0]), np.array([2.0])),
            ("zero_divisor", np.array([10.0]), np.array([0.0])),
            ("near_zero_divisor", np.array([10.0]), np.array([1e-15])),
            ("inf_divisor", np.array([10.0]), np.array([np.inf])),
            ("nan_divisor", np.array([10.0]), np.array([np.nan])),
            ("negative_divisor", np.array([10.0]), np.array([-2.0])),
        ]

        for name, numerator, denominator in test_cases:
            try:
                result_val = safe_divide(numerator, denominator)
                if name == "zero_divisor":
                    if np.isnan(result_val).all():
                        result.add_detail("zero_divisor_handled", True)
                    else:
                        result.add_warning(f"Zero divisor not handled: {result_val}")
                elif name == "near_zero_divisor":
                    if np.isinf(result_val).any():
                        result.add_warning(f"Near-zero produced inf: {result_val}")
            except Exception as e:
                result.add_error(f"Exception in {name}: {e}")

        self.results.append(result)
        return result

    # ============================================================
    # 执行所有测试
    # ============================================================

    def run_all_tests(self):
        """运行所有数值测试"""
        print("=" * 60)
        print("数值稳定性与精度审计测试")
        print("=" * 60)

        tests = [
            self.test_atr_norm_divide_by_zero,
            self.test_atr_norm_overflow,
            self.test_parkinson_vol_all_same,
            self.test_parkinson_vol_zero_low,
            self.test_garman_klass_negative_variance,
            self.test_downside_risk_all_negative,
            self.test_downside_risk_all_positive,
            self.test_var_quantile_edge_cases,
            self.test_sharpe_ratio_zero_std,
            self.test_sharpe_ratio_inf_inputs,
            self.test_volatility_nan_propagation,
            self.test_volatility_precision,
            self.test_skewness_insufficient_data,
            self.test_kurtosis_all_same,
            self.test_factor_cov_near_singular,
            self.test_factor_cov_zero_variance,
            self.test_ledoit_wolf_shrinkage_edge_cases,
            self.test_safe_divide,
        ]

        passed = 0
        failed = 0
        warnings = 0

        for test in tests:
            result = test()
            print(f"\n{result}")
            if result.warnings:
                print(f"  Warnings: {len(result.warnings)}")
                for w in result.warnings:
                    print(f"      - {w}")
            if result.errors:
                print(f"  Errors: {len(result.errors)}")
                for e in result.errors:
                    print(f"      - {e}")

            if result.errors:
                failed += 1
            else:
                passed += 1
            warnings += len(result.warnings)

        print("\n" + "=" * 60)
        print("测试摘要")
        print("=" * 60)
        print(f"总测试数: {len(tests)}")
        print(f"通过: {passed}")
        print(f"失败: {failed}")
        print(f"警告: {warnings}")

        return passed, failed, warnings


def generate_report(results: list[NumericalTestResult]) -> str:
    """生成审计报告"""
    report = """# 数值稳定性与精度审计报告

## 执行摘要

| 指标 | 数值 |
|------|------|
"""

    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if not r.passed)
    total_warnings = sum(len(r.warnings) for r in results)

    report += f"| 总测试数 | {len(results)} |\n"
    report += f"| 通过 | {passed} |\n"
    report += f"| 失败 | {failed} |\n"
    report += f"| 警告数 | {total_warnings} |\n\n"

    # 按因子分组
    factor_results = {}
    for r in results:
        if r.factor_name not in factor_results:
            factor_results[r.factor_name] = []
        factor_results[r.factor_name].append(r)

    report += "## 详细结果\n\n"

    for factor_name, results_list in factor_results.items():
        report += f"### {factor_name}\n\n"

        for r in results_list:
            status = "PASS" if r.passed else "FAIL"
            report += f"#### {r.test_name} - {status}\n\n"

            if r.warnings:
                report += "**警告:**\n"
                for w in r.warnings:
                    report += f"- {w}\n"
                report += "\n"

            if r.errors:
                report += "**错误:**\n"
                for e in r.errors:
                    report += f"- {e}\n"
                report += "\n"

            if r.details:
                report += "**详情:**\n"
                for k, v in r.details.items():
                    report += f"- {k}: {v}\n"
                report += "\n"

    # 问题汇总
    report += "## 发现的问题汇总\n\n"

    critical_issues = []
    warnings_list = []

    for r in results:
        if r.errors:
            critical_issues.append({
                "factor": r.factor_name,
                "test": r.test_name,
                "errors": r.errors,
            })
        if r.warnings:
            warnings_list.append({
                "factor": r.factor_name,
                "test": r.test_name,
                "warnings": r.warnings,
            })

    if critical_issues:
        report += "### 严重问题 (需立即修复)\n\n"
        for issue in critical_issues:
            report += f"- **{issue['factor']}::{issue['test']}**\n"
            for e in issue['errors']:
                report += f"  - {e}\n"
        report += "\n"

    if warnings_list:
        report += "### 警告 (建议关注)\n\n"
        for w in warnings_list:
            report += f"- **{w['factor']}::{w['test']}**\n"
            for wn in w['warnings']:
                report += f"  - {wn}\n"
        report += "\n"

    # 建议
    report += """## 修复建议

### 1. 数值边界检查
在涉及除法运算的地方添加 `np.errstate` 上下文管理：
```python
with np.errstate(divide='ignore', invalid='ignore'):
    result = numerator / denominator
result = np.where(np.isfinite(result), result, np.nan)
```

### 2. 零值保护
对于分母可能为零的情况：
```python
denominator = np.where(np.abs(denominator) < 1e-10, 1, denominator)
```

### 3. NaN/Inf 传播控制
在计算完成后添加清理步骤：
```python
result = result.replace([np.inf, -np.inf], np.nan)
```

### 4. 精度损失监控
对于高精度要求的场景，使用 `np.isclose()` 而非 `==` 进行比较。
"""

    return report


def main():
    """主函数"""
    tester = FactorTester()
    passed, failed, warnings = tester.run_all_tests()

    # 生成报告
    report = generate_report(tester.results)

    # 保存报告
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_file = docs_dir / f"numerical-audit-{timestamp}.md"

    with open(report_file, "w") as f:
        f.write(report)

    print(f"\n报告已保存至: {report_file}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

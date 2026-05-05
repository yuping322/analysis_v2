"""Edge case tests for evaluation module robustness."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import FDRController, QualityGate, quantize_factor
from analysis_v2.evaluation.quality_gate import factor_rank_autocorrelation


class TestEdgeCases:
    """验证 evaluation 模块在极端/边界输入下的鲁棒性和正确性。"""

    # ── 1. 全相同因子值 ──────────────────────────────────────────────

    def test_all_identical_factor_values(self):
        """所有股票因子值完全相同 (全 0) → IC_mean = 0。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(0.0, index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0
        assert result.ic_analysis.ic_std == 0.0
        assert len(result.group_analysis.q_returns) == 5

    # ── 2. 全 NaN 因子 + 有效收益 ─────────────────────────────────────

    def test_all_nan_factor(self):
        """因子全 NaN, 收益有值 → 不崩溃, IC_mean = 0。"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.nan, index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0

    # ── 3. 全 NaN 收益 + 因子有值 ─────────────────────────────────────

    def test_all_nan_returns(self):
        """收益全 NaN, 因子有值 → 不崩溃, 各指标为 0。"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(np.nan, index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0
        assert result.group_analysis.q1_return == 0.0
        assert result.group_analysis.q5_return == 0.0

    # ── 4. 单只股票 ──────────────────────────────────────────────────

    def test_single_stock(self):
        """单只股票 → 无法计算截面 IC, 不崩溃, IC_mean = 0。"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")

        factor = pd.DataFrame(np.random.randn(100), index=dates, columns=["A"])
        returns = pd.DataFrame(np.random.randn(100), index=dates, columns=["A"])

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0

    # ── 5. 两只股票 ──────────────────────────────────────────────────

    def test_two_stocks(self):
        """两只股票 → 不足 10 只, 每日 IC = NaN, IC_mean = 0, 不崩溃。"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = ["A", "B"]

        factor = pd.DataFrame(np.random.randn(100, 2), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(100, 2), index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0

    # ── 6. 极少交易日 (< 30) ─────────────────────────────────────────

    def test_fewer_than_min_periods(self):
        """少于默认 min_periods=30 → 返回默认 IC result。"""
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(20, 50), index=dates, columns=symbols)
        returns = pd.DataFrame(np.random.randn(20, 50), index=dates, columns=symbols)

        qg = QualityGate()
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0
        assert result.ic_analysis.ic_std == 0.0

    # ── 7. Inf / -Inf 值 ─────────────────────────────────────────────

    def test_inf_values(self):
        """因子含 np.inf / -np.inf → 不崩溃, IC 序列中无 Inf。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        factor.iloc[:5, :] = np.inf
        factor.iloc[5:10, :10] = -np.inf

        returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        ic_series = result.ic_analysis.rolling_ic
        assert not np.any(np.isinf(ic_series))
        assert not np.any(np.isnan(ic_series))

    # ── 8. 极大值和极小值 ────────────────────────────────────────────

    def test_extreme_values(self):
        """因子 1e15 量级, 收益 1e-6 量级 → Rank IC 不受尺度影响。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(
            np.random.uniform(-1e15, 1e15, (100, 50)),
            index=dates, columns=symbols,
        )
        returns = pd.DataFrame(
            np.random.uniform(-1e-6, 1e-6, (100, 50)),
            index=dates, columns=symbols,
        )

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert np.isfinite(result.ic_analysis.ic_mean)

    # ── 9. 大部分股票缺失 ────────────────────────────────────────────

    def test_most_stocks_missing(self):
        """仅 10% 股票有因子值 → coverage_ratio ≈ 0.1。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(100)]

        returns = pd.DataFrame(np.random.randn(100, 100), index=dates, columns=symbols)

        factor = pd.DataFrame(np.random.randn(100, 100), index=dates, columns=symbols)
        mask = np.random.random((100, 100)) >= 0.9  # keep only 10%
        factor = factor.where(mask)

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor, {1: returns})

        assert abs(result.capacity_analysis.coverage_ratio - 0.1) < 0.04

    # ── 10. 不重叠的日期 ─────────────────────────────────────────────

    def test_non_overlapping_dates(self):
        """因子和收益无共同日期 → 空结果不崩溃。"""
        dates_f = pd.date_range("2024-01-01", periods=50, freq="D")
        dates_r = pd.date_range("2025-01-01", periods=50, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(50, 50), index=dates_f, columns=symbols)
        returns = pd.DataFrame(np.random.randn(50, 50), index=dates_r, columns=symbols)

        qg = QualityGate()
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0

    # ── 11. 不重叠的股票 ─────────────────────────────────────────────

    def test_non_overlapping_stocks(self):
        """因子和收益无共同股票 → 空结果不崩溃。"""
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        symbols_f = [f"S{i:04d}" for i in range(50)]
        symbols_r = [f"T{i:04d}" for i in range(50)]

        factor = pd.DataFrame(np.random.randn(50, 50), index=dates, columns=symbols_f)
        returns = pd.DataFrame(np.random.randn(50, 50), index=dates, columns=symbols_r)

        qg = QualityGate()
        result = qg.validate_factor(factor, {1: returns})

        assert result.ic_analysis.ic_mean == 0.0

    # ── 12. 极端单调模式 ─────────────────────────────────────────────

    def test_monotonic_factor_autocorrelation(self):
        """因子严格单调递增排列 → factor_rank_autocorrelation = 1.0。"""
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        ranks = np.arange(1, 51, dtype=float)
        factor = pd.DataFrame(np.tile(ranks, (100, 1)), index=dates, columns=symbols)

        autocorr = factor_rank_autocorrelation(factor)
        assert autocorr.mean() == pytest.approx(1.0, abs=1e-10)

    # ── 13. Quantile 分组边界 ────────────────────────────────────────

    def test_quantile_exact_fit(self):
        """股票数 = 分组数 (5 只, 5 组) → 每只股票独占一组。"""
        factor = pd.DataFrame(
            {"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0], "E": [5.0]},
            index=pd.date_range("2024-01-01", periods=1),
        )
        q = quantize_factor(factor, quantiles=5)
        # 每组应有且仅有一只股票
        assert q.notna().sum().sum() == 5
        assert sorted(q.iloc[0].dropna().unique().tolist()) == [1, 2, 3, 4, 5]

    def test_quantile_too_few_stocks(self):
        """股票数 < 分组数 (3 只, 5 组) → 结果全 NaN。"""
        factor = pd.DataFrame(
            {"A": [1.0], "B": [2.0], "C": [3.0]},
            index=pd.date_range("2024-01-01", periods=1),
        )
        q = quantize_factor(factor, quantiles=5)
        assert q.isna().all().all()

    # ── 14. 因子值全负 ───────────────────────────────────────────────

    def test_all_negative_factor_values(self):
        """所有因子值为负 → Rank IC 正常计算, 分组排序正确。"""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        symbols = [f"S{i:04d}" for i in range(50)]

        returns = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        factor_neg = pd.DataFrame(
            -np.abs(np.random.randn(100, 50) * 0.5 + 1.0),
            index=dates, columns=symbols,
        )

        qg = QualityGate(config={"min_periods": 5, "groups": 5})
        result = qg.validate_factor(factor_neg, {1: returns})

        assert np.isfinite(result.ic_analysis.ic_mean)
        assert len(result.group_analysis.q_returns) == 5
        for k, v in result.group_analysis.q_returns.items():
            assert np.isfinite(v)

    # ── 15. FDR 校正边界 ──────────────────────────────────────────────

    def test_fdr_all_large_pvalues(self):
        """所有 p-value > 0.1 → 无人显著。"""
        fdr = FDRController(config={"min_tests": 4})
        result = fdr.correct_multiple_testing([0.2, 0.3, 0.4, 0.5, 0.6])
        assert result.num_rejected == 0

    def test_fdr_all_small_pvalues(self):
        """所有 p-value < 0.001 → 全部显著。"""
        fdr = FDRController(config={"min_tests": 4})
        result = fdr.correct_multiple_testing(
            [0.0001, 0.0002, 0.0003, 0.0004, 0.0005]
        )
        assert result.num_rejected == 5

    def test_fdr_single_result(self):
        """仅 1 个结果 → 不足 min_tests (10), 不做 FDR, 不崩溃。"""
        fdr = FDRController()
        result = fdr.correct_multiple_testing([0.01])
        assert result.method == "none"

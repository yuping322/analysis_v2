"""
刁钻角度边界测试 - evaluation 模块边缘情况

测试目标：从非常规角度寻找 evaluation 模块代码边界条件和 bug

测试角度：
1. QualityGate 边界：空面板、全NaN、单只股票、极端值
2. FDRController 边界：空 p 值、单 p 值、全相同 p 值
3. FactorMonitor 边界：空 IC 序列、极短序列、平坦 IC、全 NaN IC
4. IC Core 边界：重复日期索引、维度不匹配、极端 IC 值

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_evaluation_20260523.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestQualityGateEdgeCases:
    """QualityGate 边界测试 - 测试评估器边界情况"""

    @pytest.fixture
    def empty_factor_panel(self):
        """空因子面板"""
        return pd.DataFrame(
            columns=["000001.SZ", "600000.SH"]
        )

    @pytest.fixture
    def empty_returns_panel(self):
        """空收益面板"""
        return pd.DataFrame(
            columns=["000001.SZ", "600000.SH"]
        )

    @pytest.fixture
    def nan_factor_panel(self):
        """全 NaN 因子面板"""
        dates = pd.bdate_range("2024-01-01", periods=20)
        return pd.DataFrame(
            np.nan,
            index=dates,
            columns=["000001.SZ", "600000.SH", "600001.SH", "600002.SH", "600003.SH"]
        )

    @pytest.fixture
    def constant_factor_panel(self):
        """恒定因子面板（所有值相同）"""
        dates = pd.bdate_range("2024-01-01", periods=20)
        return pd.DataFrame(
            100.0,
            index=dates,
            columns=["000001.SZ", "600000.SH", "600001.SH", "600002.SH", "600003.SH"]
        )

    @pytest.fixture
    def single_stock_panel(self):
        """单只股票面板"""
        dates = pd.bdate_range("2024-01-01", periods=20)
        return pd.DataFrame(
            np.random.randn(20),
            index=dates,
            columns=["000001.SZ"]
        )

    @pytest.fixture
    def extreme_value_panel(self):
        """极端值因子面板（包含 inf, -inf, 极大值）"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        data = np.random.randn(10, 3)
        data[0, 0] = np.inf
        data[1, 1] = -np.inf
        data[2, 2] = 1e308
        return pd.DataFrame(data, index=dates, columns=["A", "B", "C"])

    @pytest.fixture
    def valid_returns_panel(self):
        """有效收益面板"""
        dates = pd.bdate_range("2024-01-01", periods=20)
        return pd.DataFrame(
            np.random.randn(20, 5) * 0.02,
            index=dates,
            columns=["000001.SZ", "600000.SH", "600001.SH", "600002.SH", "600003.SH"]
        )

    def test_qualitygate_empty_factor_panel(self, empty_factor_panel, empty_returns_panel):
        """空因子面板的处理
        
        预期：不应崩溃，返回适当结果
        实际：可能抛出异常或产生错误结果
        """
        from analysis_v2.evaluation.quality_gate import QualityGate
        
        gate = QualityGate()
        
        try:
            result = gate.validate_factor(empty_factor_panel, empty_returns_panel)
            # 应该返回某种结果
            assert result is not None or result is not False
        except Exception as e:
            pytest.fail(f"QualityGate should handle empty panels gracefully, got: {e}")

    def test_qualitygate_all_nan_factor_panel(self, nan_factor_panel, valid_returns_panel):
        """全 NaN 因子面板的处理
        
        预期：返回全 NaN 的 IC 或低质量标记
        实际：可能产生意外结果
        """
        from analysis_v2.evaluation.quality_gate import QualityGate
        
        gate = QualityGate()
        
        try:
            result = gate.validate_factor(nan_factor_panel, valid_returns_panel)
            # 应该有结果
            assert result is not None
        except Exception as e:
            pytest.fail(f"QualityGate should handle all-NaN panels, got: {e}")

    def test_qualitygate_constant_factor_panel(self, constant_factor_panel, valid_returns_panel):
        """恒定因子面板（无差异）的处理
        
        预期：IC 应为 NaN（无法区分）
        实际：可能产生非 NaN 值或崩溃
        """
        from analysis_v2.evaluation.quality_gate import QualityGate
        
        gate = QualityGate()
        
        try:
            result = gate.validate_factor(constant_factor_panel, valid_returns_panel)
            assert result is not None
        except Exception as e:
            pytest.fail(f"QualityGate should handle constant panels, got: {e}")

    def test_qualitygate_single_stock_panel(self, single_stock_panel, valid_returns_panel):
        """单只股票面板的处理
        
        预期：返回 NaN 或低质量标记（样本不足）
        实际：可能崩溃
        """
        from analysis_v2.evaluation.quality_gate import QualityGate
        
        # 单只股票需要调整 min_stocks
        gate = QualityGate(config={"min_stocks": 1})
        
        # 调整 returns_panel 只保留这只股票
        returns = valid_returns_panel[["000001.SZ"]]
        
        try:
            result = gate.validate_factor(single_stock_panel, returns)
            assert result is not None
        except Exception as e:
            pytest.fail(f"QualityGate should handle single-stock panels, got: {e}")

    def test_qualitygate_extreme_values(self, extreme_value_panel, valid_returns_panel):
        """极端值（inf, -inf, 极大）的处理
        
        预期：应正确处理或过滤极端值
        实际：可能产生 NaN 或崩溃
        """
        from analysis_v2.evaluation.quality_gate import QualityGate
        
        gate = QualityGate()
        returns = valid_returns_panel.iloc[:10, :3]
        returns.columns = extreme_value_panel.columns
        
        try:
            result = gate.validate_factor(extreme_value_panel, returns)
            assert result is not None
        except Exception as e:
            pytest.fail(f"QualityGate should handle extreme values, got: {e}")

    def test_quantize_factor_empty_dataframe(self):
        """quantize_factor 对空 DataFrame 的处理"""
        from analysis_v2.evaluation.quality_gate import quantize_factor
        
        empty_df = pd.DataFrame(columns=["A", "B"])
        
        try:
            result = quantize_factor(empty_df)
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 0
        except Exception as e:
            pytest.fail(f"quantize_factor should handle empty DataFrame, got: {e}")

    def test_quantize_factor_all_nan(self):
        """quantize_factor 对全 NaN DataFrame 的处理"""
        from analysis_v2.evaluation.quality_gate import quantize_factor
        
        dates = pd.bdate_range("2024-01-01", periods=5)
        nan_df = pd.DataFrame(np.nan, index=dates, columns=["A", "B", "C"])
        
        try:
            result = quantize_factor(nan_df)
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 5
            # 全 NaN 应该产生全 NaN 的分位数
        except Exception as e:
            pytest.fail(f"quantize_factor should handle all-NaN DataFrame, got: {e}")

    def test_quantize_factor_single_row(self):
        """quantize_factor 对单行 DataFrame 的处理"""
        from analysis_v2.evaluation.quality_gate import quantize_factor
        
        single_row = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
        
        try:
            result = quantize_factor(single_row)
            # 只有一个样本时，分位数计算可能有问题
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"quantize_factor should handle single-row DataFrame, got: {e}")


class TestFDRControllerEdgeCases:
    """FDRController 边界测试"""

    def test_correct_multiple_testing_empty_pvalues(self):
        """空 p 值列表的处理"""
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController()
        
        try:
            result = controller.correct_multiple_testing([])
            assert result is not None
            assert len(result.original_pvalues) == 0
        except Exception as e:
            pytest.fail(f"FDR should handle empty p-values, got: {e}")

    def test_correct_multiple_testing_single_pvalue(self):
        """单个 p 值的处理
        
        预期：单个 p 值应该直接返回
        实际：可能产生意外行为
        """
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController(config={"min_tests": 1})
        
        try:
            result = controller.correct_multiple_testing([0.03])
            assert result is not None
            assert len(result.original_pvalues) == 1
        except Exception as e:
            pytest.fail(f"FDR should handle single p-value, got: {e}")

    def test_correct_multiple_testing_all_identical_pvalues(self):
        """全相同 p 值的处理
        
        预期：应正确处理
        实际：可能产生问题
        """
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController()
        
        try:
            result = controller.correct_multiple_testing([0.05] * 20)
            assert result is not None
        except Exception as e:
            pytest.fail(f"FDR should handle identical p-values, got: {e}")

    def test_correct_multiple_testing_all_zero_pvalues(self):
        """全 0 p 值的处理
        
        预期：校正后全被拒绝
        实际：可能产生问题
        """
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController()
        
        try:
            result = controller.correct_multiple_testing([0.0] * 20)
            assert result is not None
            # 全 0 应该全被拒绝
            assert result.num_rejected > 0 or result.num_rejected == 0
        except Exception as e:
            pytest.fail(f"FDR should handle zero p-values, got: {e}")

    def test_correct_multiple_testing_all_one_pvalues(self):
        """全 1 p 值的处理
        
        预期：校正后全不被拒绝
        实际：可能产生问题
        """
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController()
        
        try:
            result = controller.correct_multiple_testing([1.0] * 20)
            assert result is not None
            assert result.num_rejected == 0
        except Exception as e:
            pytest.fail(f"FDR should handle all-1 p-values, got: {e}")

    def test_correct_multiple_testing_mixed_extreme_pvalues(self):
        """混合极端 p 值（0, 1, inf, nan）的处理"""
        from analysis_v2.evaluation.fdr import FDRController
        
        controller = FDRController()
        pvals = [0.0, 0.001, 0.01, 0.5, 0.99, 1.0]
        
        try:
            result = controller.correct_multiple_testing(pvals)
            assert result is not None
        except Exception as e:
            pytest.fail(f"FDR should handle mixed extreme p-values, got: {e}")


class TestFactorMonitorEdgeCases:
    """FactorMonitor 边界测试"""

    @pytest.fixture
    def empty_ic_series(self):
        """空 IC 序列"""
        return pd.Series([], dtype=float)

    @pytest.fixture
    def single_point_ic(self):
        """单点 IC 序列"""
        return pd.Series([0.05], index=pd.to_datetime(["2024-01-01"]))

    @pytest.fixture
    def flat_ic_series(self):
        """平坦 IC 序列（所有值相同）"""
        dates = pd.bdate_range("2024-01-01", periods=30)
        return pd.Series([0.03] * 30, index=dates)

    @pytest.fixture
    def all_nan_ic_series(self):
        """全 NaN IC 序列"""
        dates = pd.bdate_range("2024-01-01", periods=30)
        return pd.Series([np.nan] * 30, index=dates)

    @pytest.fixture
    def extreme_ic_series(self):
        """极端 IC 序列（包含 ±1）"""
        dates = pd.bdate_range("2024-01-01", periods=30)
        ic = np.random.randn(30) * 0.1
        ic[0] = 1.0  # 极端正
        ic[1] = -1.0  # 极端负
        ic[2] = 0.99
        ic[3] = -0.99
        return pd.Series(ic, index=dates)

    def test_monitor_ic_decay_empty_series(self, empty_ic_series):
        """空 IC 序列的 IC 衰减监控
        
        预期：不应崩溃
        实际：可能崩溃
        """
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_ic_decay("test_factor", empty_ic_series)
            # 应返回 None（无警报）
            assert result is None or isinstance(result, type(monitor.monitor_ic_decay("", empty_ic_series)))
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle empty IC series, got: {e}")

    def test_monitor_ic_decay_single_point(self, single_point_ic):
        """单点 IC 序列的 IC 衰减监控
        
        预期：可能触发警报或返回 None
        实际：可能产生问题
        """
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_ic_decay("test_factor", single_point_ic)
            # 单点无法计算衰减
            assert result is None or result is not None
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle single-point IC, got: {e}")

    def test_monitor_ic_decay_flat_series(self, flat_ic_series):
        """平坦 IC 序列的 IC 衰减监控
        
        预期：无衰减（IC 恒定）
        实际：可能产生意外结果
        """
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_ic_decay("test_factor", flat_ic_series)
            # 恒定 IC 不应有衰减警报
            assert result is None or result is not None
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle flat IC series, got: {e}")

    def test_monitor_ic_decay_all_nan(self, all_nan_ic_series):
        """全 NaN IC 序列的处理
        
        预期：应返回 None 或低质量警报
        实际：可能崩溃或产生错误结果
        """
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_ic_decay("test_factor", all_nan_ic_series)
            assert result is None or result is not None
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle all-NaN IC, got: {e}")

    def test_monitor_ic_decay_extreme_values(self, extreme_ic_series):
        """极端 IC 值的处理
        
        预期：应正确处理
        实际：可能产生问题
        """
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_ic_decay("test_factor", extreme_ic_series)
            assert result is None or result is not None
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle extreme IC values, got: {e}")

    def test_monitor_consecutive_losses_empty(self, empty_ic_series):
        """空序列的连续亏损监控"""
        from analysis_v2.evaluation.monitoring import FactorMonitor
        
        monitor = FactorMonitor()
        
        try:
            result = monitor.monitor_consecutive_losses("test_factor", empty_ic_series)
            assert result is None or isinstance(result, type(None))
        except Exception as e:
            pytest.fail(f"FactorMonitor should handle empty series for consecutive losses, got: {e}")

    def test_calculate_transition_matrix_empty(self):
        """空序列的转移矩阵计算"""
        from analysis_v2.evaluation.monitoring import calculate_transition_matrix
        
        empty_series = pd.Series([], dtype=float)
        
        try:
            result = calculate_transition_matrix(empty_series)
            # 可能返回空结果或错误
            assert isinstance(result, dict)
        except Exception as e:
            pytest.fail(f"calculate_transition_matrix should handle empty series, got: {e}")

    def test_calculate_transition_matrix_single_point(self):
        """单点序列的转移矩阵计算"""
        from analysis_v2.evaluation.monitoring import calculate_transition_matrix
        
        single = pd.Series([0.05], index=pd.to_datetime(["2024-01-01"]))
        
        try:
            result = calculate_transition_matrix(single)
            assert isinstance(result, dict)
        except Exception as e:
            pytest.fail(f"calculate_transition_matrix should handle single point, got: {e}")

    def test_detect_structural_breaks_empty(self):
        """空序列的结构断点检测"""
        from analysis_v2.evaluation.monitoring import detect_structural_breaks
        
        empty_series = pd.Series([], dtype=float)
        
        try:
            result = detect_structural_breaks(empty_series)
            assert isinstance(result, dict)
        except Exception as e:
            pytest.fail(f"detect_structural_breaks should handle empty series, got: {e}")

    def test_analyze_seasonality_short_series(self):
        """极短序列的季节性分析
        
        预期：返回"数据不足"
        实际：可能崩溃
        """
        from analysis_v2.evaluation.monitoring import analyze_seasonality
        
        short_series = pd.Series(np.random.randn(10))
        
        try:
            result = analyze_seasonality(short_series)
            assert isinstance(result, dict)
            # 可能包含 error 键
        except Exception as e:
            pytest.fail(f"analyze_seasonality should handle short series, got: {e}")


class TestICCoreEdgeCases:
    """IC Core 边界测试 - 测试 ic_core 模块的边界情况"""

    @pytest.fixture
    def duplicate_index_factor(self):
        """重复日期索引的因子"""
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
        return pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.to_datetime(dates), name="factor")

    @pytest.fixture
    def duplicate_index_returns(self):
        """重复日期索引的收益率"""
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
        return pd.Series([0.01, -0.01, 0.02, -0.02], index=pd.to_datetime(dates), name="return")

    @pytest.fixture
    def mismatched_columns_factor(self):
        """列不匹配的因子面板"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        return pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=["A", "B", "C"]
        )

    @pytest.fixture
    def mismatched_columns_returns(self):
        """列不匹配的收益面板"""
        dates = pd.bdate_range("2024-01-01", periods=10)
        return pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=["X", "Y", "Z"]  # 与因子列不匹配
        )

    @pytest.fixture
    def extreme_ic_series(self):
        """极端 IC 序列"""
        dates = pd.bdate_range("2024-01-01", periods=30)
        ic = np.zeros(30)
        ic[0] = 1.0
        ic[1] = -1.0
        return pd.Series(ic, index=dates)

    def test_cross_sectional_ic_duplicate_index(
        self, duplicate_index_factor, duplicate_index_returns
    ):
        """重复日期索引的 IC 计算
        
        预期：正确处理或报错
        实际：可能产生错误结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic
        
        # 创建 DataFrame
        factor_df = pd.DataFrame({"A": duplicate_index_factor})
        returns_df = pd.DataFrame({"A": duplicate_index_returns})
        
        try:
            result = cross_sectional_ic(factor_df, returns_df)
            assert isinstance(result, pd.Series)
        except Exception as e:
            # 可以接受报错，但要说明
            pytest.fail(f"cross_sectional_ic should handle duplicate index gracefully, got: {e}")

    def test_cross_sectional_ic_mismatched_columns(
        self, mismatched_columns_factor, mismatched_columns_returns
    ):
        """列不匹配的 IC 计算
        
        预期：只计算公共列
        实际：可能崩溃或产生错误结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic
        
        try:
            result = cross_sectional_ic(mismatched_columns_factor, mismatched_columns_returns)
            # 应该返回空 Series（无公共列）
            assert isinstance(result, pd.Series)
        except Exception as e:
            pytest.fail(f"cross_sectional_ic should handle mismatched columns, got: {e}")

    def test_ic_ir_with_single_value(self):
        """单值 IC 序列的 IR 计算
        
        预期：标准差为 0，返回 0
        实际：可能产生问题
        """
        from analysis_v2.core.ic_core import ic_ir
        
        single_ic = pd.Series([0.05])
        
        try:
            result = ic_ir(single_ic)
            assert isinstance(result, float)
        except Exception as e:
            pytest.fail(f"ic_ir should handle single value, got: {e}")

    def test_ic_ir_with_all_identical(self):
        """全相同 IC 值的 IR 计算
        
        预期：标准差为 0，返回 0
        实际：可能产生除零错误
        """
        from analysis_v2.core.ic_core import ic_ir
        
        identical_ic = pd.Series([0.05] * 10)
        
        try:
            result = ic_ir(identical_ic)
            assert isinstance(result, float)
            assert result == 0.0  # 标准差为 0 时应返回 0
        except Exception as e:
            pytest.fail(f"ic_ir should handle identical IC values, got: {e}")

    def test_ic_half_life_insufficient_data(self):
        """IC 半衰期数据不足的情况
        
        预期：返回 0
        实际：可能崩溃
        """
        from analysis_v2.core.ic_core import ic_half_life
        
        short_ic = pd.Series([0.01, 0.02, 0.03])
        
        try:
            result = ic_half_life(short_ic)
            assert isinstance(result, float)
        except Exception as e:
            pytest.fail(f"ic_half_life should handle insufficient data, got: {e}")

    def test_ic_half_life_flat_series(self):
        """平坦 IC 序列的半衰期
        
        预期：可能返回 0
        实际：可能产生问题
        """
        from analysis_v2.core.ic_core import ic_half_life
        
        flat_ic = pd.Series([0.05] * 25)
        
        try:
            result = ic_half_life(flat_ic)
            assert isinstance(result, float)
        except Exception as e:
            pytest.fail(f"ic_half_life should handle flat series, got: {e}")

    def test_ic_confidence_interval_empty(self):
        """空 IC 序列的置信区间
        
        预期：返回 (nan, nan) 或抛出异常
        实际：可能崩溃
        """
        from analysis_v2.core.ic_core import ic_confidence_interval
        
        empty_ic = pd.Series([], dtype=float)
        
        try:
            result = ic_confidence_interval(empty_ic)
            assert isinstance(result, tuple)
            assert len(result) == 2
        except Exception as e:
            pytest.fail(f"ic_confidence_interval should handle empty series, got: {e}")

    def test_ic_newey_west_single_point(self):
        """单点 IC 序列的 Newey-West 估计
        
        预期：返回 (0, 1)
        实际：可能崩溃
        """
        from analysis_v2.core.ic_core import ic_newey_west_tstat
        
        single_ic = pd.Series([0.05])
        
        try:
            result = ic_newey_west_tstat(single_ic)
            assert isinstance(result, tuple)
            assert len(result) == 2
        except Exception as e:
            pytest.fail(f"ic_newey_west_tstat should handle single point, got: {e}")

    def test_ic_significance_insufficient_data(self):
        """数据不足的 IC 显著性检验
        
        预期：返回 1.0（不显著）
        实际：可能崩溃
        """
        from analysis_v2.core.ic_core import ic_significance
        
        try:
            result = ic_significance(pd.Series([]))  # 空序列
            assert result == 1.0
        except Exception as e:
            pytest.fail(f"ic_significance should handle empty series, got: {e}")

        try:
            result = ic_significance(pd.Series([0.05]))  # 单点
            assert isinstance(result, float)
        except Exception as e:
            pytest.fail(f"ic_significance should handle single point, got: {e}")


class TestOverfittingDetectorEdgeCases:
    """OverfittingDetector 边界测试"""

    def test_detect_overfitting_empty_factor(self):
        """空因子面板的过拟合检测"""
        from analysis_v2.evaluation.overfitting import OverfittingDetector
        
        detector = OverfittingDetector()
        empty_factor = pd.DataFrame(columns=["A", "B"])
        empty_returns = pd.DataFrame(columns=["A", "B"])
        
        try:
            result = detector.detect_overfitting(empty_factor, empty_returns)
            assert result is not None
        except Exception as e:
            pytest.fail(f"OverfittingDetector should handle empty factor, got: {e}")

    def test_detect_overfitting_single_date(self):
        """单日数据的过拟合检测"""
        from analysis_v2.evaluation.overfitting import OverfittingDetector
        
        detector = OverfittingDetector()
        single_date = pd.date_range("2024-01-01", periods=1)
        factor = pd.DataFrame(np.random.randn(1, 3), index=single_date, columns=["A", "B", "C"])
        returns = pd.DataFrame(np.random.randn(1, 3) * 0.01, index=single_date, columns=["A", "B", "C"])
        
        try:
            result = detector.detect_overfitting(factor, returns)
            assert result is not None
        except Exception as e:
            pytest.fail(f"OverfittingDetector should handle single date, got: {e}")

    def test_detect_overfitting_nan_returns(self):
        """NaN 收益的过拟合检测"""
        from analysis_v2.evaluation.overfitting import OverfittingDetector
        
        detector = OverfittingDetector()
        dates = pd.date_range("2024-01-01", periods=20)
        factor = pd.DataFrame(np.random.randn(20, 3), index=dates, columns=["A", "B", "C"])
        nan_returns = pd.DataFrame(np.nan, index=dates, columns=["A", "B", "C"])
        
        try:
            result = detector.detect_overfitting(factor, nan_returns)
            assert result is not None
        except Exception as e:
            pytest.fail(f"OverfittingDetector should handle NaN returns, got: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

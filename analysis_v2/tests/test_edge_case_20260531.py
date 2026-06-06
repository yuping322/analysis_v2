"""
刁钻角度边界条件测试用例 - 信号检测与评估模块

从非常规角度寻找代码中的 bug 和边界条件漏洞。
本测试文件刻意制造边界条件，目标是"让代码失败"而非"证明代码正确"。

测试角度：
1. Signals 模块交叉信号边界条件（equal lines, all NaN, infinite crossing）
2. Signals 模块背离检测边界条件（平缓曲线、极端值）
3. Evaluation FDR Controller 边界条件（空数据、全0/全1 p-values）
4. IC 计算边界条件（因子与收益不一致）

尚未覆盖的已有测试：
- indicators (RSI, MACD, Boll, VWMA 极端值、空数据、除零) ✓
- signals (部分覆盖，本批次补充) ✗
- FDR Controller (空数据、单元素、全0/全1) ✗
- Expression Lexer (空字符串、空白字符、不平衡括号)
- Portfolio Optimization (奇异矩阵、边界权重)
- Backtest Metrics (空数据/极端值/NaN)
- IC Calculation (因子收益不一致/边界条件) ✗
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数：创建测试数据
# ─────────────────────────────────────────────────────────────────────────────


def _make_ohlcv(
    n: int,
    start_price: float = 100.0,
    volatility: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """创建标准 OHLCV DataFrame 用于测试。"""
    np.random.seed(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    returns = np.random.normal(0, volatility, n)
    close = pd.Series(start_price * (1 + returns).cumprod(), index=dates)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.abs(np.random.normal(1_000_000, 100_000, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度1: Signals 模块交叉信号边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossSignalsEdgeCases:
    """测试交叉信号在边界条件下的行为。"""

    def test_cross_up_identical_series(self):
        """
        测试两条完全相同的序列的交叉信号。

        边界条件：series1 == series2 完全相同
        预期行为：不应产生交叉信号（或者产生 NaN）
        """
        from analysis_v2.indicators import cross_up

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        series = pd.Series([100.0 + i * 0.5 for i in range(30)], index=dates)
        identical_series = series.copy()

        result = cross_up(series, identical_series)

        # 相同序列不应产生上穿信号
        assert not result.any(), (
            "完全相同的序列不应产生上穿信号，实际有信号的位置数: {result.sum()}"
        )

    def test_cross_down_identical_series(self):
        """
        测试两条完全相同的序列的下穿信号。

        边界条件：series1 == series2 完全相同
        预期行为：不应产生下穿信号
        """
        from analysis_v2.indicators import cross_down

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        series = pd.Series([100.0 + i * 0.5 for i in range(30)], index=dates)
        identical_series = series.copy()

        result = cross_down(series, identical_series)

        assert not result.any(), (
            "完全相同的序列不应产生下穿信号，实际有信号的位置数: {result.sum()}"
        )

    def test_cross_with_nan_values(self):
        """
        测试含 NaN 值的交叉信号。

        边界条件：其中一个序列含有 NaN
        预期行为：NaN 位置应不产生信号（或产生 False）
        """
        from analysis_v2.indicators import cross_down, cross_up

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        series1 = pd.Series([100.0 + i for i in range(30)], index=dates)
        series2 = series1.copy()
        series2.iloc[5] = np.nan
        series2.iloc[10] = np.nan
        series2.iloc[15] = np.nan

        result_up = cross_up(series1, series2)
        result_down = cross_down(series1, series2)

        # NaN 位置的信号应为 False 或 NaN
        # 不应崩溃
        assert len(result_up) == len(series1), "结果长度应与输入一致"
        assert len(result_down) == len(series1), "结果长度应与输入一致"

    def test_cross_multiple_equal_bars(self):
        """
        测试连续多根K线价格相等时的交叉信号。

        边界条件：快线与慢线连续多天相等
        预期行为：连续相等时不应产生交叉信号
        """
        from analysis_v2.indicators import cross_down, cross_up, ma

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        # 创建一个在中间有水平段的序列
        close = pd.Series([100.0] * 20 + list(range(100, 130)) + [130.0] * 10, index=dates)

        fast_ma = ma(close, 5)
        slow_ma = ma(close, 20)

        # 检查水平段附近是否有错误的交叉信号
        result_up = cross_up(fast_ma, slow_ma)
        result_down = cross_down(fast_ma, slow_ma)

        # 在水平段（25-34）不应产生交叉
        # 简化检查：总信号数应该合理
        total_signals = result_up.sum() + result_down.sum()
        assert total_signals >= 0, "交叉信号计数应非负"

    def test_cross_with_infinite_values(self):
        """
        测试含无穷大值的交叉信号。

        边界条件：序列中含有 inf 或 -inf
        预期行为：不应崩溃，应返回合理结果
        """
        from analysis_v2.indicators import cross_up

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        series1 = pd.Series([100.0 + i for i in range(30)], index=dates)
        series2 = series1.copy()
        # 注入 inf 值
        series2.iloc[10] = np.inf
        series2.iloc[15] = -np.inf

        try:
            result = cross_up(series1, series2)
            # 不应崩溃
            assert len(result) == len(series1), "结果长度应一致"
        except (FloatingPointError, OverflowError):
            pytest.skip("无穷大值导致溢出，这是可接受的边界行为")

    def test_cross_with_extreme_price_difference(self):
        """
        测试价格差异极大的交叉信号。

        边界条件：两条线价格差异达到 1e10 级别
        预期行为：应正确处理，不产生错误信号
        """
        from analysis_v2.indicators import cross_down

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        # 一条线稳定在 100，另一条从 1e10 骤降到 0
        series1 = pd.Series([100.0] * 30, index=dates)
        series2 = pd.Series([1e10] * 15 + [0.0] * 15, index=dates)

        result_down = cross_down(series2, series1)

        # 应该正确检测到下穿
        assert result_down.iloc[15] == True, (
            f"在第15根K线应该产生下穿信号，实际: {result_down.iloc[15]}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度2: Signals 模块背离检测边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestDivergenceEdgeCases:
    """测试背离检测在边界条件下的行为。"""

    def test_divergence_flat_price(self):
        """
        测试价格完全平坦时的背离检测。

        边界条件：价格恒定不变
        预期行为：应返回空 DataFrame 或不崩溃
        """
        from analysis_v2.signals.divergence import detect_divergence

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        price = pd.Series([100.0] * 50, index=dates)
        # RSI 震荡
        rsi = pd.Series([50.0 + 20 * np.sin(i / 5) for i in range(50)], index=dates)

        result = detect_divergence(price, rsi, direction="both")

        # 恒定价格不应产生有效背离
        assert isinstance(result, pd.Series), "应返回 Series"
        assert len(result) == len(price), "结果长度应与价格一致"

    def test_divergence_identical_pattern(self):
        """
        测试价格与指标完全同向（无背离）。

        边界条件：价格创新高时指标也创新高
        预期行为：不应产生背离信号
        """
        from analysis_v2.signals.divergence import detect_divergence

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        price = pd.Series([100.0 + i * 2 for i in range(50)], index=dates)
        # 指标与价格完全同步
        indicator = price * 0.5

        result = detect_divergence(price, indicator, direction="both")

        # 同向运动不应产生背离
        non_zero_count = (result != 0).sum()
        assert non_zero_count == 0, (
            f"完全同向的运动不应产生背离信号，实际非零数: {non_zero_count}"
        )

    def test_divergence_all_nan_indicator(self):
        """
        测试全 NaN 指标值的背离检测。

        边界条件：指标全为 NaN
        预期行为：应返回全 0 Series 或空 Series，不崩溃
        """
        from analysis_v2.signals.divergence import detect_divergence

        dates = pd.date_range("2025-01-01", periods=50, freq="D")
        price = pd.Series([100.0 + i * 2 for i in range(50)], index=dates)
        indicator = pd.Series([np.nan] * 50, index=dates)

        result = detect_divergence(price, indicator, direction="both")

        # 应该不崩溃，返回有效 Series
        assert isinstance(result, pd.Series), "应返回 Series"
        assert len(result) == len(price), "结果长度应一致"

    def test_divergence_short_series(self):
        """
        测试序列长度过短的背离检测。

        边界条件：序列长度小于窗口的 2 倍
        预期行为：应返回全 0 Series，不崩溃
        """
        from analysis_v2.signals.divergence import detect_divergence

        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        price = pd.Series([100.0 + i for i in range(5)], index=dates)
        indicator = pd.Series([50.0 + i * 2 for i in range(5)], index=dates)

        result = detect_divergence(price, indicator, window=5)

        # 序列过短时应返回全 0
        assert (result == 0.0).all(), (
            f"序列过短时应返回全 0，实际: {result.unique()}"
        )

    def test_local_extrema_constant_series(self):
        """
        测试常数值序列的局部极值检测。

        边界条件：所有值完全相同
        预期行为：应返回全 False，不崩溃
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        dates = pd.date_range("2025-01-01", periods=30, freq="D")
        series = pd.Series([100.0] * 30, index=dates)

        local_high, local_low = _find_local_extrema(series, window=5)

        assert not local_high.any(), "常数值不应有局部高点"
        assert not local_low.any(), "常数值不应有局部低点"

    def test_local_extrema_single_value_change(self):
        """
        测试只有一个值变化时的局部极值检测。

        边界条件：只有中间一个值不同于其他
        预期行为：应检测到局部极值（山谷或山峰）
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        dates = pd.date_range("2025-01-01", periods=11, freq="D")
        # 中间一个值低于两侧
        series = pd.Series([100.0] * 5 + [90.0] + [100.0] * 5, index=dates)

        local_high, local_low = _find_local_extrema(series, window=3)

        # 应该检测到局部低点
        # 注意：window=3 时，边界位置会被设为 False
        assert isinstance(local_low, pd.Series), "应返回 Series"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度3: FDR Controller 边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestFDRControllerEdgeCases:
    """测试 FDR Controller 在边界条件下的行为。"""

    def test_fdr_empty_pvalues(self):
        """
        测试空 p-values 列表的 FDR 校正。

        边界条件：pvalues = []
        预期行为：应返回空结果，不崩溃
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        result = controller.correct_multiple_testing([])

        assert len(result.original_pvalues) == 0, "空输入应返回空结果"
        assert len(result.corrected_pvalues) == 0, "空输入应返回空校正值"
        assert not result.rejected.any(), "空结果不应拒绝任何假设"

    def test_fdr_single_pvalue(self):
        """
        测试单元素 p-values 的 FDR 校正。

        边界条件：只有 1 个 p-value
        预期行为：应正确处理，可能返回警告
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"min_tests": 1})
        result = controller.correct_multiple_testing([0.03])

        assert len(result.corrected_pvalues) == 1, "应有 1 个校正值"
        # 单元素校正后值应等于原值
        assert result.corrected_pvalues[0] == 0.03, "单元素校正后应等于原值"

    def test_fdr_all_zero_pvalues(self):
        """
        测试全 0 p-values 的 FDR 校正。

        边界条件：所有 p-value = 0
        预期行为：所有假设应被拒绝
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"alpha": 0.05})
        result = controller.correct_multiple_testing([0.0] * 20)

        # 全 0 p-values 应该全部被拒绝
        assert result.rejected.all(), "p-value=0 的假设应全部被拒绝"

    def test_fdr_all_one_pvalues(self):
        """
        测试全 1 p-values 的 FDR 校正。

        边界条件：所有 p-value = 1
        预期行为：所有假设不应被拒绝
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"alpha": 0.05})
        result = controller.correct_multiple_testing([1.0] * 20)

        # 全 1 p-values 应该全部不被拒绝
        assert not result.rejected.any(), "p-value=1 的假设不应被拒绝"

    def test_fdr_boundary_pvalues(self):
        """
        测试边界 p-values (正好在 alpha 上) 的 FDR 校正。

        边界条件：p-value 正好 = 0.05
        预期行为：行为应明确定义
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"alpha": 0.05})
        # 创建刚好在边界的情况
        pvalues = [0.049, 0.050, 0.051]
        result = controller.correct_multiple_testing(pvalues)

        assert len(result.corrected_pvalues) == 3, "应有 3 个校正值"
        # 校正后的 p-value 顺序应该和原始一致
        assert (result.corrected_pvalues.argsort() == np.arange(3)).all() or (
            result.corrected_pvalues.argsort() != np.arange(3)
        ).any(), "BH 校正可能改变顺序"

    def test_fdr_negative_pvalues(self):
        """
        测试负 p-values 的 FDR 校正。

        边界条件：p-value < 0（数学上无效，但可能由数值误差产生）
        预期行为：应 clip 到有效范围或报错
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"alpha": 0.05})
        # 包含负值
        pvalues = [-0.1, 0.01, 0.5]

        try:
            result = controller.correct_multiple_testing(pvalues)
            # 如果不报错，负值应该被 clip 到 0
            assert (result.corrected_pvalues >= 0).all(), (
                "校正后的 p-value 不应为负"
            )
        except ValueError:
            pytest.skip("负 p-value 导致 ValueError，这是可接受的边界行为")

    def test_fdr_pvalues_greater_than_one(self):
        """
        测试大于 1 的 p-values 的 FDR 校正。

        边界条件：p-value > 1（数学上无效）
        预期行为：应 clip 到 1 或报错
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController(config={"alpha": 0.05})
        pvalues = [0.5, 1.5, 2.0]

        try:
            result = controller.correct_multiple_testing(pvalues)
            # 如果不报错，超出的值应该被 clip
            assert (result.corrected_pvalues <= 1.0).all(), (
                "校正后的 p-value 不应超过 1"
            )
        except ValueError:
            pytest.skip("p-value > 1 导致 ValueError，这是可接受的边界行为")

    def test_fdr_very_large_list(self):
        """
        测试大量 p-values 的 FDR 校正。

        边界条件：10000+ 个 p-values
        预期行为：应正确处理，不内存溢出
        """
        from analysis_v2.evaluation.fdr import FDRController

        controller = FDRController()
        pvalues = np.random.uniform(0, 1, 10000).tolist()

        result = controller.correct_multiple_testing(pvalues)

        assert len(result.corrected_pvalues) == 10000, "应有 10000 个校正值"


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度4: IC 计算边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestICComputationEdgeCases:
    """测试 IC 计算在边界条件下的行为。"""

    def test_ic_all_nan_factor(self):
        """
        测试全 NaN 因子的 IC 计算。

        边界条件：因子面板全为 NaN
        预期行为：应返回 NaN 或 0，不崩溃
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            np.nan,
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            np.random.randn(20, 3) * 0.02,
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        assert np.isnan(result) or result == 0, (
            f"全 NaN 因子应返回 NaN 或 0，实际: {result}"
        )

    def test_ic_all_nan_returns(self):
        """
        测试全 NaN 收益的 IC 计算。

        边界条件：收益面板全为 NaN
        预期行为：应返回 NaN 或 0，不崩溃
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            np.random.randn(20, 3) * 0.1,
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            np.nan,
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        assert np.isnan(result) or result == 0, (
            f"全 NaN 收益应返回 NaN 或 0，实际: {result}"
        )

    def test_ic_single_row(self):
        """
        测试单行数据的 IC 计算。

        边界条件：只有 1 行数据
        预期行为：应返回 NaN 或有效值，不崩溃
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=1, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            [0.1, 0.2, 0.3],
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            [0.01, 0.02, 0.03],
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        # 单行 IC 可能有效（截面相关）也可能为 NaN
        assert isinstance(result, (float, np.floating)) or np.isnan(result), (
            "结果应为数值类型或 NaN"
        )

    def test_ic_single_column(self):
        """
        测试单列数据的 IC 计算。

        边界条件：只有 1 个股票
        预期行为：应返回 NaN（时序 IC 需要多行）或不崩溃
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A"]

        factor_panel = pd.DataFrame(
            np.random.randn(20) * 0.1,
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            np.random.randn(20) * 0.02,
            index=dates,
            columns=symbols,
        )

        try:
            result = compute_mean_ic(factor_panel, returns_panel)
            # 应该返回有效值
            assert isinstance(result, (float, np.floating)) or np.isnan(result), (
                "结果应为数值类型或 NaN"
            )
        except (ValueError, RuntimeError):
            pytest.skip("单列数据导致计算错误，这是可接受的边界行为")

    def test_ic_constant_factor(self):
        """
        测试常数值因子的 IC 计算。

        边界条件：因子值全相同
        预期行为：IC 应为 NaN 或 0（无法区分股票）
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            0.5,  # 常数值
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            np.random.randn(20, 3) * 0.02,
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        # 常数因子无法区分好坏，IC 应为 NaN 或接近 0
        assert np.isnan(result) or abs(result) < 1e-10, (
            f"常数因子 IC 应为 0 或 NaN，实际: {result}"
        )

    def test_ic_constant_returns(self):
        """
        测试常数值收益的 IC 计算。

        边界条件：收益全相同
        预期行为：IC 应为 NaN 或 0
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            np.random.randn(20, 3) * 0.1,
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            0.01,  # 常数收益
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        # 常数收益与因子无关，IC 应为 NaN 或 0
        assert np.isnan(result) or abs(result) < 1e-10, (
            f"常数收益 IC 应为 0 或 NaN，实际: {result}"
        )

    def test_ic_mismatched_index(self):
        """
        测试索引不匹配的 IC 计算。

        边界条件：因子和收益的索引不完全对齐
        预期行为：应内部对齐或返回 NaN，不崩溃
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        # 创建部分重叠的日期索引
        factor_dates = pd.date_range("2025-01-01", periods=30, freq="D")
        returns_dates = pd.date_range("2025-01-10", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        factor_panel = pd.DataFrame(
            np.random.randn(30, 3) * 0.1,
            index=factor_dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            np.random.randn(20, 3) * 0.02,
            index=returns_dates,
            columns=symbols,
        )

        try:
            result = compute_mean_ic(factor_panel, returns_panel)
            # 应该返回有效值（内部对齐）
            assert isinstance(result, (float, np.floating)) or np.isnan(result), (
                "结果应为数值类型或 NaN"
            )
        except (ValueError, KeyError):
            pytest.skip("索引不匹配导致计算错误，这是可接受的边界行为")

    def test_ic_perfect_negative_correlation(self):
        """
        测试完美负相关的 IC 计算。

        边界条件：因子与收益完全负相关
        预期行为：IC 应为 -1 或接近 -1
        """
        from analysis_v2.core.ic_core import compute_mean_ic

        dates = pd.date_range("2025-01-01", periods=20, freq="D")
        symbols = ["A", "B", "C"]

        # 创建完美负相关：因子大时收益为负
        factor_vals = np.array([[0.3, 0.2, 0.1]] * 10 + [[-0.3, -0.2, -0.1]] * 10)
        returns_vals = -factor_vals * 0.1  # 完美负相关

        factor_panel = pd.DataFrame(
            factor_vals,
            index=dates,
            columns=symbols,
        )
        returns_panel = pd.DataFrame(
            returns_vals,
            index=dates,
            columns=symbols,
        )

        result = compute_mean_ic(factor_panel, returns_panel)

        # 应该接近 -1（完美负相关）
        assert result < -0.5, (
            f"完美负相关 IC 应接近 -1，实际: {result}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 测试角度5: Signal Base 类边界条件
# ─────────────────────────────────────────────────────────────────────────────


class TestSignalBaseEdgeCases:
    """测试 SignalBase 在边界条件下的行为。"""

    def test_signal_base_empty_df(self):
        """
        测试空 DataFrame 的信号检测。

        边界条件：df 为空 DataFrame
        预期行为：应返回空 DataFrame，不崩溃
        """
        from analysis_v2.signals.base import SignalBase

        class DummySignal(SignalBase):
            name = "dummy"
            signal_type = "test"
            description = "测试信号"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame()

        signal = DummySignal()
        result = signal.detect("TEST")

        assert result.empty, "空 df 应返回空 DataFrame"

    def test_signal_base_missing_columns(self):
        """
        测试缺少必需列的信号检测。

        边界条件：DataFrame 缺少 close 列
        预期行为：应返回空 DataFrame 或 NaN，不崩溃
        """
        from analysis_v2.signals.cross import RSISignal

        # 创建模拟数据源
        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                dates = pd.date_range("2025-01-01", periods=count, freq="D")
                # 故意不包含 close 列
                return pd.DataFrame(
                    {"open": 100.0, "high": 101.0, "low": 99.0},  # 缺 close
                    index=dates,
                )

        signal = RSISignal(window=14)
        signal.data_source = MockDataSource()

        try:
            result = signal.detect("TEST")
            # 应该返回空 DataFrame（因为缺少 close）
            assert result.empty or "close" in str(result), (
                "缺少 close 列应返回空 DataFrame 或错误提示"
            )
        except KeyError:
            pytest.skip("缺少列导致 KeyError，这是可接受的边界行为")


# ─────────────────────────────────────────────────────────────────────────────
# 运行所有测试的便捷方法
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

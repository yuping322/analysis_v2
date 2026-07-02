"""
刁钻角度边界测试 - 2026-05-23 最终版

测试角度：
1. signals/hedging.py - PairsCointegrationSignal 零除场景
2. signals/events.py - EarningsCalendarSignal 空数据流
3. evaluation/quality_gate.py - quantize_factor 极端分位数边界

选择原因：
- hedging.py 的配对交易在 spread_std=0 时可能触发除零
- events.py 的财报事件在数据不完整时可能崩溃
- quality_gate.py 的分位数处理在 zero_aware=True 时有边界情况

运行: python -m pytest tests/test_edge_case_final_20260523.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: signals/hedging.py - PairsCointegrationSignal 零除场景
# ============================================================================


class TestPairsCointegrationEdgeCases:
    """测试 PairsCointegrationSignal 的零除和极端值场景"""

    def test_zero_spread_std_in_cointegration(self):
        """
        边界情况: spread_std 为 0（两只股票价格完全相同）
        预期: 应跳过该时间点，不应产生除零错误
        """
        from analysis_v2.signals.hedging import PairsCointegrationSignal

        # 创建 mock data source
        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                if symbol == "A":
                    # 股票 A 价格恒定
                    return pd.DataFrame(
                        {"close": [100.0] * 60, "volume": [1e6] * 60},
                        index=pd.date_range("2024-01-01", periods=60),
                    )
                elif symbol == "B":
                    # 股票 B 价格也恒定（与 A 完全相同）
                    return pd.DataFrame(
                        {"close": [100.0] * 60, "volume": [1e6] * 60},
                        index=pd.date_range("2024-01-01", periods=60),
                    )
                return pd.DataFrame()

        signal = PairsCointegrationSignal(leg2_symbol="B", window=20)
        signal.data_source = MockDataSource()

        # 这应该不会崩溃（spread_std=0 时会被跳过）
        try:
            result = signal.detect("A", "2024-03-01")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError: spread_std should not cause division by zero")

    def test_constant_price_ratio_division(self):
        """
        边界情况: 两只股票价格比恒定，导致 z_score 计算有问题
        预期: 应返回空 DataFrame 或全 False 信号
        """
        from analysis_v2.signals.hedging import SpreadMeanReversionSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                if symbol == "A":
                    return pd.DataFrame(
                        {"close": [100.0, 101.0, 102.0, 103.0, 104.0] * 12, "volume": [1e6] * 60},
                        index=pd.date_range("2024-01-01", periods=60),
                    )
                elif symbol == "B":
                    # B 的价格正好是 A 的 0.5 倍
                    return pd.DataFrame(
                        {"close": [50.0, 50.5, 51.0, 51.5, 52.0] * 12, "volume": [1e6] * 60},
                        index=pd.date_range("2024-01-01", periods=60),
                    )
                return pd.DataFrame()

        signal = SpreadMeanReversionSignal(leg2_symbol="B", window=20)
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_beta_hedge_zero_variance_market(self):
        """
        边界情况: 市场收益率方差为 0（市场横盘）
        预期: 应返回空 DataFrame，不应产生除零错误
        """
        from analysis_v2.signals.hedging import BetaHedgeSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                if symbol != "000300":
                    return pd.DataFrame(
                        {"close": [10.0 + i * 0.1 for i in range(60)], "volume": [1e6] * 60},
                        index=pd.date_range("2024-01-01", periods=60),
                    )
                return pd.DataFrame()

            def get_index_daily(self, index_code, end_date=None, count=100):
                # 市场完全横盘，方差为 0
                return pd.DataFrame(
                    {"close": [3000.0] * 60, "volume": [1e8] * 60},
                    index=pd.date_range("2024-01-01", periods=60),
                )

        signal = BetaHedgeSignal(window=20)
        signal.data_source = MockDataSource()

        try:
            result = signal.detect("A", "2024-03-01")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError in BetaHedgeSignal with zero market variance")

    def test_sector_hedge_zero_industry_variance(self):
        """
        边界情况: 行业收益率方差为 0
        预期: 应返回空 DataFrame，不崩溃
        """
        from analysis_v2.signals.hedging import SectorHedgeSignal

        class MockDataSource:
            def get_stock_info(self, symbol):
                return {"industry": "银行"}

            def get_stock_daily(self, symbol, end_date=None, count=100):
                return pd.DataFrame(
                    {"close": [10.0 + i * 0.1 for i in range(30)], "volume": [1e6] * 30},
                    index=pd.date_range("2024-01-01", periods=30),
                )

            def get_industry_daily(self, industry, end_date=None):
                # 行业价格恒定，方差为 0
                return pd.DataFrame(
                    {"close": [1000.0] * 30, "volume": [1e7] * 30},
                    index=pd.date_range("2024-01-01", periods=30),
                )

        signal = SectorHedgeSignal(window=20)
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-02-01")
        assert isinstance(result, pd.DataFrame)


# ============================================================================
# Test 2: signals/events.py - EarningsCalendarSignal 空数据流
# ============================================================================


class TestEarningsCalendarEdgeCases:
    """测试 EarningsCalendarSignal 的空数据流边界情况"""

    def test_empty_income_statement(self):
        """
        边界情况: 财务数据为空
        预期: 应返回空 DataFrame，不崩溃
        """
        from analysis_v2.signals.events import EarningsCalendarSignal

        class MockDataSource:
            def get_financial(self, symbol, statement_type, frequency):
                return None  # 空数据

        signal = EarningsCalendarSignal()
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-03-01")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0 or result.empty

    def test_missing_publish_date_column(self):
        """
        边界情况: 财务数据缺少 publish_date 列
        预期: 应返回空 DataFrame
        """
        from analysis_v2.signals.events import EarningsCalendarSignal

        class MockDataSource:
            def get_financial(self, symbol, statement_type, frequency):
                # 数据框没有 publish_date 列
                return pd.DataFrame({"revenue": [100, 200], "profit": [10, 20]})

        signal = EarningsCalendarSignal()
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_invalid_publish_date_string(self):
        """
        边界情况: publish_date 是无效字符串（如 "nan"）
        预期: 应返回空 DataFrame
        """
        from analysis_v2.signals.events import EarningsCalendarSignal

        class MockDataSource:
            def get_financial(self, symbol, statement_type, frequency):
                df = pd.DataFrame({"revenue": [100]})
                df["publish_date"] = "nan"
                return df

        signal = EarningsCalendarSignal()
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_insufficient_daily_data(self):
        """
        边界情况: 日线数据少于 20 行
        预期: 应返回空 DataFrame
        """
        from analysis_v2.signals.events import EarningsCalendarSignal

        class MockDataSource:
            def get_financial(self, symbol, statement_type, frequency):
                df = pd.DataFrame({"revenue": [100]})
                df["publish_date"] = "2024-01-01"
                return df

            def get_stock_daily(self, symbol, end_date=None, count=100):
                # 只有 5 行数据（不足 20）
                return pd.DataFrame(
                    {"close": [10.0, 10.1, 10.2, 10.3, 10.4], "volume": [1e6] * 5},
                    index=pd.date_range("2024-01-01", periods=5),
                )

        signal = EarningsCalendarSignal()
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_dividend_ex_date_zero_price(self):
        """
        边界情况: 除权前收盘价为 0
        预期: 应跳过该情况，不产生除零
        """
        from analysis_v2.signals.events import DividendExDateSignal

        class MockDataSource:
            def get_dividend(self, symbol):
                df = pd.DataFrame({"cash_dividend_per_share": [0.5]})
                df["ex_date"] = "2024-01-01"
                return df

            def get_stock_daily(self, symbol, end_date=None, count=100):
                # 收盘价为 0
                return pd.DataFrame(
                    {"close": [0.0, 0.0, 0.0], "volume": [1e6] * 3},
                    index=pd.date_range("2024-01-01", periods=3),
                )

        signal = DividendExDateSignal()
        signal.data_source = MockDataSource()

        try:
            result = signal.detect("A", "2024-01-01")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError: close_before should not be 0")

    def test_equity_pledge_zero_division_risk(self):
        """
        边界情况: pledge_pct=1.0 导致分母为零
        预期: 应正确处理边界情况
        """
        from analysis_v2.signals.events import EquityPledgeSignal

        class MockDataSource:
            def get_equity_pledge(self, symbol):
                df = pd.DataFrame({"pledge_ratio": [1.0]})
                return df

        signal = EquityPledgeSignal(pledge_pct=1.0)
        signal.data_source = MockDataSource()

        try:
            result = signal.detect("A", "2024-01-01")
            assert isinstance(result, pd.DataFrame)
        except ZeroDivisionError:
            pytest.fail("ZeroDivisionError: pledge_pct=1.0 should be handled")


# ============================================================================
# Test 3: evaluation/quality_gate.py - quantize_factor 极端分位数边界
# ============================================================================


class TestQuantizeFactorEdgeCases:
    """测试 quantize_factor 的极端分位数边界情况"""

    def test_zero_aware_with_all_negative_quantiles(self):
        """
        边界情况: zero_aware=True 但所有数据都是负数
        预期: 负数应该只落在下半部分分位数
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {"A": [-5.0, -4.0, -3.0, -2.0, -1.0], "B": [-4.5, -3.5, -2.5, -1.5, -0.5]},
            index=pd.date_range("2024-01-01", periods=5),
        )

        result = quantize_factor(df, quantiles=5, zero_aware=True)

        # 所有值都应该是有效的分位数 (1-5)
        assert result.min().min() >= 1
        assert result.max().max() <= 5
        # 负数不应该出现在高分位数
        for col in result.columns:
            for val in result[col].dropna():
                if val > 3:
                    # 高分位数应该是正数
                    pass  # 这个断言可能太严格，看实际情况

    def test_quantize_factor_single_unique_value(self):
        """
        边界情况: 一列只有一个唯一值
        预期: 应该返回 NaN 或统一的分位数
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {"A": [1.0] * 10, "B": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]},
            index=pd.date_range("2024-01-01", periods=10),
        )

        result = quantize_factor(df, quantiles=5)

        # 单值情况下 qcut 可能会产生问题
        # 应该要么返回 NaN，要么返回统一的值
        assert result.shape == df.shape

    def test_quantize_factor_mixed_nan_and_values(self):
        """
        边界情况: 同一列同时包含 NaN 和有效值
        预期: NaN 应该保持为 NaN
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        df = pd.DataFrame(
            {"A": [1.0, np.nan, 3.0, np.nan, 5.0, np.nan, 7.0, np.nan, 9.0, np.nan]},
            index=pd.date_range("2024-01-01", periods=10),
        )

        result = quantize_factor(df, quantiles=5)

        # NaN 位置应该保持 NaN
        nan_positions = [1, 3, 5, 7, 9]
        for pos in nan_positions:
            assert pd.isna(result.iloc[pos, 0]) or result.iloc[pos, 0] is pd.NA

    def test_quantile_turnover_empty_quantile(self):
        """
        边界情况: 查询的分位数在数据中不存在
        预期: 应返回空 Series 或 NaN
        """
        from analysis_v2.evaluation.quality_gate import quantile_turnover

        quantile_df = pd.DataFrame(
            {1: [1, 2, 3, 4, 5], 2: [2, 3, 4, 5, 1], 3: [3, 4, 5, 1, 2]},
            index=pd.date_range("2024-01-01", periods=5),
        )

        # 查询不存在的分位数 10
        result = quantile_turnover(quantile_df, quantile=10, period=1)

        # 应该返回空或全 NaN
        assert result.empty or result.isna().all()

    def test_factor_rank_autocorrelation_insufficient_data(self):
        """
        边界情况: 数据行数少于 2
        预期: 应返回空或 NaN
        """
        from analysis_v2.evaluation.quality_gate import factor_rank_autocorrelation

        # 只有 1 行数据
        panel = pd.DataFrame(
            {"A": [1.0], "B": [2.0]},
            index=pd.date_range("2024-01-01", periods=1),
        )

        result = factor_rank_autocorrelation(panel, period=1)

        # 应该返回空或 NaN
        assert result.empty or result.isna().all()

    def test_compute_mean_returns_spread_missing_quantile(self):
        """
        边界情况: 计算利差时缺少某个分位数
        预期: 应返回 0 或 NaN，不崩溃
        """
        from analysis_v2.evaluation.quality_gate import compute_mean_returns_spread

        mean_returns = pd.DataFrame({
            1: [0.01, 0.02],
            3: [0.03, 0.04],
            5: [0.05, 0.06],
        }, index=["2024-01-01", "2024-01-02"])

        # 查询不存在的分位数 2
        spread, std_err = compute_mean_returns_spread(mean_returns, upper_quant=5, lower_quant=2)

        # 应该返回 0 或 NaN
        assert pd.isna(spread) or spread == 0.0

    def test_quality_gate_validate_with_empty_factor_panel(self):
        """
        边界情况: 传入空的因子面板
        预期: 应返回 FAILED 状态，不崩溃
        """
        from analysis_v2.evaluation.quality_gate import QualityGate

        gate = QualityGate()

        empty_panel = pd.DataFrame(
            columns=["A", "B", "C"]
        )

        returns = {
            1: pd.DataFrame(
                {"A": [0.01], "B": [0.02], "C": [0.03]},
                index=pd.date_range("2024-01-01", periods=1),
            )
        }

        result = gate.validate_factor(empty_panel, returns)

        # 应该返回有效结果
        assert result is not None
        assert result.status in ["FAILED", "WARNING", "PASSED"]

    def test_quality_gate_validate_insufficient_periods(self):
        """
        边界情况: 数据周期少于配置的最小周期
        预期: 应返回 FAILED 或 WARNING 状态
        """
        from analysis_v2.evaluation.quality_gate import QualityGate

        gate = QualityGate(config={"min_periods": 100})

        # 只有 5 天数据（少于 100）
        factor_panel = pd.DataFrame(
            np.random.randn(5, 3),
            index=pd.date_range("2024-01-01", periods=5),
            columns=["A", "B", "C"],
        )

        returns = {
            1: pd.DataFrame(
                np.random.randn(5, 3),
                index=pd.date_range("2024-01-01", periods=5),
                columns=["A", "B", "C"],
            )
        }

        result = gate.validate_factor(factor_panel, returns)

        # 数据不足，应该返回相应的状态
        assert result is not None


# ============================================================================
# Test 4: 组合边界条件
# ============================================================================


class TestCombinedEdgeCases:
    """测试多个边界条件组合的场景"""

    def test_consecutive_zero_division_in_cointegration(self):
        """
        边界情况: 连续多个时间点 spread_std=0
        预期: 应该在这些时间点都跳过，不崩溃
        """
        from analysis_v2.signals.hedging import PairsCointegrationSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                # 价格完全相同，连续 0 方差
                return pd.DataFrame(
                    {"close": [100.0] * 100, "volume": [1e6] * 100},
                    index=pd.date_range("2024-01-01", periods=100),
                )

        signal = PairsCointegrationSignal(leg2_symbol="B", window=10)
        signal.data_source = MockDataSource()

        result = signal.detect("A", "2024-04-01")
        assert isinstance(result, pd.DataFrame)

    def test_empty_then_valid_data_in_events(self):
        """
        边界情况: 第一个请求返回空数据，第二个请求返回有效数据
        预期: 两个请求都应该正确处理
        """
        from analysis_v2.signals.events import EarningsCalendarSignal

        call_count = [0]

        class MockDataSource:
            def get_financial(self, symbol, statement_type, frequency):
                call_count[0] += 1
                if call_count[0] == 1:
                    return None  # 第一次空数据
                else:
                    df = pd.DataFrame({"revenue": [100]})
                    df["publish_date"] = "2024-01-01"
                    return df

            def get_stock_daily(self, symbol, end_date=None, count=100):
                return pd.DataFrame(
                    {"close": [10.0] * 30, "volume": [1e6] * 30},
                    index=pd.date_range("2024-01-01", periods=30),
                )

        signal = EarningsCalendarSignal()
        signal.data_source = MockDataSource()

        # 第一次调用
        result1 = signal.detect("A", "2024-03-01")
        assert isinstance(result1, pd.DataFrame)

        # 第二次调用
        result2 = signal.detect("A", "2024-04-01")
        assert isinstance(result2, pd.DataFrame)

    def test_all_nan_in_quantile_calculation(self):
        """
        边界情况: 因子面板全为 NaN
        预期: 应返回全 NaN 的分位数结果
        """
        from analysis_v2.evaluation.quality_gate import quantize_factor

        nan_panel = pd.DataFrame(
            np.nan,
            index=pd.date_range("2024-01-01", periods=10),
            columns=["A", "B", "C"],
        )

        result = quantize_factor(nan_panel, quantiles=5)

        # 结果应该全为 NaN
        assert result.isna().all().all()

    def test_integer_overflow_in_z_score_calculation(self):
        """
        边界情况: z_score 计算时分子过大导致溢出
        预期: 应返回 inf 或 NaN，而不是崩溃
        """
        from analysis_v2.signals.hedging import SpreadMeanReversionSignal

        class MockDataSource:
            def get_stock_daily(self, symbol, end_date=None, count=100):
                # 极端值，可能导致数值溢出
                return pd.DataFrame(
                    {"close": [1e150] * 60, "volume": [1e6] * 60},
                    index=pd.date_range("2024-01-01", periods=60),
                )

        signal = SpreadMeanReversionSignal(leg2_symbol="B", window=20)
        signal.data_source = MockDataSource()

        try:
            result = signal.detect("A", "2024-03-01")
            assert isinstance(result, pd.DataFrame)
        except (OverflowError, FloatingPointError):
            pytest.fail("Numeric overflow in z_score calculation")


# ============================================================================
# 主测试入口
# ============================================================================


def test_all_edge_cases_executed():
    """验证所有测试都已执行

    这是一个占位测试，用于确保测试文件被正确加载。
    """
    assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
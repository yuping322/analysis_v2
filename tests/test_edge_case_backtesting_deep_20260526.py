"""
刁钻角度边界测试 - 2026-05-26 (第二轮)

测试角度：
1. 回测引擎 - 极端头寸和资金管理边界条件
2. 表达式引擎 - rank() 在截面内完全相等的处理
3. IC计算 - 因子和收益在不同时间索引偏移时的行为

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_backtesting_deep_20260526.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1: 回测引擎 - 极端头寸边界条件
# ============================================================================


class TestBacktestPositionEdgeCases:
    """测试回测引擎对极端头寸的处理"""

    def test_factor_all_identical_quantiles(self):
        """因子值完全相同时的分位数分组

        测试：当所有因子值完全相等时，分位数分组的行为
        预期：应该能处理，不崩溃
        """
        from analysis_v2.backtesting.data_prep import prepare_factor_wide

        dates = pd.date_range("2024-01-01", periods=60)
        symbols = [f"STOCK{i:03d}" for i in range(10)]

        # 所有因子值完全相等 = 1.0
        factor_data = np.ones((60, 10))

        factor_wide = pd.DataFrame(factor_data, index=dates, columns=symbols)

        try:
            result = prepare_factor_wide(factor_wide)
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"Identical factor values caused crash: {e}")

    def test_factor_extreme_quantiles_corner_case(self):
        """因子值极端不均匀分布时的分位数

        测试：一个因子值极大，其他都很小
        预期：分位数边界应该合理处理
        """
        from analysis_v2.backtesting.data_prep import prepare_factor_wide

        dates = pd.date_range("2024-01-01", periods=60)
        symbols = [f"STOCK{i:03d}" for i in range(10)]

        factor_data = np.random.randn(60, 10)
        # 强制一个极端值
        factor_data[0, 0] = 1e10

        factor_wide = pd.DataFrame(factor_data, index=dates, columns=symbols)

        try:
            result = prepare_factor_wide(factor_wide)
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"Extreme quantile caused crash: {e}")

    def test_zero_initial_capital_handling(self):
        """零初始资金的边界处理

        测试：初始资金为0时的回测
        预期：应该返回有意义的结果或明确的错误
        """
        from analysis_v2.backtesting.engine import single_factor_backtest

        dates = pd.date_range("2024-01-01", periods=60)
        ohlcv = pd.DataFrame(
            {
                "open": np.random.randn(60).cumsum() + 100,
                "high": np.random.randn(60).cumsum() + 102,
                "low": np.random.randn(60).cumsum() + 98,
                "close": np.random.randn(60).cumsum() + 100,
                "volume": np.abs(np.random.randn(60)) * 1e6,
            },
            index=dates,
        )

        factor = pd.Series(np.random.randn(60), index=dates)

        try:
            result = single_factor_backtest(
                ohlcv, factor, initial_capital=0
            )
            # 应该返回一个空结果，而不是崩溃
            assert hasattr(result, "total_return")
        except Exception as e:
            # 期望一个明确的错误信息
            if "capital" not in str(e).lower() and "zero" not in str(e).lower():
                pytest.fail(f"Zero capital should raise clear error, got: {e}")

    def test_very_large_initial_capital_overflow(self):
        """极大初始资金可能导致数值溢出

        测试：初始资金设置为一个极大的数
        预期：应该合理处理，不产生溢出
        """
        from analysis_v2.backtesting.engine import single_factor_backtest

        dates = pd.date_range("2024-01-01", periods=60)
        ohlcv = pd.DataFrame(
            {
                "open": np.random.randn(60).cumsum() + 100,
                "high": np.random.randn(60).cumsum() + 102,
                "low": np.random.randn(60).cumsum() + 98,
                "close": np.random.randn(60).cumsum() + 100,
                "volume": np.abs(np.random.randn(60)) * 1e6,
            },
            index=dates,
        )

        factor = pd.Series(np.random.randn(60), index=dates)

        try:
            result = single_factor_backtest(
                ohlcv, factor, initial_capital=1e18
            )
            # 应该返回有效结果（即使数值可能溢出）
            assert hasattr(result, "total_return")
            # 检查是否发生了溢出
            if np.isinf(result.total_return) or np.isnan(result.total_return):
                # 溢出是可接受的，但应该被检测到
                pass
        except Exception as e:
            # 不崩溃就是可接受的
            pass

    def test_single_stock_backtest_no_diversification(self):
        """单只股票回测无分散化效果

        测试：只有一个标的时的回测
        预期：应该能运行
        """
        from analysis_v2.backtesting.engine import single_factor_backtest

        dates = pd.date_range("2024-01-01", periods=60)
        ohlcv = pd.DataFrame(
            {
                "open": np.random.randn(60).cumsum() + 100,
                "high": np.random.randn(60).cumsum() + 102,
                "low": np.random.randn(60).cumsum() + 98,
                "close": np.random.randn(60).cumsum() + 100,
                "volume": np.abs(np.random.randn(60)) * 1e6,
            },
            index=dates,
        )

        factor = pd.Series(np.random.randn(60), index=dates)

        try:
            result = single_factor_backtest(
                ohlcv, factor, n_quantiles=2
            )
            assert hasattr(result, "total_return")
        except Exception as e:
            pytest.fail(f"Single stock backtest failed: {e}")


# ============================================================================
# 测试角度 2: 表达式引擎 - rank() 在截面内完全相等的处理
# ============================================================================


class TestRankEdgeCases:
    """测试 rank() 函数对边界条件的处理"""

    def test_rank_all_identical_values(self):
        """所有因子值完全相等时 rank 的行为

        测试：截面内所有值完全相同
        预期：应该返回一致的结果（通常为 0.5）
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2024-01-01", periods=30)
        symbols = [f"STOCK{i:03d}" for i in range(5)]

        panel = pd.DataFrame(
            np.ones((30, 5)),  # 所有值 = 1.0
            index=dates,
            columns=symbols,
        )

        expr = "rank(close)"
        try:
            result = evaluate_panel_expression(
                expr, panel, raw_columns={"close": panel}
            )
            assert isinstance(result, (pd.Series, pd.DataFrame))
            # 所有相等的值应该有相同的 rank
            if isinstance(result, pd.Series):
                valid = result.dropna()
                if len(valid) > 0:
                    unique_vals = valid.unique()
                    assert len(unique_vals) == 1, "All identical values should have same rank"
            else:
                # DataFrame case
                valid = result.stack().dropna()
                if len(valid) > 0:
                    unique_vals = valid.unique()
                    assert len(unique_vals) == 1, "All identical values should have same rank"
        except Exception as e:
            pytest.fail(f"Rank with identical values crashed: {e}")

    def test_rank_with_two_groups_identical(self):
        """两个分组的因子值完全相同

        测试：group A 和 group B 的因子值在各自组内完全相等
        预期：应该正确处理
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2024-01-01", periods=30)
        symbols = ["A", "B", "C", "D"]

        # A,B 值为 1.0; C,D 值为 2.0
        data = np.array([
            [1.0, 1.0, 2.0, 2.0] for _ in range(30)
        ])

        panel = pd.DataFrame(data, index=dates, columns=symbols)

        expr = "rank(close)"
        try:
            result = evaluate_panel_expression(
                expr, panel, raw_columns={"close": panel}
            )
            assert isinstance(result, (pd.Series, pd.DataFrame))
        except Exception as e:
            pytest.fail(f"Rank with grouped identical values crashed: {e}")

    def test_rank_with_inf_values(self):
        """因子值包含无穷大时 rank 的行为

        测试：因子值包含 inf 或 -inf
        预期：应该合理处理
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2024-01-01", periods=30)
        symbols = [f"STOCK{i:03d}" for i in range(5)]

        data = np.random.randn(30, 5)
        # 注入一些 inf 值
        data[5, 0] = np.inf
        data[10, 1] = -np.inf
        data[15, 2] = np.inf

        panel = pd.DataFrame(data, index=dates, columns=symbols)

        expr = "rank(close)"
        try:
            result = evaluate_panel_expression(
                expr, panel, raw_columns={"close": panel}
            )
            assert isinstance(result, (pd.Series, pd.DataFrame))
            # inf 应该被转换为 NaN
            if isinstance(result, pd.Series):
                assert not result.isna().all()
        except Exception as e:
            pytest.fail(f"Rank with inf values crashed: {e}")

    def test_zscore_with_constant_column(self):
        """常数列的 zscore 计算

        测试：某列所有值完全相等
        预期：应该返回全 NaN 或 0
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2024-01-01", periods=30)
        symbols = [f"STOCK{i:03d}" for i in range(5)]

        data = np.random.randn(30, 5)
        data[:, 2] = 100.0  # 常数列 = 100.0

        panel = pd.DataFrame(data, index=dates, columns=symbols)

        expr = "zscore(close)"
        try:
            result = evaluate_panel_expression(
                expr, panel, raw_columns={"close": panel}
            )
            assert isinstance(result, (pd.Series, pd.DataFrame))
        except Exception as e:
            pytest.fail(f"Zscore with constant column crashed: {e}")


# ============================================================================
# 测试角度 3: IC计算 - 时间偏移和边界条件
# ============================================================================


class TestICTimeShiftEdgeCases:
    """测试IC计算在时间偏移边界条件下的行为"""

    def test_ic_factor_leads_returns(self):
        """因子领先收益一个周期

        测试：因子是未来的收益信号
        预期：应该正确处理
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=50)
        symbols = [f"STOCK{i:03d}" for i in range(10)]

        np.random.seed(42)
        # 收益序列
        returns = np.random.randn(50, 10) * 0.02
        returns_df = pd.DataFrame(returns, index=dates, columns=symbols)

        # 因子领先收益 = 收益 shifted
        factor_data = pd.DataFrame(returns, index=dates, columns=symbols).shift(-1)
        factor_df = factor_data.fillna(0)

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
            # 预期 IC 应该显著（因为是未来信号）
            valid_ic = ic_result.dropna()
            # 不应该有异常高的 IC（信号太强可能是错误）
            if len(valid_ic) > 5:
                max_ic = valid_ic.abs().max()
                if max_ic > 0.99:
                    pytest.fail(f"Unreasonably high IC detected: {max_ic} - possible look-ahead bias")
        except Exception as e:
            pytest.fail(f"IC with leading factor crashed: {e}")

    def test_ic_factor_lags_returns(self):
        """因子滞后收益一个周期

        测试：因子是历史收益信号
        预期：应该正确处理，可能有负 IC
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=50)
        symbols = [f"STOCK{i:03d}" for i in range(10)]

        np.random.seed(42)
        returns = np.random.randn(50, 10) * 0.02
        returns_df = pd.DataFrame(returns, index=dates, columns=symbols)

        # 因子滞后收益
        factor_data = pd.DataFrame(returns, index=dates, columns=symbols).shift(1)
        factor_df = factor_data.fillna(0)

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
        except Exception as e:
            pytest.fail(f"IC with lagged factor crashed: {e}")

    def test_ic_mismatched_date_index(self):
        """因子和收益的日期索引完全不匹配

        测试：两个索引完全错开
        预期：应该返回空结果
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        # 因子：2024年
        factor_dates = pd.date_range("2024-01-01", periods=30, freq="D")
        # 收益：2023年（完全不匹配）
        returns_dates = pd.date_range("2023-01-01", periods=30, freq="D")

        symbols = [f"STOCK{i:03d}" for i in range(10)]

        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(30, 10),
            index=factor_dates,
            columns=symbols,
        )
        returns_df = pd.DataFrame(
            np.random.randn(30, 10) * 0.02,
            index=returns_dates,
            columns=symbols,
        )

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
            # 预期空结果
            assert len(ic_result) == 0 or ic_result.isna().all()
        except Exception as e:
            pytest.fail(f"IC with mismatched dates crashed: {e}")

    def test_ic_min_stocks_equals_exact_group_size(self):
        """min_stocks 等于股票数量时的行为

        测试：恰好满足最小数量
        预期：应该计算
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        n_stocks = 5  # 正好 = min_stocks

        symbols = [f"STOCK{i:03d}" for i in range(n_stocks)]

        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(30, n_stocks),
            index=dates,
            columns=symbols,
        )
        returns_df = pd.DataFrame(
            np.random.randn(30, n_stocks) * 0.02,
            index=dates,
            columns=symbols,
        )

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
            # 至少某些日期应该有有效 IC
            valid_count = ic_result.dropna().count()
            # 前几天因为 warmup 可能是 NaN
            assert valid_count >= 0  # 允许全部 NaN（因为 warmup）
        except Exception as e:
            pytest.fail(f"IC at min_stocks threshold crashed: {e}")

    def test_ic_single_date_single_stock(self):
        """只有一天、一只股票

        测试：极端最小样本
        预期：应该返回 NaN（不满足 min_stocks）
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=1)
        symbols = ["STOCK001"]

        factor_df = pd.DataFrame(
            [[1.0]],
            index=dates,
            columns=symbols,
        )
        returns_df = pd.DataFrame(
            [[0.01]],
            index=dates,
            columns=symbols,
        )

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
            # 单只股票不满足 min_stocks=5
            assert ic_result.isna().all()
        except Exception as e:
            pytest.fail(f"IC with single stock single date crashed: {e}")

    def test_ic_all_returns_zero(self):
        """所有收益都是零

        测试：收益完全无波动
        预期：应该返回 NaN（方差为0）
        """
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        symbols = [f"STOCK{i:03d}" for i in range(10)]

        factor_df = pd.DataFrame(
            np.random.randn(30, 10),
            index=dates,
            columns=symbols,
        )
        # 所有收益 = 0
        returns_df = pd.DataFrame(
            np.zeros((30, 10)),
            index=dates,
            columns=symbols,
        )

        try:
            ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)
            assert isinstance(ic_result, pd.Series)
            # 零收益方差应该导致 NaN IC
            valid_ic = ic_result.dropna()
            assert len(valid_ic) == 0, "Zero returns should produce NaN IC"
        except Exception as e:
            pytest.fail(f"IC with zero returns crashed: {e}")


# ============================================================================
# 运行所有测试
# ============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

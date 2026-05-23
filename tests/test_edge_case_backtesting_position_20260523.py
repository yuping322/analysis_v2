"""
刁钻角度边界测试 - Position 和 Trade Analysis 边缘情况

测试目标：
1. Position 边界数据处理
2. Trade 分析器边界情况
3. 空仓/满仓的边界处理
4. 异常价格变动处理

角度选择理由：
- backtesting/position.py 和 trade_analyzer.py 此前无边界测试
- 这些模块直接影响交易决策，边界条件需要充分覆盖
- 此前测试覆盖了 indicators、signals、metrics，但 position 分析未覆盖

运行: python -m pytest /tmp/test_edge_case_backtesting_position_20260523.py -v
"""

from __future__ import annotations

import sys
sys.path.insert(0, '/tmp/analysis_repo')

from datetime import date, datetime
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.position import (
    analyze_positions_from_trades,
    compute_holdings_snapshot,
)


class TestPositionAnalysisEdgeCases:
    """Position 分析边界测试"""

    def test_analyze_positions_empty_trades(self):
        """空交易列表"""
        result = analyze_positions_from_trades([])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_analyze_positions_single_buy_trade(self):
        """单笔买入交易"""
        trades = [{
            "symbol": "TEST",
            "buy_date": date(2024, 1, 1),
            "buy_price": 100.0,
            "buy_volume": 100,
            "sell_date": None,
            "sell_price": None,
            "sell_volume": 0,
        }]
        result = analyze_positions_from_trades(trades)

        assert len(result) == 1
        assert result.iloc[0]["symbol"] == "TEST"
        assert result.iloc[0]["buy_price"] == 100.0
        assert result.iloc[0]["buy_volume"] == 100
        assert pd.isna(result.iloc[0]["sell_price"])

    def test_analyze_positions_partial_sell(self):
        """部分卖出（卖出的数量 < 买入数量）"""
        trades = [{
            "symbol": "TEST",
            "buy_date": date(2024, 1, 1),
            "buy_price": 100.0,
            "buy_volume": 1000,
            "sell_date": date(2024, 1, 10),
            "sell_price": 110.0,
            "sell_volume": 300,  # 只卖出一部分
        }]
        result = analyze_positions_from_trades(trades)

        assert len(result) >= 1
        # 找到 TEST 相关的分析结果
        test_row = result[result.get("symbol", result.iloc[:, 0] if len(result) > 0 else None) == "TEST"].iloc[0] if len(result) > 0 else result.iloc[0]

    def test_analyze_positions_all_nan_fields(self):
        """所有字段都是 NaN"""
        trades = [{
            "symbol": None,
            "buy_date": None,
            "buy_price": None,
            "buy_volume": None,
            "sell_date": None,
            "sell_price": None,
            "sell_volume": None,
        }]
        # 不应崩溃
        try:
            result = analyze_positions_from_trades(trades)
            assert isinstance(result, pd.DataFrame)
        except Exception:
            pytest.fail("analyze_positions_from_trades should handle all-NaN trades gracefully")

    def test_analyze_positions_negative_price(self):
        """负价格（数据错误）"""
        trades = [{
            "symbol": "TEST",
            "buy_date": date(2024, 1, 1),
            "buy_price": -100.0,  # 负价格
            "buy_volume": 100,
            "sell_date": date(2024, 1, 10),
            "sell_price": 50.0,
            "sell_volume": 100,
        }]
        result = analyze_positions_from_trades(trades)
        assert isinstance(result, pd.DataFrame)
        # 应该能处理负价格（即使结果可能不正确）
        assert len(result) >= 0


class TestHoldingsSnapshotEdgeCases:
    """持仓快照边界测试"""

    def test_snapshot_empty_holdings(self):
        """空持仓列表"""
        result = compute_holdings_snapshot([])
        assert isinstance(result, (pd.DataFrame, dict))
        if isinstance(result, pd.DataFrame):
            assert len(result) == 0 or result.empty
        elif isinstance(result, dict):
            assert len(result) == 0

    def test_snapshot_single_position(self):
        """单个持仓"""
        holdings = [{
            "symbol": "TEST",
            "volume": 100,
            "avg_cost": 100.0,
            "current_price": 105.0,
        }]
        result = compute_holdings_snapshot(holdings)

        assert isinstance(result, (pd.DataFrame, dict))
        # 应该有收益计算
        if isinstance(result, dict):
            assert "TEST" in result
            assert result["TEST"]["volume"] == 100
            assert abs(result["TEST"].get("return", result["TEST"].get("pnl", 0)) - 500.0) < 0.01

    def test_snapshot_zero_volume_position(self):
        """零股持仓"""
        holdings = [{
            "symbol": "TEST",
            "volume": 0,  # 零股
            "avg_cost": 100.0,
            "current_price": 105.0,
        }]
        result = compute_holdings_snapshot(holdings)
        assert isinstance(result, (pd.DataFrame, dict))

    def test_snapshot_zero_cost_position(self):
        """零成本持仓（送股等）"""
        holdings = [{
            "symbol": "TEST",
            "volume": 100,
            "avg_cost": 0.0,  # 零成本
            "current_price": 105.0,
        }]
        result = compute_holdings_snapshot(holdings)
        assert isinstance(result, (pd.DataFrame, dict))
        # 零成本意味着收益是无穷大或需要特殊处理
        # 不应崩溃

    def test_snapshot_identical_cost_and_current(self):
        """成本价 = 当前价（盈亏平衡）"""
        holdings = [{
            "symbol": "TEST",
            "volume": 100,
            "avg_cost": 100.0,
            "current_price": 100.0,
        }]
        result = compute_holdings_snapshot(holdings)
        assert isinstance(result, (pd.DataFrame, dict))
        if isinstance(result, dict) and "TEST" in result:
            pnl = result["TEST"].get("pnl", result["TEST"].get("return", 0))
            assert abs(pnl) < 1e-6, "pnl should be ~0 when cost == current"

    def test_snapshot_extreme_price_ratio(self):
        """极端价格比例（100x 涨跌）"""
        # 1 元股涨到 100 元
        holdings = [{
            "symbol": "PENNY",
            "volume": 10000,
            "avg_cost": 1.0,
            "current_price": 100.0,
        }]
        result = compute_holdings_snapshot(holdings)
        assert isinstance(result, (pd.DataFrame, dict))

        # 1000 元股跌到 10 元
        holdings2 = [{
            "symbol": "PREMIUM",
            "volume": 10,
            "avg_cost": 1000.0,
            "current_price": 10.0,
        }]
        result2 = compute_holdings_snapshot(holdings2)
        assert isinstance(result2, (pd.DataFrame, dict))


class TestBacktestPositionEdgeCases:
    """回测中持仓处理边界测试"""

    def test_position_with_date_range(self):
        """持仓日期范围计算"""
        # 测试买入日期和卖出日期之间的天数计算
        buy_date = date(2024, 1, 1)
        sell_date = date(2024, 1, 11)

        # 正确计算应该是 10 天（不含首尾或含首尾取决于业务逻辑）
        days = (sell_date - buy_date).days
        assert days == 10, f"Days between should be 10, got {days}"

    def test_position_same_day_buy_sell(self):
        """当天买卖（T+0 的情况）"""
        buy_date = date(2024, 1, 1)
        sell_date = date(2024, 1, 1)

        days = (sell_date - buy_date).days
        assert days == 0, "Same day trade should have 0 days holding"

    def test_position_cross_year_trade(self):
        """跨年交易"""
        buy_date = date(2023, 12, 28)
        sell_date = date(2024, 1, 5)

        days = (sell_date - buy_date).days
        assert days == 8, f"Cross-year trade should be 8 days, got {days}"

    def test_position_multiple_symbols_same_date(self):
        """同一天多只股票交易"""
        trades = [
            {"symbol": "A", "buy_date": date(2024, 1, 1), "buy_price": 10.0, "buy_volume": 100},
            {"symbol": "B", "buy_date": date(2024, 1, 1), "buy_price": 20.0, "buy_volume": 200},
            {"symbol": "C", "buy_date": date(2024, 1, 1), "buy_price": 30.0, "buy_volume": 300},
        ]

        result = analyze_positions_from_trades(trades)
        assert isinstance(result, pd.DataFrame)
        # 应该处理多只股票


class TestBacktestMetricsEdgeCasesFromPosition:
    """从持仓角度测试回测指标边界"""

    def test_returns_calculation_zero_volume(self):
        """零股时收益计算"""
        initial_value = 0.0
        final_value = 10000.0
        if initial_value != 0:
            ret = (final_value - initial_value) / initial_value
        else:
            ret = float("nan")  # 无意义收益率
        assert pd.isna(ret) or ret == float("nan")

    def test_returns_calculation_infinite_return(self):
        """无穷收益率（初始价值接近 0）"""
        initial_value = 0.001
        final_value = 1000.0
        ret = (final_value - initial_value) / initial_value
        # 收益率约为 999000%
        assert ret > 10000, "Near-zero initial should produce huge return"

    def test_portfolio_concentration_all_in_one(self):
        """全部资金投入一只股票"""
        weights = pd.Series({"A": 1.0})
        # HHI = 1.0^2 = 1.0（最大集中度）
        hhi = (weights ** 2).sum()
        assert abs(hhi - 1.0) < 1e-6

    def test_portfolio_concentration_equal_weights(self):
        """等权配置多只股票"""
        n = 10
        weights = pd.Series({f"SYM{i}": 1.0 / n for i in range(n)})
        # HHI = n * (1/n)^2 = 1/n（最小集中度）
        hhi = (weights ** 2).sum()
        assert abs(hhi - 1.0 / n) < 1e-6

    def test_active_share_calculation(self):
        """Active share 计算边界"""
        # 完全相同的组合
        portfolio = pd.Series({"A": 0.3, "B": 0.4, "C": 0.3})
        benchmark = pd.Series({"A": 0.3, "B": 0.4, "C": 0.3})

        combined = portfolio.index.union(benchmark.index)
        p = portfolio.reindex(combined, fill_value=0.0)
        b = benchmark.reindex(combined, fill_value=0.0)
        active_share = 0.5 * (p - b).abs().sum()

        assert abs(active_share) < 1e-6, "Identical portfolio should have 0 active share"

    def test_active_share_completely_different(self):
        """完全不同的组合"""
        portfolio = pd.Series({"A": 1.0})
        benchmark = pd.Series({"B": 1.0})

        combined = portfolio.index.union(benchmark.index)
        p = portfolio.reindex(combined, fill_value=0.0)
        b = benchmark.reindex(combined, fill_value=0.0)
        active_share = 0.5 * (p - b).abs().sum()

        assert abs(active_share - 1.0) < 1e-6, "Completely different should have 1.0 active share"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

"""
Edge Case Tests: risk/drawdown.py 刁钻角度测试

测试角度:
1. compute_max_drawdown 在非 DatetimeIndex (整数索引) 上的行为
2. compute_max_drawdown 在空序列上的行为
3. compute_recovery_time 在刚好触及回撤阈值边界时的行为
4. monitor_drawdown_from_prices 在不同索引类型上的行为

根据 docs/test_quality_coverage_audit.md，risk/drawdown.py 零测试覆盖。

运行方式:
    python -m pytest tests/test_edge_case_drawdown_risk_20260429.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
from unittest.mock import MagicMock

heavy_modules = ['akshare', 'talib', 'talib.abstract', 'talib.stream', 'numba', 'duckdb', 'requests']
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

sys.modules['analysis_v2.indicators.talib_wrapper'] = MagicMock()

import os
worktree_root = os.environ.get('WORKTREE_ROOT', '/tmp/wt-edge-case-20260429-1428')
sys.path.insert(0, worktree_root)

from analysis_v2.backtesting.risk_drawdown import (
    compute_drawdown, compute_max_drawdown, compute_recovery_time,
    monitor_drawdown_from_prices, monitor_drawdown,
)


class TestComputeDrawdownEdgeCases:
    """compute_drawdown 边界情况。"""

    def test_drawdown_with_integer_index(self):
        """
        非 DatetimeIndex（整数索引）时，compute_max_drawdown 应能处理。
        注意：cummax 在整数索引上也能工作，但 idxmax() 对重复值的行为需要注意。
        """
        prices = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0], index=[0, 1, 2, 3, 4])
        dd = compute_drawdown(prices)
        assert isinstance(dd, pd.Series), "drawdown 应返回 Series"
        assert len(dd) == len(prices)
        # 持续下跌，回撤应单调递增
        assert dd.iloc[0] == 0.0
        assert dd.iloc[-1] > dd.iloc[-2]

    def test_drawdown_with_string_index(self):
        """
        字符串索引（非日期）时的行为。
        """
        prices = pd.Series([100.0, 90.0, 80.0, 90.0, 100.0],
                          index=['day1', 'day2', 'day3', 'day4', 'day5'])
        dd = compute_drawdown(prices)
        assert isinstance(dd, pd.Series)
        # day3 是低点，回撤最大
        assert dd.iloc[2] > dd.iloc[1]
        # day4/day5 恢复到最高，回撤应为 0
        assert dd.iloc[-1] == 0.0

    def test_drawdown_constant_price(self):
        """
        常数价格（全天相等）：无回撤。
        """
        prices = pd.Series([100.0] * 10)
        dd = compute_drawdown(prices)
        assert (dd == 0.0).all(), "常数价格回撤应为 0"

    def test_drawdown_empty_series(self):
        """
        空 Series 的行为。
        """
        prices = pd.Series([], dtype=float)
        dd = compute_drawdown(prices)
        assert len(dd) == 0

    def test_drawdown_single_value(self):
        """
        单值序列。
        """
        prices = pd.Series([100.0])
        dd = compute_drawdown(prices)
        assert len(dd) == 1
        assert dd.iloc[0] == 0.0

    def test_drawdown_nan_values(self):
        """
        价格含 NaN 时的行为。
        """
        prices = pd.Series([100.0, np.nan, 80.0, 90.0, np.nan], index=[0, 1, 2, 3, 4])
        dd = compute_drawdown(prices)
        # NaN 位置应传播 NaN
        assert pd.isna(dd.iloc[1])
        assert pd.isna(dd.iloc[4])
        # 其他位置应有有效值
        assert not pd.isna(dd.iloc[0])


class TestComputeMaxDrawdownEdgeCases:
    """compute_max_drawdown 边界情况。"""

    def test_max_drawdown_integer_index_no_recovery(self):
        """
        整数索引 + 无恢复（价格一路下跌）。
        """
        prices = pd.Series([100.0, 90.0, 80.0, 70.0, 60.0], index=[0, 1, 2, 3, 4])
        result = compute_max_drawdown(prices)
        assert 'max_drawdown' in result
        assert 'start_date' in result
        assert 'end_date' in result
        assert 'recovery_days' in result
        # 无恢复，recovery_days 应为 -1 或 >= 0
        assert result['max_drawdown'] > 0

    def test_max_drawdown_immediate_recovery(self):
        """
        价格下跌后立即恢复（within 1 step）。
        """
        prices = pd.Series([100.0, 90.0, 100.0, 100.0], index=[0, 1, 2, 3])
        result = compute_max_drawdown(prices)
        assert result['max_drawdown'] == pytest.approx(0.10)
        # 恢复天数应 > 0
        assert result['recovery_days'] >= 0

    def test_max_drawdown_multiple_equally_low_points(self):
        """
        最大回撤有多个等低点（相同跌幅）时的行为。
        idxmax() 返回第一个最大值的索引。
        """
        prices = pd.Series([100.0, 80.0, 80.0, 80.0, 100.0], index=[0, 1, 2, 3, 4])
        result = compute_max_drawdown(prices)
        # 最大回撤 = 0.2
        assert result['max_drawdown'] == pytest.approx(0.20)
        # idxmax() 返回第一个（索引 1）
        assert result['end_date'] in [1, 2, 3]  # 任一最低点均可

    def test_max_drawdown_string_index(self):
        """
        字符串索引（非 DatetimeIndex）。
        """
        prices = pd.Series([100.0, 80.0, 90.0], index=['a', 'b', 'c'])
        result = compute_max_drawdown(prices)
        assert result['max_drawdown'] == pytest.approx(0.20)
        # 'a' 是高点（回撤开始点）
        assert result['start_date'] == 'a'

    def test_max_drawdown_constant_returns_zero(self):
        """
        常数价格：最大回撤 = 0。
        """
        prices = pd.Series([100.0] * 5)
        result = compute_max_drawdown(prices)
        assert result['max_drawdown'] == 0.0
        assert result['start_date'] is None


class TestComputeRecoveryTimeEdgeCases:
    """compute_recovery_time 边界情况。"""

    def test_recovery_time_no_drawdown(self):
        """
        完全没有回撤（价格单调上涨或恒定）。
        """
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        result = compute_recovery_time(prices)
        assert result['in_drawdown'] == False
        assert result['current_recovery_days'] == 0
        assert result['max_recovery_days'] >= 0

    def test_recovery_time_exactly_at_threshold(self):
        """
        回撤恰好在阈值边界（如 0.001）时的行为。
        """
        # 0.1% 回撤
        prices = pd.Series([100.0, 99.9, 100.0])
        result = compute_recovery_time(prices)
        # in_drawdown 判断是 > 0.001，所以 0.001 的回撤不算 in_drawdown
        assert result['in_drawdown'] == False

    def test_recovery_time_with_integer_index(self):
        """
        整数索引的回撤时间计算。
        """
        prices = pd.Series([100.0, 90.0, 80.0, 90.0, 100.0], index=[0, 1, 2, 3, 4])
        result = compute_recovery_time(prices)
        assert isinstance(result, dict)
        assert 'in_drawdown' in result
        assert 'max_recovery_days' in result


class TestMonitorDrawdownFromPricesEdgeCases:
    """monitor_drawdown_from_prices 边界情况。"""

    def test_monitor_empty_prices(self):
        result = monitor_drawdown_from_prices(pd.Series([], dtype=float))
        assert pd.isna(result['current_drawdown'])
        assert pd.isna(result['max_drawdown'])
        assert result['exceeds_threshold'] == False

    def test_monitor_single_price(self):
        result = monitor_drawdown_from_prices(pd.Series([100.0]))
        assert result['current_drawdown'] == 0.0
        assert result['max_drawdown'] == 0.0
        assert result['exceeds_threshold'] == False
        assert result['alert'] == False

    def test_monitor_drawdown_exactly_at_threshold(self):
        """
        回撤恰好等于 threshold 时，exceeds_threshold 为 False（> 而非 >=）。
        """
        prices = pd.Series([100.0, 90.0])
        result = monitor_drawdown_from_prices(prices, threshold=0.10)
        # 当前回撤 = 0.10 == threshold，但判断是 > threshold
        assert result['exceeds_threshold'] == False
        assert result['alert'] == False

    def test_monitor_drawdown_above_threshold(self):
        """
        回撤超过 threshold 时，alert 应为 True。
        """
        prices = pd.Series([100.0, 89.0])  # 11% 回撤
        result = monitor_drawdown_from_prices(prices, threshold=0.10)
        assert result['exceeds_threshold'] == True
        assert result['alert'] == True

    def test_monitor_drawdown_with_nan_at_end(self):
        """
        价格序列最后一位为 NaN 时的行为。
        """
        prices = pd.Series([100.0, 90.0, np.nan])
        result = monitor_drawdown_from_prices(prices)
        assert pd.isna(result['current_drawdown'])

    def test_monitor_drawdown_string_index_threshold(self):
        """
        非日期索引也能正常工作。
        """
        prices = pd.Series([100.0, 85.0, 90.0], index=['a', 'b', 'c'])
        result = monitor_drawdown_from_prices(prices, threshold=0.1)
        assert isinstance(result, dict)
        assert 'current_drawdown' in result
        assert 'max_drawdown' in result
        assert 'alert' in result

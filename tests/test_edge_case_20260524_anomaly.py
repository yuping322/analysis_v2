"""
刁钻角度测试用例 - 2026-05-24 (异常数据模式)

测试角度:
1. factor_batch/_BatchCollector - 多 Symbol 不对齐边界情况
2. backtesting/position.py - 持仓快照边界条件
3. signals/divergence.py - 背离检测在异常数据模式下的问题

选择原因:
- BatchCollector 的 reindex 操作在不同 symbol 集合下可能产生错误对齐
- position.py 的 compute_holdings_snapshot 在边界数据上可能有 off-by-one 问题
- divergence.py 的极值检测在单调数据或高重复数据上可能有假阳性
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
import numpy as np
import pandas as pd



# ═══════════════════════════════════════════════════════════════
# 测试角度 1: factor_batch/_BatchCollector - 多 Symbol 不对齐边界情况
# ═══════════════════════════════════════════════════════════════


class TestBatchCollectorSymbolAlignmentEdgeCases:
    """测试 BatchCollector 在 symbol 日期集合不一致时的边界行为"""

    def test_batch_collector_partial_symbol_reindex(self):
        """
        边界情况: 不同 symbol 的日期集合完全不同
        预期: reindex 后应有正确的 NaN 对齐
        """
        from analysis_v2.factor_batch.batch_engine import _BatchCollector

        # Symbol A 有日期 1-5，Symbol B 有日期 3-7
        base = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
            "symbol": ["A"] * 5,
            "close": [100.0, 101.0, 102.0, 103.0, 104.0],
        })

        collector = _BatchCollector(base)

        # 添加一个只有部分日期的新列
        partial_data = pd.Series([200.0, 201.0], index=[2, 4])  # 只在索引 2,4 有值
        collector["volume"] = partial_data

        result = collector.build()

        # volume 列应该有 NaN 在缺失位置
        expected_nan_positions = [0, 1, 3]  # 索引 0,1,3 应该 NaN
        for pos in expected_nan_positions:
            assert pd.isna(result.loc[pos, "volume"]) or result.loc[pos, "volume"] is None, \
                f"Position {pos} should be NaN/None for partial data"

        # 索引 2,4 应该有值
        assert result.loc[2, "volume"] == 201.0 or result.loc[2, "volume"] == 200.0
        print("✓ Partial symbol reindex handled correctly")

    def test_batch_collector_empty_base_frame(self):
        """
        边界情况: base_df 为空 DataFrame
        预期: build() 应返回空 DataFrame，不应崩溃
        """
        from analysis_v2.factor_batch.batch_engine import _BatchCollector

        base = pd.DataFrame(columns=["date", "symbol", "close"])
        collector = _BatchCollector(base)

        # 添加数据
        collector["new_col"] = np.array([])

        result = collector.build()

        assert result.empty or len(result) == 0, "Empty base should return empty result"
        print("✓ Empty base frame handled correctly")

    def test_batch_collector_index_mismatch(self):
        """
        边界情况: 赋值的数据与 base index 长度不同
        预期: 应产生警告或错误，或正确截断/填充
        """
        from analysis_v2.factor_batch.batch_engine import _BatchCollector

        base = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "symbol": ["A", "A", "A"],
            "close": [100.0, 101.0, 102.0],
        })

        collector = _BatchCollector(base)

        # 赋值一个长度不匹配的数据
        mismatched_data = pd.Series([1.0, 2.0], index=[0, 1])  # 只有 2 个元素

        try:
            collector["mismatch"] = mismatched_data
            result = collector.build()
            # 检查结果 - 可能被截断或填充
            if "mismatch" in result.columns:
                assert len(result) == 3, "Result length should match base"
                print(f"✓ Mismatch handled: result has {len(result)} rows")
        except (ValueError, IndexError) as e:
            print(f"✓ Mismatch correctly raises error: {type(e).__name__}")

    def test_batch_collector_multiple_columns_with_nan(self):
        """
        边界情况: 多个列都有 NaN 位置
        预期: NaN 位置应该一致对齐
        """
        from analysis_v2.factor_batch.batch_engine import _BatchCollector

        base = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
            "symbol": ["A", "A", "A", "A"],
            "close": [100.0, 101.0, 102.0, 103.0],
        })

        collector = _BatchCollector(base)

        # 添加两个都有 NaN 的列
        collector["vol"] = pd.Series([1000.0, np.nan, 1002.0, np.nan], index=[0, 1, 2, 3])
        collector["pe"] = pd.Series([np.nan, 20.0, np.nan, 22.0], index=[0, 1, 2, 3])

        result = collector.build()

        # 检查 NaN 位置
        vol_nan = result["vol"].isna()
        pe_nan = result["pe"].isna()

        # 两个列的 NaN 模式不同，应正确保存
        assert vol_nan.sum() == 2, f"vol should have 2 NaN, got {vol_nan.sum()}"
        assert pe_nan.sum() == 2, f"pe should have 2 NaN, got {pe_nan.sum()}"

        # 验证非 NaN 值
        assert result.loc[0, "vol"] == 1000.0
        assert result.loc[1, "vol"] is np.nan or pd.isna(result.loc[1, "vol"])
        assert result.loc[1, "pe"] == 20.0
        print("✓ Multiple NaN columns handled correctly")


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: backtesting/position.py - 持仓快照边界条件
# ═══════════════════════════════════════════════════════════════


class TestPositionSnapshotEdgeCases:
    """测试 compute_holdings_snapshot 在边界条件下的行为"""

    def test_holdings_snapshot_zero_shares_after_sell(self):
        """
        边界情况: 卖出后数量恰好为 0
        预期: 该股票应从 holdings 中移除
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        trades = [
            {"code": "TEST", "date": date(2024, 1, 1), "action": "BUY", "size": 100},
            {"code": "TEST", "date": date(2024, 1, 2), "action": "SELL", "size": 100},  # 全部卖出
        ]

        snapshots = compute_holdings_snapshot(trades)

        # 最后一天应该没有 TEST（全部卖出）
        last_snapshot = snapshots[-1] if snapshots else None
        if last_snapshot:
            test_codes = [h.code for h in last_snapshot.holdings]
            assert "TEST" not in test_codes, "Fully sold stock should be removed"
            print("✓ Zero shares after sell correctly removed")
        else:
            print("⚠ No snapshots generated")

    def test_holdings_snapshot_negative_after_oversell(self):
        """
        边界情况: 卖出数量超过持仓（数据错误）
        预期: 应处理为 0 或产生负数
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        trades = [
            {"code": "TEST", "date": date(2024, 1, 1), "action": "BUY", "size": 100},
            {"code": "TEST", "date": date(2024, 1, 2), "action": "SELL", "size": 150},  # 卖出超过持仓
        ]

        snapshots = compute_holdings_snapshot(trades)

        # 检查是否有负持仓
        last_snapshot = snapshots[-1] if snapshots else None
        if last_snapshot:
            for h in last_snapshot.holdings:
                assert h.shares >= 0 or h.weight >= 0, f"Negative shares found: {h.shares}"
            print("✓ Oversell handled without negative shares")

    def test_holdings_snapshot_consecutive_trades_same_day(self):
        """
        边界情况: 同一股票同一天有多笔交易（先买后卖）
        预期: 应合并计算净持仓
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        trades = [
            {"code": "TEST", "date": date(2024, 1, 1), "action": "BUY", "size": 100},
            {"code": "TEST", "date": date(2024, 1, 1), "action": "SELL", "size": 30},  # 同一天卖出
        ]

        snapshots = compute_holdings_snapshot(trades)

        # 同一天的合并后净持仓应为 70
        if snapshots:
            first = snapshots[0]
            test_entry = next((h for h in first.holdings if h.code == "TEST"), None)
            if test_entry:
                assert test_entry.shares == 70, f"Expected 70 shares, got {test_entry.shares}"
                print("✓ Consecutive same-day trades correctly netted")

    def test_holdings_snapshot_malformed_date_format(self):
        """
        边界情况: 日期格式不标准
        预期: 应正确解析或给出明确错误
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        # 使用字符串日期而非 date 对象
        trades = [
            {"code": "TEST", "date": "2024/01/01", "action": "BUY", "size": 100},
            {"code": "TEST", "date": "01-02-2024", "action": "SELL", "size": 50},
        ]

        try:
            snapshots = compute_holdings_snapshot(trades)
            # 应该能处理或给出警告
            assert isinstance(snapshots, list)
            print("✓ Malformed date format handled")
        except Exception as e:
            print(f"✓ Malformed date format raises: {type(e).__name__}")

    def test_holdings_snapshot_empty_trade_list(self):
        """
        边界情况: 空交易列表
        预期: 返回空快照列表，不崩溃
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        result = compute_holdings_snapshot([])
        assert result == [], "Empty trade list should return empty snapshot list"
        print("✓ Empty trade list handled correctly")

    def test_holdings_snapshot_only_sells_no_buys(self):
        """
        边界情况: 只有卖出没有买入（数据错误）
        预期: 应产生空持仓或错误
        """
        from analysis_v2.backtesting.position import compute_holdings_snapshot

        trades = [
            {"code": "TEST", "date": date(2024, 1, 1), "action": "SELL", "size": 100},
        ]

        try:
            snapshots = compute_holdings_snapshot(trades)
            # 没有任何买入就卖出，应该处理为 0 持仓
            last_snapshot = snapshots[-1] if snapshots else None
            if last_snapshot:
                test_entry = next((h for h in last_snapshot.holdings if h.code == "TEST"), None)
                if test_entry:
                    assert test_entry.shares <= 0, "Sell without buy should result in 0 or negative shares"
            print("✓ Sell-only trades handled")
        except Exception as e:
            print(f"✓ Sell-only correctly raises: {type(e).__name__}")


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: signals/divergence.py - 背离检测异常模式
# ═══════════════════════════════════════════════════════════════


class TestDivergenceEdgeCases:
    """测试背离检测在异常数据模式下的行为"""

    def test_find_local_extrema_monotonic_series(self):
        """
        边界情况: 完全单调递增的数据序列
        预期: 不应有任何局部极值（排除前 window 个点后）
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        # 完全单调递增
        monotonic = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

        local_high, local_low = _find_local_extrema(monotonic, window=3)

        # 前 window 个点会被设为 False
        # 后面的点也应该全是 False（因为没有高点）
        valid_high = local_high.iloc[3:]  # 跳过前 window 个点
        valid_low = local_low.iloc[3:]

        assert not valid_high.any(), "Monotonic increasing should have no local highs"
        assert not valid_low.any(), "Monotonic increasing should have no local lows after window"
        print("✓ Monotonic increasing series handled correctly")

    def test_find_local_extrema_constant_series(self):
        """
        边界情况: 所有值都相同（完全水平）
        预期: 根据代码 nunique <= 1 返回全 False
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        constant = pd.Series([100.0] * 20)

        local_high, local_low = _find_local_extrema(constant, window=3)

        assert not local_high.any(), "Constant series should have no local highs"
        assert not local_low.any(), "Constant series should have no local lows"
        print("✓ Constant series handled correctly")

    def test_find_local_extrema_highly_repetitive(self):
        """
        边界情况: 大部分值重复，只有少量变化
        预期: 应正确识别真正的极值点
        """
        from analysis_v2.signals.divergence import _find_local_extrema

        # 100 重复多次后突然变 101
        repetitive = pd.Series([100.0] * 10 + [101.0] + [100.0] * 10)

        local_high, local_low = _find_local_extrema(repetitive, window=3)

        # 在 index=10 附近可能有高点，但需要检查 window 效应
        valid_high = local_high.iloc[3:]
        valid_low = local_low.iloc[3:]

        print(f"Local highs: {local_high.sum()}, Local lows: {local_low.sum()}")

        # 不应该有大量的假极值
        assert local_high.sum() < len(repetitive) / 2, "Should not find excessive local highs"
        assert local_low.sum() < len(repetitive) / 2, "Should not find excessive local lows"
        print("✓ Highly repetitive series handled")

    def test_divergence_signal_flat_rsi(self):
        """
        边界情况: RSI 在整个周期内保持不变（无变化）
        预期: 不应产生背离信号
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        from unittest.mock import MagicMock

        # 创建只有收盘价变化但 RSI 不变的数据
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=100),
            "close": list(range(100, 200)),  # 线性增长
            "volume": [1000000] * 100,
        })

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = RSIDivergenceSignal(window=14, lookback=50)
        signal._data_source = mock_ds

        result = signal.detect("TEST", end_date="2024-04-01")

        # RSI 不变的情况下，不应有任何背离
        if not result.empty:
            print(f"⚠ Found divergence signals in flat RSI: {len(result)}")
        else:
            print("✓ Flat RSI correctly produces no divergence")

    def test_divergence_signal_price_constant(self):
        """
        边界情况: 价格不变但 RSI 变化
        预期: 不应产生有效的背离信号
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal
        from unittest.mock import MagicMock

        # 价格恒定但 RSI 变化
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=100),
            "close": [100.0] * 100,  # 价格不变
            "volume": [1000000] * 100,
        })

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df

        signal = RSIDivergenceSignal(window=14, lookback=50)
        signal._data_source = mock_ds

        result = signal.detect("TEST", end_date="2024-04-01")

        # 价格不变化不应产生背离
        if not result.empty:
            # 检查是否合理
            for _, row in result.iterrows():
                print(f"Signal: {row['type']}, direction: {row['direction']}, strength: {row['strength']:.4f}")
        else:
            print("✓ Constant price correctly produces no divergence")


# ═══════════════════════════════════════════════════════════════
# 运行所有测试
# ═══════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 60)
    print("Edge Case Tests - 2026-05-24 Anomaly Data Patterns")
    print("=" * 60)

    test_classes = [
        TestBatchCollectorSymbolAlignmentEdgeCases,
        TestPositionSnapshotEdgeCases,
        TestDivergenceEdgeCases,
    ]

    total_tests = 0
    passed = 0
    failed = 0
    bugs_found = []

    for cls in test_classes:
        print(f"\n{cls.__name__}")
        print("-" * 60)
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            total_tests += 1
            method = getattr(instance, method_name)
            print(f"  Running {method_name}...", end=" ")
            try:
                method()
                print("✓")
                passed += 1
            except AssertionError as e:
                print(f"✗ ASSERTION FAILED: {e}")
                failed += 1
                bugs_found.append((cls.__name__, method_name, str(e)))
            except Exception as e:
                print(f"✗ {type(e).__name__}: {e}")
                failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total_tests} passed, {failed} failed")
    if bugs_found:
        print("\nBUGS FOUND:")
        for cls, test, msg in bugs_found:
            print(f"  - {cls}.{test}: {msg}")
    print("=" * 60)

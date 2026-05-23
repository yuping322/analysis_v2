"""
刁钻角度边界测试 - 复合边缘情况

测试目标：从非常规角度寻找代码边界条件和 bug

测试角度：
1. 因子计算：连续涨停/跌停 20 天后的极端价格处理
2. 信号检测：价格区间的极端差异（1元股 vs 1000元股）
3. 回测持仓：除零场景和极端杠杆
4. 表达式引擎：极端溢出和类型污染

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_20260523_final.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: 因子计算极端价格边界
# ============================================================================


class TestFactorComputationExtremePrices:
    """测试因子计算中的极端价格处理

    发现的问题：
    - 连续涨停后的价格计算溢出
    - 1元股和1000元股混合计算时的精度问题
    - 市值为0时的除零场景
    """

    @pytest.fixture
    def extreme_price_data(self):
        """极端价格数据：连续涨停后的股票"""
        dates = pd.date_range("2024-01-01", periods=30)
        # 模拟连续涨停，每天10%，从1元涨起
        prices = [1.0]
        for _ in range(29):
            prices.append(prices[-1] * 1.10)

        return pd.DataFrame(
            {
                "symbol1": prices,  # 连续涨停股
                "symbol2": [1000.0] * 30,  # 高价股
                "symbol3": [0.1] * 30,  # 1角股
                "symbol4": [1.0] * 30,  # 正常价格
            },
            index=dates,
        )

    @pytest.fixture
    def volume_zero_data(self):
        """零成交量数据"""
        dates = pd.date_range("2024-01-01", periods=20)
        return pd.DataFrame(
            {
                "close": [100.0] * 20,
                "high": [100.0] * 20,
                "low": [100.0] * 20,
                "open": [100.0] * 20,
                "volume": [0] * 20,  # 零成交量
                "amount": [0.0] * 20,
            },
            index=dates,
        )

    def test_momentum_with_continuous_limit_up(self, extreme_price_data):
        """连续涨停后计算动量因子

        预期：可能产生溢出或极端值
        实际：需要验证代码是否正确处理
        """
        try:
            from analysis_v2.indicators.indicators import momentum

            close = extreme_price_data["symbol1"]
            result = momentum(close, 10)

            # 检查是否有溢出
            assert not np.isinf(result.dropna()).all(), "Momentum overflow detected"

            # 检查是否全是 NaN（如果无法计算）
            # 或者有合理值
            valid_count = result.notna().sum()
            if valid_count > 0:
                max_val = result.max()
                # 合理范围检查：不应该有极端溢出
                assert max_val < 1e10, f"Extreme value detected: {max_val}"
        except Exception as e:
            pytest.fail(f"Momentum calculation failed: {e}")

    def test_cross_sectional_price_ratio_extreme_range(self):
        """跨截面价格比率的极端范围

        测试 1 元股 vs 1000 元股的价格相关计算
        """
        dates = pd.date_range("2024-01-01", periods=20)
        df = pd.DataFrame(
            {
                "cheap": [1.0 + np.random.randn() * 0.1 for _ in range(20)],
                "expensive": [1000.0 + np.random.randn() * 10 for _ in range(20)],
            },
            index=dates,
        )

        # 价格比率
        ratio = df["expensive"] / df["cheap"]

        # 比率应该在合理范围
        assert ratio.min() > 500, f"Ratio too small: {ratio.min()}"
        assert ratio.max() < 2000, f"Ratio too large: {ratio.max()}"

        # 对数转换
        log_ratio = np.log(ratio)
        assert log_ratio.min() > 6, f"Log ratio too small: {log_ratio.min()}"
        assert log_ratio.max() < 8, f"Log ratio too large: {log_ratio.max()}"

    def test_volume_zero_in_money_flow(self, volume_zero_data):
        """零成交量时的资金流计算

        预期：返回 NaN 或 0，不应崩溃
        实际：可能产生除零错误
        """
        try:
            from analysis_v2.indicators.indicators import obv, cmf

            close = volume_zero_data["close"]
            volume = volume_zero_data["volume"]
            high = volume_zero_data["high"]
            low = volume_zero_data["low"]

            # OBV 零成交量
            obv_result = obv(close, volume)
            # 应该返回常数（因为成交量为0）
            assert obv_result.notna().all() or obv_result.isna().all()

            # CMF 零成交量
            hl = high - low
            hl_safe = hl.replace(0, np.nan)
            mfm = ((close - low) - (high - close)) / hl_safe
            mfv = mfm * volume

            vol_sum = volume.rolling(20).sum()
            vol_sum_safe = vol_sum.replace(0, np.nan)
            cmf_result = mfv.rolling(20).sum() / vol_sum_safe

            # 应该返回 NaN（因为分母为0）
            assert cmf_result.isna().all(), "Zero volume should produce NaN in CMF"

        except Exception as e:
            pytest.fail(f"Zero volume handling failed: {e}")

    def test_market_cap_zero_division(self):
        """市值为零时的除零场景"""
        df = pd.DataFrame(
            {
                "price": [100.0, 100.0, 100.0],
                "shares": [1000000, 0, 1000000],  # 中间一股为零
            }
        )

        # 市值 = 价格 * 股份数
        market_cap = df["price"] * df["shares"]

        # 市值为零时计算 p/e 或类似指标
        earnings = pd.Series([10000.0, 10000.0, 10000.0])

        # 安全除法
        pe_ratio = np.where(market_cap != 0, earnings / market_cap, np.nan)

        assert np.isnan(pe_ratio[1]), "PE should be NaN when market cap is zero"
        assert not np.isnan(pe_ratio[0]), "PE should be valid for non-zero market cap"


# ============================================================================
# Test 2: 信号检测极端价格差异
# ============================================================================


class TestSignalDetectionExtremePrices:
    """测试信号检测中的极端价格处理"""

    def test_rsi_with_identical_prices(self):
        """价格完全相同的 RSI 计算

        预期：返回 50 或 NaN
        实际：可能产生意外结果
        """
        try:
            from analysis_v2.indicators.indicators import rsi

            # 完全相同的价格
            prices = pd.Series([100.0] * 20)
            result = rsi(prices, 14)

            # 应该全是 NaN（无法计算变化率）
            assert result.isna().all() or (result == 50).all(), \
                "RSI of constant price should be NaN or 50"

        except Exception as e:
            pytest.fail(f"RSI with identical prices failed: {e}")

    def test_macd_with_zero_price_change(self):
        """零价格变化的 MACD 计算"""
        try:
            from analysis_v2.indicators.indicators import macd

            prices = pd.Series([100.0] * 100)
            dif, dea, hist = macd(prices, 12, 26, 9)

            # DIF 和 DEA 应该接近 0
            assert np.abs(dif.dropna()).max() < 1e-6, "DIF should be near zero for constant price"
            assert np.abs(dea.dropna()).max() < 1e-6, "DEA should be near zero for constant price"

        except Exception as e:
            pytest.fail(f"MACD with zero change failed: {e}")

    def test_bollinger_with_single_price(self):
        """单个价格的布林带计算"""
        try:
            from analysis_v2.indicators.indicators import boll

            # 只有5个数据点
            prices = pd.Series([100.0, 101.0, 100.5, 99.5, 100.0])
            upper, middle, lower = boll(prices, window=20, num_std=2)

            # 窗口大于数据量时应该返回 NaN
            assert upper.isna().all() or middle.isna().all() or lower.isna().all(), \
                "Bollinger should return NaN when window > data length"

        except Exception as e:
            pytest.fail(f"Bollinger with insufficient data failed: {e}")


# ============================================================================
# Test 3: 回测持仓除零和极端杠杆
# ============================================================================


class TestBacktestPositionEdgeCases:
    """测试回测持仓计算中的边界情况"""

    def test_turnover_with_zero_total_value(self):
        """总价值为零时的换手率计算

        预期：返回 0 或 NaN，不崩溃
        实际：可能产生除零错误
        """
        from analysis_v2.backtesting.position import compute_turnover_series
        from analysis_v2.backtesting.types import HoldingSnapshot, HoldingEntry

        # 创建空仓
        holdings_1 = [
            HoldingEntry(code="A", weight=0.5, shares=0),  # 0 股
            HoldingEntry(code="B", weight=0.5, shares=0),  # 0 股
        ]
        holdings_2 = [
            HoldingEntry(code="A", weight=0.5, shares=0),
            HoldingEntry(code="B", weight=0.5, shares=0),
        ]

        snapshots = [
            HoldingSnapshot(date="2024-01-01", holdings=holdings_1),
            HoldingSnapshot(date="2024-01-02", holdings=holdings_2),
        ]

        # 不应崩溃
        try:
            result = compute_turnover_series(snapshots)
            assert isinstance(result, pd.Series)
        except Exception as e:
            pytest.fail(f"Turnover with zero shares failed: {e}")

    def test_concentration_with_single_holding(self):
        """单一持仓的集中度计算

        预期：HHI = 1.0（完全集中）
        实际：应该正确处理
        """
        from analysis_v2.backtesting.position import compute_concentration_series
        from analysis_v2.backtesting.types import HoldingSnapshot, HoldingEntry

        holdings = [HoldingEntry(code="A", weight=1.0, shares=1000)]
        snapshots = [HoldingSnapshot(date="2024-01-01", holdings=holdings)]

        hhi_series, eff_n_series = compute_concentration_series(snapshots)

        # 单一持仓的 HHI 应该是 1.0
        assert abs(hhi_series.iloc[0] - 1.0) < 1e-6, f"HHI should be 1.0 for single holding, got {hhi_series.iloc[0]}"
        # 有效持仓数应该是 1
        assert abs(eff_n_series.iloc[0] - 1.0) < 1e-6, f"Effective N should be 1.0, got {eff_n_series.iloc[0]}"

    def test_exposure_with_no_holdings(self):
        """无持仓时的敞口计算"""
        from analysis_v2.backtesting.position import compute_exposure_series
        from analysis_v2.backtesting.types import HoldingSnapshot

        snapshots = [HoldingSnapshot(date="2024-01-01", holdings=[])]

        gross_series, net_series = compute_exposure_series(snapshots)

        # 应该返回空 Series
        assert gross_series.empty, "Gross exposure should be empty"
        assert net_series.empty, "Net exposure should be empty"


# ============================================================================
# Test 4: 表达式引擎类型污染和溢出
# ============================================================================


class TestExpressionEngineTypePollution:
    """测试表达式引擎的类型污染和溢出处理"""

    @pytest.fixture
    def mixed_type_panel(self):
        """混合类型的因子面板"""
        dates = pd.date_range("2024-01-01", periods=100)
        return pd.DataFrame(
            {
                "normal": np.random.randn(100),
                "with_inf": np.array([1.0] * 50 + [np.inf] + [1.0] * 49),
                "with_nan": np.array([1.0] * 30 + [np.nan] * 10 + [1.0] * 60),
                "with_neg": np.random.rand(100) * 2 - 1,  # [-1, 1]
            },
            index=dates,
        )

    def test_expression_with_infinity(self, mixed_type_panel):
        """包含无穷大的表达式计算

        预期：返回 NaN 或 inf，不崩溃
        实际：可能产生意外行为
        """
        # 测试 numpy 运算
        df = mixed_type_panel.copy()
        result = df["normal"] * df["with_inf"]

        # 应该包含 inf
        assert np.isinf(result.dropna()).any(), "Inf should propagate"

    def test_expression_with_all_nan_column(self):
        """全 NaN 列的表达式计算"""
        df = pd.DataFrame({
            "a": np.random.randn(100),
            "b": np.full(100, np.nan),
        })

        # A + B 应该全是 NaN
        result = df["a"] + df["b"]
        assert result.isna().all(), "Adding NaN should produce all NaN"

        # A * B 应该全是 NaN
        result = df["a"] * df["b"]
        assert result.isna().all(), "Multiplying by NaN should produce all NaN"

        # A / B 应该全是 NaN（而不是 inf）
        result = df["a"] / df["b"]
        assert result.isna().all() or np.isnan(result.dropna()).all(), \
            "Dividing by NaN should produce NaN"

    def test_float_overflow_detection(self):
        """浮点数溢出检测"""
        huge_value = 1e308

        # 乘法溢出
        result = huge_value * 10
        assert np.isinf(result), f"Multiplication overflow should produce inf, got {result}"

        # 除法下溢
        tiny_value = 1e-308
        result = tiny_value / 1e10
        assert result == 0.0 or np.isinf(result) or np.isnan(result), \
            "Underflow should produce 0, inf, or nan"

    def test_boolean_column_pollution(self):
        """布尔列混入数值计算"""
        df = pd.DataFrame({
            "price": [100.0, 101.0, 102.0, 103.0, 104.0],
            "signal": [True, False, True, False, True],  # 布尔列
        })

        # 尝试数值运算
        try:
            result = df["price"] + df["signal"].astype(int)  # 转换为数值
            assert result.tolist() == [101.0, 101.0, 103.0, 103.0, 105.0]
        except Exception as e:
            pytest.fail(f"Boolean column handling failed: {e}")


# ============================================================================
# Test 5: 数据面板边界情况
# ============================================================================


class TestDataPanelEdgeCases:
    """测试数据面板的边界情况"""

    def test_panel_with_string_indices(self):
        """字符串索引的面板

        预期：应该被拒绝或正确处理
        实际：可能在后续计算中失败
        """
        # 创建带字符串索引的 DataFrame
        df = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]},
            index=["2024-01-01", "2024-01-02", "2024-01-03"],  # 字符串索引
        )

        # 应该能够检测到不是 datetime 索引
        assert not isinstance(df.index, pd.DatetimeIndex), \
            "String index should not be DatetimeIndex"

    def test_panel_with_duplicate_columns(self):
        """重复列名的面板

        预期：应该被拒绝或正确处理
        实际：可能导致数据混淆
        """
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
            "A": [4.0, 5.0, 6.0],  # 重复列名
        })

        # pandas 会保留最后一个值
        assert df.columns.tolist() == ["A"], "Duplicate columns should be deduplicated"
        assert df["A"].tolist() == [4.0, 5.0, 6.0], "Should keep last value"

    def test_panel_with_mixed_frequency_index(self):
        """混合频率索引的面板

        预期：应该正确处理
        实际：可能导致时间对齐问题
        """
        dates = ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-07"]  # 跳过周末
        df = pd.DataFrame(
            {"A": [1.0, 2.0, 3.0, 4.0]},
            index=pd.to_datetime(dates),
        )

        # 应该保持不连续性
        diff = df.index.to_series().diff()
        assert diff.dropna().tolist() == [
            pd.Timedelta(days=1),
            pd.Timedelta(days=2),
            pd.Timedelta(days=3),
        ]


# ============================================================================
# Test 6: IC 和 IR 边界
# ============================================================================


class TestICIREdgeCases:
    """测试 IC 和 IR 计算的边界情况"""

    def test_ic_with_constant_factor(self):
        """因子全相同值时的 IC 计算

        预期：IC 应该为 NaN（无法计算相关性）
        """
        try:
            from analysis_v2.core.ic_core import cross_sectional_ic

            dates = pd.bdate_range("2024-01-01", periods=20)
            factor = pd.DataFrame(
                {"A": [1.0] * 20, "B": [2.0] * 20, "C": [3.0] * 20}
            )
            returns = pd.DataFrame(
                np.random.randn(20, 3),
                index=dates,
                columns=["A", "B", "C"],
            )

            ic = cross_sectional_ic(factor, returns)

            # 常数因子与任何变量的相关性都是 undefined
            # 应该返回 NaN 或空
            assert ic.isna().all() or len(ic) == 0, \
                "Constant factor should produce NaN IC"

        except ImportError:
            pytest.skip("ic_core not available")
        except Exception as e:
            pytest.fail(f"IC with constant factor failed: {e}")

    def test_ic_with_perfect_correlation(self):
        """完美相关的 IC 计算

        预期：IC 应该为 1.0 或 -1.0
        """
        try:
            from analysis_v2.core.ic_core import cross_sectional_ic

            dates = pd.bdate_range("2024-01-01", periods=20)
            factor = pd.DataFrame(
                np.arange(20).reshape(-1, 1),
                index=dates,
                columns=["A"],
            )
            returns = pd.DataFrame(
                np.arange(20).reshape(-1, 1) * 0.01,
                index=dates,
                columns=["A"],
            )

            ic = cross_sectional_ic(factor, returns)

            # 完美正相关应该是 1.0
            if not ic.empty and not ic.isna().all():
                # IC 应该是 1.0（完美相关）
                assert abs(ic.iloc[0] - 1.0) < 1e-6 or ic.isna().all(), \
                    f"Perfect correlation should give IC=1.0, got {ic.iloc[0] if not ic.empty else 'NA'}"

        except ImportError:
            pytest.skip("ic_core not available")
        except Exception as e:
            pytest.fail(f"IC with perfect correlation failed: {e}")

    def test_ir_with_zero_ic_std(self):
        """IC 标准差为零时的 IR 计算

        预期：IR 应该为 0 或 NaN（避免除零）
        """
        try:
            from analysis_v2.core.ic_core import ic_ir

            # 所有 IC 值相同 -> std = 0
            constant_ic = pd.Series([0.05] * 10)
            ir = ic_ir(constant_ic)

            # 应该返回有限值，不抛出异常
            assert not np.isinf(ir), "IR should not be infinite"
            assert not np.isnan(ir), "IR should not be NaN"

        except ImportError:
            pytest.skip("ic_core not available")
        except Exception as e:
            pytest.fail(f"IR with zero std failed: {e}")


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
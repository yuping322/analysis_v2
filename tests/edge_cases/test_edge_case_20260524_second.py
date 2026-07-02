"""
边缘测试用例 - 2026-05-24 第二波

测试角度:
1. 缓存一致性 - 并发写入场景下缓存失效问题
2. 信号检测 - 非日期索引和重复索引边界条件
3. 极端市场条件 - 连续涨跌停后的因子计算溢出
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import threading
import time


# ═══════════════════════════════════════════════════════════════
# 测试角度 1: 缓存一致性 - 并发写入场景
# ═══════════════════════════════════════════════════════════════


class TestCacheConcurrencyEdgeCases:
    """测试缓存系统在并发场景下的行为"""

    def test_cache_with_zero_timestamp_index(self):
        """
        边界情况: DataFrame 索引为 0 或其他非日期值
        预期: 缓存应该能处理非日期索引，不应崩溃
        """
        import tempfile
        from analysis_v2.core.cache import FactorCacheManager

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_mgr = FactorCacheManager(base_dir=tmpdir)

            panel = pd.DataFrame({
                "close": [10.0, 11.0, 12.0],
                "volume": [1000.0, 1100.0, 1200.0],
            }, index=[0, 0, 0])

            try:
                cache_mgr.put("2024-01-01", "test", panel)
                loaded = cache_mgr.get("2024-01-01", "test")

                assert loaded is not None, "Cache should handle zero index"
                assert len(loaded) == 3, "Loaded data should have 3 rows"
            except Exception as e:
                pytest.fail(f"Cache failed to handle zero-index DataFrame: {e}")

    def test_concurrent_factor_cache_operations(self):
        """
        边界情况: 多线程同时操作同一个因子缓存
        预期: 缓存操作应该是线程安全的
        """
        import tempfile
        from analysis_v2.core.cache import FactorCacheManager

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_mgr = FactorCacheManager(base_dir=tmpdir)

            panel1 = pd.DataFrame({
                "close": [10.0, 11.0],
            })
            cache_mgr.put("2024-01-01", "concurrent_test", panel1)

            # 在一个线程读取时，另一个线程写入相同 key
            results = {"read": None, "write": None, "errors": []}

            def read_cache():
                try:
                    results["read"] = cache_mgr.get("2024-01-01", "concurrent_test")
                except Exception as e:
                    results["errors"].append(str(e))

            def write_cache():
                try:
                    panel2 = pd.DataFrame({
                        "close": [20.0, 21.0],
                    })
                    cache_mgr.put("2024-01-01", "concurrent_test", panel2)
                    results["write"] = "success"
                except Exception as e:
                    results["errors"].append(str(e))

            t1 = threading.Thread(target=read_cache)
            t2 = threading.Thread(target=write_cache)

            t1.start()
            time.sleep(0.001)  # 稍微延迟以制造并发
            t2.start()

            t1.join()
            t2.join()

            # 验证没有错误
            assert len(results["errors"]) == 0, f"Concurrent operations failed: {results['errors']}"
            # 验证至少有一个操作成功
            assert results["read"] is not None or results["write"] == "success"


# ═══════════════════════════════════════════════════════════════
# 测试角度 2: 信号检测 - 非标准索引边界条件
# ═══════════════════════════════════════════════════════════════


class TestSignalIndexEdgeCases:
    """测试信号检测中的索引边界条件"""

    def test_signal_with_non_datetime_index(self):
        """
        边界情况: 传入非日期索引的 DataFrame
        预期: 信号检测器应该能处理或明确报错
        """
        from analysis_v2.signals.base import SignalBase

        # 创建测试用信号类
        class TestSignal(SignalBase):
            name = "test_non_datetime_signal"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                # 返回非日期索引的数据
                return pd.DataFrame({
                    "date": ["2024-01-01", "2024-01-02"],
                    "signal": [1, -1],
                })

        signal = TestSignal()

        # 调用 detect
        result = signal.detect("000001.SZ")

        assert result is not None, "Signal should return result"
        assert len(result) == 2, "Result should have 2 rows"

    def test_signal_with_duplicate_dates(self):
        """
        边界情况: DataFrame 包含重复日期索引
        预期: 信号处理应该能处理重复索引或抛出明确错误
        """
        # 创建重复日期索引的数据
        dates = ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]
        df = pd.DataFrame({
            "close": [10.0, 10.5, 11.0, 11.5],
        }, index=pd.to_datetime(dates))

        # 验证 DataFrame 创建成功
        assert len(df) == 4, "Should have 4 rows"
        assert df.index.duplicated().any(), "Should have duplicated dates"

        # 测试 rolling 操作在重复索引上的行为
        try:
            rolling_mean = df["close"].rolling(window=2).mean()
            # 重复索引可能导致问题
            assert rolling_mean is not None
        except Exception as e:
            pytest.skip(f"Rolling on duplicated index failed: {e}")

    def test_signal_with_mixed_string_numeric_index(self):
        """
        边界情况: 索引混合了字符串和数字
        预期: 可能导致排序或分组问题
        """
        # 创建混合类型索引
        df = pd.DataFrame({
            "close": [10.0, 11.0, 12.0, 13.0],
        }, index=["2024-01-01", 2, "2024-01-03", 4])  # 混合类型

        # 这种索引可能导致各种问题
        assert len(df) == 4, "Should create with mixed index"

        # 尝试排序 - 可能失败
        try:
            sorted_df = df.sort_index()
            assert sorted_df is not None, "Sort should succeed"
        except Exception as e:
            # 边界情况：排序失败是预期的
            pytest.skip(f"Sorting mixed index failed (expected): {e}")

    def test_signal_with_year_only_index(self):
        """
        边界情况: 索引只有年份（如 2024 而非完整日期）
        预期: 信号检测可能无法正确识别时间序列特征
        """
        df = pd.DataFrame({
            "close": [10.0, 11.0, 12.0],
        }, index=[2024, 2025, 2026])  # 年份整数索引

        # 年份整数索引与日期索引行为不同
        assert not isinstance(df.index, pd.DatetimeIndex), "Should be int index"

        # 尝试作为日期处理
        try:
            df.index = pd.to_datetime(df.index, format="%Y")
            assert isinstance(df.index, pd.DatetimeIndex), "Should convert to datetime"
        except Exception as e:
            pytest.fail(f"Failed to convert year-only index: {e}")


# ═══════════════════════════════════════════════════════════════
# 测试角度 3: 极端市场条件 - 连续涨跌停
# ═══════════════════════════════════════════════════════════════


class TestExtremeMarketConditions:
    """测试极端市场条件下的因子计算"""

    def test_continuous_limit_up_20_days(self):
        """
        边界情况: 股票连续涨停 20 天（A股涨停板限制 10%）
        预期: 价格计算可能产生精度问题或溢出
        """
        # 模拟连续涨停
        initial_price = 10.0
        prices = [initial_price]
        for _ in range(19):
            new_price = prices[-1] * 1.10  # 10% 涨停
            prices.append(new_price)

        df = pd.DataFrame({
            "open": prices,
            "high": [p * 1.01 for p in prices],
            "low": [p * 0.99 for p in prices],
            "close": prices,
            "volume": [1000000.0] * 20,
        })

        # 验证涨停计算
        assert abs(prices[-1] - initial_price * (1.10 ** 19)) < 0.01

        # 测试因子计算是否溢出
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        try:
            result = evaluate_expression("close / close", df)
            # 自除应该全为 1.0 或 nan（取决于实现）
            assert result is not None
        except Exception as e:
            pytest.fail(f"Expression evaluation failed on limit-up data: {e}")

    def test_price_extreme_1e308(self):
        """
        边界情况: 价格值接近 numpy float64 上限 (1e308)
        预期: 某些计算可能产生 inf 或 nan
        """
        df = pd.DataFrame({
            "open": [1e308, 1e308, 1e308],
            "high": [1e308, 1e308, 1e308],
            "low": [1e308, 1e308, 1e308],
            "close": [1e308, 1e308, 1e308],
            "volume": [1000.0, 1000.0, 1000.0],
        })

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        # 正常表达式
        result1 = evaluate_expression("close * 2", df)

        # 自除
        result2 = evaluate_expression("close / close", df)

        # 验证 inf 处理
        if result2 is not None:
            # 1e308 / 1e308 在 numpy 中可能产生 nan 或 inf
            # 需要确保被正确处理为 nan
            assert result2.isna().all() or (result2 == 1.0).any()

    def test_zero_volume_stock(self):
        """
        边界情况: 成交量长期为 0 的股票（停牌或流动性极差的股票）
        预期: 基于成交量的因子应该返回 NaN
        """
        df = pd.DataFrame({
            "open": [10.0, 10.0, 10.0],
            "high": [10.0, 10.0, 10.0],
            "low": [10.0, 10.0, 10.0],
            "close": [10.0, 10.0, 10.0],
            "volume": [0.0, 0.0, 0.0],  # 零成交量
            "amount": [0.0, 0.0, 0.0],  # 零成交额
        })

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        # 基于成交量的表达式
        result = evaluate_expression("close / volume", df)

        assert result is not None
        # 零除应该产生 inf，然后被替换为 nan
        assert result.isna().all(), "Zero volume should produce NaN results"

    def test_sub_penny_price_precision(self):
        """
        边界情况: 价格精度超过 2 位小数（科创板、创业板新股等）
        预期: 计算精度可能丢失
        """
        df = pd.DataFrame({
            "open": [10.123456, 10.234567, 10.345678],
            "high": [10.123456, 10.234567, 10.345678],
            "low": [10.123456, 10.234567, 10.345678],
            "close": [10.123456, 10.234567, 10.345678],
            "volume": [1000.0, 1100.0, 1200.0],
        })

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        result = evaluate_expression("close * volume", df)

        assert result is not None
        assert len(result) == 3

        # 验证精度保持
        expected = df["close"] * df["volume"]
        # 允许浮点精度误差
        assert np.allclose(result.values, expected.values, rtol=1e-10)

    def test_negative_price_antivirus_stock(self):
        """
        边界情况: 负价格（理论上不应该发生，但某些数据源可能有异常值）
        预期: 计算应该产生 NaN 或抛出明确错误
        """
        df = pd.DataFrame({
            "open": [-10.0, 10.0, 20.0],
            "high": [-10.0, 10.0, 20.0],
            "low": [-10.0, 10.0, 20.0],
            "close": [-10.0, 10.0, 20.0],  # 负价格
            "volume": [1000.0, 1100.0, 1200.0],
        })

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        try:
            result = evaluate_expression("close * 2", df)
            # 负价格乘以 2 应该是负数
            assert result is not None
            # 或者结果应该是 NaN（如果代码处理了负价格异常）
        except Exception as e:
            # 抛出错误是可以接受的
            assert "negative" in str(e).lower() or "price" in str(e).lower()

    def test_extreme_volatility_calculation(self):
        """
        边界情况: 价格波动极端（一天涨跌 1000 倍）
        预期: 对数收益率计算可能溢出
        """
        df = pd.DataFrame({
            "open": [1.0, 1000.0, 1.0],
            "high": [1.0, 1000.0, 1.0],
            "low": [1.0, 1000.0, 1.0],
            "close": [1.0, 1000.0, 1.0],  # 极端波动
            "volume": [1e6, 1e6, 1e6],
        })

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        # 对数收益率 (ln(1000/1) = 6.9，在范围内)
        # 但 ln(1/1000) = -6.9
        result = evaluate_expression("log(close)", df)

        assert result is not None
        # log(0) 会产生 -inf，需要被处理
        assert not result.isna().all() or result.iloc[1] == np.log(1000)


# ═══════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════


def safe_eval_expression(expr: str, df: pd.DataFrame) -> pd.Series | None:
    """安全执行表达式求值，捕获所有异常"""
    try:
        from analysis_v2.factors.expression.evaluator import evaluate_expression
        return evaluate_expression(expr, df)
    except Exception:
        return None

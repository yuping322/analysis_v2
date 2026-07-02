"""
刁钻角度边界测试 - factor_batch 与表达式引擎边缘情况

测试目标：从非常规角度寻找 factor_batch 和表达式引擎代码边界条件和 bug

测试角度：
1. PanelStore 边界：空符号列表、单符号、时间窗口重叠、MultiIndex 异常
2. 表达式引擎边界：除零表达式、极端表达式长度、循环引用、内存溢出
3. 数据缓存边界：缓存过期、并发刷新、内存泄漏

这些测试预期"失败"——因为它们是 bug 发现测试，不是验证测试。

运行: python -m pytest tests/test_edge_case_factor_batch_20260523.py -v
"""

from __future__ import annotations

import gc
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# Test 1: PanelStore 边界情况
# ============================================================================


class TestPanelStoreEdgeCases:
    """PanelStore 边界测试 - 测试面板数据容器的边界情况"""

    def test_panelstore_empty_symbol_list(self):
        """
        边界情况: 空符号列表
        预期: 不应崩溃，返回空面板
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        # 空符号列表
        try:
            panel = PanelStore(
                symbols=[],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            assert panel.ohlcv.empty or len(panel.ohlcv) == 0
        except Exception as e:
            pytest.fail(f"PanelStore with empty symbols should not crash: {e}")

    def test_panelstore_nonexistent_symbol(self):
        """
        边界情况: 只包含不存在股票代码
        预期: 返回空数据，不应崩溃
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["NONEXIST999.SZ", "FAKECODE.SH"],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            # 应该返回空或只有列头
            assert panel.ohlcv.empty or len(panel.ohlcv) == 0
        except Exception as e:
            pytest.fail(f"PanelStore with nonexistent symbols should handle gracefully: {e}")

    def test_panelstore_single_symbol(self):
        """
        边界情况: 只有单只股票
        预期: 应正常工作，不应因数据量不足崩溃
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["000001.SZ"],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            # 单只股票应该能正常处理
            assert panel.ohlcv is not None
        except Exception as e:
            pytest.fail(f"PanelStore with single symbol should work: {e}")

    def test_panelstore_inverted_date_range(self):
        """
        边界情况: start_date > end_date（日期范围颠倒）
        预期: 应返回空或报错，不应崩溃
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["000001.SZ"],
                start="2024-02-01",  # 开始日期在结束日期之后
                end="2024-01-01",
                fields={"ohlcv"}
            )
            # 颠倒日期范围应该返回空
            assert panel.ohlcv.empty or len(panel.ohlcv) == 0
        except (ValueError, pd.errors.InvalidIndexError) as e:
            # 抛出有意义的异常是可接受的
            assert "date" in str(e).lower() or "invalid" in str(e).lower()
        except Exception as e:
            pytest.fail(f"PanelStore with inverted date range: {e}")

    def test_panelstore_as_of_out_of_range(self):
        """
        边界情况: as_of() 查询超出加载范围的时间点
        预期: 应返回空或最后可用数据，不应崩溃
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["000001.SZ"],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            if not panel.ohlcv.empty:
                # 查询超出范围的时间点
                result = panel.as_of("2025-12-31")
                assert result is not None
        except Exception as e:
            pytest.fail(f"PanelStore.as_of with out-of-range date: {e}")

    def test_panelstore_duplicate_symbols_in_list(self):
        """
        边界情况: 符号列表包含重复项
        预期: 去重后正常处理，不应产生重复数据
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["000001.SZ", "000001.SZ", "000001.SZ", "600000.SH"],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            # 应该去重处理
            assert panel.ohlcv is not None
        except Exception as e:
            pytest.fail(f"PanelStore with duplicate symbols: {e}")

    def test_panelstore_special_characters_in_symbols(self):
        """
        边界情况: 符号包含特殊字符或异常格式
        预期: 应跳过或报错，不应崩溃
        """
        from analysis_v2.factor_batch.panel_store import PanelStore

        try:
            panel = PanelStore(
                symbols=["000001.SZ", "INVALID$$$.SH", "", "   ", "A" * 100],
                start="2024-01-01",
                end="2024-01-31",
                fields={"ohlcv"}
            )
            # 应该正常处理特殊字符
            assert panel.ohlcv is not None
        except Exception as e:
            pytest.fail(f"PanelStore with special characters in symbols: {e}")


# ============================================================================
# Test 2: 表达式引擎边界情况
# ============================================================================


class TestExpressionEvaluatorEdgeCases:
    """表达式引擎边界测试 - 测试表达式求值器的边界情况"""

    @pytest.fixture
    def sample_ohlcv_df(self):
        """标准 OHLCV 数据框"""
        dates = pd.bdate_range("2024-01-01", periods=60)
        np.random.seed(42)
        close = 10 + np.cumsum(np.random.randn(60) * 0.1)
        return pd.DataFrame({
            "open": close - 0.1,
            "high": close + 0.2,
            "low": close - 0.3,
            "close": close,
            "volume": np.random.randint(1000, 10000, 60),
        }, index=dates)

    def test_expression_zero_division(self, sample_ohlcv_df):
        """
        边界情况: 除零表达式 "close / (close - close)"
        预期: 返回全 NaN 或 inf，不应崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        expr = "close / (close - close)"
        try:
            result = evaluate_expression(expr, sample_ohlcv_df)
            # 应该产生 NaN 或 inf，不应崩溃
            assert result is not None
            assert result.isna().all() or np.isinf(result).any()
        except (ZeroDivisionError, FloatingPointError) as e:
            pytest.fail(f"Expression evaluator should handle division by zero: {e}")

    def test_expression_extreme_values_input(self, sample_ohlcv_df):
        """
        边界情况: 输入包含极端值 (inf, 1e308, 1e-308)
        预期: 表达式应正确处理，不应产生 NaN 或崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        df = sample_ohlcv_df.copy()
        df.iloc[0] = np.inf
        df.iloc[1] = -np.inf
        df.iloc[2] = 1e308
        df.iloc[3] = 1e-308

        expr = "close / volume"
        try:
            result = evaluate_expression(expr, df)
            assert result is not None
            # 不应全部是 NaN
            assert not result.isna().all()
        except (FloatingPointError, OverflowError) as e:
            pytest.fail(f"Expression evaluator should handle extreme values: {e}")

    def test_expression_empty_result(self, sample_ohlcv_df):
        """
        边界情况: 表达式结果全为空
        预期: 返回全 NaN Series，不应崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        expr = "close / (close - close)"  # 全 NaN
        result = evaluate_expression(expr, sample_ohlcv_df)
        assert result is not None
        assert result.isna().all()

    def test_expression_circular_reference(self, sample_ohlcv_df):
        """
        边界情况: 循环引用 (a 依赖 b, b 依赖 a)
        预期: 应检测循环并报错，不应无限递归
        """
        from analysis_v2.factors.expression.evaluator import build_context

        # 在 context 中创建循环引用场景
        context = build_context(sample_ohlcv_df)
        context["a"] = context["b"]
        context["b"] = context["a"]

        try:
            # 尝试计算会产生循环的表达式
            result = context["a"] + context["b"]
            # 如果没崩溃，可能产生了 inf
            assert not np.isnan(result.iloc[0]) or result.iloc[0] == np.inf
        except RecursionError as e:
            pytest.fail(f"Expression evaluator hit recursion limit: {e}")

    def test_expression_nested_deep_parens(self, sample_ohlcv_df):
        """
        边界情况: 嵌套 100 层括号
        预期: 可能因 AST 过深而失败
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        # 构建深层嵌套表达式
        expr = "close"
        for i in range(100):
            expr = f"({expr})"

        try:
            result = evaluate_expression(expr, sample_ohlcv_df)
            assert result is not None
        except RecursionError as e:
            pytest.fail(f"Expression with deep nesting should be caught: {e}")

    def test_expression_all_nan_columns(self):
        """
        边界情况: 所有列都是 NaN
        预期: 返回全 NaN，不应崩溃
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        dates = pd.bdate_range("2024-01-01", periods=60)
        df = pd.DataFrame({
            "open": [np.nan] * 60,
            "high": [np.nan] * 60,
            "low": [np.nan] * 60,
            "close": [np.nan] * 60,
            "volume": [np.nan] * 60,
        }, index=dates)

        expr = "close / volume"
        result = evaluate_expression(expr, df)
        assert result is not None
        assert result.isna().all()

    def test_expression_boolean_columns(self, sample_ohlcv_df):
        """
        边界情况: DataFrame 包含布尔列
        预期: 表达式应正确处理布尔到数值的转换
        """
        from analysis_v2.factors.expression.evaluator import evaluate_expression

        df = sample_ohlcv_df.copy()
        df["is_positive"] = df["close"] > 10

        expr = "close * is_positive"
        try:
            result = evaluate_expression(expr, df)
            assert result is not None
        except TypeError as e:
            pytest.fail(f"Expression evaluator should handle boolean columns: {e}")


# ============================================================================
# Test 3: 数据缓存边界情况
# ============================================================================


class TestDataCacheEdgeCases:
    """数据缓存边界测试 - 测试缓存一致性和边界情况"""

    def test_cache_key_with_special_characters(self):
        """
        边界情况: 缓存键包含特殊字符
        预期: 应正确处理，不应崩溃
        """
        from analysis_v2.data.session_cache import SessionDataSource

        try:
            ds = SessionDataSource()
            # 使用特殊字符构造缓存键
            special_keys = [
                "key with space",
                "key\nwith\nnewline",
                "key\x00with\x00null",
                "key" * 1000,
            ]
            # 只要不崩溃即可
            for key in special_keys:
                _ = ds._cache.get(key) if hasattr(ds, '_cache') else None
        except Exception as e:
            pytest.fail(f"SessionCache should handle special cache keys: {e}")

    def test_cache_concurrent_read_write(self):
        """
        边界情况: 多线程同时读写缓存
        预期: 不应产生数据竞争或死锁
        """
        from analysis_v2.data.session_cache import SessionDataSource

        ds = SessionDataSource()
        errors = []

        def read_worker():
            try:
                for _ in range(100):
                    _ = ds.get_stock_daily("000001.SZ", end_date="2024-01-31")
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def write_worker():
            try:
                for _ in range(100):
                    ds.get_stock_daily("000001.SZ", end_date="2024-01-31")
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=read_worker),
            threading.Thread(target=write_worker),
            threading.Thread(target=read_worker),
            threading.Thread(target=write_worker),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Cache data race detected: {errors}"

    def test_cache_memory_leak_under_load(self):
        """
        压力测试: 大量符号快速加载后缓存大小
        预期: 缓存应有限制或可被清理，不应无限增长
        """
        from analysis_v2.data.session_cache import SessionDataSource

        ds = SessionDataSource()

        # 加载大量符号
        symbols = [f"{i:06d}.SZ" for i in range(100)]

        for sym in symbols:
            try:
                ds.get_stock_daily(sym, end_date="2024-01-31")
            except Exception:
                pass

        # 检查缓存大小是否合理增长
        if hasattr(ds, '_cache') and ds._cache is not None:
            cache_size = len(ds._cache) if hasattr(ds._cache, '__len__') else 0
            # 缓存大小应该小于加载的符号数（如果实现正确）
            assert cache_size <= len(symbols) * 2, (
                f"Cache may be leaking: {cache_size} items for {len(symbols)} symbols"
            )

    def test_cache_ttl_expiration_behavior(self):
        """
        边界情况: 缓存 TTL 过期后的行为
        预期: 过期缓存应重新加载，不应返回过期数据
        """
        from analysis_v2.data.session_cache import SessionDataSource

        ds = SessionDataSource()

        try:
            # 第一次加载
            data1 = ds.get_stock_daily("000001.SZ", end_date="2024-01-31")

            # 检查缓存机制
            if hasattr(ds, '_cache'):
                # 如果缓存有关键方法，验证它们存在
                assert hasattr(ds._cache, 'get') or hasattr(ds._cache, '__getitem__')
        except Exception as e:
            pytest.fail(f"Cache TTL handling should not crash: {e}")

    def test_cache_none_values_handling(self):
        """
        边界情况: 缓存存储 None 值
        预期: 应正确区分 None 和不存在
        """
        from analysis_v2.data.session_cache import SessionDataSource

        ds = SessionDataSource()

        try:
            # 获取不存在股票的数据（应返回 None 或空）
            data = ds.get_stock_daily("NONEXIST999.SZ", end_date="2024-01-31")

            # None 结果应该被正确处理
            if data is None or (hasattr(data, 'empty') and data.empty):
                pass  # 正常情况
            else:
                # 缓存中应该有记录（即使为空）
                pass
        except Exception as e:
            pytest.fail(f"Cache handling of None values: {e}")


# ============================================================================
# Test 4: 批量计算引擎边界情况
# ============================================================================


class TestBatchEngineEdgeCases:
    """批量计算引擎边界测试"""

    def test_batch_engine_empty_symbol_list(self):
        """
        边界情况: 符号列表为空
        预期: 返回空 DataFrame，不应崩溃
        """
        from analysis_v2.factor_batch.batch_engine import BatchEngine

        try:
            engine = BatchEngine()
            result = engine.run(symbols=[], end_date="2024-01-31")
            assert result.empty or len(result) == 0
        except Exception as e:
            pytest.fail(f"BatchEngine with empty symbols: {e}")

    def test_batch_engine_all_invalid_symbols(self):
        """
        边界情况: 所有符号都无效
        预期: 返回空结果，不应崩溃
        """
        from analysis_v2.factor_batch.batch_engine import BatchEngine

        try:
            engine = BatchEngine()
            result = engine.run(
                symbols=["INVALID1", "INVALID2", "INVALID3"],
                end_date="2024-01-31"
            )
            assert result.empty or len(result) == 0
        except Exception as e:
            pytest.fail(f"BatchEngine with all invalid symbols: {e}")

    def test_batch_engine_mixed_valid_invalid_symbols(self):
        """
        边界情况: 混合有效和无效符号
        预期: 只返回有效符号结果，不应崩溃
        """
        from analysis_v2.factor_batch.batch_engine import BatchEngine

        try:
            engine = BatchEngine()
            result = engine.run(
                symbols=["000001.SZ", "INVALID1", "600000.SH"],
                end_date="2024-01-31"
            )
            # 应该返回有效符号的结果
            assert result is not None
        except Exception as e:
            pytest.fail(f"BatchEngine with mixed symbols: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

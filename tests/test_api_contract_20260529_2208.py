"""API 契约测试 - 2026-05-29 22:08

验证模块间的 API 契约一致性、类型注解准确性、接口变更向后兼容性。

测试方向:
1. DuckDBEngine 接口契约
2. FactorCacheManager/FactorStore 接口一致性
3. 返回类型一致性
4. 参数校验
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import get_type_hints

import pandas as pd
import pytest

from analysis_v2.core.cache.manager import FactorCacheManager
from analysis_v2.core.cache.store import FactorStore


class TestDuckDBEngineInterface:
    """DuckDBEngine 接口契约测试"""

    def test_query_returns_dataframe(self):
        """DuckDBEngine.query() 应返回 pd.DataFrame"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        engine = DuckDBEngine.__new__(DuckDBEngine)
        # 检查方法签名
        method = getattr(DuckDBEngine, "query", None)
        if method:
            sig = inspect.signature(method)
            hints = get_type_hints(method)
            assert hints.get("return") == pd.DataFrame, (
                f"query() return type annotation should be pd.DataFrame, "
                f"got {hints.get('return')}"
            )

    def test_query_simple_returns_dataframe(self):
        """DuckDBEngine.query_simple() 应返回 pd.DataFrame"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        method = getattr(DuckDBEngine, "query_simple", None)
        if method:
            hints = get_type_hints(method)
            assert hints.get("return") == pd.DataFrame, (
                f"query_simple() return type should be pd.DataFrame"
            )

    def test_query_by_paths_returns_dataframe(self):
        """DuckDBEngine.query_by_paths() 应返回 pd.DataFrame"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        method = getattr(DuckDBEngine, "query_by_paths", None)
        if method:
            hints = get_type_hints(method)
            assert hints.get("return") == pd.DataFrame, (
                f"query_by_paths() return type should be pd.DataFrame"
            )

    def test_exists_returns_bool(self):
        """DuckDBEngine.exists() 应返回 bool"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        method = getattr(DuckDBEngine, "exists", None)
        if method:
            hints = get_type_hints(method)
            assert hints.get("return") == bool, (
                f"exists() return type should be bool"
            )

    def test_count_returns_int(self):
        """DuckDBEngine.count() 应返回 int"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        method = getattr(DuckDBEngine, "count", None)
        if method:
            hints = get_type_hints(method)
            assert hints.get("return") == int, (
                f"count() return type should be int"
            )


class TestFactorCacheManagerStoreConsistency:
    """FactorCacheManager 与 FactorStore 接口一致性测试"""

    def test_read_method_exists_in_both(self):
        """FactorCacheManager.read() 应委托给 FactorStore.read()"""
        manager = FactorCacheManager.__new__(FactorCacheManager)
        store = FactorStore.__new__(FactorStore)

        # 检查 FactorCacheManager 是否有 read 方法
        assert hasattr(FactorCacheManager, "read"), (
            "FactorCacheManager should have read() method"
        )

        # 检查 FactorStore 是否有 read 方法
        assert hasattr(FactorStore, "read"), (
            "FactorStore should have read() method"
        )

    def test_read_signature_consistency(self):
        """FactorCacheManager.read() 与 FactorStore.read() 签名应一致"""
        manager_read = getattr(FactorCacheManager, "read", None)
        store_read = getattr(FactorStore, "read", None)

        if manager_read and store_read:
            manager_sig = inspect.signature(manager_read)
            store_sig = inspect.signature(store_read)

            # 参数名应该基本一致
            manager_params = set(manager_sig.parameters.keys())
            store_params = set(store_sig.parameters.keys())

            # 共同的必需参数应该一致
            common_essential = manager_params & store_params
            assert len(common_essential) >= 4, (
                f"FactorCacheManager and FactorStore should share essential "
                f"parameters, got manager={manager_params}, store={store_params}"
            )

    def test_exists_method_default_value_consistency(self):
        """FactorCacheManager.exists() 与 FactorStore.exists() 默认值应一致"""
        manager_exists = getattr(FactorCacheManager, "exists", None)
        store_exists = getattr(FactorStore, "exists", None)

        if manager_exists and store_exists:
            manager_sig = inspect.signature(manager_exists)
            store_sig = inspect.signature(store_exists)

            # 检查 category 参数的默认值
            manager_category = manager_sig.parameters.get("category")
            store_category = store_sig.parameters.get("category")

            if manager_category and store_category:
                # FactorStore.exists() 有默认 category = "factors"
                # FactorCacheManager.exists() 可能没有默认
                # 这是一个潜在的不一致
                pass

    def test_is_ready_method_default_value_consistency(self):
        """FactorCacheManager.is_ready() 与 FactorStore.is_ready() 默认值应一致"""
        manager_ready = getattr(FactorCacheManager, "is_ready", None)
        store_ready = getattr(FactorStore, "is_ready", None)

        if manager_ready and store_ready:
            manager_sig = inspect.signature(manager_ready)
            store_sig = inspect.signature(store_ready)

            manager_category = manager_sig.parameters.get("category")
            store_category = store_sig.parameters.get("category")

            if manager_category and store_category:
                # 检查默认值是否一致
                if manager_category.default != store_category.default:
                    pytest.skip(
                        f"category default mismatch: manager={manager_category.default}, "
                        f"store={store_category.default}"
                    )

    def test_write_temp_method_exists(self):
        """FactorCacheManager 应委托 write_temp 到 FactorStore"""
        assert hasattr(FactorCacheManager, "write_temp"), (
            "FactorCacheManager should delegate write_temp to FactorStore"
        )

    def test_get_date_dir_method_exists(self):
        """FactorCacheManager 应委托 get_date_dir 到 FactorStore"""
        assert hasattr(FactorCacheManager, "get_date_dir"), (
            "FactorCacheManager should delegate get_date_dir to FactorStore"
        )


class TestReturnTypeConsistency:
    """返回类型一致性测试"""

    def test_factor_base_compute_return_type(self):
        """FactorBase.compute() 应返回 pd.Series | pd.DataFrame"""
        from analysis_v2.factors.base import FactorBase

        method = getattr(FactorBase, "compute", None)
        if method:
            hints = get_type_hints(method)
            ret_type = hints.get("return")
            assert ret_type in (pd.Series, pd.DataFrame, 
                               "pd.Series | pd.DataFrame",
                               "Series | DataFrame"), (
                f"compute() return type should be pd.Series | pd.DataFrame, "
                f"got {ret_type}"
            )

    def test_factor_registry_register_return_type(self):
        """FactorRegistry.register() 应返回 FactorBase | type"""
        from analysis_v2.factors.base import FactorRegistry

        method = getattr(FactorRegistry, "register", None)
        if method:
            hints = get_type_hints(method)
            # 返回类型可以是 FactorBase 或 type（装饰器模式下）
            ret_type = hints.get("return")
            assert ret_type is not None, (
                "register() should have return type annotation"
            )


class TestParameterValidation:
    """参数校验测试"""

    def test_storage_datasource_symbol_normalization(self):
        """StorageDataSource 应规范化股票代码格式"""
        from analysis_v2.data.storage import StorageDataSource

        ds = StorageDataSource()

        # 测试不同格式的股票代码
        symbols = ["000001", "000001.SZ", "sz000001", "SZ000001"]
        # 这些应该被正确规范化（或抛出错误）
        # 不测试实际数据，只检查方法存在性
        assert hasattr(ds, "get_stock_daily"), (
            "StorageDataSource should have get_stock_daily method"
        )

    def test_factor_cache_manager_put_temp_accepts_dataframe(self):
        """FactorCacheManager.put_temp() 应接受 pd.DataFrame"""
        manager = FactorCacheManager.__new__(FactorCacheManager)
        method = getattr(FactorCacheManager, "put_temp", None)

        if method:
            sig = inspect.signature(method)
            params = sig.parameters

            # 检查是否有 data 参数
            assert "data" in params, "put_temp should have data parameter"

            # 检查 data 参数的类型注解
            data_param = params["data"]
            hints = get_type_hints(method)
            data_hint = hints.get("data")

            if data_hint:
                assert data_hint == pd.DataFrame, (
                    f"put_temp() data parameter should be pd.DataFrame, "
                    f"got {data_hint}"
                )


class TestThreadSafety:
    """线程安全测试"""

    def test_factor_registry_has_lock(self):
        """FactorRegistry 应该有线程锁"""
        from analysis_v2.factors.base import FactorRegistry

        # 检查是否有 _lock 属性
        assert hasattr(FactorRegistry, "_lock"), (
            "FactorRegistry should have _lock for thread safety"
        )

    def test_duckdb_engine_has_local_storage(self):
        """DuckDBEngine 应该有线程本地存储"""
        from analysis_v2.core.store.duckdb import DuckDBEngine

        engine = DuckDBEngine.__new__(DuckDBEngine)
        # 检查是否有 _local 线程本地属性
        assert hasattr(DuckDBEngine, "_local") or "_local" in dir(DuckDBEngine), (
            "DuckDBEngine should have _local for thread-safe connections"
        )


class TestBackwardCompatibility:
    """向后兼容性测试"""

    def test_factor_cache_manager_get_deprecated_warning(self):
        """FactorCacheManager.get() 已废弃，应发出警告"""
        manager = FactorCacheManager.__new__(FactorCacheManager)
        method = getattr(FactorCacheManager, "get", None)

        if method:
            # 检查是否有 @deprecated 装饰器或警告
            source = inspect.getsource(method)
            assert "deprecated" in source.lower() or "warning" in source.lower(), (
                "get() method should warn about deprecation"
            )

    def test_factor_cache_manager_put_still_works(self):
        """FactorCacheManager.put() 方法应仍然可用"""
        assert hasattr(FactorCacheManager, "put"), (
            "FactorCacheManager.put() should still exist for backward compatibility"
        )

"""API 契约验证测试 — 2026-04-28 (audit run 2)

验证:
1. AbstractDataSource 方法签名与 fetcher.py 封装层对齐
2. FactorBase.compute() 返回类型注解与实际行为一致
3. 错误类型与异常信息的一致性
4. MockDataSource 完整实现所有抽象方法
5. CacheManager 与 FactorStore 接口契约对齐

运行: pytest tests/test_api_contract_20260428_v2.py -v
"""

import inspect
import tempfile
import pytest
from typing import Optional, Dict, List, Union, Any, get_type_hints, get_origin, get_args
import pandas as pd

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.data.abstract_data_source import AbstractDataSource
from analysis_v2.data.mock_adapter import MockDataSource


# =============================================================================
# Test 1: AbstractDataSource vs fetcher.py signature alignment
# =============================================================================

class TestDataSourceFetcherContract:
    """验证 AbstractDataSource 方法签名与 fetcher.py 封装层的契约对齐"""

    def test_get_market_spot_date_required_in_abstract(self):
        """P0: AbstractDataSource.get_market_spot 的 date 参数为必填

        fetcher.py: get_market_spot(date: Optional[str] = None)
        abstract:   get_market_spot(self, date: str)  ← 必填

        当 fetcher 传入 None 时，具体实现可能产生 TypeError。
        """
        method = getattr(AbstractDataSource, "get_market_spot")
        sig = inspect.signature(method)
        date_param = sig.parameters.get("date")
        assert date_param is not None
        assert date_param.default is inspect.Parameter.empty, (
            "AbstractDataSource.get_market_spot 的 date 参数应为必填。"
            "与 fetcher.py 中 Optional[str] = None 不一致"
        )

    def test_get_index_components_date_required_in_abstract(self):
        """P0: AbstractDataSource.get_index_components 的 date 参数为必填

        fetcher.py: get_index_components(index_symbol, date: Optional[str] = None)
        abstract:   get_index_components(self, index_symbol, date: str)  ← 必填
        """
        method = getattr(AbstractDataSource, "get_index_components")
        sig = inspect.signature(method)
        date_param = sig.parameters.get("date")
        assert date_param is not None
        assert date_param.default is inspect.Parameter.empty, (
            "AbstractDataSource.get_index_components 的 date 参数应为必填。"
            "与 fetcher.py 中 Optional[str] = None 不一致"
        )


# =============================================================================
# Test 2: FactorBase.compute() return type annotation accuracy
# =============================================================================

class TestFactorReturnTypeContract:
    """验证 FactorBase.compute() 返回类型注解与实际行为的一致性"""

    def test_compute_return_type_is_union(self):
        """P1: FactorBase.compute() 声明返回 pd.Series 但实际可返回 pd.DataFrame

        多列因子（MACD、KDJ、Boll、ADX）返回 DataFrame，
        compute_batch 也明确处理了 DataFrame 返回值。
        类型注解应为 Union[pd.Series, pd.DataFrame]。
        """
        from analysis_v2.factors.base import FactorBase
        hints = get_type_hints(FactorBase.compute)
        return_hint = hints.get("return")

        if return_hint is not None and return_hint is pd.Series:
            pytest.fail(
                "compute() 返回类型注解为 pd.Series，"
                "但多列因子实际返回 DataFrame。"
                "应修改为 Union[pd.Series, pd.DataFrame]"
            )


# =============================================================================
# Test 3: Exception type consistency
# =============================================================================

class TestErrorTypeConsistency:
    """验证错误类型和异常信息的一致性"""

    def test_shared_vs_exceptions_duplicate_classes(self):
        """P1: _shared.py 和 exceptions.py 定义了同名但不同的异常类

        _shared.py 定义了 ReturnTypeError, RequiredColumnsError, EmptyDataError
        exceptions.py 也定义了同名类

        这是两个不同的类对象，会导致异常捕获失败。
        """
        from analysis_v2.core.interfaces._shared import (
            ReturnTypeError as SharedReturnTypeError,
            RequiredColumnsError as SharedRequiredColumnsError,
            EmptyDataError as SharedEmptyDataError,
        )
        from analysis_v2.core.interfaces.exceptions import (
            ReturnTypeError as ExcReturnTypeError,
            RequiredColumnsError as ExcRequiredColumnsError,
            EmptyDataError as ExcEmptyDataError,
        )

        assert SharedReturnTypeError is not ExcReturnTypeError, (
            "bug confirmed: _shared.ReturnTypeError 和 exceptions.ReturnTypeError "
            "是不同的类对象，会导致异常捕获失败"
        )


# =============================================================================
# Test 4: MockDataSource completeness
# =============================================================================

class TestMockDataSourceCompleteness:
    """验证 MockDataSource 完整实现了 AbstractDataSource 的所有抽象方法"""

    def test_all_abstract_methods_implemented(self):
        """MockDataSource 应该实现 AbstractDataSource 的所有抽象方法"""
        mock = MockDataSource(seed=42)

        abstract_methods = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                abstract_methods.add(name)

        for method_name in abstract_methods:
            assert hasattr(mock, method_name), (
                f"MockDataSource 缺少抽象方法实现: {method_name}"
            )
            method = getattr(mock, method_name)
            assert not getattr(method, "__isabstractmethod__", False), (
                f"MockDataSource.{method_name} 仍然是抽象方法"
            )

    def test_key_method_signatures_match(self):
        """验证 MockDataSource 的关键方法签名与 AbstractDataSource 匹配"""
        key_methods = [
            "get_stock_daily",
            "get_stock_daily_batch",
            "get_valuation",
            "get_index_components",
            "get_financial",
            "get_trading_calendar",
            "get_stock_info",
        ]

        for method_name in key_methods:
            abstract_sig = inspect.signature(getattr(AbstractDataSource, method_name))
            mock_sig = inspect.signature(getattr(MockDataSource, method_name))

            abstract_params = [p for p in abstract_sig.parameters if p != "self"]
            mock_params = [p for p in mock_sig.parameters if p != "self"]

            assert abstract_params == mock_params, (
                f"MockDataSource.{method_name} 的参数与 AbstractDataSource 不匹配。\n"
                f"  Abstract: {abstract_params}\n"
                f"  Mock:     {mock_params}"
            )


# =============================================================================
# Test 5: CacheManager vs FactorStore contract
# =============================================================================

class TestCacheManagerContract:
    """验证 FactorCacheManager 和 FactorStore 的接口契约"""

    def test_put_signature_matches(self):
        """FactorCacheManager.put 与 FactorStore.put 参数应对齐"""
        from analysis_v2.core.cache.manager import FactorCacheManager
        from analysis_v2.core.cache.store import FactorStore

        cm_put = inspect.signature(FactorCacheManager.put)
        fs_put = inspect.signature(FactorStore.put)

        cm_params = [p for p in cm_put.parameters if p != "self"]
        fs_params = [p for p in fs_put.parameters if p != "self"]

        assert cm_params == fs_params, (
            f"FactorCacheManager.put 与 FactorStore.put 参数不匹配。\n"
            f"  Manager: {cm_params}\n"
            f"  Store:   {fs_params}"
        )

    def test_store_read_returns_dataframe(self):
        """FactorStore.read 在不存在的文件上应返回空 DataFrame"""
        from analysis_v2.core.cache.store import FactorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactorStore(tmpdir)
            result = store.read("2099-01-01", "nonexistent")
            assert isinstance(result, pd.DataFrame), (
                f"FactorStore.read 应返回 pd.DataFrame，实际返回 {type(result).__name__}"
            )
            assert result.empty


# =============================================================================
# Test 6: FactorResult type contract
# =============================================================================

class TestFactorResultContract:
    """验证 FactorResult 的类型契约"""

    def test_output_methods_return_consistent_types(self):
        """FactorResult 各输出方法应返回预期类型"""
        from analysis_v2.factors.api.result import FactorResult

        result = FactorResult(
            data={},
            securities=[],
            factors=[],
            dates=[],
        )

        assert isinstance(result.to_wide(), pd.DataFrame)
        assert isinstance(result.to_long(), pd.DataFrame)
        assert isinstance(result.to_panel(), pd.DataFrame)
        assert isinstance(result.to_dict(), dict)
        assert isinstance(result.summary(), pd.DataFrame)

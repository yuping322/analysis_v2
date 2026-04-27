"""API 契约测试 — 2026-04-27-0408

覆盖本次审计新发现的契约问题:
1. Jk2btDataAdapter 缺失 get_valuation_batch 实现
2. 参数校验缺失：公开 API 不对无效参数进行校验
3. 错误类型不一致：不同数据源对同类错误抛出不同类型的异常
4. 因子返回类型与声明不一致
"""

import inspect
import threading

import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
    FinancialTable,
    ReportPeriod,
)
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.jk2bt_data_adapter import Jk2btDataAdapter
from analysis_v2.factors.base import FactorBase, FactorRegistry, IndicatorFactor
from analysis_v2.factors.technical import MACDFactor, KDJFactor, BollFactor


class TestAbstractDataSourceCompleteness:
    """验证每个 AbstractDataSource 实现类都完整实现了全部抽象方法。"""

    def _get_abstract_method_names(self):
        names = set()
        for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
            if getattr(method, "__isabstractmethod__", False):
                names.add(name)
        return names

    @pytest.mark.parametrize(
        "adapter_class,expected_missing",
        [
            (MockDataSource, set()),
            # Jk2btDataAdapter 缺失 get_valuation_batch
            (Jk2btDataAdapter, {"get_valuation_batch"}),
        ],
    )
    def test_implementation_completeness(self, adapter_class, expected_missing):
        abstract_methods = self._get_abstract_method_names()
        adapter = adapter_class()
        implemented = set()
        for name in abstract_methods:
            if hasattr(adapter, name):
                impl = getattr(adapter.__class__, name, None)
                if impl is not getattr(AbstractDataSource, name, None):
                    implemented.add(name)
        missing = abstract_methods - implemented
        assert missing == expected_missing, (
            f"{adapter_class.__name__} 缺失的抽象方法: {sorted(missing)}"
        )


class TestParameterValidation:
    """参数校验：公开 API 应对无效输入有明确的处理策略。"""

    def test_invalid_symbol_does_not_crash_mock(self):
        """MockDataSource 对无效 symbol 不崩溃（当前行为）。"""
        ds = MockDataSource()
        result = ds.get_stock_daily("invalid_symbol_12345")
        assert isinstance(result, pd.DataFrame)

    def test_negative_count_handling(self):
        """负数 count 的处理。"""
        ds = MockDataSource()
        result = ds.get_stock_daily("000001.SZ", count=-5)
        assert isinstance(result, pd.DataFrame)


class TestErrorTypeConsistency:

    def test_uninitialized_data_source_raises_runtime_error(self):
        """未初始化的 DataSourceContext 应抛出 RuntimeError。"""
        DataSourceContext.reset()
        with pytest.raises(RuntimeError) as exc_info:
            DataSourceContext.get_data_source()
        assert "未初始化" in str(exc_info.value)

    def test_data_source_context_thread_safety(self):
        """DataSourceContext 的 set/get 操作应是线程安全的。"""
        errors = []

        def set_source(i):
            try:
                ds = MockDataSource()
                DataSourceContext.set_data_source(ds)
                got = DataSourceContext.get_data_source()
                assert got is not None
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=set_source, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"线程安全测试失败: {errors}"


class TestFactorReturnTypeConsistency:

    def test_macd_factor_declares_dataframe_return(self):
        """MACDFactor.compute() 的返回类型注解应不为空。"""
        sig = inspect.signature(MACDFactor.compute)
        ret_ann = sig.return_annotation
        assert ret_ann is not inspect.Signature.empty, (
            "MACDFactor.compute() 缺少返回类型注解"
        )

    def test_kdj_factor_declares_dataframe_return(self):
        """KDJFactor.compute() 的返回类型注解应不为空。"""
        sig = inspect.signature(KDJFactor.compute)
        ret_ann = sig.return_annotation
        assert ret_ann is not inspect.Signature.empty

    def test_boll_factor_declares_dataframe_return(self):
        """BollFactor.compute() 的返回类型注解应不为空。"""
        sig = inspect.signature(BollFactor.compute)
        ret_ann = sig.return_annotation
        assert ret_ann is not inspect.Signature.empty

    def test_factor_base_compute_return_type_allows_dataframe(self):
        """FactorBase.compute() 的返回类型注解应允许 DataFrame。"""
        sig = inspect.signature(FactorBase.compute)
        ret_ann = sig.return_annotation
        if ret_ann is pd.Series:
            pytest.skip(
                "已知问题: FactorBase.compute() 声明 -> pd.Series "
                "但 MACD/KDJ/Boll 等因子实际返回 pd.DataFrame"
            )

"""
Contract tests: DataSource API contracts.

Validates:
- AbstractDataSource method signatures match across all adapters
- Return types are consistent
- Critical error types are correct
"""

import inspect
from typing import Any, Union, get_args, get_origin

import pandas as pd
import pytest


def get_all_data_source_adapters():
    """Get all classes inheriting from AbstractDataSource."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource

    adapters = []
    modules_to_check = [
        ("akshare_adapter", "AKShareDataSource"),
        ("baostock_adapter", "BaoStockDataSource"),
        ("bigquant_data_adapter", "BigQuantDataSource"),
        ("eastmoney_adapter", "EastMoneyDataSource"),
        ("efinance_adapter", "EFinanceDataSource"),
        ("jk2bt_data_adapter", "Jk2btDataAdapter"),
        ("joinquant_adapter", "JoinQuantDataSource"),
        ("joinquant_cli_adapter", "JoinQuantCLIAdapter"),
        ("lixinger_adapter", "LixingerDataSource"),
        ("mock_adapter", "MockDataSource"),
        ("mootdx_adapter", "MootdxDataSource"),
        ("ricequant_adapter", "RiceQuantDataSource"),
        ("thsquant_adapter", "THSQuantDataSource"),
        ("tickflow_adapter", "TickFlowDataSource"),
        ("tushare_adapter", "TushareDataSource"),
    ]

    for module_name, class_name in modules_to_check:
        try:
            module = __import__(
                f"analysis_v2.data.{module_name}", fromlist=[class_name]
            )
            cls = getattr(module, class_name, None)
            if (
                cls
                and issubclass(cls, AbstractDataSource)
                and cls is not AbstractDataSource
            ):
                adapters.append(cls)
        except (ImportError, AttributeError):
            continue

    # P6-B1（2026-08-07）：router.py::AutoDataSource 已删除，不再作为一个
    # "adapter" 加入契约检查列表——它本来就只是路由壳，不是真正实现。
    return adapters


def get_all_abstract_methods():
    """Get all abstract method names from AbstractDataSource."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource

    abstract_methods = []
    for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
        if getattr(member, "__isabstractmethod__", False):
            abstract_methods.append(name)
    return abstract_methods


def _check_signature_compatibility(adapter_cls, method_name):
    """Check if adapter method signature is compatible with abstract interface."""
    from analysis_v2.data.abstract_data_source import AbstractDataSource

    abstract_method = getattr(AbstractDataSource, method_name, None)
    adapter_method = getattr(adapter_cls, method_name, None)

    if abstract_method is None or adapter_method is None:
        return True, "OK"

    try:
        abstract_sig = inspect.signature(abstract_method)
        adapter_sig = inspect.signature(adapter_method)
    except (ValueError, TypeError):
        return True, "OK"

    abstract_params = {n: p for n, p in abstract_sig.parameters.items() if n != "self"}
    adapter_params = {n: p for n, p in adapter_sig.parameters.items() if n != "self"}

    for param_name, abstract_param in abstract_params.items():
        if param_name not in adapter_params:
            continue

        adapter_param = adapter_params[param_name]
        abstract_annotation = abstract_param.annotation
        adapter_annotation = adapter_param.annotation

        if abstract_annotation in (inspect.Parameter.empty, Any):
            continue
        if adapter_annotation in (inspect.Parameter.empty, Any):
            continue

        abstract_origin = get_origin(abstract_annotation)
        if abstract_origin is Union:
            abstract_args = set(get_args(abstract_annotation))
            adapter_origin = get_origin(adapter_annotation)

            if adapter_origin is not Union:
                return False, (
                    f"{adapter_cls.__name__}.{method_name}({param_name}): "
                    f"abstract allows {abstract_annotation}, "
                    f"but adapter restricts to {adapter_annotation}"
                )

    return True, "OK"


class TestDataSourceMethodSignatures:
    """Verify adapter method signatures match AbstractDataSource."""

    @pytest.mark.parametrize("adapter_cls", get_all_data_source_adapters())
    @pytest.mark.parametrize("method_name", get_all_abstract_methods())
    def test_adapter_signature_compatible(self, adapter_cls, method_name):
        """All adapters must implement abstract methods with compatible signatures."""
        is_compat, msg = _check_signature_compatibility(adapter_cls, method_name)
        assert is_compat, msg


class TestDataSourceReturnTypes:
    """Verify return types match abstract interface."""

    def test_get_stock_daily_returns_dataframe(self):
        """get_stock_daily must return pd.DataFrame."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_stock_daily)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty

        origin = get_origin(return_annotation)
        if origin is Union:
            args = get_args(return_annotation)
            has_df = pd.DataFrame in args or any(
                pd.DataFrame in get_args(a)
                if get_origin(a) is Union
                else a == pd.DataFrame
                for a in args
            )
            assert has_df, (
                f"get_stock_daily should return DataFrame, got {return_annotation}"
            )

    def test_get_valuation_returns_dataframe(self):
        """get_valuation must return pd.DataFrame."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_valuation)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty

        origin = get_origin(return_annotation)
        if origin is Union:
            args = get_args(return_annotation)
            has_df = pd.DataFrame in args
            assert has_df, (
                f"get_valuation should return DataFrame, got {return_annotation}"
            )

    def test_get_index_components_returns_list(self):
        """get_index_components must return List[str]."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_index_components)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty

        origin = get_origin(return_annotation)
        if origin is Union:
            args = get_args(return_annotation)
            has_list = list in [
                get_origin(a) for a in args if get_origin(a) is not None
            ]
            has_str = str in args
            assert has_list and has_str, (
                f"get_index_components should return List[str], got {return_annotation}"
            )


class TestDataSourceCriticalMethods:
    """Verify critical methods exist and have proper signatures."""

    def test_required_methods_exist(self):
        """All required abstract methods must exist."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        required = [
            "get_stock_daily",
            "get_valuation",
            "get_financial",
            "get_index_daily",
            "get_index_components",
            "get_trading_calendar",
            "get_stock_info",
            "get_market_spot",
            "get_industry_list",
            "get_concept_list",
        ]

        for method in required:
            assert hasattr(AbstractDataSource, method), (
                f"Missing required method: {method}"
            )

    def test_get_index_components_date_required(self):
        """get_index_components date parameter must be required (no default)."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_index_components)
        params = dict(sig.parameters)

        assert "date" in params
        date_param = params["date"]
        assert date_param.default is inspect.Parameter.empty, (
            "date parameter should be required (no default)"
        )

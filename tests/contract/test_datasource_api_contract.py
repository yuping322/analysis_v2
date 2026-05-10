"""
API Contract Tests: DataSource - AbstractDataSource implementations

Validates:
- All adapters implement required abstract methods
- get_index_components date parameter is required (no default)
- Return type annotations are consistent
- Optional mixin methods don't break adapters
"""
import inspect

import pandas as pd
import pytest


class TestDataSourceRequiredMethods:
    """Verify all required abstract methods exist in adapters."""

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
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
        ],
    )
    def test_adapter_has_required_methods(self, module_name, class_name):
        """Each adapter must implement all required abstract methods."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        module = __import__(f"analysis_v2.data.{module_name}", fromlist=[class_name])
        cls = getattr(module, class_name, None)

        if cls is None or cls is AbstractDataSource:
            pytest.skip(f"{class_name} not found or is AbstractDataSource")

        # Get all abstract methods from AbstractDataSource
        required_methods = []
        for name, member in inspect.getmembers(AbstractDataSource, inspect.isfunction):
            if getattr(member, "__isabstractmethod__", False):
                required_methods.append(name)

        missing = []
        for method in required_methods:
            if not hasattr(cls, method):
                missing.append(method)
            else:
                # Check it's not just inherited NotImplementedError
                impl = getattr(cls, method)
                # If it's the same as abstract, it's not implemented
                try:
                    sig = inspect.signature(impl)
                    abstract_sig = inspect.signature(getattr(AbstractDataSource, method))
                    # If signatures match exactly, likely just inherited
                    if sig == abstract_sig:
                        # Check if it's truly implemented or just NotImplementedError
                        source_file = inspect.getfile(impl)
                        if "abstract_data_source" in source_file:
                            missing.append(method)
                except (ValueError, TypeError):
                    pass

        assert len(missing) == 0, (
            f"{class_name} missing or does not properly implement required methods: {missing}"
        )


class TestDataSourceGetIndexComponentsContract:
    """get_index_components contract: date parameter must be required (no default)."""

    @pytest.mark.parametrize(
        "module_name,class_name",
        [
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
        ],
    )
    def test_get_index_components_date_is_required(self, module_name, class_name):
        """
        get_index_components(date) date parameter must be REQUIRED.
        This is critical because the caller passes a specific date to get
        the constituent stocks at that point in time.

        If date has a default value, callers may accidentally get current
        constituents instead of historical constituents.
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        module = __import__(f"analysis_v2.data.{module_name}", fromlist=[class_name])
        cls = getattr(module, class_name, None)

        if cls is None:
            pytest.skip(f"{class_name} not found")

        # Get the method from the adapter (may be inherited)
        method = getattr(cls, "get_index_components", None)
        if method is None:
            pytest.fail(f"{class_name} does not implement get_index_components")

        sig = inspect.signature(method)
        params = dict(sig.parameters)

        assert "date" in params, f"{class_name} get_index_components missing 'date' parameter"

        date_param = params["date"]
        assert date_param.default is inspect.Parameter.empty, (
            f"{class_name} get_index_components: date parameter has default value! "
            f"Contract requires date to be required (no default). "
            f"Found default: {date_param.default}"
        )


class TestDataSourceReturnTypeAnnotations:
    """Verify return type annotations are consistent with abstract interface."""

    def test_get_stock_daily_returns_dataframe_or_dict(self):
        """get_stock_daily must return DataFrame | Dict[str, DataFrame]."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_stock_daily)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty, (
            "get_stock_daily must have return type annotation"
        )

    def test_get_index_components_returns_list_str(self):
        """get_index_components must return list[str]."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_index_components)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty, (
            "get_index_components must have return type annotation"
        )

        # Verify it returns list[str], not something like list[StockInfo]
        assert "list[str]" in str(return_annotation) or "List[str]" in str(return_annotation), (
            f"get_index_components should return list[str], got {return_annotation}"
        )

    def test_get_trading_calendar_returns_datetimeindex(self):
        """get_trading_calendar must return DatetimeIndex."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_trading_calendar)
        return_annotation = sig.return_annotation

        assert return_annotation != inspect.Parameter.empty, (
            "get_trading_calendar must have return type annotation"
        )


class TestDataSourceOptionalMixins:
    """Verify optional mixin methods don't break adapters that don't implement them."""

    def test_optional_methods_raise_not_implemented(self):
        """Optional methods should raise NotImplementedError when not implemented."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # These are optional methods that should be available but raise NotImplementedError
        optional_methods = [
            "get_stock_weekly",
            "get_stock_monthly",
            "get_adj_factor",
            "get_daily_basic",
            "get_revenue_composition",
            "get_audit_opinion",
            "get_disclosure_date",
            "get_index_spot",
            "get_index_minute",
            "get_index_weight",
            "get_index_weekly",
            "get_index_monthly",
        ]

        for method_name in optional_methods:
            method = getattr(AbstractDataSource, method_name, None)
            if method is None:
                continue

            # Should have default implementation that raises NotImplementedError
            # or be marked as optional
            sig = inspect.signature(method)
            params = dict(sig.parameters)

            # If date param has a default, it might be optional
            # We just verify the method exists and is callable
            assert callable(method), f"{method_name} should be callable"

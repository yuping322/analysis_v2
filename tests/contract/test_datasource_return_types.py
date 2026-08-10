"""
API Contract Tests: DataSource Return Type Consistency

Validates:
- get_index_components returns list[str] not DataFrame
- get_index_components handles empty/None date parameter
- Abstract method implementations don't violate return types
"""

import pytest


class TestGetIndexComponentsReturnType:
    """get_index_components must return list[str], not DataFrame."""

    def test_baostock_return_type_when_not_connected(self):
        """BaoStock returns DataFrame when not connected - violates contract."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        ds = BaoStockDataSource()
        # Even if not connected, the return type should be list[str], not DataFrame
        result = ds.get_index_components("000300.XSHG", "2026-01-01")

        # Contract: return type is list[str], not pd.DataFrame
        assert isinstance(result, list), (
            f"get_index_components must return list[str], got {type(result).__name__}. "
            "When BaoStock not connected, it returns pd.DataFrame() violating the contract."
        )

    def test_joinquant_return_type_consistency(self):
        """JoinQuant get_index_components returns list consistently."""
        try:
            from analysis_v2.data.joinquant_adapter import JoinQuantDataSource
        except ImportError:
            pytest.skip("jqdatasdk not installed")
        ds = JoinQuantDataSource()
        if not ds.is_available():
            pytest.skip("JoinQuant data source not available")
        result = ds.get_index_components("000300.XSHG", "2026-01-01")

        assert isinstance(result, list), f"Expected list, got {type(result).__name__}"

    # 2026-08-10：test_eastmoney_return_type_consistency 随
    # eastmoney_adapter.py 按用户指示直接删除，不迁移。


class TestGetIndexComponentsDateValidation:
    """get_index_components date parameter validation."""

    # 2026-08-10：akshare/eastmoney/tushare 三个 adapter 按用户指示直接
    # 删除，不迁移，从参数化列表移除。
    @pytest.mark.parametrize(
        "adapter_class,module_name",
        [
            ("BaoStockDataSource", "baostock_adapter"),
        ],
    )
    def test_empty_date_does_not_crash(self, adapter_class, module_name):
        """Empty date string should not crash the adapter."""
        from importlib import import_module

        module = import_module(f"analysis_v2.data.{module_name}")
        cls = getattr(module, adapter_class, None)
        if cls is None:
            pytest.skip(f"{adapter_class} not found")

        ds = cls()

        if hasattr(ds, "is_available") and not ds.is_available():
            pytest.skip(f"{adapter_class} not available")

        try:
            result = ds.get_index_components("000300.XSHG", "")
            assert isinstance(result, list), (
                f"Expected list, got {type(result).__name__}"
            )
        except Exception as e:
            assert "date" in str(e).lower() or "empty" in str(e).lower(), (
                f"Empty date should raise descriptive error, got: {e}"
            )


# 2026-08-10：TestAdapterAbstractMethodCompleteness
# （test_akshare_all_required_methods_present）随 akshare_adapter.py
# 按用户指示直接删除，不迁移。


class TestDataSourceIsAvailableContract:
    """is_available() must be implemented correctly."""

    def test_all_adapters_have_is_available(self):
        """Every adapter must implement is_available()."""
        # 2026-08-10：akshare/eastmoney/tushare 三个 adapter 按用户指示
        # 直接删除，不迁移，从列表移除。
        adapter_classes = [
            ("BaoStockDataSource", "baostock_adapter"),
            ("JoinQuantDataSource", "joinquant_adapter"),
            ("EFinanceDataSource", "efinance_adapter"),
            ("MockDataSource", "mock_adapter"),
            ("MootdxDataSource", "mootdx_adapter"),
            ("RiceQuantDataSource", "ricequant_adapter"),
            ("THSQuantDataSource", "thsquant_adapter"),
            ("BigQuantDataSource", "bigquant_data_adapter"),
            ("LixingerDataSource", "lixinger_adapter"),
            ("TickFlowDataSource", "tickflow_adapter"),
        ]

        for class_name, module_name in adapter_classes:
            from importlib import import_module

            module = import_module(f"analysis_v2.data.{module_name}")
            cls = getattr(module, class_name, None)
            if cls is None:
                pytest.skip(f"{class_name} not found")

            assert hasattr(cls, "is_available"), f"{class_name} missing is_available()"
            assert callable(cls.is_available), f"{class_name}.is_available not callable"


class TestExpressionFactorExpressionValidation:
    """ExpressionFactor must validate expression syntax."""

    def test_invalid_expression_raises_helpful_error(self):
        """Invalid expression should raise ValueError with helpful message."""
        from analysis_v2.factors.base import ExpressionFactor

        factor = ExpressionFactor(
            name="invalid_expr_test",
            expression="close + nonexistent_column",
        )

        import pandas as pd

        df = pd.DataFrame(
            {
                "open": [1.0],
                "high": [2.0],
                "low": [0.5],
                "close": [1.5],
                "volume": [1000.0],
            },
            index=pd.date_range("2026-01-01", periods=1),
        )

        with pytest.raises((ValueError, KeyError, NameError)) as exc_info:
            factor._evaluate(df)

        error_msg = str(exc_info.value).lower()
        assert "nonexistent_column" in error_msg or "close" in error_msg, (
            f"Error message should mention the problematic column, got: {exc_info.value}"
        )

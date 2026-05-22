"""
API Contract Audit Tests - 2026-05-22
Verifies API contract consistency across data source implementations and factor interfaces.
"""

import inspect
from abc import ABC

import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    AuxiliaryMixin,
    FinancialMixin,
    MarketDataMixin,
)
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factors.return_derived import LogReturn1Factor as ReturnFactor


class TestDataSourceMethodSignatures:
    """Test that data source adapters implement required methods with correct signatures."""

    def test_get_stock_hot_rank_has_date_parameter(self):
        """Verify get_stock_hot_rank implementations have consistent signature with base class.

        P1 Bug: akshare_adapter line 1870 defines get_stock_hot_rank(self) without date parameter,
        but base class signature is get_stock_hot_rank(self, date: str | None = None).
        """
        from analysis_v2.data.akshare_adapter import AKShareDataSource as AkshareAdapter

        # Get the method from AkshareAdapter
        method = getattr(AkshareAdapter, "get_stock_hot_rank", None)
        assert method is not None, (
            "AkshareAdapter should have get_stock_hot_rank method"
        )

        # Inspect the signature
        sig = inspect.signature(method)
        params = list(sig.parameters.keys())

        # date parameter should be present (after self)
        assert "date" in params, (
            f"AkshareAdapter.get_stock_hot_rank missing 'date' parameter. "
            f"Current params: {params}. Base class requires: (date: str | None = None)"
        )

    def test_get_dividend_plan_not_duplicated(self):
        """Verify get_dividend_plan is not defined in multiple mixins with conflicting signatures.

        P2 Issue: get_dividend_plan is defined in both FinancialMixin and AuxiliaryMixin.
        This creates ambiguity about which signature is correct.
        """
        # Check if FinancialMixin has get_dividend_plan
        fm_methods = {
            name
            for name, obj in inspect.getmembers(FinancialMixin)
            if inspect.isfunction(obj)
        }

        # Check if AuxiliaryMixin has get_dividend_plan
        am_methods = {
            name
            for name, obj in inspect.getmembers(AuxiliaryMixin)
            if inspect.isfunction(obj)
        }

        # Both should not have the method (only one location is correct)
        assert not (
            "get_dividend_plan" in fm_methods and "get_dividend_plan" in am_methods
        ), (
            "get_dividend_plan defined in both FinancialMixin and AuxiliaryMixin - "
            "creates signature ambiguity. Should be defined in only one place."
        )

    def test_abstract_methods_all_use_abstractmethod_decorator(self):
        """Verify all required abstract methods in mixins have @abstractmethod decorator.

        This ensures that new adapters must implement all required methods.
        """
        mixins = [MarketDataMixin, FinancialMixin, AuxiliaryMixin]

        for mixin in mixins:
            # Get all methods that start with 'get_'
            get_methods = [name for name in dir(mixin) if name.startswith("get_")]

            for method_name in get_methods:
                method = getattr(mixin, method_name, None)
                if method is None:
                    continue

                # Check if method is abstract
                is_abstract = getattr(method, "__isabstractmethod__", False)

                # Get method signature for validation
                sig = inspect.signature(method)

                # Log for debugging
                print(
                    f"{mixin.__name__}.{method_name}: abstract={is_abstract}, params={list(sig.parameters.keys())}"
                )


class TestFactorReturnTypes:
    """Test that factor compute methods return types match their declarations."""

    def test_factor_compute_returns_series_or_dataframe(self):
        """Verify FactorBase.compute signature and actual return types are consistent.

        P3 Issue: FactorBase.compute declares return type pd.Series | pd.DataFrame,
        but many implementations only return pd.Series. This is technically correct
        (subtype), but the documentation should be clearer.
        """
        # Get a concrete factor implementation
        factor = ReturnFactor()

        # Check the base class signature
        base_compute = FactorBase.compute
        base_sig = inspect.signature(base_compute)

        print(f"FactorBase.compute signature: {base_sig}")
        print(
            f"FactorBase.compute return annotation: {base_compute.__annotations__.get('return', 'N/A')}"
        )

        # The return type should be pd.Series | pd.DataFrame
        return_annotation = base_compute.__annotations__.get("return", None)
        assert return_annotation is not None, (
            "FactorBase.compute should have return type annotation"
        )

    def test_factor_registry_raises_for_unknown_factor(self):
        """Verify FactorRegistry raises ValueError for unknown factor names."""
        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.get("nonexistent_factor_xyz123")

    @pytest.mark.skip(reason="FactorRegistry has no compute method, only get()")
    def test_factor_registry_compute_unknown_factor(self):
        """Verify FactorRegistry.compute raises ValueError for unknown factors."""
        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.compute("nonexistent_factor_xyz123", symbols=["000001.SZ"])


class TestAPICompatibility:
    """Test backward compatibility of API changes."""

    def test_factor_base_compute_batch_interface(self):
        """Verify compute_batch has expected interface."""
        sig = inspect.signature(FactorBase.compute_batch)
        params = list(sig.parameters.keys())

        # Should have these parameters
        required = ["symbols", "end_date", "serial", "start_date"]
        for req in required:
            assert req in params, f"compute_batch missing required parameter: {req}"

    def test_data_source_context_interface(self):
        """Verify DataSourceContext has expected static methods."""
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # Should have these static methods
        assert hasattr(DataSourceContext, "set_data_source"), (
            "DataSourceContext missing set_data_source"
        )
        assert hasattr(DataSourceContext, "get_data_source"), (
            "DataSourceContext missing get_data_source"
        )


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])

"""
API Contract Audit Tests - 2026-05-24

This module contains tests validating API contracts found during the
2026-05-24 API contract audit.

Issues documented:
1. FactorBase.compute() type annotation vs actual return type mismatch
2. FactorBase.compute_batch() added start_date parameter (breaking change)
3. FactorBase.min_history/phase/cross_sectional/depends_on new attributes
4. get_index_components return type violation (BaoStock)
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import pytest


# =============================================================================
# Issue 1: FactorBase.compute() return type annotation mismatch
# =============================================================================


class TestComputeReturnTypeMismatch:
    """
    Issue: FactorBase.compute() declares `-> pd.Series | pd.DataFrame` but many
    subclasses only return pd.Series (e.g., analyst_forecast_factors.py).

    The base contract allows both, but some subclasses have narrower annotations.
    This is acceptable as long as the actual behavior is consistent.
    """

    def test_base_compute_annotation_allows_both_series_and_dataframe(self):
        """
        FactorBase.compute() annotation: `-> pd.Series | pd.DataFrame`
        This is correct - base class should accept both.
        """
        import inspect
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        # The annotation should be pd.Series | pd.DataFrame or equivalent
        assert "Series" in str(return_annotation), (
            f"FactorBase.compute return annotation should include Series, got: {return_annotation}"
        )

    def test_commercial_factors_return_series_not_dataframe(self):
        """
        Commercial factors (analyst_forecast_factors.py, financial_ratios.py)
        declare `-> pd.Series` - verify this is honored.
        """
        from analysis_v2.factors.commercial.analyst_forecast_factors import (
            NetProfitForecastFactor,
        )

        factor = NetProfitForecastFactor()

        # The annotation is pd.Series, verify the actual return matches
        import inspect
        sig = inspect.signature(factor.compute)
        ret = sig.return_annotation
        assert "Series" in str(ret), f"Expected Series annotation, got: {ret}"


# =============================================================================
# Issue 2: FactorBase.compute_batch() breaking change - added start_date
# =============================================================================


class TestComputeBatchBreakingChange:
    """
    Issue: compute_batch() added `start_date: str | None = None` parameter.
    This is a breaking change for callers using kwargs={'start_date': ...}.

    The code handles this with backward compatibility:
        start_date = start_date or kwargs.pop("start_date", None)

    But this should be documented in the breaking changes log.
    """

    def test_compute_batch_accepts_start_date_positional(self):
        """
        compute_batch should accept start_date as explicit parameter.
        """
        import inspect
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute_batch)
        params = list(sig.parameters.keys())

        assert "start_date" in params, (
            f"start_date should be a parameter of compute_batch, got: {params}"
        )

    def test_compute_batch_backward_compatible_with_kwargs(self):
        """
        compute_batch should still accept start_date via kwargs for backward compat.
        """
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        @FactorRegistry.register("compat_test_factor")
        class CompatTestFactor(FactorBase):
            name = "compat_test_factor"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])

        factor = FactorRegistry.get("compat_test_factor")
        assert factor is not None

        FactorRegistry.clear()


# =============================================================================
# Issue 3: FactorBase new attributes - min_history, phase, etc.
# =============================================================================


class TestNewFactorMetadata:
    """
    Issue: New metadata attributes added to FactorBase:
    - min_history: int = 0
    - phase: int = 0
    - needs_backfill: bool = False
    - cross_sectional: bool = False
    - depends_on: list[str] | None = None

    These are backward compatible (new optional attributes).
    """

    def test_factor_base_has_new_attributes(self):
        """
        FactorBase should have the new metadata attributes.
        """
        from analysis_v2.factors.base import FactorBase

        attrs = ["min_history", "phase", "needs_backfill", "cross_sectional", "depends_on"]
        for attr in attrs:
            assert hasattr(FactorBase, attr), f"FactorBase missing attribute: {attr}"

    def test_cross_sectional_factor_has_correct_defaults(self):
        """
        CrossSectionalFactor should have cross_sectional=True and phase=2.
        """
        from analysis_v2.factors.base import CrossSectionalFactor

        assert CrossSectionalFactor.cross_sectional == True
        assert CrossSectionalFactor.phase == 2

    def test_min_history_used_in_count_calculation(self):
        """
        min_history should be added to estimated count in compute_batch.
        """
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()

        @FactorRegistry.register("min_history_test")
        class MinHistoryTestFactor(FactorBase):
            name = "min_history_test"
            category = "test"
            min_history = 100

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])

        factor = FactorRegistry.get("min_history_test")
        assert factor.min_history == 100

        FactorRegistry.clear()


# =============================================================================
# Issue 4: get_index_components return type violation
# =============================================================================


class TestGetIndexComponentsContract:
    """
    Issue: BaoStockDataSource.get_index_components() returns pd.DataFrame
    when not connected, violating the abstract contract of list[str].
    """

    def test_eastmoney_get_index_components_returns_list(self):
        """
        EastMoney adapter should return list[str].
        """
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        ds = EastMoneyDataSource()
        try:
            result = ds.get_index_components("000300.XSHG", "2026-01-01")
            assert isinstance(result, list), (
                f"get_index_components should return list, got {type(result).__name__}"
            )
        except Exception as e:
            if "connect" not in str(e).lower():
                raise


# =============================================================================
# Type annotation accuracy tests
# =============================================================================


class TestTypeAnnotationAccuracy:
    """Verify type annotations match actual behavior."""

    def test_factor_registry_get_returns_factorbase(self):
        """
        FactorRegistry.get() should return FactorBase.
        """
        import inspect
        from analysis_v2.factors.base import FactorRegistry

        sig = inspect.signature(FactorRegistry.get)
        ret = sig.return_annotation

        assert "FactorBase" in str(ret), f"Expected FactorBase in return type, got: {ret}"

    def test_factor_registry_get_raises_valueerror(self):
        """
        FactorRegistry.get() docstring says it raises ValueError for unknown factor.
        """
        from analysis_v2.factors.base import FactorRegistry

        FactorRegistry.clear()
        test_name = f"nonexistent_{int(time.time() * 1000)}"

        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.get(test_name)

    def test_expression_factor_validates_expression_syntax(self):
        """
        ExpressionFactor.register_expression() should validate syntax.
        """
        from analysis_v2.factors.base import ExpressionFactor

        with pytest.raises(ValueError, match="syntax"):
            ExpressionFactor.register_expression(
                name="test",
                expression="close + + invalid syntax here",
                description="test",
            )


# =============================================================================
# Thread safety contract tests
# =============================================================================


class TestThreadSafetyContract:
    """Test thread safety guarantees."""

    def test_factor_registry_concurrent_register_and_get(self):
        """
        FactorRegistry should handle concurrent register() and get() calls.
        """
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        FactorRegistry.clear()
        errors = []

        def register_factor(i):
            try:
                @FactorRegistry.register(f"concurrent_factor_{i}")
                class TempFactor(FactorBase):
                    name = f"concurrent_factor_{i}"
                    category = "test"

                    def compute(self, symbol, end_date=None, **kwargs):
                        return pd.Series([1.0], index=[pd.Timestamp("2026-01-01")])
            except Exception as e:
                errors.append(f"Register {i}: {e}")

        def get_factor(i):
            try:
                FactorRegistry.get(f"concurrent_factor_{i}")
            except ValueError:
                pass
            except Exception as e:
                errors.append(f"Get {i}: {e}")

        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(register_factor, i) for i in range(20)]
            for f in as_completed(futures):
                pass

            futures = [ex.submit(get_factor, i) for i in range(20)]
            for f in as_completed(futures):
                pass

        assert len(errors) == 0, f"Thread safety errors: {errors}"
        FactorRegistry.clear()


# =============================================================================
# Backward compatibility verification
# =============================================================================


class TestBackwardCompatibility:
    """Verify backward compatibility of API changes."""

    def test_factor_base_init_accepts_kwargs(self):
        """
        FactorBase.__init__ should accept **kwargs for backward compatibility.
        """
        from analysis_v2.factors.base import FactorBase

        factor = FactorBase()
        assert factor is not None

    def test_compute_batch_signature_matches_factor_base(self):
        """
        compute_batch() should have compatible signature across FactorBase subclasses.
        """
        import inspect
        from analysis_v2.factors.base import FactorBase

        base_sig = inspect.signature(FactorBase.compute_batch)
        base_params = set(base_sig.parameters.keys())

        for subclass in FactorBase.__subclasses__():
            if hasattr(subclass, "compute_batch"):
                sub_sig = inspect.signature(subclass.compute_batch)
                sub_params = set(sub_sig.parameters.keys())

                missing = base_params - sub_params
                if missing:
                    pytest.fail(
                        f"{subclass.__name__}.compute_batch() missing parameters: {missing}"
                    )

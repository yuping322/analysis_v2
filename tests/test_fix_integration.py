"""Integration test: all fixes working together with a small universe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

_NEEDS_DATA_SOURCE = True
pytestmark = pytest.mark.skipif(
    _NEEDS_DATA_SOURCE,
    reason="Integration test requires real/ mock data source",
)


class TestSmallUniverseCompute:
    """Compute simple factors on a tiny symbol set."""

    def test_simple_technical_factors(self):
        """Simple technical factors should compute without errors."""
        from analysis_v2.factors import FactorRegistry

        factors_to_test = [
            "ma_5",
            "ma_10",
            "ma_20",
            "rsi_14",
        ]

        result = FactorRegistry.compute_factors_batch(
            factors_to_test,
            symbols=["000001.SZ", "000002.SZ", "600519.SH"],
            end_date="2026-06-01",
            count=300,
        )

        assert isinstance(result, dict), f"Expected dict, got {type(result)}"
        for name in factors_to_test:
            assert name in result, f"Factor '{name}' missing from results"
            df = result[name]
            assert isinstance(df, pd.DataFrame), (
                f"Result for '{name}' should be DataFrame"
            )
            assert isinstance(df.index, pd.DatetimeIndex), (
                f"'{name}' index should be DatetimeIndex, got {type(df.index)}"
            )
            assert len(df.columns) > 0, f"'{name}' has no symbol columns"
            assert len(df) > 0, f"'{name}' returned empty DataFrame"

    def test_compute_with_serial_flag(self):
        """Serial mode should also work (no thread pool contention)."""
        from analysis_v2.factors import FactorRegistry

        result = FactorRegistry.compute_factors_batch(
            ["ma_5", "ma_10", "rsi_14", "volatility_20"],
            symbols=["000001.SZ"],
            end_date="2026-06-01",
            serial=True,
            count=300,
        )

        assert isinstance(result, dict)
        assert len(result) >= 3

    def test_empty_symbols_list(self):
        """Empty symbols list should return empty DataFrames, not crash."""
        from analysis_v2.factors import FactorRegistry

        result = FactorRegistry.compute_factors_batch(
            ["ma_5", "rsi_14"],
            symbols=[],
            end_date="2026-06-01",
        )

        assert isinstance(result, dict)
        for name in ["ma_5", "rsi_14"]:
            assert name in result
            assert isinstance(result[name], pd.DataFrame)


class TestBatchConfig:
    """BatchConfig should work with pipeline."""

    def test_batch_config_defaults(self):
        """Default BatchConfig values should be sensible."""
        from analysis_v2.factor_batch.config import BatchConfig

        config = BatchConfig(start_date="2026-01-01", end_date="2026-06-01")
        assert config.chunk_days > 0
        assert config.factor_batch_size > 0
        assert config.workers > 0

    def test_pipeline_run_accepts_config(self):
        """Pipeline run should accept a BatchConfig."""
        from analysis_v2.factor_batch.pipeline import run
        from analysis_v2.factor_batch.types import BatchConfig

        import inspect

        sig = inspect.signature(run)
        has_config = any(
            p.annotation is BatchConfig or str(p.annotation).endswith("BatchConfig")
            for p in sig.parameters.values()
        )
        assert has_config, "run() should accept BatchConfig parameter"


class TestNumbaWarning:
    """Numba detection should work."""

    def test_numba_detection(self):
        """_NUMBA_AVAILABLE should be defined in indicators modules."""
        from analysis_v2.indicators.indicators import _NUMBA_AVAILABLE

        assert _NUMBA_AVAILABLE is not None


class TestSchemaValidator:
    """SchemaValidator date type check."""

    def test_date_schema_validation(self):
        """validate_date_schema should detect date type issues."""
        from analysis_v2.core.store.validator import SchemaValidator

        validator = SchemaValidator("test", {})

        good_df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            }
        )
        errors = validator.validate_date_schema(good_df)
        assert len(errors) == 0, f"Good date should have no errors: {errors}"

        bad_df = pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-02"],
            }
        )
        errors2 = validator.validate_date_schema(bad_df)
        assert len(errors2) > 0, "String dates should trigger errors"

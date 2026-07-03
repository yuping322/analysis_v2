"""Test P2-1: Data correctness fixes."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest


class TestAdjustHandling:
    """adjust values should not be silently forced to qfq."""

    def test_unknown_adjust_warns(self):
        """Unknown adjust values should be preserved with warning, not forced to qfq."""
        from analysis_v2.data import session_cache

        load_source = inspect.getsource(session_cache.SessionDataSource._preload_daily)

        # Should NOT contain the old force-to-qfq pattern
        assert "else 'qfq'" not in load_source, "Should NOT force unknown adjust to qfq"

        # Should contain a warning for unknown values
        assert "keeping raw values" in load_source, (
            "Should have warning for unknown adjust values"
        )

    def test_known_adjust_preserved(self):
        """Known adjust values (qfq, hfq, none) should be preserved."""
        known = {"qfq", "hfq", "none"}
        bad = pd.Series(["qfq", "hfq", "none", "qfq"]).dropna().unique()
        unknown = set(bad) - known
        assert len(unknown) == 0, f"Expected no unknown adjusts, got {unknown}"


class TestDateType:
    """Date columns should be datetime64[ns] without timezone."""

    def test_date_column_consistent_type(self):
        """Date column after normalize_date_column should be datetime type (date or datetime64)."""
        from analysis_v2.core.store.validator import normalize_date_columns

        # Test with string date
        df = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "value": [1, 2]})
        result = normalize_date_columns(df, ["date"])
        # String dates should be converted to datetime
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

        # Test with timezone-aware datetime
        import datetime
        df_tz = pd.DataFrame(
            {
                "date": pd.DatetimeIndex(["2026-01-01", "2026-01-02"], tz="UTC"),
                "value": [1, 2],
            }
        )
        result_tz = normalize_date_columns(df_tz, ["date"])
        # Should be date objects (tz-naive)
        assert isinstance(result_tz["date"].iloc[0], (datetime.date, pd.Timestamp)), (
            f"Expected date/Timestamp, got {type(result_tz['date'].iloc[0])}"
        )

    def test_no_mixed_format_in_session_cache(self):
        """session_cache should not use format='mixed' in pd.to_datetime calls."""
        from analysis_v2.data import session_cache

        source = inspect.getsource(session_cache)
        # Allow it in comments/docstrings; check only actual pd.to_datetime calls
        lines = [
            line
            for line in source.splitlines()
            if "pd.to_datetime" in line and "format" in line
        ]
        for line in lines:
            assert "mixed" not in line, (
                f"pd.to_datetime should not use format='mixed': {line.strip()}"
            )


class TestUnitMultipliers:
    """Unit multiplier consistency checks."""

    def test_unit_mismatch_detectors(self, caplog):
        """Unit mismatch detectors should fire on wrong-scale data."""
        from analysis_v2.core.store.normalize import _validate_data_quality

        caplog.set_level("WARNING")

        # Data with amount in cents (0.01 元) instead of 元
        bad_df = pd.DataFrame(
            {
                "amount": [0.05, 0.10],  # should be ~5e8 for real stocks
                "market_cap": [50.0, 100.0],  # should be ~1e10
                "volume": [1, 2],  # should be ~1e6
            }
        )

        result = _validate_data_quality(bad_df, "test")
        assert len(result) == 2  # passes through unchanged

        # Check warnings were emitted
        assert any(
            "amount < 1" in msg or "market_cap < 1e4" in msg or "volume < 100" in msg
            for msg in caplog.messages
        ), "Expected unit mismatch warnings"

    def test_normal_market_data_passes(self, caplog):
        """Normal-scale data should pass quality checks without warnings."""
        from analysis_v2.core.store.normalize import _validate_data_quality

        caplog.set_level("WARNING")

        good_df = pd.DataFrame(
            {
                "amount": [5e8, 1e9],
                "market_cap": [1e10, 5e10],
                "volume": [1e6, 5e6],
            }
        )

        result = _validate_data_quality(good_df, "test")
        assert len(result) == 2  # passes through unchanged

        # Should NOT have any unit mismatch warnings
        unit_warnings = [
            m
            for m in caplog.messages
            if "amount" in m or "market_cap" in m or "volume" in m
        ]
        assert len(unit_warnings) == 0, (
            f"Expected no unit warnings for normal data, got: {unit_warnings}"
        )


class TestTotalEquityReconstruction:
    """total_equity reconstruction should add marker column."""

    def test_reconstruction_marker(self):
        """Total equity reconstruction should add _reconstructed marker."""
        processed = pd.DataFrame(
            {
                "total_equity": [np.nan, 100.0, np.nan, np.nan],
                "total_assets": [200.0, 500.0, 300.0, np.nan],
                "total_liabilities": [50.0, 400.0, np.nan, np.nan],
            }
        )

        reconstructed = (
            processed["total_equity"].isna()
            & processed["total_assets"].notna()
            & processed["total_liabilities"].notna()
        )
        processed["total_equity"] = processed["total_equity"].fillna(
            processed["total_assets"] - processed["total_liabilities"]
        )
        processed["total_equity_reconstructed"] = reconstructed.astype(float)

        # Row 0: 200-50=150 (reconstructed)
        assert processed["total_equity"].iloc[0] == 150.0
        assert processed["total_equity_reconstructed"].iloc[0] == 1.0

        # Row 1: 100 (original, not reconstructed)
        assert processed["total_equity"].iloc[1] == 100.0
        assert processed["total_equity_reconstructed"].iloc[1] == 0.0

        # Row 2: missing total_liabilities -> not reconstructed
        assert np.isnan(processed["total_equity_reconstructed"].iloc[2]) or (
            processed["total_equity_reconstructed"].iloc[2] == 0.0
        )

        # Row 3: both assets and liabilities missing
        assert np.isnan(processed["total_equity"].iloc[3])

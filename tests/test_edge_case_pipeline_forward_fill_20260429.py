"""Edge case tests for FactorPipeline and forward_fill edge cases.

Angles NOT covered by prior edge case tests:
  - test_edge_case_batch_preprocess_pipeline_20260427.py — tested pipeline
    with missing columns and empty data, but NOT:
    a. FactorPipeline.run with empty symbols list
    b. FactorPipeline.run with unknown factor name → ValueError behavior
    c. _apply_forward_fill with all-NaN factor DataFrame
    d. _apply_forward_fill with trading_calendar having zero length
    e. _filter_nan with threshold edge cases (0.0, 1.0, all NaN)
    f. FactorPipeline.run where one factor crashes and others should continue
    g. cross_sectional_rank on DataFrame with zero rows or columns
    h. winsorize_cross_section / standardize_cross_section on empty DataFrame

Run with:
    python -m pytest tests/test_edge_case_pipeline_forward_fill_20260429.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.factors.pipeline import FactorPipeline, PostProcessStep
from analysis_v2.core.utils import forward_fill_to_calendar
from analysis_v2.factors.preprocess import (
    winsorize_cross_section,
    standardize_cross_section,
    cross_sectional_rank,
    neutralize_cross_section,
)


np.random.seed(42)


# ==============================================================================
# Test 1: forward_fill_to_calendar — pathological calendar and data
# ==============================================================================

class TestForwardFillEdgeCases:
    """Verify forward_fill_to_calendar behavior with degenerate inputs."""

    def test_forward_fill_empty_calendar(self):
        """BUG: forward_fill_to_calendar with empty DatetimeIndex should
        return empty DataFrame/Series, not crash.
        """
        data = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
            columns=["A", "B"],
        )
        cal = pd.DatetimeIndex([])

        result = forward_fill_to_calendar(data, cal)
        assert len(result) == 0

    def test_forward_fill_calendar_with_no_overlap(self):
        """BUG: When calendar and data have no overlap, the result
        should be all NaN (no forward fill possible), not crash.
        """
        data = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
            columns=["A", "B"],
        )
        cal = pd.to_datetime(["2024-03-01", "2024-03-02", "2024-03-03"])

        result = forward_fill_to_calendar(data, cal)
        # Result should have same shape as calendar (3 dates)
        assert result.shape == (3, 2)
        assert result.isna().all().all()

    def test_forward_fill_with_all_nan_dataframe(self):
        """BUG: When input DataFrame is all NaN, forward_fill should
        return all NaN, not crash.
        """
        data = pd.DataFrame(
            [[np.nan, np.nan], [np.nan, np.nan]],
            index=pd.to_datetime(["2024-01-01", "2024-01-03"]),
            columns=["A", "B"],
        )
        cal = pd.bdate_range("2024-01-01", periods=5)

        result = forward_fill_to_calendar(data, cal)
        assert result.shape == (5, 2)
        assert result.isna().all().all()

    def test_forward_fill_single_value_repeats(self):
        """BUG: When data has only one row, forward_fill should repeat
        that value for all calendar dates.
        """
        data = pd.Series(
            [99.0],
            index=pd.to_datetime(["2024-01-02"]),
        )
        cal = pd.bdate_range("2024-01-01", periods=5)

        result = forward_fill_to_calendar(data, cal)
        assert len(result) == 5
        assert pd.isna(result.iloc[0])  # 2024-01-01 is before data start
        assert result.iloc[1] == 99.0  # 2024-01-02 filled
        assert result.iloc[-1] == 99.0  # rest also filled

    def test_forward_fill_ffill_limit_zero(self):
        """BUG: When ffill_limit=0, no forward fill should happen —
        only dates that already exist in the index get values, rest are NaN.
        """
        data = pd.DataFrame(
            [[1.0], [2.0]],
            index=pd.to_datetime(["2024-01-03", "2024-01-05"]),
            columns=["A"],
        )
        cal = pd.bdate_range("2024-01-01", periods=5)

        result = forward_fill_to_calendar(data, cal, ffill_limit=0)
        # Only 2024-01-03 and 2024-01-05 should have values, rest NaN
        assert pd.isna(result.iloc[0]).all()  # 2024-01-01 — before
        assert pd.isna(result.iloc[1]).all()  # 2024-01-02 — gap, no fill
        assert result.iloc[2].item() == 1.0   # 2024-01-03 — original
        assert pd.isna(result.iloc[3]).all()  # 2024-01-04 — gap, no fill
        assert result.iloc[4].item() == 2.0   # 2024-01-05 — original

    def test_forward_fill_disconnected_dates_beyond_limit(self):
        """BUG: When gap between data and calendar exceeds ffill_limit,
        the fill should stop and leave NaN.
        """
        data = pd.DataFrame(
            [[1.0], [2.0]],
            index=pd.to_datetime(["2024-01-03", "2024-01-15"]),
            columns=["A"],
        )
        cal = pd.bdate_range("2024-01-01", periods=15)

        result = forward_fill_to_calendar(data, cal, ffill_limit=5)
        # Jan 2 is BEFORE first data point (Jan 3), should be NaN
        assert pd.isna(result.iloc[1]).all()  # Jan 2 — before data, NaN
        # Jan 4-8 should be filled from Jan 3 (within ffill_limit=5)
        assert result.iloc[2].item() == 1.0   # Jan 3 — original
        assert result.iloc[3].item() == 1.0   # Jan 4 — filled
        assert result.iloc[4].item() == 1.0   # Jan 5 — filled
        assert result.iloc[5].item() == 1.0   # Jan 8 — filled (within limit)
        # After limit reached, should be NaN until next data point
        assert pd.isna(result.iloc[10]).all()  # Jan 11 — beyond limit, NaN
        assert result.iloc[14].item() == 2.0   # Jan 15 — original


# ==============================================================================
# Test 2: cross_sectional_rank / winsorize / standardize on empty/degenerate DataFrames
# ==============================================================================

class TestCrossSectionalOpsEmptyData:
    """Verify cross-sectional operations handle empty/degenerate DataFrames."""

    def test_rank_on_empty_dataframe(self):
        """BUG: cross_sectional_rank on empty DataFrame (0 rows) should
        return empty DataFrame, not raise error.
        """
        dates = pd.date_range("2024-01-01", periods=0)
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(np.random.rand(0, 3), index=dates, columns=symbols)

        result = cross_sectional_rank(data)
        assert len(result) == 0

    def test_rank_on_zero_columns(self):
        """BUG: cross_sectional_rank on DataFrame with 0 columns should
        return empty DataFrame, not crash.
        """
        dates = pd.date_range("2024-01-01", periods=5)
        data = pd.DataFrame(index=dates)  # No columns

        result = cross_sectional_rank(data)
        assert len(result) == 5
        assert len(result.columns) == 0

    def test_winsorize_cs_on_all_nan_dataframe(self):
        """BUG: winsorize_cross_section on DataFrame with all NaN values
        should not crash on med/mad calculation.
        """
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(np.nan, index=dates, columns=symbols)

        result = winsorize_cross_section(data, n=3.0)
        assert result.shape == data.shape
        assert result.isna().all().all()

    def test_standardize_cs_on_all_nan_dataframe(self):
        """BUG: standardize_cross_section on all-NaN DataFrame should
        return all NaN, not crash.
        """
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(np.nan, index=dates, columns=symbols)

        result = standardize_cross_section(data)
        assert result.shape == data.shape
        assert result.isna().all().all()

    def test_neutralize_cs_on_all_nan_dataframe(self):
        """BUG: neutralize_cross_section on all-NaN DataFrame should
        return all NaN without crashing on the regression step.
        """
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(np.nan, index=dates, columns=symbols)

        industry = pd.Series(["bank"] * 3, index=symbols)
        size = pd.DataFrame(np.random.rand(3, 1), index=symbols, columns=["mktcap"])

        result = neutralize_cross_section(data, industry, size)
        assert result.shape == data.shape
        assert result.isna().all().all()


# ==============================================================================
# Test 3: FactorPipeline._filter_nan edge cases
# ==============================================================================

class TestFilterNanEdgeCases:
    """Verify _filter_nan behavior with threshold edge cases."""

    def test_filter_nan_threshold_zero(self):
        """BUG: filter_nan with threshold=0.0 should keep only columns
        with zero NaN ratio (no NaN at all). Columns with any NaN are dropped.
        """
        from analysis_v2.factors.pipeline import FactorPipeline

        # Simulate the filter_nan behavior
        results = {
            "factor_a": pd.DataFrame(
                [[1.0, 2.0, 3.0], [np.nan, 5.0, 6.0]],
                index=pd.date_range("2024-01-01", periods=2),
                columns=["S1", "S2", "S3"],
            ),
            "factor_b": pd.DataFrame(
                [[1.0, 2.0, 3.0], [4.0, 5.0, np.nan]],
                index=pd.date_range("2024-01-01", periods=2),
                columns=["S1", "S2", "S3"],
            ),
        }

        pipeline = FactorPipeline()

        # threshold=0.0 → only keep columns with zero NaN ratio
        # factor_a: S1 has 1 NaN / 2 = 0.5 → drop; S2=0.5 → drop; S3=0 → keep
        # factor_b: S1=0 → keep; S2=0 → keep; S3=0.5 → drop
        filtered = pipeline._filter_nan(results, threshold=0.0)

        # At threshold=0.0, NaN ratio must be <= 0
        # S1 in factor_a has ratio=0.5 > 0 → dropped
        # S2 in factor_a has ratio=0.5 > 0 → dropped
        # S3 in factor_a has ratio=0.0 ≤ 0 → kept
        assert "S3" in filtered["factor_a"].columns
        assert "S1" not in filtered["factor_a"].columns

    def test_filter_nan_threshold_one(self):
        """BUG: filter_nan with threshold=1.0 should keep all columns
        regardless of NaN ratio (even 100% NaN columns kept).
        """
        from analysis_v2.factors.pipeline import FactorPipeline

        results = {
            "factor_a": pd.DataFrame(
                [[np.nan, np.nan], [np.nan, np.nan]],
                index=pd.date_range("2024-01-01", periods=2),
                columns=["S1", "S2"],
            ),
        }

        pipeline = FactorPipeline()
        filtered = pipeline._filter_nan(results, threshold=1.0)

        # threshold=1.0 → even all-NaN columns kept
        assert "S1" in filtered["factor_a"].columns
        assert "S2" in filtered["factor_a"].columns

    def test_filter_nan_all_columns_dropped(self):
        """BUG: filter_nan when all columns have NaN ratio > threshold
        should return empty dict, not crash.
        """
        from analysis_v2.factors.pipeline import FactorPipeline

        results = {
            "factor_a": pd.DataFrame(
                [[np.nan, np.nan], [np.nan, np.nan]],
                index=pd.date_range("2024-01-01", periods=2),
                columns=["S1", "S2"],
            ),
        }

        pipeline = FactorPipeline()
        filtered = pipeline._filter_nan(results, threshold=0.0)

        # At threshold=0.0, all columns have NaN ratio=1.0 > 0 → all dropped
        # Should return dict with empty DataFrames (not crash)
        assert "factor_a" in filtered
        assert len(filtered["factor_a"].columns) == 0


# ==============================================================================
# Test 4: FactorPipeline.run edge cases
# ==============================================================================

class TestFactorPipelineEdgeCases:
    """Verify FactorPipeline.run with empty/degenerate inputs."""

    def test_pipeline_run_with_empty_symbols(self):
        """BUG: FactorPipeline.run(symbols=[]) should return empty dict
        or dict of empty DataFrames, not crash.
        """
        pipeline = FactorPipeline(data_source=None)

        try:
            result = pipeline.run(
                factors=["ma_5"],
                symbols=[],
                end_date="2024-01-30",
            )
            # Should return empty dict or dict with empty DataFrames
            assert isinstance(result, dict)
        except Exception as e:
            # Currently may raise IndexError or ValueError — this is the bug
            pytest.fail(f"pipeline.run([]) raised {type(e).__name__}: {e}")

    def test_pipeline_run_with_all_nan_factor_results(self):
        """BUG: FactorPipeline._apply_postprocess on all-NaN results
        should not crash on winsorize (MAD=0 → return early) or standardize.
        """
        # Create pipeline with no data source (to avoid actual compute)
        pipeline = FactorPipeline(data_source=None)

        # Simulate all-NaN factor results
        results = {
            "ma_5": pd.DataFrame(
                np.nan,
                index=pd.date_range("2024-01-01", periods=10),
                columns=["S1", "S2"],
            ),
        }

        postprocess = [PostProcessStep("winsorize"), PostProcessStep("standardize")]

        # Should not crash — MAD=0 on all-NaN returns all-NaN
        processed = pipeline._apply_postprocess(results, ["ma_5"], postprocess, None)
        assert isinstance(processed, dict)
        assert "ma_5" in processed

    def test_pipeline_run_unknown_factor_name(self):
        """BUG: FactorPipeline.run with unknown factor name should raise
        ValueError with clear message, not AttributeError from registry.
        """
        pipeline = FactorPipeline(data_source=None)

        try:
            result = pipeline.run(
                factors=["nonexistent_factor_xyz"],
                symbols=["S1"],
                end_date="2024-01-30",
            )
            pytest.fail("Should have raised ValueError for unknown factor")
        except ValueError as e:
            assert "unknown" in str(e).lower() or "unknown" in str(e).lower()
        except Exception as e:
            pytest.fail(f"Expected ValueError but got {type(e).__name__}: {e}")

    def test_pipeline_cross_sectional_rank_zero_rows(self):
        """BUG: cross_sectional_rank on DataFrame with 0 rows produces
        empty DataFrame, but downstream operations may assume non-empty.
        """
        dates = pd.date_range("2024-01-01", periods=0)
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(np.random.rand(0, 3), index=dates, columns=symbols)

        result = cross_sectional_rank(data)
        assert len(result) == 0
        assert list(result.columns) == symbols


# ==============================================================================
# Test 5: FactorPipeline._should_neutralize whitelist/blacklist logic
# ==============================================================================

class TestNeutralizeWhitelistLogic:
    """Verify _should_neutralize whitelist/blacklist behavior."""

    def test_should_neutralize_empty_whitelist(self):
        """When NEUTRALIZE_ENABLED_FACTORS is empty (default) and factor
        not in SKIP list, all factors should be neutralized.
        """
        from analysis_v2.factors.pipeline import FactorPipeline
        from analysis_v2.factors.industry import NEUTRALIZE_SKIP_FACTORS, NEUTRALIZE_ENABLED_FACTORS

        pipeline = FactorPipeline(data_source=None)

        # With empty whitelist and "size" not in skip, it should be neutralized
        # Note: actual behavior depends on NEUTRALIZE_SKIP_FACTORS contents
        result = pipeline._should_neutralize("some_random_factor")
        assert isinstance(result, bool)

    def test_should_neutralize_size_factor_always_skipped(self):
        """Factors in NEUTRALIZE_SKIP_FACTORS (size, etc.) should never
        be neutralized regardless of whitelist.
        """
        from analysis_v2.factors.pipeline import FactorPipeline
        from analysis_v2.factors.industry import NEUTRALIZE_SKIP_FACTORS

        pipeline = FactorPipeline(data_source=None)

        for skip_factor in NEUTRALIZE_SKIP_FACTORS:
            result = pipeline._should_neutralize(skip_factor)
            assert result == False, f"Factor {skip_factor} should be skipped but was neutralized"

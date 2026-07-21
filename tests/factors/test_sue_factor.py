"""Tests for SUEFactor's PIT (point-in-time) disclosure-date alignment.

Beta+Alpha alpha-layer enhancement plan (docs/design/
beta_alpha_alpha_enhancement_plan_20260720.md, W2.1): SUEFactor previously
indexed EPS by report_date (fiscal period end), which assumes the market
knows earnings the instant the quarter ends — an average ~30 day lookahead
window before the actual disclosure date. These tests verify:

1. _align_to_disclosure_date correctly shifts the series index to the real
   disclosure date when the data source provides it.
2. It falls back to the original (report_date-indexed) series — without
   raising — when the data source doesn't implement get_disclosure_date
   (e.g. MockDataSource, matching most non-Tushare adapters today).
3. It falls back gracefully on empty/malformed disclosure data too.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.events import SUEFactor


@pytest.fixture
def eps_series():
    dates = pd.date_range("2020-03-31", periods=16, freq="QE")
    rng = np.random.RandomState(0)
    return pd.Series(rng.uniform(0.1, 1.0, size=16), index=dates)


class TestAlignToDisclosureDateWithData:
    def test_shifts_index_to_actual_disclosure_date(self, eps_series):
        """A well-formed disclosure table should move each value off its
        report_date onto the later actual_date, never leaving it in place."""
        factor = SUEFactor()
        disclosure_df = pd.DataFrame(
            {
                "report_date": eps_series.index,
                # Disclosure always lags the fiscal period end by ~25 days.
                "actual_date": eps_series.index + pd.Timedelta(days=25),
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = disclosure_df
        DataSourceContext.set_data_source(mock_ds)

        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)

        assert len(aligned) == len(eps_series)
        assert not aligned.index.equals(eps_series.index)
        for original_date, new_date in zip(eps_series.index, aligned.index, strict=True):
            assert new_date == original_date + pd.Timedelta(days=25)
        # Values themselves must be preserved, only the index moves.
        np.testing.assert_array_equal(aligned.to_numpy(), eps_series.to_numpy())

    def test_handles_disclosure_date_column_alias(self, eps_series):
        """disclosure_date is an accepted alias for actual_date."""
        factor = SUEFactor()
        disclosure_df = pd.DataFrame(
            {
                "report_date": eps_series.index,
                "disclosure_date": eps_series.index + pd.Timedelta(days=30),
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = disclosure_df
        DataSourceContext.set_data_source(mock_ds)

        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)
        assert len(aligned) == len(eps_series)
        assert aligned.index[0] == eps_series.index[0] + pd.Timedelta(days=30)

    def test_drops_report_dates_missing_from_mapping(self, eps_series):
        """If disclosure data only covers some quarters, unmapped quarters
        must be dropped, not silently kept at their report_date (which
        would reintroduce lookahead for exactly those rows)."""
        factor = SUEFactor()
        partial = eps_series.index[:-2]  # missing the last 2 quarters
        disclosure_df = pd.DataFrame(
            {
                "report_date": partial,
                "actual_date": partial + pd.Timedelta(days=20),
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = disclosure_df
        DataSourceContext.set_data_source(mock_ds)

        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)
        assert len(aligned) == len(partial)
        assert eps_series.index[-1] not in aligned.index


class TestAlignToDisclosureDateFallback:
    """When the data source can't supply disclosure dates, the factor must
    keep working (not raise) but must not claim PIT alignment happened."""

    def test_falls_back_when_source_raises_not_implemented(self, eps_series, caplog):
        factor = SUEFactor()
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.side_effect = NotImplementedError
        DataSourceContext.set_data_source(mock_ds)

        with caplog.at_level("WARNING"):
            aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)

        pd.testing.assert_series_equal(aligned, eps_series)
        assert any("fall" in r.message.lower() for r in caplog.records)

    def test_falls_back_on_empty_disclosure_data(self, eps_series):
        factor = SUEFactor()
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = pd.DataFrame()
        DataSourceContext.set_data_source(mock_ds)

        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)
        pd.testing.assert_series_equal(aligned, eps_series)

    def test_falls_back_on_unrecognized_schema(self, eps_series):
        factor = SUEFactor()
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = pd.DataFrame(
            {"some_other_column": [1, 2, 3]}
        )
        DataSourceContext.set_data_source(mock_ds)
        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)
        pd.testing.assert_series_equal(aligned, eps_series)

    def test_falls_back_when_aligned_result_too_short(self, eps_series):
        """If mapping leaves fewer than 8 usable quarters, prefer the
        original (unaligned) series over a too-short aligned one, since SUE
        itself requires >= 8 quarters."""
        factor = SUEFactor()
        disclosure_df = pd.DataFrame(
            {
                "report_date": eps_series.index[:3],
                "actual_date": eps_series.index[:3] + pd.Timedelta(days=20),
            }
        )
        mock_ds = MagicMock()
        mock_ds.get_disclosure_date.return_value = disclosure_df
        DataSourceContext.set_data_source(mock_ds)

        aligned = factor._align_to_disclosure_date("000001.SZ", eps_series, None)
        pd.testing.assert_series_equal(aligned, eps_series)


class TestSUEFactorEndToEndWithMockDataSource:
    """MockDataSource (used across the test suite for equivalence tests)
    does not implement get_disclosure_date, matching most non-Tushare
    adapters today. SUEFactor.compute() must still work end-to-end via the
    fallback path rather than erroring out."""

    def test_compute_does_not_raise_with_mock_data_source(self):
        ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(ds)
        factor = SUEFactor()
        result = factor.compute("000001.SZ", end_date="2026-05-15")
        assert isinstance(result, pd.Series)

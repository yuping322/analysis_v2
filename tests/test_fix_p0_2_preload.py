"""Test P0-2: SessionDataSource preload window covers max_min_history."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from analysis_v2.data.session_cache import MAX_DAILY_LOOKBACK


class MockBaseDS:
    """Minimal mock base data source."""

    def __init__(self):
        self._manager = None


@pytest.fixture(autouse=True)
def _mock_session_deps():
    """Mock DuckDBEngine and _TABLES so SessionDataSource doesn't touch real data."""
    with patch("analysis_v2.data.session_cache.DuckDBEngine") as mock_engine:
        mock_engine.return_value.batch_load.return_value = pd.DataFrame()
        with patch("analysis_v2.data.session_cache._TABLES") as mock_tables:
            mock_tables.list_all.return_value = {}
            yield


def _make_ds(
    symbols: list[str] | None = None,
    end_date: str = "2026-06-01",
    max_daily_count: int | None = None,
    **kwargs,
):
    from analysis_v2.data.session_cache import SessionDataSource

    params = {
        "base_ds": MockBaseDS(),
        "symbols": symbols or ["000001.SZ"],
        "end_date": end_date,
    }
    if max_daily_count is not None:
        params["max_daily_count"] = max_daily_count
    params.update(kwargs)
    return SessionDataSource(**params)


class TestLookbackComputation:
    """Verify max_daily_count drives lookback window."""

    def test_default_lookback_is_400(self):
        ds = _make_ds()
        lb = pd.Timestamp(ds._lookback_start)
        end = pd.Timestamp("2026-06-01")
        actual_days = (end - lb).days
        target = int(MAX_DAILY_LOOKBACK * 1.5)
        assert actual_days >= target - 50, (
            f"Default lookback is only {actual_days} days, "
            f"expected ~{target} for max_daily_count={MAX_DAILY_LOOKBACK}"
        )

    def test_lookback_scales_with_max_daily_count(self):
        ds = _make_ds(max_daily_count=800)
        lb = pd.Timestamp(ds._lookback_start)
        end = pd.Timestamp("2026-06-01")
        actual_days = (end - lb).days
        target = int(800 * 1.5)
        assert actual_days >= target - 50, (
            f"lookback_start {ds._lookback_start} is only {actual_days} days "
            f"before end_date, expected ~{target} days for max_daily_count=800"
        )

    def test_lookback_contrast_with_old_24mo(self):
        end = "2026-06-01"
        end_ts = pd.Timestamp(end)
        old_lb = end_ts - pd.DateOffset(months=24)
        old_days = (end_ts - old_lb).days
        ds = _make_ds()
        new_days = (end_ts - pd.Timestamp(ds._lookback_start)).days
        assert new_days < old_days, (
            f"New lookback {new_days}d should be shorter than old 24mo ({old_days}d) "
            f"for default max_daily_count={MAX_DAILY_LOOKBACK}"
        )

    def test_lookback_uses_custom_end_date(self):
        ds = _make_ds(end_date="2025-01-15")
        lb = pd.Timestamp(ds._lookback_start)
        end = pd.Timestamp("2025-01-15")
        actual_days = (end - lb).days
        target = int(MAX_DAILY_LOOKBACK * 1.5)
        assert actual_days >= target - 50, (
            f"With end_date=2025-01-15, lookback {ds._lookback_start} is "
            f"only {actual_days}d back, expected ~{target}d"
        )

    def test_explicit_lookback_start_takes_precedence(self):
        ds = _make_ds(max_daily_count=9999, lookback_start="2024-01-01")
        assert ds._lookback_start == "2024-01-01"

    def test_explicit_fin_lookback_start_takes_precedence(self):
        ds = _make_ds(fin_lookback_start="2024-01-01")
        assert ds._fin_lookback == "2024-01-01"

    def test_lookback_with_large_max_daily_count(self):
        ds = _make_ds(max_daily_count=2000)
        lb = pd.Timestamp(ds._lookback_start)
        end = pd.Timestamp("2026-06-01")
        actual_days = (end - lb).days
        target = int(2000 * 1.5)
        assert actual_days >= target - 50, (
            f"With max_daily_count=2000, lookback is {actual_days}d, "
            f"expected ~{target}d"
        )


class TestBaseIntegration:
    """Verify compute_factors_batch passes max_min_history to SessionDataSource."""

    def test_source_contains_max_daily_count(self):
        from analysis_v2.factors.base import FactorRegistry

        import inspect

        source = inspect.getsource(FactorRegistry.compute_factors_batch)
        # The auto-wrap constructs SessionDataSource — check for that
        assert "SessionDataSource" in source, (
            "compute_factors_batch should wrap in SessionDataSource"
        )
        # Check max_min_history is computed
        assert "max_min_history" in source


class TestNoLazyReload:
    """With sufficient preload window, get_stock_daily uses cache instead of lazy reload."""

    def test_reload_not_called_when_cache_has_enough_data(self):
        ds = _make_ds(
            symbols=["000001.SZ", "000002.SZ"],
            end_date="2026-01-01",
            max_daily_count=600,
        )

        dates = pd.bdate_range(end="2026-01-01", periods=600, freq="B")
        mock_df = pd.DataFrame(
            {
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.5,
                "volume": 1000,
            },
            index=dates,
        )
        mock_df.index.name = None
        ds._daily["000001.sz"] = {"qfq": mock_df}

        with patch.object(ds, "_reload_daily_for_symbol") as mock_reload:
            result = ds.get_stock_daily("000001.SZ", end_date="2026-01-01", count=500)
        mock_reload.assert_not_called()
        assert len(result) == 500

    def test_reload_triggered_when_cache_too_small(self):
        ds = _make_ds(
            symbols=["000001.SZ"],
            end_date="2026-01-01",
            max_daily_count=600,
        )

        dates = pd.bdate_range(end="2026-01-01", periods=100, freq="B")
        mock_df = pd.DataFrame(
            {
                "open": 10.0,
                "high": 11.0,
                "low": 9.0,
                "close": 10.5,
                "volume": 1000,
            },
            index=dates,
        )
        mock_df.index.name = None
        ds._daily["000001.sz"] = {"qfq": mock_df}

        with patch.object(ds, "_reload_daily_for_symbol") as mock_reload:
            ds.get_stock_daily("000001.SZ", end_date="2026-01-01", count=500)
        mock_reload.assert_called_once()

"""Tests for factor panel building."""
from analysis_v2.mining.factor_panel import list_available_factors_in_range


def test_list_available_factors_in_range_returns_list():
    result = list_available_factors_in_range("2024-01-01", "2024-01-31", cache_dir="/tmp/nonexistent_cache")
    assert isinstance(result, list)

"""Test P0-1: PanelContext cache key simplification and size increase."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from analysis_v2.factors.base import FactorRegistry


@pytest.fixture(autouse=True)
def clear_cache():
    """Clear panel ctx cache before each test."""
    FactorRegistry._panel_ctx_cache.clear()
    FactorRegistry._panel_ctx_cache_lock = type(FactorRegistry._panel_ctx_cache_lock)()


def test_cache_key_ignores_dates_only():
    """Cache key ignores start/end dates when count+symbols match."""
    syms = ["000001.SZ", "000002.SZ"]

    with patch.object(
        FactorRegistry, "_build_shared_panel_ctx", return_value="cached_ctx"
    ) as mock_build:
        FactorRegistry._build_shared_panel_ctx_cached(
            syms, "2020-01-01", "2020-06-01", 252
        )
        FactorRegistry._build_shared_panel_ctx_cached(
            syms,
            "2020-06-02",
            "2020-12-01",
            252,  # same count → cached
        )
        assert mock_build.call_count == 1, (
            f"Expected 1 build call (cache hit on same symbols+count), got {mock_build.call_count}"
        )


def test_cache_miss_on_different_symbols():
    """Different symbols = cache miss."""
    syms_a = ["000001.SZ", "000002.SZ"]
    syms_b = ["600519.SH", "000858.SZ"]

    with patch.object(
        FactorRegistry, "_build_shared_panel_ctx", return_value="cached_ctx"
    ) as mock_build:
        FactorRegistry._build_shared_panel_ctx_cached(syms_a, None, None, 252)
        FactorRegistry._build_shared_panel_ctx_cached(syms_b, None, None, 252)
        assert mock_build.call_count == 2, (
            f"Expected 2 build calls (different symbols), got {mock_build.call_count}"
        )


def test_cache_size_eviction():
    """Cache evicts oldest entry when > _MAX_PANEL_CTX_CACHE_SIZE."""
    with patch.object(
        FactorRegistry, "_build_shared_panel_ctx", return_value="cached_ctx"
    ) as mock_build:
        groups = [[f"000{i:03d}.SZ" for i in range(n * 3, n * 3 + 3)] for n in range(6)]
        for syms in groups:
            FactorRegistry._build_shared_panel_ctx_cached(syms, None, None, 252)

        assert mock_build.call_count == 6

        assert len(FactorRegistry._panel_ctx_cache) <= 1


def test_cache_size_constant_updated():
    """Verify _MAX_PANEL_CTX_CACHE_SIZE is 1 (mem safety)."""
    assert FactorRegistry._MAX_PANEL_CTX_CACHE_SIZE == 1, (
        f"Expected _MAX_PANEL_CTX_CACHE_SIZE == 1, got "
        f"{FactorRegistry._MAX_PANEL_CTX_CACHE_SIZE}"
    )

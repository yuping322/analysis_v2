"""Unit tests for data module."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def test_list_available_factors():
    from analysis_v2.ml.alpha_lab.data import list_available_factors

    factors = list_available_factors((2026,))
    assert isinstance(factors, list)
    assert len(factors) > 100
    assert all(isinstance(f, str) for f in factors)


def test_load_factor_panel_single_year():
    from analysis_v2.ml.alpha_lab.data import load_factor_panel

    fp, rp, cp = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    assert isinstance(fp, pd.DataFrame)
    assert isinstance(rp, pd.DataFrame)
    assert isinstance(cp, pd.DataFrame)
    assert fp.shape[0] > 100_000
    assert rp.shape[1] == 1
    assert "future_return_1d" in rp.columns
    assert cp is not None
    assert "close" in cp.columns


def test_get_pool_symbols_all():
    from analysis_v2.ml.alpha_lab.data import get_pool_symbols, load_factor_panel

    fp, _, _ = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    syms = get_pool_symbols("ALL", panel=fp)
    assert len(syms) > 1000


def test_get_pool_symbols_hs300():
    from analysis_v2.ml.alpha_lab.data import get_pool_symbols, load_factor_panel

    fp, _, _ = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    syms = get_pool_symbols("HS300", panel=fp)
    assert 100 < len(syms) < 400


def test_build_wide_panel():
    from analysis_v2.ml.alpha_lab.data import build_wide_panel, load_factor_panel

    fp, _, _ = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    factors_to_test = ["market_cap", "roe_ttm", "close"]
    factors_to_test = [f for f in factors_to_test if f in fp.columns]
    wides = build_wide_panel(fp, factor_cols=factors_to_test)
    assert "market_cap" in wides
    if "roe_ttm" in factors_to_test:
        assert "roe_ttm" in wides
    for name, w in wides.items():
        assert isinstance(w, pd.DataFrame)
        assert w.shape[0] > 50
        assert w.shape[1] > 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

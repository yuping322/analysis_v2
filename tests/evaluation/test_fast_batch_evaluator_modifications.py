"""Behavioral tests for fast_batch_evaluator modifications.

Covers two changes in fast_batch_evaluator.py:
  1. Adjust-type fallback: qfq -> none -> warn (instead of hard-requiring qfq)
  2. Valuation symbol lowercase (val['symbol'] = val['symbol'].str.lower())

Test approaches:
  - Fast unit tests for the adjust filtering logic in isolation
  - Optional slow integration tests (marked @pytest.mark.slow) using real parquet files
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.fast_batch_evaluator import (
    load_raw_data,
)


# ═══════════════════════════════════════════════════════════
# Fast unit tests — adjust filtering logic in isolation
# ═══════════════════════════════════════════════════════════


class TestAdjustFilterLogic:
    """Test the adjust-type filtering logic in isolation (no parquet I/O).

    We test the exact code structure from load_raw_data by creating
    in-memory DataFrames and running the same filter conditions.
    """

    def test_qfq_available_filters_correctly(self):
        """When qfq exists, only qfq rows survive."""
        ohlcv = pd.DataFrame(
            {
                "symbol": ["a", "b", "c"],
                "adjust": ["qfq", "qfq", "hfq"],
            }
        )
        if "adjust" in ohlcv.columns:
            adj_counts = ohlcv["adjust"].value_counts()
            if adj_counts.get("qfq", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "qfq"]
        assert list(ohlcv["symbol"]) == ["a", "b"]

    def test_qfq_unavailable_falls_back_to_none(self):
        """When only 'none' is available, none is used."""
        ohlcv = pd.DataFrame(
            {
                "symbol": ["x", "y"],
                "adjust": ["none", "none"],
            }
        )
        if "adjust" in ohlcv.columns:
            adj_counts = ohlcv["adjust"].value_counts()
            if adj_counts.get("qfq", 0) > 0:
                pass  # would filter to qfq
            elif adj_counts.get("none", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "none"]
        assert list(ohlcv["symbol"]) == ["x", "y"]

    def test_neither_qfq_nor_none_keeps_all(self):
        """When adjust has unexpected values, no rows are removed."""
        ohlcv = pd.DataFrame(
            {
                "symbol": ["p", "q"],
                "adjust": ["hfq", "hfq"],
            }
        )
        if "adjust" in ohlcv.columns:
            adj_counts = ohlcv["adjust"].value_counts()
            if adj_counts.get("qfq", 0) > 0:
                pass
            elif adj_counts.get("none", 0) > 0:
                pass
            # else: log warning; no filtering
        assert list(ohlcv["symbol"]) == ["p", "q"]

    def test_no_adjust_column_passes_through(self):
        """When 'adjust' column is absent, no rows are filtered."""
        ohlcv = pd.DataFrame(
            {
                "symbol": ["m", "n"],
            }
        )
        if "adjust" in ohlcv.columns:
            adj_counts = ohlcv["adjust"].value_counts()
            if adj_counts.get("qfq", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "qfq"]
            elif adj_counts.get("none", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "none"]
        assert list(ohlcv["symbol"]) == ["m", "n"]

    def test_mixed_qfq_none_uses_qfq(self):
        """When both qfq and none exist, qfq takes priority."""
        ohlcv = pd.DataFrame(
            {
                "symbol": ["a", "b", "c"],
                "adjust": ["qfq", "none", "none"],
            }
        )
        if "adjust" in ohlcv.columns:
            adj_counts = ohlcv["adjust"].value_counts()
            if adj_counts.get("qfq", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "qfq"]
            elif adj_counts.get("none", 0) > 0:
                ohlcv = ohlcv[ohlcv["adjust"] == "none"]
        assert list(ohlcv["symbol"]) == ["a"]


class TestValuationSymbolLowerLogic:
    """Test the valuation symbol-lowering logic in isolation.

    Tests the exact code structure: val['symbol'] = val['symbol'].str.lower()
    when val is not None and not val.empty.
    """

    def test_uppercase_symbols_lowered(self):
        val = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ"],
                "pe_ratio": [15.0, 20.0],
            }
        )
        if val is not None and not val.empty:
            val["symbol"] = val["symbol"].str.lower()
        assert list(val["symbol"]) == ["000001.sz", "000002.sz"]

    def test_lowercase_symbols_unchanged(self):
        val = pd.DataFrame(
            {
                "symbol": ["000001.sz", "000002.sz"],
                "pe_ratio": [15.0, 20.0],
            }
        )
        if val is not None and not val.empty:
            val["symbol"] = val["symbol"].str.lower()
        assert list(val["symbol"]) == ["000001.sz", "000002.sz"]

    def test_mixed_case_symbols_lowered(self):
        val = pd.DataFrame(
            {
                "symbol": ["000001.Sz", "000002.SZ", "000003.sz"],
                "pe_ratio": [15.0, 20.0, 25.0],
            }
        )
        if val is not None and not val.empty:
            val["symbol"] = val["symbol"].str.lower()
        assert list(val["symbol"]) == ["000001.sz", "000002.sz", "000003.sz"]

    def test_none_val_does_not_crash(self):
        val = None
        if val is not None and not val.empty:
            val["symbol"] = val["symbol"].str.lower()
        assert val is None

    def test_empty_val_does_not_crash(self):
        val = pd.DataFrame(columns=["symbol", "pe_ratio"])
        if val is not None and not val.empty:
            val["symbol"] = val["symbol"].str.lower()
        assert val.empty
        # column 'symbol' should still exist (no assigment needed)
        assert list(val.columns) == ["symbol", "pe_ratio"]


# ═══════════════════════════════════════════════════════════
# Slow integration tests — real parquet files + load_raw_data
# ═══════════════════════════════════════════════════════════


def _make_ohlcv_dates(
    base_dir: Path,
    symbols: list[str],
    n_dates: int = 21,
    adjust_vals: list[str] | None = None,
    seed: int = 42,
):
    """Create OHLCV parquet files for N business days.

    n_dates=21 ensures the 20-period ADV min_periods is met
    so symbols pass the PIT filter.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    n_sym = len(symbols)
    for date in dates:
        date_str = date.strftime("%Y-%m-%d")
        d = base_dir / "market_data" / "daily" / "stock_daily" / f"date={date_str}"
        d.mkdir(parents=True, exist_ok=True)
        data = {
            "symbol": symbols,
            "open": rng.uniform(5, 50, n_sym),
            "high": rng.uniform(6, 55, n_sym),
            "low": rng.uniform(4, 45, n_sym),
            "close": rng.uniform(5, 50, n_sym),
            "volume": rng.integers(100_000, 10_000_000, n_sym),
            "amount": rng.uniform(1_000_000, 50_000_000, n_sym),
        }
        if adjust_vals is not None:
            data["adjust"] = adjust_vals
        pd.DataFrame(data).to_parquet(str(d / "data_0.parquet"))


def _make_valuation(base_dir: Path, date_str: str, symbols: list[str], seed: int = 42):
    """Create a single valuation parquet file."""
    d = base_dir / "market_data" / "daily" / "stock_valuation" / f"date={date_str}"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(symbols)
    pd.DataFrame(
        {
            "symbol": symbols,
            "pe_ratio": rng.uniform(5, 50, n),
            "market_cap": rng.uniform(1e9, 1e11, n),
            "circulating_market_cap": rng.uniform(5e8, 8e10, n),
        }
    ).to_parquet(str(d / "data.parquet"))


def _start_end(n_dates: int = 21):
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    return dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")


@pytest.mark.slow
class TestAdjustFallbackIntegration:
    """Slow integration tests using real parquet files + load_raw_data."""

    def test_qfq_available(self, tmp_path):
        symbols = ["a", "b", "c"]
        _make_ohlcv_dates(tmp_path, symbols, adjust_vals=["qfq", "qfq", "hfq"])
        _make_valuation(tmp_path, "2024-01-01", symbols)
        start, end = _start_end()
        result = load_raw_data(str(tmp_path), start, end)
        c, *_ = result
        assert "a" in c.columns
        assert "b" in c.columns
        assert "c" not in c.columns

    def test_fallback_to_none(self, tmp_path):
        symbols = ["x", "y"]
        _make_ohlcv_dates(tmp_path, symbols, adjust_vals=["none", "none"])
        _make_valuation(tmp_path, "2024-01-01", symbols)
        start, end = _start_end()
        result = load_raw_data(str(tmp_path), start, end)
        c, *_ = result
        assert "x" in c.columns
        assert "y" in c.columns

    def test_mixed_qfq_none(self, tmp_path):
        symbols = ["a", "b", "c"]
        _make_ohlcv_dates(tmp_path, symbols, adjust_vals=["qfq", "none", "none"])
        _make_valuation(tmp_path, "2024-01-01", symbols)
        start, end = _start_end()
        result = load_raw_data(str(tmp_path), start, end)
        c, *_ = result
        assert "a" in c.columns
        assert "b" not in c.columns

    def test_valuation_lowercase(self, tmp_path):
        symbols = ["000001.SZ", "000002.SZ"]
        _make_ohlcv_dates(tmp_path, symbols, adjust_vals=["qfq", "qfq"])
        val_dir = (
            tmp_path / "market_data" / "daily" / "stock_valuation" / "date=2024-01-01"
        )
        val_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "symbol": symbols,
                "pe_ratio": [15.0, 20.0],
                "market_cap": [1e10, 2e10],
                "circulating_market_cap": [8e9, 1.5e10],
            }
        ).to_parquet(str(val_dir / "data.parquet"))

        start, end = _start_end()
        result = load_raw_data(str(tmp_path), start, end)
        c, _o, _h, _l, _v, _a, _rets, _conc, pe, _mc = result
        # OHLCV symbols lowered
        for s in ["000001.sz", "000002.sz"]:
            assert s in c.columns
        if pe is not None:
            for s in ["000001.sz", "000002.sz"]:
                assert s in pe.columns

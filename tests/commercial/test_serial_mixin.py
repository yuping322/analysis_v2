"""
Tests for _SerialComputeBatchMixin
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import time

import pandas as pd
import pytest

from analysis_v2.factors.base import FactorBase, FactorComputeError
from analysis_v2.factors.financials import _SerialComputeBatchMixin


class _OKFactor(_SerialComputeBatchMixin, FactorBase):
    name = "ok_factor"
    category = "test"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates)


class _ErrFactor(_SerialComputeBatchMixin, FactorBase):
    name = "err_factor"
    category = "test"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        from ..data._error import API_EXCEPTIONS

        msg = "mock API error"
        raise API_EXCEPTIONS[0](msg)


class _MixedFactor(_SerialComputeBatchMixin, FactorBase):
    name = "mixed_factor"
    category = "test"
    error_policy = "tolerant"

    def __init__(self, fail_symbols: set | None = None):
        super().__init__()
        self._fail_symbols = fail_symbols or {"FAIL.SZ"}

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        if symbol in self._fail_symbols:
            from ..data._error import API_EXCEPTIONS

            msg = "mock API error"
            raise API_EXCEPTIONS[0](msg)
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        return pd.Series([10.0, 20.0, 30.0], index=dates)


class _StrictFactor(_SerialComputeBatchMixin, FactorBase):
    name = "strict_factor"
    category = "test"
    error_policy = "strict"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        from ..data._error import API_EXCEPTIONS

        msg = "mock API error"
        raise API_EXCEPTIONS[0](msg)


class TestSerialComputeBatchMixin:
    def test_normal_compute_batch(self):
        factor = _OKFactor()
        symbols = ["A.SZ", "B.SZ", "C.SZ"]
        result = factor.compute_batch(symbols, end_date="2025-01-05")

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == symbols
        assert len(result) == 5
        assert result.notna().all().all()
        assert (result["A.SZ"] == [1.0, 2.0, 3.0, 4.0, 5.0]).all()

    def test_empty_symbols(self):
        factor = _OKFactor()
        result = factor.compute_batch([], end_date="2025-01-05")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_api_error_caught_and_continues(self):
        factor = _MixedFactor(fail_symbols={"B.SZ"})
        symbols = ["A.SZ", "B.SZ", "C.SZ"]
        result = factor.compute_batch(symbols, end_date="2025-01-03")

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == symbols
        assert result["A.SZ"].notna().all()
        assert result["B.SZ"].isna().all()
        assert result["C.SZ"].notna().all()

    def test_all_fail_tolerant_returns_nan(self):
        factor = _ErrFactor()
        result = factor.compute_batch(["A.SZ", "B.SZ"], end_date="2025-01-03")

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["A.SZ", "B.SZ"]
        assert result.isna().all().all()

    def test_strict_policy_raises(self):
        factor = _StrictFactor()
        with pytest.raises(FactorComputeError, match="strict_factor"):
            factor.compute_batch(["A.SZ", "B.SZ"], end_date="2025-01-03")

    def test_start_date_filter(self):
        factor = _OKFactor()
        symbols = ["A.SZ"]
        result = factor.compute_batch(
            symbols, end_date="2025-01-05", start_date="2025-01-03"
        )

        assert len(result) == 3
        assert result.index[0] == pd.Timestamp("2025-01-03")

    def test_count_passed_to_compute(self):
        class _CountCheckFactor(_SerialComputeBatchMixin, FactorBase):
            name = "count_check"
            category = "test"
            error_policy = "tolerant"
            captured_kwargs: dict = {}

            def compute(self, symbol, end_date=None, **kwargs):
                self.captured_kwargs = kwargs
                return pd.Series(dtype=float)

        factor = _CountCheckFactor()
        factor.compute_batch(["A.SZ"], end_date="2025-01-10", count=10)
        assert factor.captured_kwargs.get("count") == 10

    def test_timeout_returns_nan(self):
        class _SlowFactor(_SerialComputeBatchMixin, FactorBase):
            name = "slow_factor"
            category = "test"
            error_policy = "tolerant"
            _symbol_timeout = 0.1

            def compute(self, symbol, end_date=None, **kwargs):
                time.sleep(0.5)
                return pd.Series(dtype=float)

        factor = _SlowFactor()
        t0 = time.time()
        result = factor.compute_batch(["A.SZ"], end_date="2025-01-03")
        elapsed = time.time() - t0

        assert elapsed < 2, f"expected fast timeout, took {elapsed:.2f}s"
        assert isinstance(result, pd.DataFrame)
        assert result.isna().all().all()

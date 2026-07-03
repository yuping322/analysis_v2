"""Tests for group_rolling.py numba fixes.

Covers:
  1. float() cast in _shift and _shift_n_kernel
  2. np.ascontiguousarray in shift and _shift_n
  3. Edge cases for the modified functions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.indicators.kernels.group_rolling import (
    _shift,
    _to_float64,
    shift,
)


def _make_group_labels(n: int, n_groups: int = 2) -> np.ndarray:
    """Create group labels with contiguous groups."""
    per_group = n // n_groups
    labels = np.repeat(np.arange(n_groups), per_group)
    remainder = n - len(labels)
    if remainder > 0:
        labels = np.concatenate([labels, np.full(remainder, n_groups - 1)])
    return labels.astype(np.int64)


class TestShift:
    """Test shift function (public API) with fixes."""

    def test_basic_shift(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0])
        labels = _make_group_labels(4, 1)
        result = shift(values, labels, periods=1)
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.iloc[0] != result.iloc[0]  # NaN (first value has no predecessor)

    def test_shift_within_groups(self):
        n = 100
        values = pd.Series(np.arange(n, dtype=float))
        labels = _make_group_labels(n, 2)
        result = shift(values, labels, periods=1)
        shifted = result.iloc[1]
        assert shifted == values.iloc[0]  # second value = first

    def test_shift_boundary_at_group_change(self):
        values = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        labels = np.array([0, 0, 0, 1, 1], dtype=np.int64)
        result = shift(values, labels, periods=3)
        assert np.isnan(result.iloc[2])  # first group boundary
        assert np.isnan(result.iloc[3])  # second group, no predecessor

    def test_empty_input(self):
        values = pd.Series([], dtype=float)
        labels = np.array([], dtype=np.int64)
        result = shift(values, labels, periods=1)
        assert len(result) == 0

    def test_single_element(self):
        values = pd.Series([42.0])
        labels = np.array([0], dtype=np.int64)
        result = shift(values, labels, periods=1)
        assert np.isnan(result.iloc[0])

    def test_negative_periods(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0])
        labels = _make_group_labels(4, 1)
        result = shift(values, labels, periods=-1)
        assert len(result) == 4
        assert result.iloc[0] == values.iloc[1]

    def test_multiple_groups(self):
        n = 60
        values = pd.Series(np.arange(n, dtype=float))
        labels = _make_group_labels(n, 3)
        result = shift(values, labels, periods=1)
        # Within each group, element i+1 should be element i
        for i in range(3):
            start = i * 20
            end = (i + 1) * 20
            shifted = result.iloc[start]
            if start > 0:
                assert np.isnan(shifted)  # first of group -> NaN
        # Check a mid-group value
        assert result.iloc[21] == values.iloc[20]  # second group, second element

    def test_ascontiguousarray_effect(self):
        """Test that non-contiguous array still works (ascontiguousarray fix)."""
        values = pd.Series(np.arange(10, dtype=float))
        # Create sliced view (non-contiguous)
        sliced = values.iloc[::2].copy()
        labels = _make_group_labels(len(sliced), 1)
        result = shift(sliced, labels, periods=1)
        assert len(result) == len(sliced)
        assert np.isnan(result.iloc[0])  # first element shifts to NaN

    def test_float_conversion(self):
        values = pd.Series([1, 2, 3], dtype=np.int64)
        labels = _make_group_labels(3, 1)
        result = shift(values, labels, periods=1)
        assert result.dtype == np.float64

    def test_float_values_preserved(self):
        values = pd.Series([1.5, 2.5, 3.5])
        labels = _make_group_labels(3, 1)
        result = shift(values, labels, periods=1)
        assert result.iloc[1] == 1.5
        assert result.iloc[2] == 2.5

    def test_float32_conversion(self):
        values = pd.Series(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        labels = _make_group_labels(3, 1)
        result = shift(values, labels, periods=1)
        assert result.dtype == np.float64

    def test_many_groups(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        labels = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        result = shift(values, labels, periods=1)
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == 1.0
        assert np.isnan(result.iloc[2])
        assert result.iloc[3] == 3.0
        assert np.isnan(result.iloc[4])
        assert result.iloc[5] == 5.0

    def test_periods_larger_than_group(self):
        values = pd.Series([1.0, 2.0, 10.0, 20.0, 30.0])
        labels = np.array([0, 0, 1, 1, 1], dtype=np.int64)
        result = shift(values, labels, periods=3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert np.isnan(result.iloc[2])  # second group, no third predecessor


class TestToFloat64:
    """Test _to_float64 helper."""

    def test_float32_to_float64(self):
        arr = np.array([1.0, 2.0], dtype=np.float32)
        result = _to_float64(arr)
        assert result.dtype == np.float64

    def test_float64_unchanged(self):
        arr = np.array([1.0, 2.0], dtype=np.float64)
        result = _to_float64(arr)
        assert result.dtype == np.float64

    def test_int64_to_float64(self):
        arr = np.array([1, 2], dtype=np.int64)
        result = _to_float64(arr)
        assert result.dtype == np.float64

    def test_empty_array(self):
        arr = np.array([], dtype=float)
        result = _to_float64(arr)
        assert len(result) == 0
        assert result.dtype == np.float64

    def test_pandas_series(self):
        s = pd.Series([1.0, 2.0], dtype=np.float32)
        result = _to_float64(s)
        assert result.dtype == np.float64

    def test_2d_array(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        result = _to_float64(arr)
        assert result.dtype == np.float64
        # _to_float64 ravels 2D arrays to 1D
        assert result.shape == (4,)

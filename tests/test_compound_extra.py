"""Tests for G_PER and PB_ROE compound factors.

These factors delegate to other registered factors via FactorRegistry.get().
We register lightweight mock factors that return known pd.Series.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.factors import FactorBase, FactorRegistry


# ── helpers ─────────────────────────────────────────────────────────


def _make_mock_factor(series: pd.Series) -> FactorBase:
    """Create a minimal FactorBase subclass that returns a fixed series."""
    mock = MagicMock(spec=FactorBase)
    mock.compute.return_value = series
    mock.compute_batch.return_value = pd.DataFrame(dict.fromkeys(["TEST.SZ"], series))
    mock.name = "mock_factor"
    return mock


def _make_daily_index(n: int = 50, start: str = "2022-01-01") -> pd.DatetimeIndex:
    """Create a daily DatetimeIndex."""
    return pd.bdate_range(start=start, periods=n, freq="B")


def _register_test_factor(name: str, series: pd.Series) -> None:
    """Register a mock factor into FactorRegistry."""
    mock_factor = _make_mock_factor(series)
    # Use the internal registry directly to avoid decorator side effects
    FactorRegistry._FactorRegistry__factors[name] = mock_factor
    if name.lower() != name:
        FactorRegistry._FactorRegistry__aliases[name.lower()] = name


def _unregister_factor(name: str) -> None:
    """Remove a factor from FactorRegistry."""
    FactorRegistry._FactorRegistry__factors.pop(name, None)
    FactorRegistry._FactorRegistry__aliases.pop(name.lower(), None)


def _mock_ds_with_valuation(
    pe_series: pd.Series | None = None,
    pb_series: pd.Series | None = None,
) -> MagicMock:
    """Mock data source returning valuation data."""
    ds = MagicMock()
    val_cols: dict[str, pd.Series] = {}
    if pe_series is not None:
        val_cols["pe_ratio"] = pe_series
    if pb_series is not None:
        val_cols["pb_ratio"] = pb_series
    val_df = pd.DataFrame(val_cols) if val_cols else pd.DataFrame()
    ds.get_valuation.return_value = val_df
    ds.get_stock_daily.return_value = pd.DataFrame()
    return ds


# ====================================================================
# G_PER tests
# ====================================================================


class TestGPERFactor:
    """G_PER = np_parent_growth / pe_ratio."""

    FACTOR_NAME = "G_PER"
    DEP_GROWTH = "np_parent_growth"
    DEP_PE = "pe_ratio"

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get(self.FACTOR_NAME)
        except ValueError:
            pytest.skip(f"{self.FACTOR_NAME} factor not registered")

    def setup_method(self):
        self._registered: list[str] = []

    def teardown_method(self):
        for name in reversed(self._registered):
            _unregister_factor(name)
        self._registered.clear()

    def _reg(self, name: str, series: pd.Series):
        _register_test_factor(name, series)
        self._registered.append(name)

    # ── compute() ─────────────────────────────────────────────────

    def test_basic_compute(self, factor):
        dates = _make_daily_index(20)
        idx = dates[:10]
        growth = pd.Series(
            [0.10, 0.15, 0.20, 0.05, 0.25, 0.30, 0.12, 0.18, 0.22, 0.08], index=idx
        )
        pe = pd.Series(
            [10.0, 12.0, 15.0, 8.0, 20.0, 25.0, 11.0, 14.0, 18.0, 9.0], index=idx
        )
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pe)

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        expected = growth / pe
        np.testing.assert_allclose(result.values, expected.values, atol=1e-10)

    def test_pe_division_protection(self, factor):
        """Zero PE should produce NaN (via safe_divide) instead of Inf."""
        dates = _make_daily_index(20)
        idx = dates[:5]
        growth = pd.Series([0.10, 0.15, 0.20, 0.05, 0.25], index=idx)
        pe = pd.Series([10.0, 0.0, 15.0, 0.0, 20.0], index=idx)
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pe)

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert np.isnan(result.iloc[1])
        assert np.isnan(result.iloc[3])
        assert not np.isnan(result.iloc[0])
        assert not np.isnan(result.iloc[2])

    def test_growth_factor_returns_empty(self, factor):
        """Upstream growth factor returns empty → empty result."""
        dates = _make_daily_index(20)
        pe = pd.Series([10.0] * 10, index=dates[:10])
        self._reg(self.DEP_GROWTH, pd.Series(dtype=float))
        self._reg(self.DEP_PE, pe)

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_pe_factor_returns_empty(self, factor):
        """Upstream PE factor returns empty → empty result."""
        dates = _make_daily_index(20)
        growth = pd.Series([0.10] * 10, index=dates[:10])
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pd.Series(dtype=float))

        ds = _mock_ds_with_valuation()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_non_overlapping_indexes(self, factor):
        """No common dates between growth and PE → empty."""
        dates = _make_daily_index(20)
        growth = pd.Series([0.10] * 5, index=dates[:5])
        pe = pd.Series([10.0] * 5, index=dates[10:15])
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pe)

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_factor_not_registered(self, factor):
        """Factor removed from registry → ValueError from FactorRegistry.get()."""
        _unregister_factor(self.DEP_GROWTH)
        with pytest.raises(ValueError, match="Unknown factor"):
            factor.compute("TEST.SZ")

    def test_negative_growth_and_pe(self, factor):
        """Negative values should still produce valid ratios."""
        dates = _make_daily_index(20)
        idx = dates[:3]
        growth = pd.Series([-0.05, 0.10, -0.02], index=idx)
        pe = pd.Series([10.0, -5.0, 15.0], index=idx)
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pe)

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert len(result) == 3
        assert not np.isnan(result.iloc[0])
        assert not np.isnan(result.iloc[2])

    # ── compute_batch() ────────────────────────────────────────────

    def test_batch_basic(self, factor):
        dates = _make_daily_index(20)
        idx = dates[:5]
        growth = pd.Series([0.10, 0.15, 0.20, 0.05, 0.25], index=idx)
        pe = pd.Series([10.0, 12.0, 15.0, 8.0, 20.0], index=idx)

        # For batch, we need the mock factors' compute_batch to work
        mock_growth = _make_mock_factor(growth)
        mock_growth.compute_batch.return_value = pd.DataFrame({"TEST.SZ": growth})
        mock_pe = _make_mock_factor(pe)
        mock_pe.compute_batch.return_value = pd.DataFrame({"TEST.SZ": pe})
        self._reg(self.DEP_GROWTH, growth)
        self._reg(self.DEP_PE, pe)
        FactorRegistry._FactorRegistry__factors[self.DEP_GROWTH] = mock_growth
        FactorRegistry._FactorRegistry__factors[self.DEP_PE] = mock_pe

        ds = _mock_ds_with_valuation(pe_series=pe)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute_batch(["TEST.SZ"])

        assert not result.empty
        expected = growth / pe
        np.testing.assert_allclose(
            result["TEST.SZ"].values, expected.values, atol=1e-10
        )


# ====================================================================
# PB_ROE tests
# ====================================================================


class TestPBRoeFactor:
    """PB_ROE = pb_ratio / roe_ttm."""

    FACTOR_NAME = "PB_ROE"
    DEP_PB = "pb_ratio"
    DEP_ROE = "roe_ttm"

    @pytest.fixture
    def factor(self):
        try:
            return FactorRegistry.get(self.FACTOR_NAME)
        except ValueError:
            pytest.skip(f"{self.FACTOR_NAME} factor not registered")

    def setup_method(self):
        self._registered: list[str] = []

    def teardown_method(self):
        for name in reversed(self._registered):
            _unregister_factor(name)
        self._registered.clear()

    def _reg(self, name: str, series: pd.Series):
        _register_test_factor(name, series)
        self._registered.append(name)

    # ── compute() ─────────────────────────────────────────────────

    def test_basic_compute(self, factor):
        dates = _make_daily_index(20)
        idx = dates[:8]
        pb = pd.Series([1.2, 1.5, 1.8, 1.0, 2.0, 1.3, 1.6, 1.4], index=idx)
        roe = pd.Series([0.10, 0.12, 0.15, 0.08, 0.18, 0.11, 0.14, 0.13], index=idx)
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, roe)

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert not result.empty
        expected = pb / roe
        np.testing.assert_allclose(result.values, expected.values, atol=1e-10)

    def test_zero_roe_protection(self, factor):
        """Zero ROE should produce NaN instead of Inf."""
        dates = _make_daily_index(20)
        idx = dates[:4]
        pb = pd.Series([1.2, 1.5, 1.8, 1.0], index=idx)
        roe = pd.Series([0.10, 0.0, 0.15, 0.0], index=idx)
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, roe)

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert np.isnan(result.iloc[1])
        assert np.isnan(result.iloc[3])
        assert not np.isnan(result.iloc[0])

    def test_negative_pb_and_roe(self, factor):
        """Negative PB/ROE should still compute."""
        dates = _make_daily_index(20)
        idx = dates[:3]
        pb = pd.Series([-1.2, 1.5, -2.0], index=idx)
        roe = pd.Series([0.10, -0.05, 0.15], index=idx)
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, roe)

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")

        assert len(result) == 3

    def test_upstream_factor_not_registered(self, factor):
        _unregister_factor(self.DEP_ROE)
        with pytest.raises(ValueError, match="Unknown factor"):
            factor.compute("TEST.SZ")

    def test_pb_factor_returns_empty(self, factor):
        idx = _make_daily_index(20)[:5]
        roe = pd.Series([0.10] * 5, index=idx)
        self._reg(self.DEP_PB, pd.Series(dtype=float))
        self._reg(self.DEP_ROE, roe)

        ds = _mock_ds_with_valuation()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_roe_factor_returns_empty(self, factor):
        idx = _make_daily_index(20)[:5]
        pb = pd.Series([1.2] * 5, index=idx)
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, pd.Series(dtype=float))

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_non_overlapping_indexes(self, factor):
        dates = _make_daily_index(20)
        pb = pd.Series([1.2] * 5, index=dates[:5])
        roe = pd.Series([0.10] * 5, index=dates[10:15])
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, roe)

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute("TEST.SZ")
        assert result.empty

    def test_both_factors_not_registered(self, factor):
        _unregister_factor(self.DEP_PB)
        _unregister_factor(self.DEP_ROE)
        with pytest.raises(ValueError):
            factor.compute("TEST.SZ")

    # ── compute_batch() ────────────────────────────────────────────

    def test_batch_basic(self, factor):
        dates = _make_daily_index(20)
        idx = dates[:5]
        pb = pd.Series([1.2, 1.5, 1.8, 1.0, 2.0], index=idx)
        roe = pd.Series([0.10, 0.12, 0.15, 0.08, 0.18], index=idx)

        mock_pb = _make_mock_factor(pb)
        mock_pb.compute_batch.return_value = pd.DataFrame({"TEST.SZ": pb})
        mock_roe = _make_mock_factor(roe)
        mock_roe.compute_batch.return_value = pd.DataFrame({"TEST.SZ": roe})
        self._reg(self.DEP_PB, pb)
        self._reg(self.DEP_ROE, roe)
        FactorRegistry._FactorRegistry__factors[self.DEP_PB] = mock_pb
        FactorRegistry._FactorRegistry__factors[self.DEP_ROE] = mock_roe

        ds = _mock_ds_with_valuation(pb_series=pb)
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            result = factor.compute_batch(["TEST.SZ"])

        assert not result.empty
        expected = pb / roe
        np.testing.assert_allclose(
            result["TEST.SZ"].values, expected.values, atol=1e-10
        )

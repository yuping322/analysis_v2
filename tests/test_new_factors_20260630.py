"""
Tests for newly added factors (Batch 2026-06-30).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.barra import BABFactor
from analysis_v2.factors.events import SUEFactor
from analysis_v2.factors.financials import AltmanZFactor
from analysis_v2.factors.momentum import Reversal3YFactor, Reversal5YFactor
from analysis_v2.factors.pca_factors import PC1Factor
from analysis_v2.factors.style_quality import (
    AQIFactor,
    DEPIFactor,
    MScoreCompositeFactor,
    TATAFactor,
)
from analysis_v2.factors.technical import BollPctBFactor


class MockFactor:
    def __init__(self, series=None, df=None):
        self._series = series
        self._df = df

    def compute(self, symbol, end_date=None, **kwargs):
        if self._series is not None:
            return self._series
        if self._df is not None:
            return self._df
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):  # noqa: FBT002
        if self._df is None:
            return pd.DataFrame()
        return self._df


def _make_series(values, freq="QE"):
    dates = pd.date_range("2020-12-31", periods=len(values), freq=freq)
    return pd.Series(values, index=dates, dtype=float)


def _patch_ds():
    ds = MagicMock()
    ds.get_stock_daily.return_value = pd.DataFrame()
    return patch.object(DataSourceContext, "get_data_source", return_value=ds)


# ===========================================================================
# BABFactor
# ===========================================================================


class TestBABFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("bab")
        assert f is not None

    @patch.object(FactorRegistry, "get")
    def test_compute_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = BABFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = BABFactor()
        result = f.compute_batch(["X", "Y"])
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_normal(self, mock_get):
        beta_series = _make_series([0.8, 1.0, 1.2])
        mock_get.return_value = MockFactor(series=beta_series)
        f = BABFactor()
        result = f.compute("X")
        assert not result.empty
        assert result.iloc[-1] == pytest.approx(-1.2)

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_normal(self, mock_get):
        dates = pd.date_range("2020-12-31", periods=3, freq="QE")
        df = pd.DataFrame({"A": [0.8, 1.0, 1.2]}, index=dates)
        mock_get.return_value = MockFactor(df=df)
        f = BABFactor()
        result = f.compute_batch(["A"])
        assert not result.empty
        assert result.loc[dates[-1], "A"] == pytest.approx(-1.2)


# ===========================================================================
# SUEFactor
# ===========================================================================


class TestSUEFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("sue")
        assert f is not None

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_eps_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = SUEFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_eps_too_short(self, mock_get):
        eps = _make_series([1.0] * 15)
        mock_get.return_value = MockFactor(series=eps)
        f = SUEFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = SUEFactor()
        result = f.compute_batch(["X", "Y"])
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_normal(self, mock_get):
        eps_vals = [
            1.0,
            1.1,
            1.0,
            1.0,
            1.2,
            1.3,
            1.1,
            1.2,
            1.3,
            1.4,
            1.3,
            1.3,
            1.5,
            1.6,
            1.4,
            1.5,
        ]
        eps = _make_series(eps_vals)
        mock_get.return_value = MockFactor(series=eps)
        f = SUEFactor()
        result = f.compute("X")
        assert not result.empty


# ===========================================================================
# BollPctBFactor
# ===========================================================================


class TestBollPctBFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("boll_pct_b")
        assert f is not None

    def test_compute_empty_when_no_boll_factor(self):
        with patch.object(FactorRegistry, "get", return_value=None):
            f = BollPctBFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_batch_empty(self):
        with patch.object(FactorRegistry, "get", return_value=MockFactor()):
            with _patch_ds():
                f = BollPctBFactor()
                result = f.compute_batch(["X"])
                assert result.empty

    def test_compute_normal(self):
        dates = pd.date_range("2025-01-01", periods=5, freq="D")
        boll_df = pd.DataFrame(
            {
                "boll_upper": [12.0, 12.0, 12.0, 12.0, 12.0],
                "boll_lower": [8.0, 8.0, 8.0, 8.0, 8.0],
            },
            index=dates,
        )
        close_series = pd.Series([9.0, 10.0, 11.0, 8.0, 10.0], index=dates)
        stock_df = pd.DataFrame({"close": close_series}, index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = stock_df
        boll_mock = MockFactor(df=boll_df)
        with patch.object(FactorRegistry, "get", return_value=boll_mock):
            with patch.object(DataSourceContext, "get_data_source", return_value=ds):
                f = BollPctBFactor()
                result = f.compute("X")
                assert not result.empty
                expected = (close_series - 8.0) / (12.0 - 8.0)
                pd.testing.assert_series_equal(result, expected)


# ===========================================================================
# Reversal1YFactor (原 Reversal3YFactor, shift 250)
# ===========================================================================


class TestReversal3YFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("reversal_1y")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            result = f.compute_batch(["X", "Y"])
            assert result.empty

    def test_compute_normal(self):
        dates = pd.date_range("2020-01-01", periods=300, freq="D")
        close = pd.Series(np.linspace(10, 20, 300), index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame({"close": close})
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal3YFactor()
            result = f.compute("X")
            assert not result.empty
            assert result.iloc[-1] == pytest.approx(20.0 / close.iloc[-251] - 1)


# ===========================================================================
# Reversal2YFactor (原 Reversal5YFactor, shift 400)
# ===========================================================================


class TestReversal5YFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("reversal_2y")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            result = f.compute_batch(["X", "Y"])
            assert result.empty

    def test_compute_normal(self):
        dates = pd.date_range("2020-01-01", periods=500, freq="D")
        close = pd.Series(np.linspace(10, 20, 500), index=dates)
        ds = MagicMock()
        ds.get_stock_daily.return_value = pd.DataFrame({"close": close})
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = Reversal5YFactor()
            result = f.compute("X")
            assert not result.empty
            assert result.iloc[-1] == pytest.approx(20.0 / close.iloc[-401] - 1)


# ===========================================================================
# AQIFactor
# ===========================================================================


class TestAQIFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("AQI")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = AQIFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_normal(self):
        dates = _make_series([1.0] * 8).index
        balance = pd.DataFrame(
            {
                "current_assets": [100.0] * 8,
                "fixed_assets": [50.0] * 8,
                "total_assets": [200.0] * 8,
            },
            index=dates,
        )
        ds = MagicMock()
        ds.get_financial.return_value = balance
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = AQIFactor()
            result = f.compute("X")
            assert not result.empty

    def test_compute_missing_cols(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame(
            {"total_assets": [200.0]}, index=_make_series([1.0]).index
        )
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = AQIFactor()
            result = f.compute("X")
            assert result.empty


# ===========================================================================
# DEPIFactor
# ===========================================================================


class TestDEPIFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("DEPI")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = DEPIFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_missing_cashflow_table(self):
        ds = MagicMock()

        def _fin(*_a, table="", **_kw):
            return {
                "cashflow": pd.DataFrame(),
                "balance": pd.DataFrame(
                    {"fixed_assets": [100.0]}, index=_make_series([1.0]).index
                ),
            }.get(table, pd.DataFrame())

        ds.get_financial.side_effect = _fin
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = DEPIFactor()
            result = f.compute("X")
            assert result.empty


# ===========================================================================
# TATAFactor
# ===========================================================================


class TestTATAFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("TATA")
        assert f is not None

    def test_compute_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = TATAFactor()
            result = f.compute("X")
            assert result.empty

    def test_compute_batch_empty(self):
        ds = MagicMock()
        ds.get_financial.return_value = pd.DataFrame()
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = TATAFactor()
            result = f.compute_batch(["X", "Y"])
            assert result.empty

    def test_compute_normal(self):
        dates = _make_series([1.0] * 8).index
        income = pd.DataFrame({"net_profit": [10.0] * 8}, index=dates)
        cashflow = pd.DataFrame({"net_operate_cash_flow": [6.0] * 8}, index=dates)
        balance = pd.DataFrame({"total_assets": [100.0] * 8}, index=dates)

        def fin_side(symbol, table, period):
            return {"income": income, "cashflow": cashflow, "balance": balance}.get(
                table, pd.DataFrame()
            )

        ds = MagicMock()
        ds.get_financial.side_effect = fin_side
        with patch.object(DataSourceContext, "get_data_source", return_value=ds):
            f = TATAFactor()
            result = f.compute("X")
            assert not result.empty


# ===========================================================================
# MScoreCompositeFactor
# ===========================================================================


class TestMScoreCompositeFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("M_SCORE")
        assert f is not None

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_no_sub_factors(self, mock_get):
        mock_get.return_value = None
        f = MScoreCompositeFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty_when_no_sub_factors(self, mock_get):
        mock_get.return_value = None
        f = MScoreCompositeFactor()
        result = f.compute_batch(["X"])
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_normal(self, mock_get):
        sub_series = _make_series([1.0] * 8)
        mock_get.return_value = MockFactor(series=sub_series)
        f = MScoreCompositeFactor()
        result = f.compute("X")
        assert not result.empty
        weights = {
            "DSRI": 0.92,
            "GMI": 0.528,
            "AQI": 0.404,
            "SGI": 0.892,
            "DEPI": 0.115,
            "SGAI": -0.172,
            "TATA": 4.679,
            "LVGI": -0.327,
        }
        expected = sum(weights.values()) - 4.84
        assert result.iloc[-1] == pytest.approx(expected)

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty_when_sub_returns_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = MScoreCompositeFactor()
        result = f.compute_batch(["X"])
        assert result.empty


# ===========================================================================
# AltmanZFactor
# ===========================================================================


class TestAltmanZFactor:
    def test_factor_registered(self):
        f = FactorRegistry.get("altman_z")
        assert f is not None

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_no_sub_factors(self, mock_get):
        mock_get.return_value = None
        f = AltmanZFactor()
        result = f.compute("X")
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_batch_empty(self, mock_get):
        mock_get.return_value = None
        f = AltmanZFactor()
        result = f.compute_batch(["X"])
        assert result.empty

    @patch.object(FactorRegistry, "get")
    def test_compute_empty_when_sub_returns_empty(self, mock_get):
        mock_get.return_value = MockFactor()
        f = AltmanZFactor()
        result = f.compute("X")
        assert result.empty


# ===========================================================================
# PC1Factor
# ===========================================================================


class TestPC1Factor:
    def test_factor_registered(self):
        f = FactorRegistry.get("pc_1")
        assert f is not None

    def test_compute_returns_empty(self):
        f = PC1Factor()
        result = f.compute("X")
        assert result.empty

    def test_compute_batch_empty_when_all_factors_fail(self):
        def registry_get(name):
            raise ValueError(name)

        with patch.object(FactorRegistry, "get", side_effect=registry_get):
            f = PC1Factor()
            result = f.compute_batch(["X", "Y"])
            assert result.empty

    def test_compute_batch_normal(self):
        dates = pd.date_range("2025-01-01", periods=3, freq="D")
        sub_df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]}, index=dates)
        with patch.object(FactorRegistry, "get", return_value=MockFactor(df=sub_df)):
            f = PC1Factor()
            result = f.compute_batch(["A", "B"])
            assert not result.empty
            assert "A" in result.columns
            assert "B" in result.columns

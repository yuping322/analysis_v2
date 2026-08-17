import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.trend_signals import (
    ADXTrendSignal,
    AroonSignal,
    DMICrossSignal,
    DonchianChannelSignal,
    IchimokuSignal,
    SARReversalSignal,
    SuperTrendSignal,
    TRIXSignal,
)

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=dates,
    )


class TestADXTrendSignal:
    def test_adx_trend_attributes(self):
        assert ADXTrendSignal.name == "adx_trend"
        assert ADXTrendSignal.signal_type == "trend"
        desc = ADXTrendSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_adx_trend_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_adx_trend_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_adx_trend_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_adx_trend_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_adx_trend_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No ADX signals generated")
        assert result["strength"].between(0, 1).all()

    def test_adx_trend_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No ADX signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

    def test_adx_trend_direction_valid(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = ADXTrendSignal(window=14, trend_threshold=25, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No ADX signals generated")
        assert result["direction"].isin({"buy", "sell", "hold"}).all()


class TestDMICrossSignal:
    def test_dmi_cross_attributes(self):
        assert DMICrossSignal.name == "dmi_cross"
        assert DMICrossSignal.signal_type == "trend"
        desc = DMICrossSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_dmi_cross_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_dmi_cross_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_dmi_cross_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_dmi_cross_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_dmi_cross_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No DMI cross signals generated")
        assert result["strength"].between(0, 1).all()

    def test_dmi_cross_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No DMI cross signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

    def test_dmi_cross_direction_valid(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DMICrossSignal(window=14, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No DMI cross signals generated")
        assert result["direction"].isin({"buy", "sell"}).all()


class TestSARReversalSignal:
    def test_sar_reversal_attributes(self):
        assert SARReversalSignal.name == "sar_reversal"
        assert SARReversalSignal.signal_type == "trend"
        desc = SARReversalSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_sar_reversal_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_sar_reversal_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_sar_reversal_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_sar_reversal_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_sar_reversal_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No SAR reversal signals generated")
        assert result["strength"].between(0, 1).all()

    def test_sar_reversal_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No SAR reversal signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

    def test_sar_reversal_direction_valid(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SARReversalSignal(
            af_start=0.02, af_increment=0.02, af_max=0.2, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No SAR reversal signals generated")
        assert result["direction"].isin({"buy", "sell"}).all()


class TestTRIXSignal:
    def test_trix_signal_attributes(self):
        assert TRIXSignal.name == "trix_signal"
        assert TRIXSignal.signal_type == "trend"
        desc = TRIXSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_trix_signal_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_trix_signal_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_trix_signal_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"open": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_trix_signal_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_trix_signal_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No TRIX signals generated")
        assert result["strength"].between(0, 1).all()

    def test_trix_signal_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = TRIXSignal(window=12, signal_period=9, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No TRIX signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)


class TestAroonSignal:
    def test_aroon_signal_attributes(self):
        assert AroonSignal.name == "aroon_signal"
        assert AroonSignal.signal_type == "trend"
        desc = AroonSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_aroon_signal_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_aroon_signal_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_aroon_signal_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_aroon_signal_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_aroon_signal_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Aroon signals generated")
        assert result["strength"].between(0, 1).all()

    def test_aroon_signal_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = AroonSignal(window=25, upper=70, lower=30, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Aroon signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)


class TestSuperTrendSignal:
    def test_super_trend_attributes(self):
        assert SuperTrendSignal.name == "super_trend"
        assert SuperTrendSignal.signal_type == "trend"
        desc = SuperTrendSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_super_trend_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_super_trend_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_super_trend_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_super_trend_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_super_trend_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No SuperTrend signals generated")
        assert result["strength"].between(0, 1).all()

    def test_super_trend_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No SuperTrend signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)


class TestIchimokuSignal:
    def test_ichimoku_attributes(self):
        assert IchimokuSignal.name == "ichimoku"
        assert IchimokuSignal.signal_type == "trend"
        desc = IchimokuSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_ichimoku_detect_schema(self):
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_ichimoku_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_ichimoku_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_ichimoku_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_ichimoku_strength_in_range(self):
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Ichimoku signals generated")
        assert result["strength"].between(0, 1).all()

    def test_ichimoku_metadata_jsonable(self):
        df = _make_ohlcv(n=300)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = IchimokuSignal(
            tenkan=9, kijun=26, senkou=52, displacement=26, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Ichimoku signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)


class TestDonchianChannelSignal:
    def test_donchian_attributes(self):
        assert DonchianChannelSignal.name == "donchian"
        assert DonchianChannelSignal.signal_type == "trend"
        desc = DonchianChannelSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc)

    def test_donchian_detect_schema(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == EXPECTED_COLS

    def test_donchian_empty_on_short_data(self):
        df = _make_ohlcv(n=5)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_donchian_empty_on_missing_columns(self):
        df = pd.DataFrame(
            {"close": [1, 2, 3]}, index=pd.bdate_range("2023-06-01", periods=3)
        )
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_donchian_empty_on_empty_df(self):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    def test_donchian_strength_in_range(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Donchian signals generated")
        assert result["strength"].between(0, 1).all()

    def test_donchian_metadata_jsonable(self):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal = DonchianChannelSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        if result.empty:
            pytest.skip("No Donchian signals generated")
        for meta in result["metadata"]:
            assert isinstance(meta, dict)
            json.dumps(meta)

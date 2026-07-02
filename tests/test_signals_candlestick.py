import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.candlestick import (
    DarkCloudCoverSignal,
    DojiSignal,
    EngulfingSignal,
    EveningStarSignal,
    HammerSignal,
    HangingManSignal,
    HaramiSignal,
    InvertedHammerSignal,
    MorningStarSignal,
    PiercingLineSignal,
    ShootingStarSignal,
    ThreeWhiteBlackSignal,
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
        {"open": open_p, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )


SIGNAL_CASES = [
    pytest.param(DojiSignal(), "doji", "candlestick", id="doji"),
    pytest.param(HammerSignal(), "hammer", "candlestick", id="hammer"),
    pytest.param(HangingManSignal(), "hanging_man", "candlestick", id="hanging_man"),
    pytest.param(
        ShootingStarSignal(), "shooting_star", "candlestick", id="shooting_star"
    ),
    pytest.param(
        InvertedHammerSignal(), "inverted_hammer", "candlestick", id="inverted_hammer"
    ),
    pytest.param(EngulfingSignal(), "engulfing", "candlestick", id="engulfing"),
    pytest.param(HaramiSignal(), "harami", "candlestick", id="harami"),
    pytest.param(
        MorningStarSignal(), "morning_star", "candlestick", id="morning_star"
    ),
    pytest.param(
        EveningStarSignal(), "evening_star", "candlestick", id="evening_star"
    ),
    pytest.param(
        PiercingLineSignal(), "piercing_line", "candlestick", id="piercing_line"
    ),
    pytest.param(
        DarkCloudCoverSignal(),
        "dark_cloud_cover",
        "candlestick",
        id="dark_cloud_cover",
    ),
    pytest.param(
        ThreeWhiteBlackSignal(), "three_wb", "candlestick", id="three_wb"
    ),
]


class TestCandlestickAttributes:
    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_name(self, signal, exp_name, exp_type):
        assert signal.name == exp_name

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_signal_type(self, signal, exp_name, exp_type):
        assert signal.signal_type == exp_type

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_description_has_chinese(self, signal, exp_name, exp_type):
        desc = signal.description
        has_chinese = any("\u4e00" <= c <= "\u9fff" for c in desc)
        has_chinese = has_chinese or any("\u3400" <= c <= "\u4dbf" for c in desc)
        assert has_chinese, f"description '{desc}' has no Chinese characters"

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_description_is_string(self, signal, exp_name, exp_type):
        assert isinstance(signal.description, str)
        assert len(signal.description) > 0


class TestCandlestickDetect:
    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_detect_returns_dataframe(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_detect_schema(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            assert list(result.columns) == EXPECTED_COLS

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_empty_on_empty_dataframe(self, signal, exp_name, exp_type):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_empty_on_insufficient_rows(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=1)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_empty_on_missing_columns(self, signal, exp_name, exp_type):
        df = pd.DataFrame({"foo": [1.0, 2.0]}, index=pd.bdate_range("2024-01-01", periods=2))
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        assert isinstance(result, pd.DataFrame)
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_strength_in_range(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            assert result["strength"].between(0, 1).all(), (
                f"strength out of range: {result['strength'].describe()}"
            )

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_direction_valid(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            valid = {"buy", "sell", "hold"}
            assert result["direction"].isin(valid).all(), (
                f"invalid direction values: {result['direction'].unique()}"
            )

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_metadata_jsonable(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            for md in result["metadata"]:
                assert isinstance(md, dict), f"metadata is not dict: {type(md)}"
                json.dumps(md)

    @pytest.mark.parametrize("signal,exp_name,exp_type", SIGNAL_CASES)
    def test_date_is_datetime(self, signal, exp_name, exp_type):
        df = _make_ohlcv(n=200)
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = df
        signal._data_source = mock_ds

        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_engulfing_constructor_params(self):
        s = EngulfingSignal(min_ratio=1.5)
        assert s.min_ratio == 1.5

    def test_morning_star_constructor_params(self):
        s = MorningStarSignal(gap_ratio=0.1, penetration=0.6)
        assert s.gap_ratio == 0.1
        assert s.penetration == 0.6

    def test_evening_star_constructor_params(self):
        s = EveningStarSignal(gap_ratio=0.1, penetration=0.6)
        assert s.gap_ratio == 0.1
        assert s.penetration == 0.6

    def test_three_wb_constructor_params(self):
        s = ThreeWhiteBlackSignal(min_body_ratio=0.3)
        assert s.min_body_ratio == 0.3

"""
Tests for extreme signals (BIAS, KDJ, WR, CCI).
"""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.extreme import (
    BIASExtremeSignal,
    CCISignal,
    KDJSignal,
    WRSignal,
)

EXPECTED_COLS = ["date", "type", "direction", "strength", "metadata"]


def _make_ohlcv(n=200, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1_000_000, 10_000_000, n)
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


SIGNAL_CASES = [
    (
        BIASExtremeSignal,
        {"window": 6, "overbought": 5, "oversold": -5},
        "bias_extreme",
        "extreme",
    ),
    (
        KDJSignal,
        {"n": 9, "m1": 3, "m2": 3, "overbought": 80, "oversold": 20},
        "kdj_signal",
        "extreme",
    ),
    (
        WRSignal,
        {"window": 14, "overbought": -20, "oversold": -80},
        "wr_signal",
        "extreme",
    ),
    (
        CCISignal,
        {"window": 14, "overbought": 100, "oversold": -100},
        "cci_signal",
        "extreme",
    ),
]


class TestExtremeSignals:
    @pytest.mark.parametrize("cls,kwargs,expected_name,expected_type", SIGNAL_CASES)
    def test_attributes(self, cls, kwargs, expected_name, expected_type):
        assert cls.name == expected_name
        assert cls.signal_type == expected_type
        has_chinese = any("\u4e00" <= c <= "\u9fff" for c in cls.description)
        assert has_chinese, f"{cls.name}: description has no Chinese characters"

    @pytest.mark.parametrize("cls,kwargs,_,__", SIGNAL_CASES)
    def test_detect_returns_correct_schema(self, cls, kwargs, _, __):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200, seed=42)
        signal = cls(**kwargs)
        signal._data_source = mock_ds
        result = signal.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == EXPECTED_COLS
        if not result.empty:
            assert result["direction"].isin(["buy", "sell"]).all()

    @pytest.mark.parametrize("cls,kwargs,_,__", SIGNAL_CASES)
    def test_empty_dataframe_when_short(self, cls, kwargs, _, __):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        signal = cls(**kwargs)
        signal._data_source = mock_ds
        result = signal.detect("000001.SZ")
        assert result.empty
        assert list(result.columns) == EXPECTED_COLS

    @pytest.mark.parametrize("cls,kwargs,_,__", SIGNAL_CASES)
    def test_strength_in_range(self, cls, kwargs, _, __):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200, seed=42)
        signal = cls(**kwargs)
        signal._data_source = mock_ds
        result = signal.detect("000001.SZ", end_date="2024-01-15")
        if not result.empty:
            assert (result["strength"] >= 0).all()
            assert (result["strength"] <= 1).all()

    @pytest.mark.parametrize("cls,kwargs,_,__", SIGNAL_CASES)
    def test_metadata_jsonable(self, cls, kwargs, _, __):
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200, seed=42)
        signal = cls(**kwargs)
        signal._data_source = mock_ds
        result = signal.detect("000001.SZ", end_date="2024-01-15")
        for _, row in result.iterrows():
            json.dumps(row["metadata"])

    def test_all_names_unique(self):
        names = [c[2] for c in SIGNAL_CASES]
        assert len(names) == len(set(names)), f"Duplicate signal names: {names}"

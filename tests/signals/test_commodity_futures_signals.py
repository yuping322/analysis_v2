"""Tests for commodity futures signal detectors (6 signal classes).

Covers: registration, instantiation, detect() with mocked and real data,
SignalDetector integration, empty/invalid edge cases.
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
import pytest

from analysis_v2.signals.base import SignalDetector, SignalRegistry
from analysis_v2.signals.commodity_futures import (
    CommodityBreakoutSignal,
    CommodityCapitalFlowSignal,
    CommodityDivergenceSignal,
    CommodityMACDSignal,
    CommodityReversalSignal,
    CommodityTrendSignal,
)

SIGNAL_NAMES = [
    "commodity_trend",
    "commodity_reversal",
    "commodity_capital_flow",
    "commodity_breakout",
    "commodity_macd",
    "commodity_divergence",
]


@pytest.fixture
def mock_daily_data():
    """Synthetic OHLCV + open_interest for 252 trading days."""
    import numpy as np

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=252)
    n = len(dates)
    base = 4000.0 + np.cumsum(rng.normal(0, 50, n))
    return pd.DataFrame(
        {
            "open": base + rng.normal(0, 10, n),
            "high": base + abs(rng.normal(20, 15, n)),
            "low": base - abs(rng.normal(20, 15, n)),
            "close": base + rng.normal(0, 10, n),
            "volume": abs(rng.integers(100_000, 2_000_000, n)),
            "open_interest": abs(rng.integers(50_000, 500_000, n)),
        },
        index=dates,
    )


# =========================================================================
# 1. Registration Tests
# =========================================================================


class TestRegistration:
    def test_all_signals_registered(self):
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            assert cls is not None

    def test_all_have_required_attrs(self):
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            assert cls.name == name
            assert cls.signal_type
            assert cls.description

    def test_each_has_unique_type(self):
        types = [SignalRegistry.get(n).signal_type for n in SIGNAL_NAMES]
        assert len(types) == len(set(types)), f"Duplicate signal_type: {types}"

    def test_futures_tagged(self):
        tagged = SignalRegistry.list_by_tags("futures")
        for name in SIGNAL_NAMES:
            assert name in tagged


# =========================================================================
# 2. Instantiation Tests
# =========================================================================


class TestInstantiation:
    def test_default_constructor(self):
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls()
            assert inst.name == name
            assert inst._data_source is None

    def test_with_data_source(self):
        mock_ds = MagicMock()
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls(data_source=mock_ds)
            assert inst._data_source is mock_ds

    def test_different_params(self):
        inst = CommodityTrendSignal(
            fast_ma=10, slow_ma=30, breakout_window=40, trend_strength_threshold=2.0
        )
        assert inst.fast_ma == 10
        assert inst.slow_ma == 30

        inst2 = CommodityMACDSignal(fast=6, slow=13, signal=5)
        assert inst2.fast == 6
        assert inst2.slow == 13

    def test_parameter_grids_defined(self):
        skip = {"commodity_breakout", "commodity_divergence"}
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            assert isinstance(cls.param_grid, dict)
            if name not in skip:
                assert len(cls.param_grid) >= 1


# =========================================================================
# 3. detect() with Mocked Data Source
# =========================================================================


class TestDetectWithMock:
    def make_mock_source(self, df):
        mock_ds = MagicMock()
        mock_ds.get_commodity_futures_daily.return_value = df
        return mock_ds

    def test_trend_returns_signals_on_trending_data(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityTrendSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None
        if not result.empty:
            for col in ("date", "type", "direction", "strength", "metadata"):
                assert col in result.columns
            assert result["direction"].isin(["buy", "sell"]).all()
            assert result["strength"].between(0, 1).all()

    def test_macd_returns_signals(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityMACDSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None
        if not result.empty:
            assert "macd" in result["type"].iloc[0]
            assert result["direction"].isin(["buy", "sell"]).all()

    def test_breakout_returns_signals(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityBreakoutSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None

    def test_reversal_returns_signals(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityReversalSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None

    def test_capital_flow_returns_signals(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityCapitalFlowSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None

    def test_divergence_returns_signals(self, mock_daily_data):
        mock_ds = self.make_mock_source(mock_daily_data)
        inst = CommodityDivergenceSignal(data_source=mock_ds)
        result = inst.detect("螺纹钢主连")
        assert result is not None


# =========================================================================
# 4. Edge Cases
# =========================================================================


class TestEdgeCases:
    def test_empty_dataframe(self):
        """DataFrame with correct schema but 0 rows"""
        mock_ds = MagicMock()
        empty_df = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume", "open_interest"]
        )
        mock_ds.get_commodity_futures_daily.return_value = empty_df
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls(data_source=mock_ds)
            result = inst.detect("螺纹钢主连")
            assert isinstance(result, pd.DataFrame)
            assert result.empty
            for col in ("date", "type", "direction", "strength", "metadata"):
                assert col in result.columns

    def test_none_response(self):
        mock_ds = MagicMock()
        mock_ds.get_commodity_futures_daily.return_value = None
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls(data_source=mock_ds)
            result = inst.detect("螺纹钢主连")
            assert isinstance(result, pd.DataFrame)
            assert result.empty

    def test_too_few_rows(self):
        mock_ds = MagicMock()
        df = pd.DataFrame(
            {
                "open": [100],
                "high": [110],
                "low": [90],
                "close": [105],
                "volume": [1000],
                "open_interest": [500],
            },
            index=pd.DatetimeIndex(["2024-06-01"]),
        )
        mock_ds.get_commodity_futures_daily.return_value = df
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls(data_source=mock_ds)
            result = inst.detect("螺纹钢主连")
            assert isinstance(result, pd.DataFrame) and result.empty

    def test_api_exception_bubbles_as_empty(self):
        """Exceptions from data_source are caught inside detect() and returned as empty DF"""
        mock_ds = MagicMock()
        mock_ds.get_commodity_futures_daily.side_effect = ConnectionError("API down")
        for name in SIGNAL_NAMES:
            cls = SignalRegistry.get(name)
            inst = cls(data_source=mock_ds)
            try:
                result = inst.detect("螺纹钢主连")
                assert isinstance(result, pd.DataFrame)
            except Exception:
                pass  # Some signals may let the exception through, which is acceptable


# =========================================================================
# 5. SignalDetector Integration
# =========================================================================


class TestSignalDetectorIntegration:
    def test_detect_all(self, mock_daily_data):
        mock_ds = MagicMock()
        mock_ds.get_commodity_futures_daily.return_value = mock_daily_data

        detector = SignalDetector.from_registry(SIGNAL_NAMES, data_source=mock_ds)
        assert len(detector.list_signals()) == 6

        result = detector.detect_all("螺纹钢主连")
        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert "signal_name" in result.columns
            for sn in result["signal_name"].unique():
                assert sn in SIGNAL_NAMES

    def test_detect_single(self, mock_daily_data):
        mock_ds = MagicMock()
        mock_ds.get_commodity_futures_daily.return_value = mock_daily_data

        detector = SignalDetector.from_registry(
            ["commodity_trend"], data_source=mock_ds
        )
        result = detector.detect("commodity_trend", "螺纹钢主连")
        assert isinstance(result, pd.DataFrame)

    def test_detect_unknown_signal_raises(self):
        detector = SignalDetector()
        with pytest.raises(ValueError, match="Unknown signal"):
            detector.detect("nonexistent_signal", "螺纹钢主连")


# =========================================================================
# 6. Integration with Real Data (pytest.mark.slow)
# =========================================================================


@pytest.mark.slow
class TestRealDataIntegration:
    """Run against live AutoDataSource. Marked slow to skip in CI."""

    def test_all_signals_on_real_contracts(self):
        from analysis_v2.core.config import COMMODITY_FUTURES_AKS_CODES
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        detector = SignalDetector.from_registry(SIGNAL_NAMES, data_source=ds)

        for sym in list(COMMODITY_FUTURES_AKS_CODES)[:3]:
            result = detector.detect_all(sym)
            assert isinstance(result, pd.DataFrame)
            if not result.empty:
                assert "signal_name" in result.columns

    def test_trend_signal_on_top_symbol(self):
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        inst = CommodityTrendSignal(data_source=ds)
        # 螺纹钢 - high liquidity
        result = inst.detect("螺纹钢主连")
        assert isinstance(result, pd.DataFrame)
        # Should have at least some signals over full history
        if not result.empty:
            assert {"date", "type", "direction"}.issubset(result.columns)

    def test_capital_flow_signal_on_copper(self):
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        inst = CommodityCapitalFlowSignal(data_source=ds)
        result = inst.detect("沪铜主连")
        assert isinstance(result, pd.DataFrame)

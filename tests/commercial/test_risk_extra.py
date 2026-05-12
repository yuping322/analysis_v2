"""
Tests for risk / momentum factors from risk_extra.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from analysis_v2.factors.commercial.risk_extra import (
    MaximumMarginFactor,
    RawBetaFactor,
    RelativeStrengthFactor,
)

from analysis_v2.data.abstract_data_source import DataSourceContext


class MockDailyDataSource:
    """Mock data source providing get_stock_daily / get_index_daily for risk factor tests."""

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(seed)

    def _daily_ohlcv(self, count: int, end_date: str):
        n = count
        rng = self._rng
        dates = pd.date_range(end=pd.Timestamp(end_date), periods=n, freq="B")
        close = np.cumsum(rng.normal(0, 1, n)) + 20
        close = np.maximum(close, 1)
        high = close + np.abs(rng.normal(0, 0.5, n))
        low = close - np.abs(rng.normal(0, 0.5, n))
        volume = rng.uniform(1e5, 1e8, n)
        return pd.DataFrame(
            {
                "open": low + rng.uniform(size=n) * (high - low),
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": volume * close,
            },
            index=dates,
        )

    def get_stock_daily(
        self, symbol: str, end_date: str = None, count: int = 500, adjust: str = "qfq"
    ):
        if end_date is None:
            end_date = "2025-12-31"
        return self._daily_ohlcv(count, end_date)

    def get_index_daily(self, symbol: str, end_date: str = None, count: int = 500):
        if end_date is None:
            end_date = "2025-12-31"
        return self._daily_ohlcv(count, end_date)


class TestRiskExtraFactors:
    def setup_method(self):
        self.ds = MockDailyDataSource(seed=42)
        DataSourceContext.set_data_source(self.ds)

    def teardown_method(self):
        DataSourceContext.reset()

    def _compute(self, factor_cls, symbol="000001.SZ", end_date="2025-12-31", **kwargs):
        factor = factor_cls()
        return factor.compute(symbol, end_date=end_date, **kwargs)

    # ── RawBetaFactor ──────────────────────────────────────────────
    def test_raw_beta_returns_series(self):
        result = self._compute(RawBetaFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        assert result.notna().any()

    def test_raw_beta_values_reasonable(self):
        result = self._compute(RawBetaFactor)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid > -3).all()
        assert (valid < 3).all()

    def test_raw_beta_early_values_are_nan(self):
        """First 20 observations should be NaN (min_periods=20)."""
        result = self._compute(RawBetaFactor)
        assert pd.isna(result.iloc[0])

    # ── RelativeStrengthFactor ─────────────────────────────────────
    def test_relative_strength_returns_series(self):
        result = self._compute(RelativeStrengthFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        assert result.notna().any()

    def test_relative_strength_positive(self):
        result = self._compute(RelativeStrengthFactor)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    # ── MaximumMarginFactor ────────────────────────────────────────
    def test_maximum_margin_returns_series(self):
        result = self._compute(MaximumMarginFactor)
        assert isinstance(result, pd.Series)
        assert len(result) > 0
        assert result.notna().any()

    def test_maximum_margin_positive(self):
        result = self._compute(MaximumMarginFactor)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_maximum_margin_first_values_nan(self):
        """First 5 observations should be NaN (min_periods=5)."""
        result = self._compute(MaximumMarginFactor)
        assert pd.isna(result.iloc[0])

    # ── Empty case ─────────────────────────────────────────────────
    def test_returns_empty_when_data_source_empty(self):
        class EmptyMock:
            def get_stock_daily(self, *a, **kw):
                return pd.DataFrame()

            def get_index_daily(self, *a, **kw):
                return pd.DataFrame()

        DataSourceContext.set_data_source(EmptyMock())
        factor = RawBetaFactor()
        result = factor.compute("000001.SZ", end_date="2025-12-31")
        assert isinstance(result, pd.Series)
        assert result.empty

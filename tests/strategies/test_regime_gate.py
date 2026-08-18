"""Tests for R1 regime gate in IndustryRotationV1.

Covers:
  - gate defaults exist as class attributes
  - _check_market_gate behavior: normal market, panic breadth, panic vol spike
  - generate() with use_market_gate=True
  - gate_stats attached to output DataFrame
  - kwargs passthrough for gate thresholds
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.industry_rotation import IndustryRotationV1


class TestRegimeGate:
    """R1: Regime gate replaces drawdown stop."""

    @pytest.fixture
    def strategy(self):
        return IndustryRotationV1()

    @pytest.fixture
    def normal_close(self):
        """Normal market: positive drift, moderate vol, 120 days, 50 'stocks'."""
        np.random.seed(1)
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        rng = np.random.default_rng(1)
        rets = rng.normal(0.0005, 0.015, (120, 50))
        prices = (1 + rets).cumprod(axis=0)
        return pd.DataFrame(
            prices, index=dates, columns=[f"S{i:04d}" for i in range(50)]
        )

    @pytest.fixture
    def panic_close(self):
        """Panic market: sustained negative drift, ~10% of stocks up per day."""
        np.random.seed(2)
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        rng = np.random.default_rng(2)
        # Mostly negative returns; only ~10% positive
        rets = rng.normal(-0.008, 0.025, (120, 50))
        # Force only 10% positive each day
        for i in range(120):
            rets[i, :45] = -abs(rets[i, :45])  # 90% negative
        prices = (1 + rets).cumprod(axis=0)
        return pd.DataFrame(
            prices, index=dates, columns=[f"S{i:04d}" for i in range(50)]
        )

    @pytest.fixture
    def vol_spike_close(self):
        """Vol spike market: normal drift but sudden massive vol increase."""
        np.random.seed(3)
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        rng = np.random.default_rng(3)
        rets = rng.normal(0.0005, 0.015, (120, 50))
        # Last 5 days: 4x normal vol
        rets[-5:] = rng.normal(0.0005, 0.06, (5, 50))
        prices = (1 + rets).cumprod(axis=0)
        return pd.DataFrame(
            prices, index=dates, columns=[f"S{i:04d}" for i in range(50)]
        )

    def test_gate_defaults_exist(self, strategy):
        """Contract: gate parameters are accessible as class attributes."""
        assert 0.0 < strategy.GATE_BREADTH_THRESHOLD < 1.0
        assert strategy.GATE_VOL_SPIKE_MULTIPLE > 1.0
        assert strategy.GATE_BREADTH_WINDOW > 0
        assert strategy.GATE_VOL_SPIKE_WINDOW > 0

    def test_gate_normal_market(self, strategy, normal_close):
        """Normal market: gate should be open (is_safe=True)."""
        is_safe, info = strategy._check_market_gate(normal_close, len(normal_close) - 1)
        assert is_safe is True
        assert info["breadth"] >= 0.25  # advance ratio should be near 50%

    def test_gate_panic_breadth(self, strategy, panic_close):
        """Panic market with <25% breadth: gate should close."""
        is_safe, info = strategy._check_market_gate(panic_close, len(panic_close) - 1)
        # breadth should be well below 25%
        assert info["breadth"] < 0.25
        assert is_safe is False

    def test_gate_vol_spike(self, strategy, vol_spike_close):
        """Vol spike > 2.5x baseline: gate should close."""
        is_safe, info = strategy._check_market_gate(
            vol_spike_close, len(vol_spike_close) - 1
        )
        # vol_ratio should be > 2.5
        assert info["vol_ratio"] > 2.5
        assert is_safe is False

    def test_gate_insufficient_history(self, strategy):
        """Short history (<60d): gate remains open by default."""
        small = pd.DataFrame(
            np.random.randn(10, 50), columns=[f"S{i:04d}" for i in range(50)]
        )
        is_safe, _ = strategy._check_market_gate(small, 5)
        assert is_safe is True

    def test_generate_with_gate_returns_dataframe(self, strategy):
        """generate() with use_market_gate=True still returns DataFrame."""
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)
        close = pd.DataFrame(
            rng.lognormal(0.0005, 0.015, (120, 50)).cumprod(axis=0),
            index=dates,
            columns=symbols,
        )
        dummy = pd.DataFrame(
            rng.normal(0, 0.02, (120, 50)),
            index=dates,
            columns=symbols,
        )
        factor_panels = {
            "dmi": dummy.abs(),
            "yoy_eps": dummy,
            "momentum_60d": dummy,
            "crowding_davol20": dummy,
            "prosperity_yoy": dummy,
        }
        weights = strategy.generate(factor_panels, close, use_market_gate=True)
        assert isinstance(weights, pd.DataFrame)
        assert len(weights) > 0

    def test_generate_with_gate_attaches_stats(self, strategy):
        """When use_market_gate=True, weights.attrs has gate_stats."""
        dates = pd.date_range("2025-01-01", periods=120, freq="B")
        symbols = [f"S{i:04d}" for i in range(50)]
        rng = np.random.default_rng(42)
        close = pd.DataFrame(
            rng.lognormal(0.0005, 0.015, (120, 50)).cumprod(axis=0),
            index=dates,
            columns=symbols,
        )
        dummy = pd.DataFrame(
            rng.normal(0, 0.02, (120, 50)),
            index=dates,
            columns=symbols,
        )
        factor_panels = {
            "dmi": dummy.abs(),
            "yoy_eps": dummy,
            "momentum_60d": dummy,
            "crowding_davol20": dummy,
            "prosperity_yoy": dummy,
        }
        weights = strategy.generate(factor_panels, close, use_market_gate=True)
        assert "gate_stats" in weights.attrs
        assert len(weights.attrs["gate_stats"]) > 0

    def test_gate_kwargs_override(self, strategy, panic_close):
        """Gate thresholds can be overridden via kwargs."""
        # Normal threshold (0.25) would close gate on panic data,
        # but if we set threshold to 0.01 (very low), gate stays open
        is_safe, _ = strategy._check_market_gate(
            panic_close, len(panic_close) - 1, breadth_threshold=0.01
        )
        assert is_safe is True

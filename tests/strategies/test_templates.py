"""Tests for strategy templates."""
import pandas as pd
import pytest

from analysis_v2.strategies.templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MomentumStrategy,
    MeanReversionStrategy,
)
from analysis_v2.strategies.base import BaseStrategy


def test_equal_weight_strategy():
    factor = pd.Series({"A": 0.1, "B": -0.05, "C": 0.03})
    s = EqualWeightStrategy()
    signals = s.generate_signals(factor)
    weights = s.get_weights(signals)
    assert isinstance(s, BaseStrategy)
    assert weights.sum() == pytest.approx(1.0)


def test_momentum_strategy():
    factor = pd.Series({"A": 0.1, "B": -0.05, "C": 0.03, "D": -0.02})
    s = MomentumStrategy(top_n=2)
    signals = s.generate_signals(factor)
    assert signals["A"] == 1
    assert signals["C"] == 1
    assert signals["B"] == 0
    assert signals["D"] == 0


def test_mean_reversion_strategy():
    factor = pd.Series({"A": 0.1, "B": -0.05, "C": 0.03, "D": -0.08})
    s = MeanReversionStrategy(bottom_n=2)
    signals = s.generate_signals(factor)
    assert signals["D"] == 1
    assert signals["B"] == 1
    assert signals["A"] == 0


def test_market_cap_strategy():
    factor = pd.Series({"A": 0.1, "B": -0.05, "C": 0.03})
    market_caps = pd.Series({"A": 1e10, "B": 5e9, "C": 2e10})
    s = MarketCapWeightStrategy(market_caps=market_caps)
    signals = s.generate_signals(factor)
    weights = s.get_weights(signals)
    assert weights.sum() == pytest.approx(1.0)
    assert weights["C"] > weights["A"]


def test_market_cap_strategy_no_caps():
    factor = pd.Series({"A": 0.1, "B": -0.05})
    s = MarketCapWeightStrategy()
    signals = s.generate_signals(factor)
    weights = s.get_weights(signals)
    assert weights.sum() == pytest.approx(1.0)

"""Tests for synergy factors and signals."""

from __future__ import annotations

import pandas as pd


class TestSynergyFactor:
    def test_factor_registration(self):
        from analysis_v2.factors.base import FactorRegistry

        names = FactorRegistry.list_factors()
        expected = {
            "theme_resonance_5d",
            "theme_resonance_20d",
            "theme_coherence",
            "theme_leader_score",
        }
        assert expected.issubset(names), f"Missing: {expected - set(names)}"

    def test_factor_basics(self):
        from analysis_v2.factors.synergy_factor import ThemeResonanceFactor

        factor = ThemeResonanceFactor(
            name="test_resonance",
            window=5,
            metric="resonance",
        )
        assert factor.name == "test_resonance"
        assert factor.category == "synergy"
        assert factor.error_policy == "tolerant"

    def test_signal_import(self):
        from analysis_v2.signals.synergy import ThemeResonanceSignal

        signal = ThemeResonanceSignal()
        assert signal.name == "theme_resonance"
        assert signal.signal_type == "synergy"

    def test_signal_registration(self):
        from analysis_v2.signals.base import SignalRegistry

        signal_cls = SignalRegistry.get("theme_resonance")
        assert signal_cls is not None

    def test_no_theme_returns_nan(self):
        from analysis_v2.factors.synergy_factor import ThemeResonanceFactor

        factor = ThemeResonanceFactor(
            name="test_no_theme",
            window=5,
            metric="resonance",
        )
        result = factor.compute("999999.XSHE", "2024-01-15")
        assert isinstance(result, pd.Series)
        assert result.empty or result.isna().all()

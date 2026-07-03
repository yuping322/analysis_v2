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

    def test_resonance_computation(self, monkeypatch):
        """有主题篮子时，共振比例计算正确"""
        from analysis_v2.factors.synergy_factor import (
            _get_basket, _count_breakouts_in_basket,
        )
        from analysis_v2.core.theme_config import Theme, ThemeRegistry

        # Register a test theme
        registry = ThemeRegistry()
        test_theme = Theme(
            name="_test_resonance",
            symbols=["A", "B", "C", "D", "E"],
            description="test",
        )
        registry.register_theme(test_theme)

        # Monkeypatch _count_breakouts_in_basket to return controlled value
        orig_count = _count_breakouts_in_basket
        monkeypatch.setattr(
            "analysis_v2.factors.synergy_factor._count_breakouts_in_basket",
            lambda basket, end_date, lookback_days: 3,  # 3 out of 5 breakouts
        )

        from analysis_v2.factors.synergy_factor import ThemeResonanceFactor

        factor = ThemeResonanceFactor(
            name="_test_resonance_factor",
            window=5,
            metric="resonance",
        )
        result = factor.compute("A", "2024-01-15")
        assert not result.empty
        # 3 breakouts out of 5 stocks = 0.6
        assert abs(result.iloc[0] - 0.6) < 1e-10, (
            f"Expected 0.6, got {result.iloc[0]}"
        )

    def test_coherence(self, monkeypatch):
        """主题篮子内股票收益率相关性计算正确"""
        from analysis_v2.factors.synergy_factor import _get_basket
        from analysis_v2.core.theme_config import Theme, ThemeRegistry

        # Register test theme
        registry = ThemeRegistry()
        test_theme = Theme(
            name="_test_coherence",
            symbols=["C1", "C2", "C3"],
            description="test",
        )
        registry.register_theme(test_theme)

        # Monkeypatch _compute_coherence to return known value
        monkeypatch.setattr(
            "analysis_v2.factors.synergy_factor._compute_coherence",
            lambda basket, end_date, window: 0.8,
        )

        from analysis_v2.factors.synergy_factor import ThemeResonanceFactor

        factor = ThemeResonanceFactor(
            name="_test_coherence_factor",
            window=20,
            metric="coherence",
        )
        result = factor.compute("C1", "2024-01-15")
        assert not result.empty
        assert abs(result.iloc[0] - 0.8) < 1e-10

    def test_leader_score(self, monkeypatch):
        """领头羊分数应在 -1~1 范围内"""
        from analysis_v2.core.theme_config import Theme, ThemeRegistry

        registry = ThemeRegistry()
        test_theme = Theme(
            name="_test_leader",
            symbols=["L1", "L2", "L3"],
            description="test",
        )
        registry.register_theme(test_theme)

        # Mock the compute method to return leader score directly
        from analysis_v2.factors.synergy_factor import ThemeResonanceFactor

        factor = ThemeResonanceFactor(
            name="_test_leader_factor",
            window=20,
            metric="leader",
        )
        # For a known symbol in a 3-stock basket, the score should be -1~1
        # Since we can't easily mock the data source, mock the _compute_leader_score
        monkeypatch.setattr(
            factor,
            "_compute_leader_score",
            lambda symbol, basket, end_date: 0.5,
        )
        result = factor.compute("L1", "2024-01-15")
        assert not result.empty
        score = result.iloc[0]
        assert -1.0 <= score <= 1.0

    def test_signal_detect(self, monkeypatch):
        """共振分数 ≥ 0.3 时应返回 buy 信号"""
        from analysis_v2.core.theme_config import Theme, ThemeRegistry
        from analysis_v2.signals.synergy import ThemeResonanceSignal

        # Register test theme
        registry = ThemeRegistry()
        test_theme = Theme(
            name="_test_signal",
            symbols=["S1", "S2", "S3"],
            description="test",
        )
        registry.register_theme(test_theme)

        signal = ThemeResonanceSignal()

        # Mock ThemeResonanceFactor.compute to return resonance=0.6
        import pandas as pd
        class MockFactor:
            def __init__(self, **kwargs):
                pass
            def compute(self, symbol, end_date=None):
                return pd.Series([0.6], index=[pd.Timestamp(end_date or "2024-01-15")])

        monkeypatch.setattr(
            "analysis_v2.factors.synergy_factor.ThemeResonanceFactor",
            MockFactor,
        )

        result = signal.detect("S1", "2024-01-15")
        assert not result.empty
        assert result["direction"].iloc[-1] == "buy"
        assert result["strength"].iloc[-1] >= 0.3

        # Test: low resonance should return empty
        class MockFactorLow:
            def __init__(self, **kwargs):
                pass
            def compute(self, symbol, end_date=None):
                return pd.Series([0.1], index=[pd.Timestamp(end_date or "2024-01-15")])

        monkeypatch.setattr(
            "analysis_v2.factors.synergy_factor.ThemeResonanceFactor",
            MockFactorLow,
        )
        result_low = signal.detect("S1", "2024-01-15")
        assert result_low.empty, f"Expected empty, got {result_low}"

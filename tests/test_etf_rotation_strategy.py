"""Tests for ETF rotation strategy definitions (analysis_v2.strategies.etf_rotation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.etf_rotation import (
    ETF_ROTATION_STRATEGIES,
)


class TestStrategyMeta:
    def test_strategies_registered(self):
        """All three ETF rotation strategies should be present in the registry."""
        names = list(ETF_ROTATION_STRATEGIES.keys())
        assert "ETFRotation_Beta" in names
        assert "ETFRotation_BetaAlpha" in names
        assert "ETFRotation_AlphaOnly" in names

    def test_beta_meta(self):
        meta = ETF_ROTATION_STRATEGIES["ETFRotation_Beta"]
        assert meta.group == "etf_rotation"
        assert "etf_vol_trnd_score" in meta.factors_needed
        assert "20d" in meta.holding_periods

    def test_beta_alpha_meta(self):
        meta = ETF_ROTATION_STRATEGIES["ETFRotation_BetaAlpha"]
        assert meta.group == "etf_rotation"
        assert "vpt_windowed_20" in meta.factors_needed
        assert "vpt_windowed_20" in (meta.directional_weights or meta.weights)

    def test_alpha_only_meta(self):
        meta = ETF_ROTATION_STRATEGIES["ETFRotation_AlphaOnly"]
        assert meta.group == "etf_rotation"
        assert "vpt_windowed_20" in meta.factors_needed
        assert "vpt_windowed_20" in (meta.directional_weights or meta.weights)

    def test_descriptions_not_empty(self):
        for name, meta in ETF_ROTATION_STRATEGIES.items():
            assert meta.description, f"{name} should have a description"

    def test_unique_names(self):
        names = list(ETF_ROTATION_STRATEGIES.keys())
        assert len(names) == len(set(names))

"""
Tests for analysis_v2.evaluation.statistics.market_assessment

Tests the public API (_presets module and __init__ wrappers).
Skips data-intensive assess() integration tests.
"""

from __future__ import annotations

from pprint import pformat

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    DIMENSION_FACTOR_MAP,
)
from analysis_v2.evaluation.statistics.market_assessment import (
    get_preset_dimensions,
    list_presets,
    print_summary,
)
from analysis_v2.evaluation.statistics.market_assessment._pipeline import (
    _analyze_market_state,
    get_resolved_preset,
)
from analysis_v2.evaluation.statistics.market_assessment._presets import (
    PRESETS,
    PRESET_4D,
    PRESET_8D,
    PRESET_15D,
    PRESET_18D,
    PRESET_ALL,
    PRESET_NAMES,
    build_active_preset,
    get_active_dims,
    get_preset,
)


# ══════════════════════════════════════════
# Presets — structural integrity
# ══════════════════════════════════════════


class TestPresetsStructure:

    def test_preset_4d_has_core_dims(self):
        """4D = Defense, Alpha, SMB, Theme."""
        assert PRESET_4D == ["Defense", "Alpha", "SMB", "Theme"]

    def test_preset_8d_extends_4d(self):
        """8D starts with the 4 core dims, then adds 4 price/risk/pattern/flow dims."""
        assert PRESET_8D[:4] == PRESET_4D
        assert len(PRESET_8D) == 8
        assert all(d in PRESET_8D for d in ("VolumePrice", "VolatilityRisk", "Pattern", "Flow"))

    def test_preset_15d_no_duplicates(self):
        """15D has no duplicate dimension names."""
        assert len(PRESET_15D) == len(set(PRESET_15D)), (
            f"Duplicates in 15D: {PRESET_15D}"
        )

    def test_preset_18d_includes_all_registered(self):
        """18D = all DIMENSION_FACTOR_MAP keys + Analyst."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            DIMENSION_FACTOR_MAP,
        )
        expected = list(DIMENSION_FACTOR_MAP.keys())
        if "Analyst" not in expected:
            expected = expected + ["Analyst"]
        assert set(PRESET_18D) == set(expected), (
            f"18D missing: {set(expected) - set(PRESET_18D)}, "
            f"extras: {set(PRESET_18D) - set(expected)}"
        )
        # Order doesn't matter, but count does
        assert len(PRESET_18D) == len(expected)

    def test_preset_all_same_as_18d(self):
        """ALL = 18D."""
        assert PRESET_ALL == PRESET_18D

    def test_presets_dict_contains_all_keys(self):
        """PRESETS has all expected named presets."""
        expected = {"4d", "8d", "15d", "18d", "all", "active"}
        actual = set(PRESETS.keys())
        missing = expected - actual
        extras = actual - expected
        assert not missing, f"Missing presets: {missing}"
        assert not extras, f"Unexpected presets: {extras}"

    def test_no_duplicates_in_any_preset(self):
        """No preset list contains duplicate dimension names."""
        for name, dims in PRESETS.items():
            assert len(dims) == len(set(dims)), (
                f"Duplicate dims in preset '{name}': {dims}"
            )

    def test_build_active_preset_excludes_empty_factors(self):
        """Active preset only includes dims with non-empty factors list."""
        active = build_active_preset()
        for dim in active:
            cfg = DIMENSION_FACTOR_MAP.get(dim, {})
            n_factors = len(cfg.get("factors", []))
            assert n_factors > 0, (
                f"Active dim '{dim}' has {n_factors} factors but was included"
            )
        # Verify deprecated dims are excluded
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            if len(cfg.get("factors", [])) == 0:
                assert dim not in active, (
                    f"Deprecated/empty dim '{dim}' should not be in active"
                )


# ══════════════════════════════════════════
# Presets — functional API
# ══════════════════════════════════════════


class TestPresetsAPI:

    def test_get_preset_valid(self):
        """get_preset returns correct list for known presets."""
        for name in ("4d", "8d", "15d", "18d", "all", "active"):
            result = get_preset(name)
            assert isinstance(result, list)
            assert len(result) > 0
            if name in ("4d", "8d", "15d"):
                assert result[0] == "Defense"

    def test_get_preset_case_insensitive(self):
        """get_preset is case-insensitive."""
        assert get_preset("4D") == get_preset("4d")
        assert get_preset("ALL") == get_preset("all")
        assert get_preset("Active") == get_preset("active")

    def test_get_preset_invalid_raises(self):
        """Invalid preset name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            get_preset("nonexistent")
        with pytest.raises(ValueError):
            get_preset("")

    def test_get_active_dims_matches_build(self):
        """get_active_dims returns same as build_active_preset()."""
        assert get_active_dims() == build_active_preset()

    def test_get_resolved_preset_active(self):
        """get_resolved_preset('active') delegates to get_active_dims."""
        resolved = get_resolved_preset("active")
        assert resolved == get_active_dims()

    def test_get_resolved_preset_4d(self):
        """get_resolved_preset('4d') returns 4D list."""
        assert get_resolved_preset("4d") == PRESET_4D

    def test_get_resolved_preset_8d(self):
        """get_resolved_preset('8d') returns 8D list."""
        assert get_resolved_preset("8d") == PRESET_8D

    def test_preset_18d_larger_than_15d(self):
        """18D should have more dims than 15D (includes empty-factor dims)."""
        assert len(PRESET_18D) >= len(PRESET_15D)
        # 18D includes CashFlow (empty) which 15D doesn't have
        assert "CashFlow" in PRESET_18D


# ══════════════════════════════════════════
# Public API (__init__.py)
# ══════════════════════════════════════════


class TestPublicAPI:

    def test_list_presets_returns_expected_keys(self):
        """list_presets returns a dict with expected preset names."""
        presets = list_presets()
        expected_keys = {"4d", "8d", "15d", "18d", "all", "active"}
        actual_keys = set(presets.keys())
        missing = expected_keys - actual_keys
        assert not missing, f"Missing preset descriptions: {missing}"
        # All values are non-empty strings
        for name, desc in presets.items():
            assert isinstance(desc, str) and len(desc) > 0, (
                f"Empty description for preset '{name}'"
            )

    def test_get_preset_dimensions_valid(self):
        """get_preset_dimensions returns dims for valid presets."""
        for name in ("4d", "8d", "15d", "18d", "all", "active"):
            dims = get_preset_dimensions(name)
            assert isinstance(dims, list)
            assert len(dims) > 0

    def test_get_preset_dimensions_case_insensitive(self):
        """get_preset_dimensions is case-insensitive."""
        assert get_preset_dimensions("4D") == get_preset_dimensions("4d")

    def test_get_preset_dimensions_invalid_raises(self):
        """Invalid preset raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            get_preset_dimensions("does_not_exist")

    def test_get_preset_dimensions_active_only_nonempty_factors(self):
        """'active' preset excludes empty-factor dims."""
        active = get_preset_dimensions("active")
        for dim in active:
            cfg = DIMENSION_FACTOR_MAP.get(dim, {})
            n = len(cfg.get("factors", []))
            assert n > 0, f"Active dim '{dim}' has {n} factors"

    def test_print_summary_handles_empty_result(self):
        """print_summary with empty result dict doesn't crash."""
        result = {}
        summary = print_summary(result)
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_print_summary_with_minimal_result(self):
        """print_summary with minimal result fields."""
        result = {
            "significance": {
                "Defense": {
                    "mean_pct": 0.15, "t": 1.8, "p": 0.07,
                    "fdr_sig": False, "nom_sig": True,
                    "n_windows_nom": 3, "n_total_windows": 10,
                },
            },
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": ["a", "b"]},
            },
            "data_quality": {
                "n_total_dates": 60, "n_total_factors": 24,
                "n_symbols_cross_section": 5500, "n_high_nan": 2,
                "high_nan_factors": ["factor_x", "factor_y"],
            },
            "output_dir": "/tmp/test_market_assessment",
            "elapsed_seconds": 3.14,
        }
        summary = print_summary(result)
        assert isinstance(summary, str)
        assert len(summary) > 0
        # Check key content
        assert "Defense" in summary
        assert "15.0" in summary.replace("\n", " ") or "+0.1500" in summary
        assert "60天" in summary or "60" in summary
        assert "5500" in summary

    def test_print_summary_all_nominal_sig(self):
        """print_summary with all dimensions significant."""
        result = {
            "significance": {
                "Defense": {
                    "mean_pct": 0.25, "t": 3.1, "p": 0.002,
                    "fdr_sig": True, "nom_sig": True,
                },
                "Alpha": {
                    "mean_pct": -0.1, "t": -1.5, "p": 0.13,
                    "fdr_sig": False, "nom_sig": False,
                },
            },
            "availability": {},
            "data_quality": {},
            "output_dir": "/tmp/test",
            "elapsed_seconds": 0.5,
        }
        summary = print_summary(result)
        assert "Defense" in summary
        assert "✅" in summary  # FDR sig marker

    def test_4d_preset_in_presets_dict(self):
        """4D preset accessible via PRESETS dict."""
        assert "4d" in PRESETS
        assert PRESETS["4d"] == PRESET_4D

    def test_18d_includes_analyst(self):
        """18D includes Analyst dimension (special, not in DIMENSION_FACTOR_MAP)."""
        assert "Analyst" in PRESET_18D


# ══════════════════════════════════════════
# Pipeline — _analyze_market_state
# ══════════════════════════════════════════


class TestAnalyzeMarketState:

    def test_empty_dim_alpha(self):
        """Empty dim_alpha → 'unknown' state."""
        dim_alpha = pd.DataFrame()
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "unknown"
        assert "数据不足" in result["summary"]

    def test_short_data(self):
        """Fewer than 5 rows → 'unknown' state."""
        dim_alpha = pd.DataFrame(
            np.random.randn(3, 2), columns=["Defense", "Alpha"]
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "unknown"

    def test_normal_data_returns_structure(self):
        """Normal data returns expected structure."""
        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            rng.normal(0, 1, (30, 2)), columns=["Defense", "Alpha"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert "state" in result
        assert "summary" in result
        assert "latest_date" in result
        assert "dimensions" in result
        assert "trend_5d" in result
        # state should be "mixed" for random data (low values)
        assert result["state"] in ("mixed", "broad_strength", "broad_weakness")
        assert "Defense" in result["dimensions"]
        assert "Alpha" in result["dimensions"]
        d = result["dimensions"]["Defense"]
        assert "current" in d
        assert "percentile_60d" in d
        assert "trend_5d" in d
        assert "state" in d

    def test_defense_dominant(self):
        """High Defense, low Alpha → 'risk_off'."""
        rng = np.random.default_rng(42)
        data_base = rng.normal(0, 0.3, (30, 4))
        data_base[-1] = [2.5, -1.0, 0.2, 0.1]  # last row: high Defense
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        # With defense strongly positive and alpha negative
        assert result["state"] == "risk_off"

    def test_alpha_dominant(self):
        """High Alpha, low Defense → 'risk_on_momentum'."""
        rng = np.random.default_rng(42)
        data_base = rng.normal(0, 0.3, (30, 4))
        data_base[-1] = [-1.5, 2.5, 0.2, 0.1]  # last row: high Alpha
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "risk_on_momentum"

    def test_trend_5d_calculation(self):
        """trend_5d = recent_5_mean - prior_5_mean."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 0.5, (20, 1))
        # Make last 5 days consistently higher
        data[-5:] += 1.0
        dim_alpha = pd.DataFrame(
            data, columns=["Defense"],
            index=pd.date_range("2026-06-01", periods=20, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        tr = result["trend_5d"]["Defense"]
        assert tr > 0.3, f"Expected positive trend, got {tr}"


# ══════════════════════════════════════════
# Pipeline — get_resolved_preset
# ══════════════════════════════════════════


class TestGetResolvedPreset:

    def test_resolve_4d_str(self):
        """String preset '4d' resolves to 4D list."""
        assert get_resolved_preset("4d") == PRESET_4D

    def test_resolve_active_str(self):
        """String preset 'active' resolves dynamically."""
        resolved = get_resolved_preset("active")
        assert isinstance(resolved, list)
        assert len(resolved) > 0
        assert resolved == get_active_dims()

    def test_resolve_invalid_raises(self):
        """Invalid preset name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown preset"):
            get_resolved_preset("magic")


# ══════════════════════════════════════════
# DIMENSION_FACTOR_MAP integration — sanity
# ══════════════════════════════════════════


class TestDimensionMapIntegration:

    def test_defense_has_min_factors(self):
        """Defense dimension has at least 3 factors."""
        cfg = DIMENSION_FACTOR_MAP.get("Defense", {})
        n = len(cfg.get("factors", []))
        assert n >= 3, f"Defense has only {n} factors"

    def test_alpha_has_min_factors(self):
        """Alpha dimension has at least 3 factors."""
        cfg = DIMENSION_FACTOR_MAP.get("Alpha", {})
        n = len(cfg.get("factors", []))
        assert n >= 3, f"Alpha has only {n} factors"

    def test_smb_invert_correct(self):
        """SMB invert list has all factors (smaller is better)."""
        cfg = DIMENSION_FACTOR_MAP.get("SMB", {})
        for f in cfg.get("factors", []):
            assert f in cfg.get("invert", []), (
                f"SMB factor '{f}' should be inverted"
            )

    def test_factors_exist_in_daily_returns_schema(self):
        """All factor names match expected format (no obvious typos)."""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            for f in cfg.get("factors", []):
                assert isinstance(f, str) and len(f) > 0, (
                    f"Invalid factor '' in dim '{dim}'"
                )
                assert f == f.strip(), (
                    f"Factor '{f}' in dim '{dim}' has whitespace issues"
                )


# ══════════════════════════════════════════
# All-mark test — runs all presets through conversion
# ══════════════════════════════════════════


class TestFlatConversion:

    def test_preset_names_are_stable(self):
        """PRESET_NAMES list matches expected presets."""
        expected = {"4d", "8d", "15d", "18d", "all", "active"}
        assert set(PRESET_NAMES) == expected

    def test_presets_can_be_passed_to_assess(self):
        """All preset dims pass basic validation (not crashed by assess)."""
        # Just verify they can be imported and basic structure is sound
        for name, dims in PRESETS.items():
            assert isinstance(dims, list), f"Preset '{name}' not a list"
            assert len(dims) > 0, f"Preset '{name}' is empty"
            # Each dim is a non-empty string
            for d in dims:
                assert isinstance(d, str) and len(d) > 0, (
                    f"Preset '{name}' has invalid dim: '{d}'"
                )

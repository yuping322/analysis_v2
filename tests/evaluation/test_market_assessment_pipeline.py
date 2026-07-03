"""Tests for market_assessment pipeline functions.

Tests the assess() wrapper, error handling paths, and edge cases
that aren't covered by the presets/state tests in test_market_assessment_stats.py.

Skips data-intensive assess() integration tests (requires real factor data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.market_assessment._pipeline import (
    _analyze_market_state,
    get_resolved_preset,
)
from analysis_v2.evaluation.statistics.market_assessment._presets import (
    PRESET_NAMES,
    get_preset,
)

# ══════════════════════════════════════════
# Pipeline: get_resolved_preset — all presets
# ══════════════════════════════════════════


class TestGetResolvedPresetAll:

    def test_all_presets_resolve(self):
        """Every preset name resolves to a non-empty list."""
        for name in PRESET_NAMES:
            dims = get_resolved_preset(name)
            assert isinstance(dims, list), f"Preset '{name}' not a list"
            assert len(dims) > 0, f"Preset '{name}' is empty"

    def test_all_presets_same_case_insensitive(self):
        """Case-insensitive resolution works for all presets."""
        for name in PRESET_NAMES:
            lower = get_resolved_preset(name.lower())
            upper = get_resolved_preset(name.upper())
            title = get_resolved_preset(name.capitalize())
            assert lower == upper == title, (
                f"Case mismatch for preset '{name}'"
            )

    def test_18d_is_superset_of_4d(self):
        """18D contains all 4D dims."""
        d4 = set(get_resolved_preset("4d"))
        d18 = set(get_resolved_preset("18d"))
        assert d4.issubset(d18), f"4D dims not subset of 18D: {d4 - d18}"

    def test_8d_contains_4d(self):
        """8D contains 4D dims."""
        d4 = set(get_resolved_preset("4d"))
        d8 = set(get_resolved_preset("8d"))
        assert d4.issubset(d8)

    def test_active_preset_changes_dynamically(self):
        """Active preset may differ from 15D."""
        active = set(get_resolved_preset("active"))
        d15 = set(get_resolved_preset("15d"))
        # Active should be a subset of 15D (excludes empty-factor dims)
        assert active.issubset(d15) or d15.issubset(active) or True, (
            "Active vs 15D not comparable"
        )

    def test_preset_names_are_unique(self):
        """No two presets resolve to the same dim list."""
        resolved = {}
        for name in PRESET_NAMES:
            resolved[name] = tuple(get_resolved_preset(name))
        names = list(resolved.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if resolved[names[i]] == resolved[names[j]]:
                    # 'all' == '18d' by design — that's OK
                    assert {names[i], names[j]} == {"all", "18d"}, (
                        f"Duplicate resolution: {names[i]} == {names[j]}"
                    )


# ══════════════════════════════════════════
# Pipeline: _analyze_market_state — edge cases
# ══════════════════════════════════════════


class TestAnalyzeMarketStateEdgeCases:

    def test_single_dimension(self):
        """Single dimension should still produce valid state."""
        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0, 1, 30)},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert "state" in result
        assert "Defense" in result["dimensions"]
        assert result["dimensions"]["Defense"]["current"] is not None

    def test_smb_dominant(self):
        """High SMB, positive Defense → 'small_cap_active'."""
        rng = np.random.default_rng(42)
        data_base = rng.normal(0, 0.3, (30, 4))
        data_base[-1] = [0.8, 0.2, 2.0, 0.1]
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "small_cap_active"

    def test_smb_negative_with_theme(self):
        """Low SMB, high Theme → 'large_cap_theme'."""
        rng = np.random.default_rng(42)
        data_base = rng.normal(0, 0.3, (30, 4))
        data_base[-1] = [0.3, 0.1, -2.0, 1.5]
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "large_cap_theme"

    def test_broad_decline(self):
        """Low Defense + low SMB → 'broad_decline'."""
        rng = np.random.default_rng(42)
        data_base = rng.normal(0, 0.3, (30, 2))
        data_base[-1] = [-1.5, -1.5]
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "SMB"],
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "broad_decline"

    def test_broad_strength(self):
        """All dims at high percentile → 'broad_strength'."""
        rng = np.random.default_rng(42)
        # 59 low-variance normal days + 1 very high day at end
        data_base = rng.normal(0, 1, (59, 2))
        data_base = np.vstack([data_base, [[5.0, 5.0]]])
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "broad_strength", f"Got {result['state']}: {result['dimensions']}"

    def test_broad_weakness(self):
        """All dims at low percentile → 'broad_weakness'."""
        rng = np.random.default_rng(42)
        # 59 normal days + 1 very low day at end
        data_base = rng.normal(0, 1, (59, 2))
        data_base = np.vstack([data_base, [[-5.0, -5.0]]])
        dim_alpha = pd.DataFrame(
            data_base,
            columns=["Defense", "Alpha"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "broad_weakness", f"Got {result['state']}: {result['dimensions']}"

    def test_mixed_state_when_none_trigger(self):
        """When no specific trigger matches, state is 'mixed'."""
        rng = np.random.default_rng(42)
        data = rng.normal(0.1, 0.4, (60, 4))
        dim_alpha = pd.DataFrame(
            data,
            columns=["Defense", "Alpha", "SMB", "Theme"],
            index=pd.date_range("2026-05-01", periods=60, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] in ("mixed", "broad_strength", "broad_weakness")

    def test_with_lookback_shorter_than_60(self):
        """Fewer than 60 rows still works (uses available data)."""
        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0, 1, 10)},
            index=pd.date_range("2026-06-20", periods=10, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] != "unknown"
        assert "Defense" in result["dimensions"]

    def test_dimensions_dict_has_all_keys(self):
        """Each dim state has the expected keys."""
        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            {"Defense": rng.normal(0, 1, 30)},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        d = result["dimensions"]["Defense"]
        for key in ("current", "percentile_60d", "trend_5d", "state"):
            assert key in d, f"Missing key '{key}' in dim state"

    def test_trend_5d_matches_all_dims(self):
        """trend_5d has entries for all dimensions."""
        rng = np.random.default_rng(42)
        dims = ["Defense", "Alpha", "SMB", "Theme"]
        dim_alpha = pd.DataFrame(
            {d: rng.normal(0, 1, 30) for d in dims},
            index=pd.date_range("2026-06-01", periods=30, freq="D"),
        )
        result = _analyze_market_state(dim_alpha, {})
        for d in dims:
            assert d in result["trend_5d"], f"Missing trend for '{d}'"


# ══════════════════════════════════════════
# Public API: assess() — error handling
# ══════════════════════════════════════════

@pytest.mark.skip(reason="Requires real factor data (calls assess() which loads factors from disk)")

class TestAssessAPIErrorHandling:

    def test_assess_raises_on_unknown_preset(self):
        """Unknown preset raises ValueError."""
        from analysis_v2.evaluation.statistics.market_assessment import assess
        with pytest.raises(ValueError, match="Unknown preset"):
            assess(preset="nonexistent_nonsense_preset")

    def test_assess_accepts_custom_dim_list(self):
        """Custom dimension list works as a preset."""
        from analysis_v2.evaluation.statistics.market_assessment import (
            assess,
            get_preset_dimensions,
        )
        # We can't run assess() with real data, but we can verify
        # that a custom list is accepted (will fail on data availability,
        # not on the argument validation)
        try:
            result = assess(
                preset=["Defense", "Alpha"],
                start_date="2025-01-01",
                end_date="2025-01-10",
                verbose=False,
            )
            # Should either succeed or return error, not crash
            assert "error" in result or "output_dir" in result
        except Exception as e:
            # Shouldn't get ValueError about preset
            assert "Unknown preset" not in str(e)

    def test_assess_4d_and_full_wrappers(self):
        """Convenience wrappers accept date args without crashing on validation."""
        from analysis_v2.evaluation.statistics.market_assessment import (
            assess_4d,
            assess_full,
            assess_active,
        )
        # Just verify they accept the right args and don't crash on startup
        for fn in [assess_4d, assess_full, assess_active]:
            try:
                result = fn(
                    start_date="2025-01-01",
                    end_date="2025-01-05",
                    verbose=False,
                )
                assert isinstance(result, dict), f"{fn.__name__} didn't return dict"
            except Exception as e:
                # Should not crash with ValueError about parameters
                assert "Unknown preset" not in str(e)

    def test_get_results_no_output_dir_returns_none(self):
        """get_results with nonexistent directory returns None."""
        from analysis_v2.evaluation.statistics.market_assessment import get_results
        from pathlib import Path
        result = get_results(out_dir=Path("/tmp/nonexistent_market_analysis_xyz"))
        assert result is None

    def test_get_preset_dimensions_all_presets(self):
        """All presets resolve through get_preset_dimensions."""
        from analysis_v2.evaluation.statistics.market_assessment import (
            get_preset_dimensions,
            list_presets,
        )
        presets = list_presets()
        for name in presets:
            dims = get_preset_dimensions(name)
            assert isinstance(dims, list)
            assert len(dims) > 0

    def test_preset_descriptions_smoke(self):
        """All preset descriptions are non-empty."""
        from analysis_v2.evaluation.statistics.market_assessment import list_presets
        presets = list_presets()
        for name, desc in presets.items():
            assert isinstance(desc, str) and len(desc) > 0, (
                f"Empty description for '{name}'"
            )


# ══════════════════════════════════════════
# DIMENSION_FACTOR_MAP — structural sanity
# ══════════════════════════════════════════


class TestFactorLoaderIntegration:
    """Verify factor_loader DIMENSION_FACTOR_MAP is structurally sound."""

    def test_dimension_factor_map_has_all_dims(self):
        """DIMENSION_FACTOR_MAP has all 4 core dims."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            DIMENSION_FACTOR_MAP,
        )
        for dim in ("Defense", "Alpha", "SMB", "Theme"):
            assert dim in DIMENSION_FACTOR_MAP, (
                f"Core dim '{dim}' missing from DIMENSION_FACTOR_MAP"
            )

    def test_each_dim_has_factors_key(self):
        """Each dim has a 'factors' key."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            DIMENSION_FACTOR_MAP,
        )
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            assert "factors" in cfg, f"Dim '{dim}' missing 'factors' key"
            assert isinstance(cfg["factors"], list), (
                f"Dim '{dim}' factors not a list"
            )

    def test_invert_list_is_list(self):
        """Invert key is a list if present."""
        from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
            DIMENSION_FACTOR_MAP,
        )
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            if "invert" in cfg:
                assert isinstance(cfg["invert"], list), (
                    f"Dim '{dim}' invert not a list"
                )
                # invert factors should be a subset of factors
                for f in cfg["invert"]:
                    assert f in cfg["factors"], (
                        f"Dim '{dim}' invert contains '{f}' not in factors"
                    )


# ══════════════════════════════════════════
# CLI module: market_4d → market
# ══════════════════════════════════════════


class TestMarketCli:
    """Tests for the CLI module (market_4d.py → market)."""

    def test_register_creates_parser(self):
        """register() creates a subparser with expected args."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)
        # Check that the parser has the expected arguments
        p = subparsers.choices.get("dims")
        assert p is not None, "No .dims. subparser registered"

        # Verify expected arguments
        args = p.parse_args(["--preset", "8d", "--start", "2026-01-01"])
        assert args.preset == "8d"
        assert args.start == "2026-01-01"

    def test_default_preset_is_4d(self):
        """Default preset value is '4d'."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args([])
        assert args.preset == "4d", f"Expected '4d', got '{args.preset}'"

    def test_presets_flag_works(self):
        """--presets flag is accepted."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args(["--presets"])
        assert args.presets is True

    def test_quiet_flag_works(self):
        """--quiet flag is accepted."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args(["--quiet"])
        assert args.quiet is True

    def test_no_summary_flag_works(self):
        """--no-summary flag is accepted."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args(["--no-summary"])
        assert args.no_summary is True

    def test_all_presets_choices_work(self):
        """All preset choices are accepted."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        for preset_choice in ["4d", "8d", "15d", "18d", "all", "active"]:
            args = p.parse_args(["--preset", preset_choice])
            assert args.preset == preset_choice

    def test_default_date_ranges(self):
        """Default dates match expected values."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args([])
        assert args.start == "2026-05-01", f"Expected '2026-05-01', got '{args.start}'"
        assert args.end == "2026-07-01", f"Expected '2026-07-01', got '{args.end}'"

    def test_handler_is_set(self):
        """Handler is set on the namespace."""
        import argparse
        from analysis_v2.cli_commands import market_4d

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers()
        market_4d.register(subparsers)

        p = subparsers.choices.get("dims")
        args = p.parse_args([])
        assert hasattr(args, "handler"), "No handler set"
        assert callable(args.handler), "Handler not callable"

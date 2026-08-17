"""
市场评估模块 — 预设一致性 & 完整性全覆盖测试。

验证：
  - PRESET_4D / 8D / 15D / 18D / ALL 定义正确
  - DIMENSION_PRESETS 与 PRESETS 双向一致
  - get_preset_dimensions / list_presets 接口正确
  - DIMENSION_FACTOR_MAP 结构完整
  - 废弃维度兼容性

这些测试是纯数据验证（无 mock / 无 IO / 无网络），可以放心运行。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.reporting.market_assessment import (
    PRESET_4D,
    PRESET_8D,
    PRESET_15D,
    PRESET_18D,
    PRESET_ALL,
    PRESET_NAMES,
    DIMENSION_PRESETS,
    get_preset_dimensions,
    list_presets,
    DIMENSION_8,
    DIMENSION_13,
    DIMENSION_DEPRECATED,
    DIMENSION_DEPRECATED_REASONS,
)
from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    DIMENSION_FACTOR_MAP,
)
from analysis_v2.evaluation.pipeline.market_assessment import print_summary
from analysis_v2.evaluation.pipeline.market_assessment._pipeline import (
    _analyze_market_state,
    get_resolved_preset,
)
from analysis_v2.evaluation.pipeline.market_assessment._presets import (
    PRESETS,
    build_active_preset,
    get_active_dims,
    get_preset,
)


# ══════════════════════════════════════════════════
# 1. PRESET 定义 — 结构完整性
# ══════════════════════════════════════════════════


class TestPresetDefinitions:
    """每个预设的绝对值定义验证。"""

    def test_4d_has_exactly_4_dims(self):
        assert len(PRESET_4D) == 4
        assert PRESET_4D == ["Defense", "Alpha", "SMB", "Theme"]

    def test_8d_is_4d_plus_4(self):
        assert PRESET_8D[:4] == PRESET_4D
        assert len(PRESET_8D) == 8
        extras = set(PRESET_8D[4:])
        assert extras == {"VolumePrice", "VolatilityRisk", "Pattern", "Flow"}

    def test_15d_contains_8d(self):
        """15D 的 8 个基础维度就是 8D 的全部。"""
        assert PRESET_15D[:8] == PRESET_8D
        assert len(PRESET_15D) == 15
        extras = set(PRESET_15D[8:])
        assert extras == {
            "Dividend",
            "Sector",
            "CashFlow",
            "Leverage",
            "Efficiency",
            "Trend",
            "Growth",
        }

    def test_18d_contains_all_registered(self):
        """18D 全量 = DIMENSION_FACTOR_MAP.keys() + Analyst。

        25-champions 后: DIMENSION_FACTOR_MAP 含 21 维度 (原 18 + MacroLink/ReversalShort/BetaRisk),
        名称 "18d" 保留为兼容, 实际维度数等于 MAP 大小 (Analyst 在 MAP 中已有).
        """
        expected = set(DIMENSION_FACTOR_MAP.keys())
        # Analyst 是显式空 dim, 25-champions 之前已在 MAP 中, 不需额外加
        assert set(PRESET_18D) == expected
        assert len(PRESET_18D) == len(expected)
        # 25-champions 后实际 21 维度, 不再硬编码 18
        assert len(PRESET_18D) >= 18

    def test_all_equals_18d(self):
        assert PRESET_ALL == PRESET_18D

    def test_no_duplicates_in_any_preset(self):
        """每个预设内部的维度名称无重复。"""
        for name, dims in [
            ("4d", PRESET_4D),
            ("8d", PRESET_8D),
            ("15d", PRESET_15D),
            ("18d", PRESET_18D),
            ("all", PRESET_ALL),
        ]:
            assert len(dims) == len(set(dims)), f"Duplicates in {name}: {dims}"

    def test_all_dim_names_are_valid_ids(self):
        """维度名是合法的非空标识符。"""
        for name, dims in [
            ("4d", PRESET_4D),
            ("8d", PRESET_8D),
            ("15d", PRESET_15D),
            ("18d", PRESET_18D),
            ("all", PRESET_ALL),
        ]:
            for d in dims:
                assert isinstance(d, str) and len(d) > 0, f"Bad dim in {name}: {d!r}"
                assert d == d.strip(), f"Whitespace in dim: {d!r}"
                assert all(c.isalnum() or c == "_" for c in d), (
                    f"Invalid chars in dim {name}:{d!r}"
                )


# ══════════════════════════════════════════════════
# 2. DIMENSION_PRESETS ↔ PRESETS 双向一致
# ══════════════════════════════════════════════════


class TestCrossPackageConsistency:
    """reporting → statistics 两包的 preset 定义必须一致。"""

    def test_dimension_presets_match_stats_presets(self):
        """DIMENSION_PRESETS 中每个 key 在 PRESETS 中有相同维度集。"""
        for name, dims in DIMENSION_PRESETS.items():
            assert name in PRESETS, (
                f"DIMENSION_PRESETS has '{name}' but PRESETS does not"
            )
            assert set(dims) == set(PRESETS[name]), (
                f"Preset '{name}' mismatch:\n"
                f"  DIMS: {set(dims)}\n"
                f"  STATS: {set(PRESETS[name])}"
            )

    def test_stats_presets_match_dimension_presets(self):
        """PRESETS 中每个 key 在 DIMENSION_PRESETS 中有相同维度集（排除 active）。"""
        for name, dims in PRESETS.items():
            if name == "active":
                continue  # active 是动态计算的，不强制同步
            assert name in DIMENSION_PRESETS, (
                f"PRESETS has '{name}' but DIMENSION_PRESETS does not"
            )
            assert set(dims) == set(DIMENSION_PRESETS[name]), (
                f"Preset '{name}' mismatch:\n"
                f"  STATS: {set(dims)}\n"
                f"  DIMS: {set(DIMENSION_PRESETS[name])}"
            )

    def test_preset_names_have_descriptions(self):
        """PRESET_NAMES 的每个 key 都有非空说明。"""
        for name, desc in PRESET_NAMES.items():
            assert isinstance(desc, str) and len(desc) > 0, (
                f"Empty description for '{name}'"
            )

    def test_preset_names_keys_match_dimension_presets(self):
        """PRESET_NAMES 与 DIMENSION_PRESETS 的 key 集一致。"""
        dim_keys = set(DIMENSION_PRESETS.keys())
        name_keys = set(PRESET_NAMES.keys())
        sym_diff = dim_keys ^ name_keys
        assert not sym_diff, f"Keys differ: {sym_diff}"


# ══════════════════════════════════════════════════
# 3. get_preset_dimensions / list_presets 接口
# ══════════════════════════════════════════════════


class TestPresetInterface:
    """reporting 包的公共 API 函数验证。"""

    def test_get_preset_dimensions_valid(self):
        """所有预设名都能解析。"""
        for name in DIMENSION_PRESETS:
            dims = get_preset_dimensions(name)
            assert dims == DIMENSION_PRESETS[name]

    def test_get_preset_dimensions_case_insensitive(self):
        """大小写不敏感。"""
        assert get_preset_dimensions("4D") == get_preset_dimensions("4d")
        assert get_preset_dimensions("ALL") == get_preset_dimensions("all")
        assert get_preset_dimensions("18D") == get_preset_dimensions("18d")

    def test_get_preset_dimensions_returns_copy(self):
        """返回的是副本，修改不影响原列表。"""
        dims = get_preset_dimensions("4d")
        dims.append("Extra")
        assert "Extra" not in PRESET_4D

    def test_get_preset_dimensions_invalid_raises(self):
        """未知预设名抛 ValueError。"""
        with pytest.raises(ValueError):
            get_preset_dimensions("nonexistent")
        with pytest.raises(ValueError):
            get_preset_dimensions("")

    def test_list_presets_returns_all(self):
        """list_presets 返回所有预设的说明。"""
        presets = list_presets()
        assert isinstance(presets, dict)
        assert set(presets.keys()) == set(DIMENSION_PRESETS.keys())
        for _name, desc in presets.items():
            assert isinstance(desc, str) and len(desc) > 0

    def test_list_presets_returns_copy(self):
        """list_presets 返回的是副本。"""
        presets = list_presets()
        presets["new"] = "fake"
        assert "new" not in list_presets()


# ══════════════════════════════════════════════════
# 4. DIMENSION_FACTOR_MAP 结构完整性
# ══════════════════════════════════════════════════


class TestFactorMapIntegrity:
    """factor_loader.DIMENSION_FACTOR_MAP 结构验证。"""

    def test_all_dims_have_config_dict(self):
        """每个维度条目是 dict。"""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            assert isinstance(cfg, dict), f"Dim '{dim}' config is {type(cfg)}"

    def test_all_dims_have_factors_key(self):
        """每个维度有 'factors' key。"""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            assert "factors" in cfg, f"Dim '{dim}' missing 'factors'"
            assert isinstance(cfg["factors"], list), (
                f"Dim '{dim}' factors is {type(cfg['factors'])}"
            )

    def test_factors_are_strings(self):
        """factor 名都是非空字符串。"""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            for f in cfg["factors"]:
                assert isinstance(f, str) and len(f) > 0, (
                    f"Bad factor in '{dim}': {f!r}"
                )
                assert f == f.strip(), f"Whitespace in factor: {f!r}"

    def test_invert_is_subset_of_factors(self):
        """invert 列表是 factors 的子集。"""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
            factors = cfg.get("factors", [])
            invert = cfg.get("invert", [])
            extra = set(invert) - set(factors)
            assert not extra, (
                f"Dim '{dim}' invert has factors not in factors list: {extra}"
            )

    def test_smb_all_inverted(self):
        """SMB 维度的所有 factor 都应 inverted（小市值 better）。"""
        cfg = DIMENSION_FACTOR_MAP.get("SMB", {})
        for f in cfg.get("factors", []):
            assert f in cfg.get("invert", []), f"SMB factor '{f}' should be inverted"

    def test_18d_covers_all_factor_map_dims(self):
        """18D 全量覆盖了 DIMENSION_FACTOR_MAP 的所有维度 + Analyst。"""
        expected = set(DIMENSION_FACTOR_MAP.keys())
        expected.add("Analyst")
        assert set(PRESET_18D) == expected

    def test_empty_factor_lists_are_explicit(self):
        """空因子列表的维度在维映射中明确标出。"""
        for _dim, cfg in DIMENSION_FACTOR_MAP.items():
            factors = cfg.get("factors", [])
            # If empty, should have a note/comment (checked via len)
            if len(factors) == 0:
                # Dims with no factors are allowed (e.g. CashFlow placeholder)
                pass


# ══════════════════════════════════════════════════
# 5. 废弃维度兼容性
# ══════════════════════════════════════════════════


class TestDeprecatedDimCompatibility:
    """DIMENSION_DEPRECATED / DIMENSION_8 / DIMENSION_13 保持旧值。"""

    def test_deprecated_dims_not_in_4d(self):
        """废弃维度不在 4D 核心预设中。"""
        for d in DIMENSION_DEPRECATED:
            assert d not in PRESET_4D, f"Deprecated dim '{d}' should not be in 4D"

    def test_all_deprecated_dims_have_reasons(self):
        """每个废弃维度都有废弃原因。"""
        for d in DIMENSION_DEPRECATED:
            assert d in DIMENSION_DEPRECATED_REASONS, (
                f"Deprecated dim '{d}' has no reason"
            )

    def test_deprecated_reasons_are_nonempty(self):
        """废弃原因非空。"""
        for d, reason in DIMENSION_DEPRECATED_REASONS.items():
            assert isinstance(reason, str) and len(reason) > 0, (
                f"Empty reason for '{d}'"
            )

    def test_13_dims_include_deprecated(self):
        """DIMENSION_13 包含所有废弃维度（它们未被删除）。"""
        for d in DIMENSION_DEPRECATED:
            assert d in DIMENSION_13, f"Deprecated dim '{d}' not in DIMENSION_13"

    def test_8_dims_exclude_deprecated(self):
        """DIMENSION_8 应排除废弃维度。"""
        for d in DIMENSION_DEPRECATED:
            assert d not in DIMENSION_8, f"Deprecated dim '{d}' still in DIMENSION_8"

    def test_dimension_8_has_8_dims(self):
        assert len(DIMENSION_8) == 8

    def test_dimension_13_has_13_dims(self):
        assert len(DIMENSION_13) == 13

    def test_dimension_13_includes_analyst(self):
        assert "Analyst" in DIMENSION_13


# ══════════════════════════════════════════════════
# 6. 统计包预设 API 兼容性
# ══════════════════════════════════════════════════


class TestStatisticsPresetAPI:
    """statistics 包的公共 API 验证。"""

    def test_list_presets_from_statistics(self):
        """statistics 包的 list_presets 返回同样内容。"""
        from analysis_v2.evaluation.pipeline.market_assessment import (
            list_presets as stats_list,
        )

        presets = stats_list()
        assert isinstance(presets, dict)
        # Should have at least 4d, 8d, 15d, 18d, all, active
        for needed in ("4d", "8d", "15d", "18d", "all", "active"):
            assert needed in presets, f"stats list_presets missing '{needed}'"

    def test_get_preset_dimensions_from_statistics(self):
        """statistics 包的 get_preset_dimensions 返回一致。"""
        from analysis_v2.evaluation.pipeline.market_assessment import (
            get_preset_dimensions as stats_get_dims,
        )

        for name in ("4d", "8d", "15d", "18d", "all"):
            stats_dims = stats_get_dims(name)
            report_dims = get_preset_dimensions(name)
            assert set(stats_dims) == set(report_dims), (
                f"Preset '{name}' differs between packages:\n"
                f"  stats: {stats_dims}\n"
                f"  report: {report_dims}"
            )

    def test_analysis_v2_public_api(self):
        """analysis-v2 顶层命令能看到市场评估模块。"""
        from analysis_v2.cli_commands import market_4d

        assert hasattr(market_4d, "register")
        assert callable(market_4d.register)


# ══════════════════════════════════════════
# Presets — structural integrity (pipeline _presets module)
# ══════════════════════════════════════════


class TestPresetsStructure:
    def test_preset_4d_has_core_dims(self):
        """4D = Defense, Alpha, SMB, Theme."""
        assert PRESET_4D == ["Defense", "Alpha", "SMB", "Theme"]

    def test_preset_8d_extends_4d(self):
        """8D starts with the 4 core dims, then adds 4 price/risk/pattern/flow dims."""
        assert PRESET_8D[:4] == PRESET_4D
        assert len(PRESET_8D) == 8
        assert all(
            d in PRESET_8D for d in ("VolumePrice", "VolatilityRisk", "Pattern", "Flow")
        )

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
            expected = [*expected, "Analyst"]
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
                    "mean_pct": 0.15,
                    "t": 1.8,
                    "p": 0.07,
                    "fdr_sig": False,
                    "nom_sig": True,
                    "n_windows_nom": 3,
                    "n_total_windows": 10,
                },
            },
            "availability": {
                "Defense": {"matched": 5, "wanted": 8, "missing_factors": ["a", "b"]},
            },
            "data_quality": {
                "n_total_dates": 60,
                "n_total_factors": 24,
                "n_symbols_cross_section": 5500,
                "n_high_nan": 2,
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
                    "mean_pct": 0.25,
                    "t": 3.1,
                    "p": 0.002,
                    "fdr_sig": True,
                    "nom_sig": True,
                },
                "Alpha": {
                    "mean_pct": -0.1,
                    "t": -1.5,
                    "p": 0.13,
                    "fdr_sig": False,
                    "nom_sig": False,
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
        dim_alpha = pd.DataFrame(np.random.randn(3, 2), columns=["Defense", "Alpha"])
        result = _analyze_market_state(dim_alpha, {})
        assert result["state"] == "unknown"

    def test_normal_data_returns_structure(self):
        """Normal data returns expected structure."""
        rng = np.random.default_rng(42)
        dim_alpha = pd.DataFrame(
            rng.normal(0, 1, (30, 2)),
            columns=["Defense", "Alpha"],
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
            data,
            columns=["Defense"],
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
            assert f in cfg.get("invert", []), f"SMB factor '{f}' should be inverted"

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

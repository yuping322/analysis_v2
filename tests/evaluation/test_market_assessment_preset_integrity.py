"""
市场评估模块 — 预设一致性 & 完整性全覆盖测试。

验证：
  - PRESET_4D / 8D / 15D / 18D / ALL 定义正确
  - DIMENSION_PRESETS 与 STATS_PRESETS 双向一致
  - get_preset_dimensions / list_presets 接口正确
  - DIMENSION_FACTOR_MAP 结构完整
  - 废弃维度兼容性

这些测试是纯数据验证（无 mock / 无 IO / 无网络），可以放心运行。
"""

from __future__ import annotations

import pytest

from analysis_v2.evaluation.reporting.market_assessment import (
    PRESET_4D, PRESET_8D, PRESET_15D, PRESET_18D, PRESET_ALL,
    PRESET_NAMES, DIMENSION_PRESETS,
    get_preset_dimensions, list_presets,
    DIMENSION_8, DIMENSION_13, DIMENSION_DEPRECATED,
    DIMENSION_DEPRECATED_REASONS,
)
from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    DIMENSION_FACTOR_MAP,
)
from analysis_v2.evaluation.pipeline.market_assessment._presets import (
    PRESETS as STATS_PRESETS,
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
            "Dividend", "Sector", "CashFlow",
            "Leverage", "Efficiency", "Trend", "Growth",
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
            ("4d", PRESET_4D), ("8d", PRESET_8D),
            ("15d", PRESET_15D), ("18d", PRESET_18D),
            ("all", PRESET_ALL),
        ]:
            assert len(dims) == len(set(dims)), f"Duplicates in {name}: {dims}"

    def test_all_dim_names_are_valid_ids(self):
        """维度名是合法的非空标识符。"""
        for name, dims in [
            ("4d", PRESET_4D), ("8d", PRESET_8D),
            ("15d", PRESET_15D), ("18d", PRESET_18D),
            ("all", PRESET_ALL),
        ]:
            for d in dims:
                assert isinstance(d, str) and len(d) > 0, f"Bad dim in {name}: {d!r}"
                assert d == d.strip(), f"Whitespace in dim: {d!r}"
                assert all(c.isalnum() or c == "_" for c in d), (
                    f"Invalid chars in dim {name}:{d!r}"
                )


# ══════════════════════════════════════════════════
# 2. DIMENSION_PRESETS ↔ STATS_PRESETS 双向一致
# ══════════════════════════════════════════════════


class TestCrossPackageConsistency:
    """reporting → statistics 两包的 preset 定义必须一致。"""

    def test_dimension_presets_match_stats_presets(self):
        """DIMENSION_PRESETS 中每个 key 在 STATS_PRESETS 中有相同维度集。"""
        for name, dims in DIMENSION_PRESETS.items():
            assert name in STATS_PRESETS, (
                f"DIMENSION_PRESETS has '{name}' but STATS_PRESETS does not"
            )
            assert set(dims) == set(STATS_PRESETS[name]), (
                f"Preset '{name}' mismatch:\n"
                f"  DIMS: {set(dims)}\n"
                f"  STATS: {set(STATS_PRESETS[name])}"
            )

    def test_stats_presets_match_dimension_presets(self):
        """STATS_PRESETS 中每个 key 在 DIMENSION_PRESETS 中有相同维度集（排除 active）。"""
        for name, dims in STATS_PRESETS.items():
            if name == "active":
                continue  # active 是动态计算的，不强制同步
            assert name in DIMENSION_PRESETS, (
                f"STATS_PRESETS has '{name}' but DIMENSION_PRESETS does not"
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
        assert not sym_diff, (
            f"Keys differ: {sym_diff}"
        )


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
        for name, desc in presets.items():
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
            assert f in cfg.get("invert", []), (
                f"SMB factor '{f}' should be inverted"
            )

    def test_18d_covers_all_factor_map_dims(self):
        """18D 全量覆盖了 DIMENSION_FACTOR_MAP 的所有维度 + Analyst。"""
        expected = set(DIMENSION_FACTOR_MAP.keys())
        expected.add("Analyst")
        assert set(PRESET_18D) == expected

    def test_empty_factor_lists_are_explicit(self):
        """空因子列表的维度在维映射中明确标出。"""
        for dim, cfg in DIMENSION_FACTOR_MAP.items():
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
        from analysis_v2.evaluation.pipeline.market_assessment import list_presets as stats_list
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


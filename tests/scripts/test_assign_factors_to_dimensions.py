"""测试 assign_factors_to_dimensions.py — 因子→维度映射逻辑."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# ── 动态加载脚本模块 ──
_SCRIPT = Path(__file__).parents[2] / "scripts" / "assign_factors_to_dimensions.py"
_spec = importlib.util.spec_from_file_location("assign_factors_mod", _SCRIPT)
assign_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(assign_mod)


class TestAssignDimensions:
    """assign_dimensions(factor_name, category) 的全面测试。"""

    # ── alpha101 语义映射 ──
    def test_alpha101_semantic_mapping(self):
        """alpha101 因子走精确语义映射。"""
        got = assign_mod.assign_dimensions("alpha101_001", "alpha101")
        assert len(got) >= 1
        assert "短线题材(Theme)" in got

    def test_alpha101_002_defense(self):
        got = assign_mod.assign_dimensions("alpha101_002", "alpha101")
        assert "防御底仓(Defense)" in got

    def test_alpha101_all_have_mapping(self):
        """所有 101 个 alpha101 子因子都有映射。"""
        for i in range(1, 102):
            name = f"alpha101_{i:03d}"
            got = assign_mod.assign_dimensions(name, "alpha101")
            assert len(got) >= 1, f"{name} 无映射!"
            assert len(got) <= 2, f"{name} 映射了 {len(got)} 个维度 (不应超过 2)"

    def test_alpha101_no_duplicates(self):
        """alpha101 映射结果无重复维度。"""
        for i in range(1, 102):
            name = f"alpha101_{i:03d}"
            got = assign_mod.assign_dimensions(name, "alpha101")
            assert len(got) == len(set(got)), f"{name} 有重复维度: {got}"

    @pytest.mark.parametrize(
        "prefix,expected_dim",
        [
            ("alpha", ["进攻Alpha(Alpha)"]),
            ("beta", ["防御底仓(Defense)"]),
            ("size", ["小盘SMB(SMB)"]),
            ("momentum", ["进攻Alpha(Alpha)", "技术摆动(Oscillator)"]),
            ("volatility", ["防御底仓(Defense)"]),
            ("liquidity", ["交易活跃(Activity)"]),
            ("value", ["防御底仓(Defense)"]),
        ],
    )
    def test_alpha191_prefix_mapping(self, prefix, expected_dim):
        """alpha191 因子走前缀匹配映射。"""
        got = assign_mod.assign_dimensions(f"{prefix}_001", "alpha191")
        for d in expected_dim:
            assert d in got, f"{prefix} 应映射到 {d}, 实际 {got}"

    @pytest.mark.parametrize(
        "suffix,expected_dims",
        [
            ("MA", ["技术摆动(Oscillator)"]),
            ("VMA", ["交易活跃(Activity)"]),
            ("KLEN", ["技术摆动(Oscillator)"]),
            ("KVOL", ["交易活跃(Activity)"]),
            ("SLOPE", ["进攻Alpha(Alpha)"]),
        ],
    )
    def test_qlib_suffix_mapping(self, suffix, expected_dims):
        """qlib alpha158 因子走后缀匹配映射。"""
        got = assign_mod.assign_dimensions(f"qlib_alpha158_{suffix}", "qlib")
        for d in expected_dims:
            assert d in got, f"{suffix} 应映射到 {d}, 实际 {got}"

    # ── Category 默认映射 ──
    @pytest.mark.parametrize(
        "category,expected_dim",
        [
            ("valuation", "防御底仓(Defense)"),
            ("growth", "成长性(Growth)"),
            ("volume", "交易活跃(Activity)"),
        ],
    )
    def test_category_mapping(self, category, expected_dim):
        """Category 默认映射。"""
        got = assign_mod.assign_dimensions("some_factor", category)
        assert expected_dim in got, f"{category} 应映射到 {expected_dim}, 实际 {got}"

    # ── 关键词匹配 ──
    @pytest.mark.parametrize(
        "factor_name,expected_dim",
        [
            ("roe_ttm", "会计质量(Accounting)"),
            ("revenue_growth_yoy", "成长性(Growth)"),
            ("debt_to_asset_ratio", "杠杆风险(Leverage)"),
            ("current_ratio", "流动性偿债(Liquidity)"),
            ("asset_turnover", "运营效率(Efficiency)"),
            ("operate_cash_flow", "现金流质量(CashFlow)"),
            ("analyst_rating", "分析师预期(Analyst)"),
            ("market_cap", "小盘SMB(SMB)"),
            ("roc_20", "进攻Alpha(Alpha)"),
            ("atr_14", "防御底仓(Defense)"),
            ("turnover_rate", "交易活跃(Activity)"),
            ("kdj_k", "技术摆动(Oscillator)"),
        ],
    )
    def test_keyword_mapping(self, factor_name, expected_dim):
        """关键词启发式映射。"""
        got = assign_mod.assign_dimensions(factor_name, "unknown_cat")
        assert expected_dim in got, f"{factor_name} 应映射到 {expected_dim}, 实际 {got}"

    # ── 兜底 Fallback ──
    def test_fallback_to_alpha(self):
        """完全无匹配的因子返回空列表（不再兜底到 进攻Alpha）。"""
        got = assign_mod.assign_dimensions(
            "xyzzy_nothing_matches_12345", "totally_unknown"
        )
        assert got == []

    def test_fallback_with_none_category(self):
        """category=None 且无关键词匹配时返回空列表。"""
        got = assign_mod.assign_dimensions("totally_random_name", None)
        assert got == []

    def test_fallback_with_empty_category(self):
        got = assign_mod.assign_dimensions("totally_random_name", "")
        assert got == []

    # ── 边界条件 ──
    def test_max_three_dimensions(self):
        """最多返回 3 个维度。"""
        got = assign_mod.assign_dimensions("some_factor", "financial")
        assert len(got) <= 3

    def test_no_duplicate_dimensions(self):
        """结果中无重复维度。"""
        got = assign_mod.assign_dimensions("pe_ratio", "valuation")
        assert len(got) == len(set(got))

    def test_empty_name_with_category(self):
        """空名称 + 有效 category。"""
        got = assign_mod.assign_dimensions("", "valuation")
        assert "防御底仓(Defense)" in got

    # ── 特殊因子类别 ──
    def test_alpha191_fallback_no_match(self):
        """alpha191 无前缀匹配时兜底。"""
        got = assign_mod.assign_dimensions("unknown_prefix_001", "alpha191")
        assert "进攻Alpha(Alpha)" in got

    def test_qlib_fallback_no_suffix(self):
        """qlib 无后缀匹配时兜底。"""
        got = assign_mod.assign_dimensions("qlib_alpha158_XYZ", "qlib")
        assert "防御底仓(Defense)" in got

    # ── QLIB suffix nesting edge cases ──
    def test_vstd_beats_std(self):
        """VSTD (更长 suffix) 应优先匹配, 而非 STD. VSTD→交易活跃, STD→防御底仓."""
        got = assign_mod.assign_dimensions("qlib_alpha158_VSTD", "qlib")
        assert "交易活跃(Activity)" in got, f"VSTD 应为交易活跃, 实际 {got}"

    def test_std_not_matched_by_vstd(self):
        """STD 仍应正确匹配到防御底仓 (不被 VSTD 干扰)."""
        got = assign_mod.assign_dimensions("qlib_alpha158_STD", "qlib")
        assert "防御底仓(Defense)" in got, f"STD 应为防御底仓, 实际 {got}"

    def test_wvma_three_level_nesting(self):
        """WVMA (3 级嵌套) 应优先匹配, 而非 VMA 或 MA. WVMA→交易活跃."""
        got = assign_mod.assign_dimensions("qlib_alpha158_WVMA", "qlib")
        assert "交易活跃(Activity)" in got, f"WVMA 应为交易活跃, 实际 {got}"

    def test_vma_beats_ma(self):
        """VMA (2 级嵌套) 应优先匹配, 而非 MA. VMA→交易活跃, MA→技术摆动."""
        got = assign_mod.assign_dimensions("qlib_alpha158_VMA", "qlib")
        assert "交易活跃(Activity)" in got, f"VMA 应为交易活跃, 实际 {got}"
        assert "技术摆动(Oscillator)" not in got, "VMA 不应为技术摆动"

    @pytest.mark.parametrize(
        "factor_name, expected_dims",
        [
            ("qlib_alpha158_MA", ["技术摆动(Oscillator)"]),
            ("qlib_alpha158_VMA", ["交易活跃(Activity)"]),
            ("qlib_alpha158_WVMA", ["交易活跃(Activity)"]),
            ("qlib_alpha158_STD", ["防御底仓(Defense)"]),
            ("qlib_alpha158_VSTD", ["交易活跃(Activity)"]),
        ],
    )
    def test_suffix_independence(self, factor_name, expected_dims):
        """每个 suffix 独立验证, 保证长 suffix 不影响短 suffix 的匹配."""
        got = assign_mod.assign_dimensions(factor_name, "qlib")
        for d in expected_dims:
            assert d in got, f"{factor_name} 应包含 {d}, 实际 {got}"


class TestQLibSuffixDataIntegrity:
    """QLIB_SUFFIX_MAP 数据完整性. 避免重复 key 导致映射静默覆盖."""

    def test_no_duplicate_suffix_keys(self):
        """QLIB_SUFFIX_MAP 中不应有重复 key."""
        # Build the map manually from the source
        keys = list(assign_mod.QLIB_SUFFIX_MAP.keys())
        assert len(keys) == len(set(keys)), (
            f"存在重复 suffix key! 原始 {len(keys)}, 去重 {len(set(keys))}"
        )

    def test_suffix_map_has_expected_keys(self):
        """核心 suffix 必须存在."""
        for k in ["MA", "VMA", "WVMA", "STD", "VSTD", "SLOPE"]:
            assert k in assign_mod.QLIB_SUFFIX_MAP, f"缺少核心 suffix: {k}"


class TestGetAllDims:
    """get_all_dims() 返回 13 个维度。"""

    def test_returns_13_dimensions(self):
        dims = assign_mod.get_all_dims()
        assert len(dims) == 13

    def test_contains_expected_dimensions(self):
        dims = assign_mod.get_all_dims()
        expected = [
            "防御底仓(Defense)",
            "进攻Alpha(Alpha)",
            "小盘SMB(SMB)",
            "短线题材(Theme)",
            "成长性(Growth)",
            "杠杆风险(Leverage)",
            "会计质量(Accounting)",
            "交易活跃(Activity)",
            "技术摆动(Oscillator)",
            "流动性偿债(Liquidity)",
            "运营效率(Efficiency)",
            "现金流质量(CashFlow)",
            "分析师预期(Analyst)",
        ]
        for d in expected:
            assert d in dims, f"缺少维度: {d}"

    def test_no_duplicates(self):
        dims = assign_mod.get_all_dims()
        assert len(dims) == len(set(dims))

"""Test factor_batch/config.py — DEFAULT_EXCLUDE_CATEGORIES 变更验证."""

from __future__ import annotations

from analysis_v2.factor_batch.config import DEFAULT_EXCLUDE_CATEGORIES


class TestDefaultExcludeCategories:
    """验证 alpha101/alpha191/qlib 不被排除。"""

    def test_alpha101_not_excluded(self):
        """alpha101 不应在 DEFAULT_EXCLUDE_CATEGORIES 中。"""
        assert "alpha101" not in DEFAULT_EXCLUDE_CATEGORIES, (
            "alpha101 已被排除！factor_batch 不会计算 alpha101 因子。"
        )

    def test_alpha191_not_excluded(self):
        """alpha191 不应在 DEFAULT_EXCLUDE_CATEGORIES 中。"""
        assert "alpha191" not in DEFAULT_EXCLUDE_CATEGORIES, (
            "alpha191 已被排除！factor_batch 不会计算 alpha191 因子。"
        )

    def test_qlib_not_excluded(self):
        """qlib 不应在 DEFAULT_EXCLUDE_CATEGORIES 中。"""
        assert "qlib" not in DEFAULT_EXCLUDE_CATEGORIES, (
            "qlib 已被排除！factor_batch 不会计算 qlib 因子。"
        )

    def test_ai_gen_still_excluded(self):
        """ai_gen 仍应在排除列表中。"""
        assert "ai_gen" in DEFAULT_EXCLUDE_CATEGORIES

    def test_champion_still_excluded(self):
        """champion 仍应在排除列表中。"""
        assert "champion" in DEFAULT_EXCLUDE_CATEGORIES

    def test_intraday_still_excluded(self):
        """intraday 仍应在排除列表中。"""
        assert "intraday" in DEFAULT_EXCLUDE_CATEGORIES

    def test_is_tuple(self):
        assert isinstance(DEFAULT_EXCLUDE_CATEGORIES, tuple)

    def test_only_three_excluded(self):
        """确保只有预期的 3 个类别被排除。"""
        assert len(DEFAULT_EXCLUDE_CATEGORIES) == 3, (
            f"期望 3 个排除类别, 实际 {len(DEFAULT_EXCLUDE_CATEGORIES)}: {DEFAULT_EXCLUDE_CATEGORIES}"
        )

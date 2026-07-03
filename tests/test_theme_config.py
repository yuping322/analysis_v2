"""Tests for ThemeRegistry — topic configuration and basket resolution."""

from __future__ import annotations

from analysis_v2.core.theme_config import Theme, ThemeRegistry


class TestThemeRegistry:
    def test_theme_registry(self) -> None:
        registry = ThemeRegistry()
        n_before = len(registry.list_themes())
        t = Theme(name="test_theme", symbols=["000001.XSHE", "000002.XSHE"], description="test")
        registry.register_theme(t)
        assert "test_theme" in registry.list_themes()
        assert registry.get_basket("test_theme") == ["000001.XSHE", "000002.XSHE"]
        registry._themes.pop("test_theme", None)
        assert len(registry.list_themes()) == n_before

    def test_get_basket(self) -> None:
        registry = ThemeRegistry()
        basket = registry.get_basket("AI_基础设施")
        assert isinstance(basket, list)
        if basket:
            assert ".XSHE" in basket[0] or ".XSHG" in basket[0]

    def test_resolve_theme(self) -> None:
        registry = ThemeRegistry()
        themes = registry.resolve_theme("000001.XSHE")
        assert isinstance(themes, list)

    def test_default_themes_exist(self) -> None:
        registry = ThemeRegistry()
        themes = registry.list_themes()
        assert len(themes) > 0
        known = {"AI_基础设施", "电力瓶颈", "半导体国产替代"}
        assert known.intersection(themes) == known


class TestTheme:
    def test_theme_dataclass(self) -> None:
        t = Theme(name="t1", symbols=["A", "B"], description="test")
        assert t.name == "t1"
        assert t.symbols == ["A", "B"]
        assert t.description == "test"
        assert t.source == "hardcoded"

    def test_empty_basket(self) -> None:
        t = Theme(name="empty", symbols=[], description="empty basket")
        assert t.symbols == []

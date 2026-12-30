"""Tests for ThemeRegistry — topic configuration and basket resolution."""

from __future__ import annotations

import json

import pytest

from analysis_v2.core.theme_config import Theme, ThemeRegistry


@pytest.fixture(autouse=True)
def theme_definitions(tmp_path, monkeypatch):
    """Exercise both directions of the JSON loader without global registry leakage."""
    from analysis_v2.core import theme_config
    from analysis_v2.data import theme_provider

    definitions = [
        {"name": "AI_基础设施", "symbols": ["000001.XSHE", "600001.XSHG"]},
        {"name": "电力瓶颈", "symbols": ["600002.XSHG"]},
        {"name": "半导体国产替代", "symbols": ["000001.XSHE", "600003.XSHG"]},
    ]
    (tmp_path / "theme_definitions.json").write_text(
        json.dumps(definitions), encoding="utf-8"
    )
    monkeypatch.setattr(theme_provider, "THEME_DATA_DIR", tmp_path)
    monkeypatch.setattr(theme_provider.ThemeLocalProvider, "_instance", None)
    monkeypatch.setattr(theme_config, "_theme_provider", None)
    monkeypatch.setattr(ThemeRegistry, "_instance", None)


class TestThemeRegistry:
    def test_theme_registry(self) -> None:
        registry = ThemeRegistry()
        t = Theme(
            name="test_theme",
            symbols=["000001.XSHE", "000002.XSHE"],
            description="test",
        )
        registry.register_theme(t)
        assert "test_theme" in registry.list_themes()
        assert registry.get_basket("test_theme") == ["000001.XSHE", "000002.XSHE"]

    def test_get_basket(self) -> None:
        registry = ThemeRegistry()
        basket = registry.get_basket("AI_基础设施")
        assert isinstance(basket, list)
        assert basket == ["000001.XSHE", "600001.XSHG"]

    def test_resolve_theme(self) -> None:
        registry = ThemeRegistry()
        themes = registry.resolve_theme("000001.XSHE")
        assert isinstance(themes, list)
        assert set(themes) == {"AI_基础设施", "半导体国产替代"}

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
        assert t.source == "json_file"

    def test_empty_basket(self) -> None:
        t = Theme(name="empty", symbols=[], description="empty basket")
        assert t.symbols == []

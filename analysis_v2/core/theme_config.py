"""主题配置注册表 — 主题定义、股票篮子和规则引擎。

ThemeRegistry 委托数据层 ThemeLocalProvider 作为数据源。
ThemeLocalProvider 从 parquet 缓存 + JSON 文件加载主题定义。

用法:
    from analysis_v2.core.theme_config import ThemeRegistry

    # 获取主题篮子
    basket = ThemeRegistry().get_basket("AI_基础设施")

    # 查询股票所属主题
    themes = ThemeRegistry().resolve_theme("000977.XSHE")  # 浪潮信息
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from .config import THEME_DATA_DIR

logger = logging.getLogger(__name__)


@dataclass
class Theme:
    """主题定义"""
    name: str
    symbols: list[str]
    description: str
    keywords: list[str] = field(default_factory=list)
    source: str = "json_file"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "symbols": self.symbols,
            "description": self.description,
            "keywords": self.keywords,
            "source": self.source,
        }


_theme_provider: object | None = None


def _get_provider():
    """延迟获取 ThemeLocalProvider（避免循环导入）"""
    global _theme_provider
    if _theme_provider is None:
        from ..data.theme_provider import ThemeLocalProvider
        _theme_provider = ThemeLocalProvider()
    return _theme_provider


class ThemeRegistry:
    """主题注册表（单例）— 委托 ThemeLocalProvider 管理主题→股票篮子的映射"""

    _instance: ClassVar[ThemeRegistry | None] = None

    def __new__(cls) -> ThemeRegistry:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        # Delegate to data-layer ThemeLocalProvider for theme data
        # ThemeRegistry layer handles keyword rules + cache
        self._cache: dict[str, Theme] = {}
        # symbol → [theme_name, ...] 反向索引
        self._symbol_to_themes: dict[str, list[str]] = {}
        self._resolve_by_rule_available: bool | None = None
        self._load()

    def _load(self) -> None:
        """从 ThemeLocalProvider 加载全部主题"""
        provider = _get_provider()
        for entry in provider.get_themes():
            theme = Theme(
                name=entry["name"],
                symbols=entry["symbols"],
                description=entry.get("description", ""),
                keywords=entry.get("keywords", []),
                source=entry.get("source", "json_file"),
            )
            self._register(theme)

    def _register(self, theme: Theme) -> None:
        """内部注册主题（同名覆盖）"""
        self._cache[theme.name] = theme
        for sym in theme.symbols:
            existing = self._symbol_to_themes.setdefault(sym, [])
            if theme.name not in existing:
                existing.append(theme.name)

    def register_theme(self, theme: Theme) -> None:
        """公开注册主题接口"""
        self._register(theme)

    def get_basket(self, theme_name: str) -> list[str]:
        """获取主题股列表。主题不存在时返回空列表。"""
        theme = self._cache.get(theme_name)
        if theme is None:
            return []
        return list(theme.symbols)

    def resolve_theme(self, symbol: str) -> list[str]:
        """返回 symbol 所属的主题列表。

        优先从反向索引查找，如果未命中则通过规则引擎（keyword + industry）匹配。
        """
        themes = self._symbol_to_themes.get(symbol, [])
        if not themes:
            themes = self._resolve_by_rule(symbol)
        return list(dict.fromkeys(themes))  # deduplicate

    def has_symbol(self, symbol: str) -> bool:
        """检查 symbol 是否已在已注册主题中（不触发数据源）"""
        return symbol in self._symbol_to_themes

    def _resolve_by_rule(self, symbol: str) -> list[str]:
        """规则引擎解析：通过 keyword 和行业分类匹配主题"""
        if not self._is_data_source_available():
            return []

        matched = []
        try:
            from ..data.abstract_data_source import DataSourceContext
            ds = DataSourceContext.get_data_source()
            industry = ds.get_industry_classification(symbol)
            industry_name = (industry or "").lower() if industry else ""
            stock_name = (
                ds.get_stock_name(symbol).lower()
                if hasattr(ds, "get_stock_name")
                else ""
            )
        except Exception:
            return []

        for theme_name, theme in self._cache.items():
            for kw in theme.keywords:
                if kw.lower() in industry_name or kw.lower() in stock_name:
                    matched.append(theme_name)
                    break

        if matched:
            self._symbol_to_themes.setdefault(symbol, []).extend(matched)
        return matched

    def _is_data_source_available(self) -> bool:
        if self._resolve_by_rule_available is None:
            try:
                from ..data.abstract_data_source import DataSourceContext
                _ = DataSourceContext.get_data_source()
                self._resolve_by_rule_available = hasattr(_, "get_industry_classification")
            except Exception:
                self._resolve_by_rule_available = False
        return bool(self._resolve_by_rule_available)

    def list_themes(self) -> list[str]:
        """列出所有已注册主题名"""
        return list(self._cache.keys())

    def get_theme(self, theme_name: str) -> Theme | None:
        """获取主题对象"""
        return self._cache.get(theme_name)

    def get_symbols_for_theme(self, theme_name: str) -> list[str]:
        """获取主题下的所有 stock symbols（等价于 get_basket）"""
        return self.get_basket(theme_name)

    def get_themes_for_symbol(self, symbol: str) -> list[str]:
        """获取 symbol 所属的所有主题（等价于 resolve_theme）"""
        return self.resolve_theme(symbol)

    def to_dict(self) -> dict[str, dict]:
        """导出全部主题为序列化字典"""
        return {name: theme.to_dict() for name, theme in self._cache.items()}

    def __len__(self) -> int:
        return len(self._cache)

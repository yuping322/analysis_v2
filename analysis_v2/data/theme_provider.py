"""主题本地数据提供者 — 从 parquet 缓存 + JSON 文件加载主题定义。

实现 ThemeMixin 接口，作为 AutoDataSource 的 theme_local 源。
数据来源：
  data_cache/themes/themes.parquet（缓存）→ theme_definitions.json（原始定义）
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from ..core.config import THEME_DATA_DIR

logger = logging.getLogger(__name__)


def _is_valid_symbols(symbols: str | list | None) -> list[str]:
    """Parse and validate symbol string/list - handles NaN, empty, etc."""
    if symbols is None:
        return []
    if isinstance(symbols, list):
        return [s for s in symbols if s and str(s).strip() and str(s).lower() != 'nan']
    if isinstance(symbols, str):
        parts = symbols.split(',')
        return [s for s in parts if s and s.strip() and s.lower() != 'nan']
    return []


class ThemeLocalProvider:
    """主题本地提供者 — 从 parquet 缓存 + JSON 文件缓存加载主题定义。

    提供方法:
        get_themes()        -> list[dict]
        get_theme_baskets() -> dict[str, list[str]]
        resolve_symbol_themes(symbol) -> list[str]
    """

    _instance: ClassVar[ThemeLocalProvider | None] = None
    _themes: list[dict] | None = None
    _baskets: dict[str, list[str]] | None = None
    _symbol_to_themes: dict[str, list[str]] | None = None

    def __new__(cls) -> ThemeLocalProvider:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._themes is not None:
            return
        self._load()

    def _load(self) -> None:
        """从 parquet 缓存 + JSON 文件加载所有主题"""
        themes: list[dict] = []
        baskets: dict[str, list[str]] = {}
        symbol_to_themes: dict[str, list[str]] = {}
        skipped_empty = 0

        # 1. 优先从 parquet 缓存加载（比 JSON 解析快 10x）
        parquet_file = THEME_DATA_DIR / "themes.parquet"
        if parquet_file.exists():
            try:
                import pandas as pd
                df = pd.read_parquet(parquet_file)
                for _, row in df.iterrows():
                    name = row["name"]
                    symbols_str = row.get("symbols", "")
                    symbols = _is_valid_symbols(symbols_str)
                    if len(symbols) == 0:
                        skipped_empty += 1
                        logger.debug("Skipping theme '%s' with zero valid symbols", name)
                        continue
                    entry = {
                        "name": name,
                        "symbols": symbols,
                        "description": row.get("description", ""),
                        "keywords": (row.get("keywords", "").split(",")
                                     if row.get("keywords", "") and row["keywords"] != "nan"
                                     else []),
                        "source": row.get("source", "cache"),
                    }
                    themes.append(entry)
                    baskets[name] = list(symbols)
                    for sym in symbols:
                        symbol_to_themes.setdefault(sym, []).append(name)
                self._themes = themes
                self._baskets = baskets
                self._symbol_to_themes = symbol_to_themes
                logger.info(
                    "ThemeLocalProvider: %d themes (%d skipped empty) from parquet cache (%d unique symbols)",
                    len(themes), skipped_empty, len(symbol_to_themes),
                )
                return
            except Exception as e:
                logger.warning("Failed to load themes from parquet: %s", e)

        # 2. 从 JSON 文件加载（无缓存时）
        theme_file = THEME_DATA_DIR / "theme_definitions.json"
        if theme_file.exists():
            try:
                with open(theme_file) as f:
                    json_themes = json.load(f)
                for item in json_themes:
                    raw_symbols = item.get("symbols", [])
                    symbols = _is_valid_symbols(raw_symbols)
                    if len(symbols) == 0:
                        skipped_empty += 1
                        logger.debug(
                            "Skipping theme '%s' from JSON with zero valid symbols",
                            item.get("name", "UNKNOWN"),
                        )
                        continue
                    name = item["name"]
                    entry = {
                        "name": name,
                        "symbols": symbols,
                        "description": item.get("description", ""),
                        "keywords": item.get("keywords", []),
                        "source": item.get("source", "json_file"),
                    }
                    themes.append(entry)
                    baskets[name] = list(symbols)
                    for sym in symbols:
                        symbol_to_themes.setdefault(sym, []).append(name)
            except Exception as e:
                logger.warning("Failed to load theme definitions: %s", e)
        else:
            logger.info("theme_definitions.json not found at %s", theme_file)

        self._themes = themes
        self._baskets = baskets
        self._symbol_to_themes = symbol_to_themes

        # 3. 写入 parquet 缓存供下次加速
        if theme_file.exists():
            try:
                import pandas as pd
                rows = []
                for t in themes:
                    rows.append({
                        "name": t["name"],
                        "symbols": ",".join(t.get("symbols", [])),
                        "description": t.get("description", ""),
                        "keywords": ",".join(t.get("keywords", [])),
                        "source": t.get("source", "json_file"),
                    })
                if not rows:
                    return
                df = pd.DataFrame(rows)
                parquet_file.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(parquet_file, index=False)
                logger.info("ThemeLocalProvider: cached %d themes to parquet", len(themes))
            except Exception as e:
                logger.warning("Failed to write themes parquet cache: %s", e)

        logger.info(
            "ThemeLocalProvider: loaded %d themes, %d unique symbols",
            len(themes), len(symbol_to_themes),
        )

    def get_themes(self) -> list[dict]:
        """获取全部主题定义列表"""
        if self._themes is None:
            self._load()
        return list(self._themes) if self._themes else []

    def get_theme_baskets(self) -> dict[str, list[str]]:
        """获取所有主题篮子映射"""
        if self._baskets is None:
            self._load()
        return dict(self._baskets) if self._baskets else {}

    def resolve_symbol_themes(self, symbol: str) -> list[str]:
        """获取股票所属的所有主题"""
        if self._symbol_to_themes is None:
            self._load()
        result = (self._symbol_to_themes or {}).get(symbol, [])
        return list(result)

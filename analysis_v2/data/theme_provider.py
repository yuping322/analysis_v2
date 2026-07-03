"""主题本地数据提供者 — 从本地缓存和硬编码主题源加载主题定义。

实现 ThemeMixin 接口，作为 AutoDataSource 的 theme_local 源。
数据来源：
  1. _DEFAULT_THEMES（约 5 个硬编码初始主题）
  2. data_cache/themes/theme_definitions.json（行业映射 + 概念主题，~129 个）
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from ..core.config import THEME_DATA_DIR

logger = logging.getLogger(__name__)

# ── 硬编码初始主题 ───────────────────────────────────────────────
_DEFAULT_THEMES: dict[str, dict] = {
    "AI_基础设施": {
        "symbols": [
            "000977.XSHE", "603019.XSHG", "000938.XSHE", "300308.XSHE",
            "300394.XSHE", "300502.XSHE", "688041.XSHG", "002229.XSHE",
            "603662.XSHG", "600839.XSHG", "002415.XSHE", "688256.XSHG",
            "688111.XSHG",
        ],
        "keywords": ["AI", "人工智能", "算力", "服务器", "GPU", "大模型"],
        "description": "AI基础设施：算力芯片、服务器、光模块、IDC",
    },
    "电力瓶颈": {
        "symbols": [
            "600900.XSHG", "601985.XSHG", "600905.XSHG", "601615.XSHG",
            "300274.XSHE", "600406.XSHG", "601567.XSHG", "603606.XSHG",
            "300763.XSHE", "688599.XSHG", "601012.XSHG", "002459.XSHE",
        ],
        "keywords": ["电力", "新能源", "光伏", "风电", "核电", "电网"],
        "description": "电力瓶颈：发电、电网设备、新能源运营商",
    },
    "半导体国产替代": {
        "symbols": [
            "688981.XSHG", "603501.XSHG", "002371.XSHE", "688012.XSHG",
            "300661.XSHE", "688008.XSHG", "600703.XSHG", "002049.XSHE",
            "300782.XSHE", "688072.XSHG", "300604.XSHE", "688126.XSHG",
        ],
        "keywords": ["半导体", "芯片", "集成电路", "晶圆", "封测", "光刻"],
        "description": "半导体国产替代：芯片设计、制造、设备、材料",
    },
    "新能源汽车": {
        "symbols": [
            "002594.XSHE", "300750.XSHE", "601238.XSHG", "000625.XSHE",
            "002074.XSHE", "300014.XSHE", "002460.XSHE", "002466.XSHE",
            "600104.XSHG", "601689.XSHG", "002920.XSHE", "300124.XSHE",
        ],
        "keywords": ["新能源汽车", "新能源车", "电动车", "锂电", "动力电池", "智能驾驶"],
        "description": "新能源汽车：整车、电池、锂矿、零部件",
    },
    "中特估/高股息": {
        "symbols": [
            "601857.XSHG", "601088.XSHG", "600900.XSHG", "601288.XSHG",
            "601398.XSHG", "601939.XSHG", "601328.XSHG", "601988.XSHG",
            "600941.XSHG", "601728.XSHG", "600028.XSHG", "601668.XSHG",
        ],
        "keywords": ["中特估", "高股息", "央企", "国企改革", "红利"],
        "description": "中特估/高股息：央企龙头、高分红、低估值",
    },
}


class ThemeLocalProvider:
    """主题本地提供者 — 从本地缓存文件 + 硬编码加载主题定义。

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
        """从硬编码 + JSON 文件加载所有主题"""
        themes: list[dict] = []
        baskets: dict[str, list[str]] = {}
        symbol_to_themes: dict[str, list[str]] = {}

        # 1. 加载硬编码主题
        for name, data in _DEFAULT_THEMES.items():
            entry = {
                "name": name,
                "symbols": data["symbols"],
                "description": data["description"],
                "keywords": data.get("keywords", []),
                "source": "hardcoded",
            }
            themes.append(entry)
            baskets[name] = list(data["symbols"])
            for sym in data["symbols"]:
                symbol_to_themes.setdefault(sym, []).append(name)

        # 2. 从 JSON 文件加载
        theme_file = THEME_DATA_DIR / "theme_definitions.json"
        if theme_file.exists():
            try:
                with open(theme_file) as f:
                    json_themes = json.load(f)
                for item in json_themes:
                    symbols = item.get("symbols", [])
                    if not symbols:
                        continue
                    name = item["name"]
                    if name in baskets:
                        # 已有硬编码定义，合并缺失的标的
                        existing = baskets[name]
                        for s in symbols:
                            if s not in existing:
                                existing.append(s)
                                symbol_to_themes.setdefault(s, []).append(name)
                        continue  # 跳过重复添加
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
            logger.info("theme_definitions.json not found at %s (will use only hardcoded themes)", theme_file)

        self._themes = themes
        self._baskets = baskets
        self._symbol_to_themes = symbol_to_themes

        logger.info(
            "ThemeLocalProvider: loaded %d themes, %d unique symbols",
            len(themes),
            len(symbol_to_themes),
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

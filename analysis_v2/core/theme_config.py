"""主题配置注册表 — 主题定义、股票篮子和规则引擎。

提供 Theme 数据类、ThemeRegistry 注册表（单例），以及从硬编码初始主题
和规则引擎中解析股票主题归属的能力。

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


# ── 硬编码初始主题 ───────────────────────────────────────────────
# 每个主题包含 10~20 只标的，通过行业 + 关键词规则定义。
# 后续可通过 theme_definitions.json 扩展。

_DEFAULT_THEMES: dict[str, dict] = {
    "AI_基础设施": {
        "symbols": [
            "000977.XSHE",  # 浪潮信息
            "603019.XSHG",  # 中科曙光
            "000938.XSHE",  # 紫光股份
            "300308.XSHE",  # 中际旭创
            "300394.XSHE",  # 天孚通信
            "300502.XSHE",  # 新易盛
            "688041.XSHG",  # 海光信息
            "002229.XSHE",  # 鸿博股份
            "603662.XSHG",  # 恒润股份
            "600839.XSHG",  # 四川长虹
            "002415.XSHE",  # 海康威视
            "688256.XSHG",  # 寒武纪
            "688111.XSHG",  # 金山办公
        ],
        "keywords": ["AI", "人工智能", "算力", "服务器", "GPU", "大模型"],
        "description": "AI基础设施：算力芯片、服务器、光模块、IDC",
    },
    "电力瓶颈": {
        "symbols": [
            "600900.XSHG",  # 长江电力
            "601985.XSHG",  # 中国核电
            "600905.XSHG",  # 三峡能源
            "601615.XSHG",  # 明阳智能
            "300274.XSHE",  # 阳光电源
            "600406.XSHG",  # 国电南瑞
            "601567.XSHG",  # 三星医疗
            "603606.XSHG",  # 东方电缆
            "300763.XSHE",  # 锦浪科技
            "688599.XSHG",  # 天合光能
            "601012.XSHG",  # 隆基绿能
            "002459.XSHE",  # 晶澳科技
        ],
        "keywords": ["电力", "新能源", "光伏", "风电", "核电", "电网"],
        "description": "电力瓶颈：发电、电网设备、新能源运营商",
    },
    "半导体国产替代": {
        "symbols": [
            "688981.XSHG",  # 中芯国际
            "603501.XSHG",  # 韦尔股份
            "002371.XSHE",  # 北方华创
            "688012.XSHG",  # 中微公司
            "300661.XSHE",  # 圣邦股份
            "688008.XSHG",  # 澜起科技
            "600703.XSHG",  # 三安光电
            "002049.XSHE",  # 紫光国微
            "300782.XSHE",  # 卓胜微
            "688072.XSHG",  # 拓荆科技
            "300604.XSHE",  # 长川科技
            "688126.XSHG",  # 沪硅产业
        ],
        "keywords": ["半导体", "芯片", "集成电路", "晶圆", "封测", "光刻"],
        "description": "半导体国产替代：芯片设计、制造、设备、材料",
    },
    "新能源汽车": {
        "symbols": [
            "002594.XSHE",  # 比亚迪
            "300750.XSHE",  # 宁德时代
            "601238.XSHG",  # 广汽集团
            "000625.XSHE",  # 长安汽车
            "002074.XSHE",  # 国轩高科
            "300014.XSHE",  # 亿纬锂能
            "002460.XSHE",  # 赣锋锂业
            "002466.XSHE",  # 天齐锂业
            "600104.XSHG",  # 上汽集团
            "601689.XSHG",  # 拓普集团
            "002920.XSHE",  # 德赛西威
            "300124.XSHE",  # 汇川技术
        ],
        "keywords": ["新能源汽车", "新能源车", "电动车", "锂电", "动力电池", "智能驾驶"],
        "description": "新能源汽车：整车、电池、锂矿、零部件",
    },
    "中特估/高股息": {
        "symbols": [
            "601857.XSHG",  # 中国石油
            "601088.XSHG",  # 中国神华
            "600900.XSHG",  # 长江电力
            "601288.XSHG",  # 农业银行
            "601398.XSHG",  # 工商银行
            "601939.XSHG",  # 建设银行
            "601328.XSHG",  # 交通银行
            "601988.XSHG",  # 中国银行
            "600941.XSHG",  # 中国移动
            "601728.XSHG",  # 中国电信
            "600028.XSHG",  # 中国石化
            "601668.XSHG",  # 中国建筑
        ],
        "keywords": ["中特估", "高股息", "央企", "国企改革", "红利"],
        "description": "中特估/高股息：央企龙头、高分红、低估值",
    },
}


@dataclass
class Theme:
    """主题定义"""
    name: str
    symbols: list[str]
    description: str
    keywords: list[str] = field(default_factory=list)
    source: str = "hardcoded"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "symbols": self.symbols,
            "description": self.description,
            "keywords": self.keywords,
            "source": self.source,
        }


class ThemeRegistry:
    """主题注册表（单例）— 管理主题→股票篮子的映射"""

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
        self._themes: dict[str, Theme] = {}
        # symbol → [theme_name, ...] 反向索引
        self._symbol_to_themes: dict[str, list[str]] = {}
        # 规则引擎：keyword → [symbol_pattern, ...]
        self._keyword_rules: list[tuple[str, list[str]]] = []
        self._load_from_disk()
        self._load_defaults()

    def _load_defaults(self) -> None:
        """加载硬编码初始主题"""
        for name, data in _DEFAULT_THEMES.items():
            theme = Theme(
                name=name,
                symbols=data["symbols"],
                description=data["description"],
                keywords=data.get("keywords", []),
                source="hardcoded",
            )
            self._register(theme)

    def _load_from_disk(self) -> None:
        """从 JSON 文件加载自定义主题"""
        theme_file = THEME_DATA_DIR / "theme_definitions.json"
        skipped = 0
        if theme_file.exists():
            try:
                with open(theme_file) as f:
                    data = json.load(f)
                for item in data:
                    symbols = item.get("symbols", [])
                    if not symbols:
                        # 空篮子主题：可能是数据源未加载或概念股映射缺失
                        # 如果来源是 concept_list，说明概念数据源未返回有效成分股
                        if item["name"] not in _DEFAULT_THEMES:
                            skipped += 1
                            src = item.get("source", "unknown")
                            logger.warning("跳过空篮子主题 [%s] (source=%s) — 需数据源补充概念股映射", item["name"], src)
                        continue
                    theme = Theme(
                        name=item["name"],
                        symbols=symbols,
                        description=item.get("description", ""),
                        keywords=item.get("keywords", []),
                        source=item.get("source", "json_file"),
                    )
                    self._register(theme)
            except Exception as e:
                logger.warning("Failed to load theme definitions from %s: %s", theme_file, e)
        if skipped:
            logger.info("跳过 %d 个空篮子主题（需数据源填充）", skipped)

    def _register(self, theme: Theme) -> None:
        """内部注册主题（无去重检查，同名覆盖）"""
        self._themes[theme.name] = theme
        for sym in theme.symbols:
            existing = self._symbol_to_themes.setdefault(sym, [])
            if theme.name not in existing:
                existing.append(theme.name)

    def register_theme(self, theme: Theme) -> None:
        """公开注册主题接口"""
        self._register(theme)

    def get_basket(self, theme_name: str) -> list[str]:
        """获取主题股列表。主题不存在时返回空列表。"""
        theme = self._themes.get(theme_name)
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
        """检查 symbol 是否已在硬编码/已注册主题中（不触发数据源）。

        与 resolve_theme 不同，此方法仅检查反向索引，不会触发
        规则引擎或数据源初始化。
        """
        return symbol in self._symbol_to_themes

    _resolve_by_rule_available: bool | None = None

    def _resolve_by_rule(self, symbol: str) -> list[str]:
        """规则引擎解析：通过 keyword 和行业分类匹配主题
        DataSource init is cached module-wide to avoid repeated 10+ second delays.
        """
        # Only try DataSource initialization once (module-level cache)
        if ThemeRegistry._resolve_by_rule_available is None:
            try:
                from ..data.abstract_data_source import DataSourceContext
                _ = DataSourceContext.get_data_source()
                ThemeRegistry._resolve_by_rule_available = hasattr(_, "get_industry_classification")
            except Exception:
                ThemeRegistry._resolve_by_rule_available = False

        if not ThemeRegistry._resolve_by_rule_available:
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

        for theme_name, theme in self._themes.items():
            for kw in theme.keywords:
                if kw.lower() in industry_name or kw.lower() in stock_name:
                    matched.append(theme_name)
                    break

        # 缓存结果
        if matched:
            self._symbol_to_themes.setdefault(symbol, []).extend(matched)
        return matched

    def list_themes(self) -> list[str]:
        """列出所有已注册主题名"""
        return list(self._themes.keys())

    def get_theme(self, theme_name: str) -> Theme | None:
        """获取主题对象"""
        return self._themes.get(theme_name)

    def get_symbols_for_theme(self, theme_name: str) -> list[str]:
        """获取主题下的所有 stock symbols（等价于 get_basket）"""
        return self.get_basket(theme_name)

    def get_themes_for_symbol(self, symbol: str) -> list[str]:
        """获取 symbol 所属的所有主题（等价于 resolve_theme）"""
        return self.resolve_theme(symbol)

    def to_dict(self) -> dict[str, dict]:
        """导出全部主题为序列化字典"""
        return {name: theme.to_dict() for name, theme in self._themes.items()}

    def __len__(self) -> int:
        return len(self._themes)

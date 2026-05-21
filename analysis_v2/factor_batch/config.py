"""因子分类映射、因子组注册表、默认配置"""

from __future__ import annotations

import logging

from ..core.config import LOOKBACK_DAYS

logger = logging.getLogger(__name__)



def classify_factors(
    factor_names: list[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """一次分类，复用全程。

    Parameters
    ----------
    factor_names : list[str]
        要分类的因子名称列表。

    Returns
    -------
    batch_factors : list[str]
        路径 A 因子列表（走向量化 batch）。
    file_groups : dict[str, list[str]]
        路径 B {文件组名: [因子名]}。

    Notes
    -----
    使用 is_vectorizable_factor() 自动判定路径 A，使用
    get_file_group_for_category() 自动映射文件组。
    """
    from ..factors import FactorRegistry

    batch: list[str] = []
    groups: dict[str, list[str]] = {}
    unknown_cats: set[str] = set()

    for name in factor_names:
        try:
            f = FactorRegistry.get(name)
        except ValueError:
            continue
        cat = f.category
        if not cat:
            continue

        if is_vectorizable_factor(name):
            batch.append(name)
        else:
            fg = get_file_group_for_category(cat)
            groups.setdefault(fg, []).append(name)
            if cat not in _LEGACY_MAP:
                unknown_cats.add(cat)

    other_factors = groups.get("other", [])
    if unknown_cats and len(other_factors) > 5:
        logger.warning(
            "Unknown categories %s (%d factors) — update _LEGACY_MAP in get_file_group_for_category()",
            unknown_cats,
            len(other_factors),
        )

    return batch, groups


# ── 默认值 ──
DEFAULT_LOOKBACK_DAYS = LOOKBACK_DAYS
DEFAULT_WORKERS = 1
DEFAULT_ADJUST = "qfq"
VOLUME_SCALE_FACTOR = 100

# 股票池（None = 从 all_symbols.txt 读取）
DEFAULT_SYMBOLS: list[str] | None = None

# 因子过滤
DEFAULT_EXCLUDE_CATEGORIES: tuple[str, ...] = (
    "ai_gen",
    "champion",
    "intraday",
    "qlib",
    "alpha101",
    "alpha191",
)
DEFAULT_FACTORS: list[str] | None = None

# 计算行为
DEFAULT_FORCE: bool = False
DEFAULT_MODE: str = "full"
DEFAULT_RETRIES: int = 0
DEFAULT_CHUNK_DAYS: int = 100
# Phase 2B: by_date | by_stock | auto（auto: 区间>30 交易日则 by_stock）
DEFAULT_COMPUTATION_MODE: str = "by_date"
DEFAULT_STOCK_WORKERS: int = 4

# 功能开关
DEFAULT_ISOLATE: bool = False
DEFAULT_BACKGROUND: bool = False

# ── 自动检测 ──

_LEGACY_MAP: dict[str, str] = {
    "quality": "financial",
    "growth": "financial",
    "guosheng": "financial",
    "valuation": "financial",
    "barra": "financial",
    "signal": "sentiment",
    "northbound": "sentiment",
    "news": "sentiment",
    "events": "sentiment",
    "industry": "market",
    "macro": "market",
    "risk_factors": "market",
    "qlib": "alpha",
    "alpha101": "alpha",
    "alpha191": "alpha",
    "ai_gen": "alpha",
    "champion": "alpha",
    "expression": "alpha",
    "custom": "alpha",
    "multi_factor": "other",
}


def is_vectorizable_factor(factor_name: str) -> bool:
    """自动判定因子是否可向量化（替代 BATCH_CATEGORIES）。

    规则（满足任一即可）：
    1. 因子有 batch_input_map() 声明且包含 OHLCV 输入
    2. 因子在向量引擎组的产出列表中
    """
    from ..factors import FactorRegistry
    from ..factors.base import Factor

    try:
        fac = FactorRegistry.get(factor_name)
    except (ValueError, KeyError):
        from .batch_engine import _engine_managed_factor_names

        return factor_name in _engine_managed_factor_names()

    if isinstance(fac, Factor):
        input_map = fac.batch_input_map()
        if input_map and any(src == "ohlcv" for src, _, _ in input_map.values()):
            return True

    from .batch_engine import _engine_managed_factor_names

    return factor_name in _engine_managed_factor_names()


def get_file_group_for_category(category: str) -> str:
    """自动判定 category 应归入哪个文件组（替代 CATEGORY_TO_FILE_GROUP）。

    规则：category 直接作为文件组名。特殊映射仅保留少数。
    """
    return _LEGACY_MAP.get(category, category)


def needs_backfill(factor_name: str) -> bool:
    """自动判定因子是否需要慢因子回填（替代 BACKFILL_CATEGORIES）。

    规则：因子声明了 financial 或 valuation 输入 → 需要回填。
    """
    from ..factors import FactorRegistry
    from ..factors.base import Factor

    try:
        fac = FactorRegistry.get(factor_name)
    except (ValueError, KeyError):
        return False
    if not isinstance(fac, Factor):
        return False
    input_map = fac.batch_input_map()
    if not input_map:
        return False
    slow_sources = {"financial", "valuation", "market"}
    return any(src in slow_sources for src, _, _ in input_map.values())

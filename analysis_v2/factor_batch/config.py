"""因子分类映射、因子组注册表、默认配置"""

from __future__ import annotations

import logging
import os

from ..core.config import FACTOR_CACHE_DIR, LOOKBACK_DAYS

logger = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = str(FACTOR_CACHE_DIR)


def classify_factors(
    factor_names: list[str],
) -> dict[str, list[str]]:
    """一次分类，复用全程。

    Parameters
    ----------
    factor_names : list[str]
        要分类的因子名称列表。

    Returns
    -------
    dict[str, list[str]]
        {文件组名: [因子名]}。所有因子都按文件组归类，
        不再区分 batch/individual 路径。
    """
    from ..factors import FactorRegistry

    groups: dict[str, list[str]] = {}
    unknown_cats: set[str] = set()

    for name in factor_names:
        meta = FactorRegistry.get_meta(name)
        if meta is None:
            continue

        # 横截面变换因子由 _phase_cross_sectional 处理，跳过常规计算路径
        if meta["cross_sectional"]:
            continue

        cat = meta["category"]
        if not cat:
            continue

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

    return groups


# ── 默认值 ──
DEFAULT_LOOKBACK_DAYS = LOOKBACK_DAYS
DEFAULT_WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2))
DEFAULT_FACTOR_WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2))
DEFAULT_ADJUST = "qfq"
VOLUME_SCALE_FACTOR = 100

# 股票池（None = 从 all_symbols.txt 读取）
DEFAULT_SYMBOLS: list[str] | None = None

# 因子过滤
DEFAULT_EXCLUDE_CATEGORIES: tuple[str, ...] = (
    "ai_gen",
    "champion",
    "intraday",
)
DEFAULT_FACTORS: list[str] | None = None

# 计算行为
DEFAULT_MODE: str = "full"
DEFAULT_RETRIES: int = 0
DEFAULT_CHUNK_DAYS: int = 100

# 因子分批：将同一文件组的因子拆成多批计算，降低峰值内存（对 market 组尤其重要）
DEFAULT_FACTOR_BATCH_SIZE: int = 15
# 功能开关
DEFAULT_ISOLATE: bool = False
DEFAULT_BACKGROUND: bool = False

# ── 自动检测 ──

# 路径 A: 可向量化的 category（batch 批量计算）
BATCH_CATEGORIES: set[str] = {
    "technical",
    "momentum",
    "volatility",
    "return_derived",
    "talib",
    "gs_quant",
    "chip",
    "smart_money",
    "news",  # 2026-07-24: news 因子均有 compute_batch 实现，按行业/概念聚合后批量回填到 symbol 面板
}

# 自动回填: 慢变因子分类（季报/年报驱动）
BACKFILL_CATEGORIES: set[str] = {
    "financial",
    "quality",
    "growth",
    "guosheng",
    "defense_quality",
    "cgo",
}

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
    "industry": "industry",
    "macro": "macro",
    "risk_factors": "risk_factors",
    "qlib": "alpha",
    "alpha101": "alpha",
    "alpha191": "alpha",
    "ai_gen": "alpha",
    "champion": "alpha",
    "expression": "alpha",
    "custom": "alpha",
    "multi_factor": "alpha",
}


def is_vectorizable_factor(factor_name: str) -> bool:
    """自动判定因子是否可向量化（替代 BATCH_CATEGORIES）。

    规则：根据因子的 category 判定。
    """
    from ..factors import FactorRegistry

    meta = FactorRegistry.get_meta(factor_name)
    if meta is None:
        return False
    return meta["category"] in BATCH_CATEGORIES


def get_file_group_for_category(category: str) -> str:
    """自动判定 category 应归入哪个文件组（替代 CATEGORY_TO_FILE_GROUP）。

    规则：category 直接作为文件组名。特殊映射仅保留少数。
    """
    return _LEGACY_MAP.get(category, category)


def needs_backfill(factor_name: str) -> bool:
    """自动判定因子是否需要慢因子回填（替代 BACKFILL_CATEGORIES）。

    规则：根据因子的 category 判定。
    """
    from ..factors import FactorRegistry

    meta = FactorRegistry.get_meta(factor_name)
    if meta is None:
        return False
    return meta["category"] in BACKFILL_CATEGORIES

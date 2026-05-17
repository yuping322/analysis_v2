"""因子分类映射、因子组注册表、默认配置"""

from __future__ import annotations

import logging

from ..core.config import LOOKBACK_DAYS, MAX_WORKERS
from ..factors import FactorRegistry

logger = logging.getLogger(__name__)

# ── 路径 A: 向量化 (纯 OHLCV 派生) 的 category ──
BATCH_CATEGORIES: set[str] = {
    "technical",
    "momentum",
    "volatility",
    "return_derived",
    "talib",
    "gs_quant",
}

# ── 路径 B: category → 文件组映射 ──
CATEGORY_TO_FILE_GROUP: dict[str, str] = {
    # financial: 基本面
    "financial": "financial",
    "quality": "financial",
    "growth": "financial",
    "guosheng": "financial",
    "valuation": "financial",
    "barra": "financial",
    # sentiment: 情绪/事件
    "sentiment": "sentiment",
    "signal": "sentiment",
    "northbound": "sentiment",
    "news": "sentiment",
    "events": "sentiment",
    # market: 市场环境
    "industry": "market",
    "macro": "market",
    "risk_factors": "market",
    # alpha: 量化/衍生
    "qlib": "alpha",
    "alpha101": "alpha",
    "alpha191": "alpha",
    "ai_gen": "alpha",
    "champion": "alpha",
    "expression": "alpha",
    "custom": "alpha",
    # 其他映射
    "multi_factor": "other",
}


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
    未被 BATCH_CATEGORIES 或 CATEGORY_TO_FILE_GROUP 覆盖的 category
    会落入 "other" 文件组，并触发 warning 日志。
    """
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

        if cat in BATCH_CATEGORIES:
            batch.append(name)
        else:
            fg = CATEGORY_TO_FILE_GROUP.get(cat, "other")
            groups.setdefault(fg, []).append(name)
            if fg == "other" and cat not in CATEGORY_TO_FILE_GROUP:
                unknown_cats.add(cat)

    other_factors = groups.get("other", [])
    if unknown_cats and len(other_factors) > 5:
        logger.warning(
            "Unknown categories %s (%d factors) in 'other' — update CATEGORY_TO_FILE_GROUP",
            unknown_cats,
            len(other_factors),
        )

    return batch, groups


# ── 自动回填: 慢变因子分类（季报/年报驱动，发布前需回填）──
# 这些分类全部映射到 CATEGORY_TO_FILE_GROUP 的 "financial" 文件组
# 管线末尾自动执行跨日期值传播（ffill + bfill）
BACKFILL_CATEGORIES: set[str] = {
    "financial",  # 纯财报: ROE, ROA, EPS, 资产负债, 现金流等  (~122 因子)
    "quality",    # 财报衍生: ACCA, DSRI, GMI, 周转率, 质量打分等 (~73 因子)
    "growth",     # 财报同比: 营收/利润增长率 (~5 因子)
    "guosheng",   # 国盛金工: yoy_bps, yoy_eps, yoy_roe, 杠杆等 (~59 因子, 含 ~13 日频)
    "barra",      # Barra 风险: earnings_yield, book_to_price 等 (~15 因子, 含 ~10 日频)
}

# ── 默认值 ──
DEFAULT_LOOKBACK_DAYS = LOOKBACK_DAYS
DEFAULT_WORKERS = 1
DEFAULT_ADJUST = "qfq"
VOLUME_SCALE_FACTOR = 100

# 股票池（None = 从 all_symbols.txt 读取）
DEFAULT_SYMBOLS: list[str] | None = None

# 因子过滤
DEFAULT_EXCLUDE_CATEGORIES: tuple[str, ...] = ("intraday","ai_gen","champion","expression","custom","qlib","alpha101","alpha191","northbound")
DEFAULT_FACTORS: list[str] | None = None

# 计算行为
DEFAULT_FORCE: bool = False
DEFAULT_RETRIES: int = 0

# 功能开关
DEFAULT_ISOLATE: bool = False
DEFAULT_BACKGROUND: bool = False

"""注册商业源因子别名 — 将商业名映射到已有的我方因子名

这些别名使得 FactorRegistry 能通过商业名查找我方因子，
无需修改每个因子的定义文件。

用法: 在 pipeline 启动时 import 本文件即可触发注册。
"""
import logging

logger = logging.getLogger(__name__)

# 商业名 → 我方因子名映射
# 用于 FactorRegistry 别名（individual 路径）
# 注意: batch 路径的别名在 computer.py 的 _ALIAS_MAP 中定义
COMMERCIAL_ALIASES = {
    # ── Barra / Style 因子 ──
    "book_to_price_ratio": "book_to_price",
    "earnings_to_price_ratio": "earnings_yield",
    "book_leverage": "leverage",
    "market_leverage": "MLEV",
    "equity_to_asset_ratio": "equity_ratio",
    "daily_standard_deviation": "historical_sigma",
    "debt_to_assets": "debt_to_asset_ratio",

    # ── 成长类因子 ──
    "net_profit_growth_rate": "earnings_growth",
    "operating_revenue_growth_rate": "revenue_growth",
    "sales_growth": "revenue_growth",
    "np_parent_company_owners_growth_rate": "np_parent_growth",

    # ── TA-Lib 因子 ──
    "MFI14": "talib_MFI_14",

    # ── 未对齐的 batch 别名（仅用于 compute_missing.py 统计）──
    # 这些在 batch _ALIAS_MAP 中已有，但不在 FactorRegistry 中
    # 不需要额外注册，batch 路径已经处理
    # "AR": "ar", "BR": "br", "ARBR": "arbr", ...
}


def register_commercial_aliases():
    """在 FactorRegistry 中注册商业源别名"""
    from analysis_v2.factors import FactorRegistry

    count = 0
    for comm_name, our_name in COMMERCIAL_ALIASES.items():
        try:
            # 检查我方因子是否存在
            factor = FactorRegistry.get(our_name)
            if factor is not None:
                # 安全注册别名
                with FactorRegistry._lock:
                    FactorRegistry._register_alias_locked(comm_name.lower(), our_name)
                count += 1
                logger.debug("Alias: %s → %s", comm_name, our_name)
            else:
                logger.warning("Cannot register alias %s → %s: factor not found", comm_name, our_name)
        except Exception as e:
            logger.warning("Failed to register alias %s → %s: %s", comm_name, our_name, e)

    logger.info("Registered %d commercial aliases", count)
    return count


# 自动注册
register_commercial_aliases()

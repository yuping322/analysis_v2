"""daily_job 因子计算配置

定义要计算的因子列表和后处理配置。
因子来自 factors 模块的注册表。

基础配置（指数、标的）来自 core.config。

查询可用因子:
    from analysis_v2.factors import FactorRegistry
    factors = FactorRegistry.list_factors()
"""

from ..core.config import (
    INDICES,
    LOOKBACK_DAYS, MAX_WORKERS,
)

LOOKBACK_DAYS = LOOKBACK_DAYS
MAX_WORKERS = MAX_WORKERS

def _load_all_indices_symbols():
    """懒加载获取全量指数成分股（沪深300+中证500+中证1000）"""
    try:
        from ..data import get_index_components
        indices = ["000300.SH", "000905.SH", "000852.SH"]
        all_stocks = set()
        for idx in indices:
            stocks = get_index_components(idx, "2026-04-25")
            all_stocks.update(stocks)
        return sorted(all_stocks)
    except Exception:
        return ["000001.SZ", "000002.SZ", "600000.SH"]

def _load_hs300_symbols():
    """获取沪深300成分股"""
    try:
        from ..data import get_index_components
        return sorted(set(get_index_components("000300.SH", "2026-04-25")))
    except Exception:
        return ["000001.SZ", "000002.SZ", "600000.SH"]

def _load_all_registered_factors():
    """懒加载获取全部注册因子"""
    try:
        from ..factors import FactorRegistry
        return FactorRegistry.list_factors()
    except Exception:
        return []

ALL_INDICES_SYMBOLS = _load_all_indices_symbols()
HS300_SYMBOLS = _load_hs300_symbols()

ALL_FACTORS = _load_all_registered_factors()  # 全量1050个因子
DEFAULT_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH", "600019.SH"]  # 5只股票

POSTPROCESS = {
    "winsorize": {"enabled": True},
    "standardize": {"enabled": True},
    "rank": {"enabled": False},
}

FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}
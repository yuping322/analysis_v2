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

ALL_INDICES_SYMBOLS = _load_all_indices_symbols()
HS300_SYMBOLS = _load_hs300_symbols()

DEFAULT_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH", "600019.SH"]  # 5只股票

TECHNICAL_FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "ema_12", "ema_26",
    "rsi_6", "rsi_14",
    "macd",  # DataFrame -> 展开为 macd_dif, macd_dea, macd_hist
    "kdj",  # DataFrame -> 展开为 kdj_k, kdj_d, kdj_j
    "boll",  # DataFrame -> 展开为 boll_up, boll, boll_down, boll_width
    "atr_14", "atr_6",
    "mac_60", "mac_120",
    "vol_ratio", "amount_ratio",
    "vwap",
    "roc_6", "roc_10", "roc_12", "roc_20", "roc_60", "roc_120",
    "aroon_down",
    "boll_up", "boll_down", "boll_width",
    "share_turnover_monthly", "average_share_turnover_annual",
]

VALUATION_FACTORS = [
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
]

BARRA_FACTORS = [
    "beta",
    "momentum",
    "residual_volatility",
    "liquidity_barra",
    "earnings_yield",
    "book_to_price",
    "size",
    "non_linear_size",
    "profitability",
    "growth",
    "leverage",
]

MOMENTUM_FACTORS = [
]

VOLUME_FACTORS = [
    "share_turnover_monthly", "average_share_turnover_annual",
]

SENTIMENT_FACTORS = [
]

ALL_FACTORS = (
    TECHNICAL_FACTORS
    + VALUATION_FACTORS
    + BARRA_FACTORS
    + MOMENTUM_FACTORS
    + VOLUME_FACTORS
    + SENTIMENT_FACTORS
)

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
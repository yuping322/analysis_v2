"""daily_job 因子计算配置

定义要计算的因子列表和后处理配置。
因子来自 factors 模块的注册表。

查询可用因子:
    from analysis_v2.factors import FactorRegistry
    factors = FactorRegistry.list_factors()
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
RAW_CACHE_DIR = CACHE_DIR / "raw"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"

LOOKBACK_DAYS = 250
MAX_WORKERS = 4

INDICES = [
    "000300.SH",   # 沪深300
    "000016.SH",   # 上证50
    "000905.SH",   # 中证500
    "399006.SZ",   # 创业板指
]

DEFAULT_SYMBOLS = [
    "000001.SZ", "000002.SZ", "600000.SH",
]

TECHNICAL_FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "ema_12", "ema_26",
    "rsi_6", "rsi_14",
    "macd",  # DataFrame → 展开为 macd_dif, macd_dea, macd_hist
    "kdj",  # DataFrame → 展开为 kdj_k, kdj_d, kdj_j
    "boll",  # DataFrame → 展开为 boll_up, boll, boll_down, boll_width
    "atr_14", "atr_6",
    "adx_14",  # DataFrame → 展开为 adx_14, plus_di_14, minus_di_14
    "volatility_20", "volatility_60",
    "momentum_10",
    "bias_6", "bias_12", "bias_24",
    "obv", "vwap",
    "mfi_14",
    "emac_10", "emac_20", "emac_60",
    "mac_60", "mac_120",
    "vol_ratio", "amount_ratio",
]

VALUATION_FACTORS = [
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
]

BARRA_FACTORS = [
    # "beta",  # 需要 get_financial
    "size", "book_to_price",
    # "earnings_yield",  # 需要财务数据
    # "profitability",  # 需要财务数据
    # "momentum",  # 需要大量历史数据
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
    "winsorize": {"enabled": True, "n": 3.0},
    "standardize": {"enabled": True, "method": "zscore"},
    "neutralize": {"enabled": False},
    "rank": {"enabled": False},
}

FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}

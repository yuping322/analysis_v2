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
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = LOOKBACK_DAYS
MAX_WORKERS = MAX_WORKERS

def _get_trading_date():
    """获取前一个交易日（默认前一天）"""
    return (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

def _load_all_indices_symbols():
    """懒加载获取全量指数成分股（沪深300+中证500+中证1000）"""
    try:
        from ..data import get_index_components
        indices = ["000300.SH", "000905.SH", "000852.SH"]
        all_stocks = set()
        date_str = _get_trading_date()
        for idx in indices:
            stocks = get_index_components(idx, date_str)
            all_stocks.update(stocks)
        return sorted(all_stocks)
    except Exception as e:
        logger.debug("_load_all_indices_symbols: failed to load indices: %s", e)
        return ["000001.SZ", "000002.SZ", "600000.SH"]

def _load_hs300_symbols():
    """获取沪深300成分股"""
    try:
        from ..data import get_index_components
        return sorted(set(get_index_components("000300.SH", _get_trading_date())))
    except Exception as e:
        logger.debug("_load_hs300_symbols: failed to load HS300: %s", e)
        return ["000001.SZ", "000002.SZ", "600000.SH"]

def _load_all_registered_factors():
    """懒加载获取全部注册因子（排除日内因子，不下载分钟数据）"""
    try:
        from ..factors import FactorRegistry
        all_factors = FactorRegistry.list_factors()
        return [f for f in all_factors
                if FactorRegistry._factors.get(f) is not None
                and FactorRegistry._factors[f].category != "intraday"]
    except Exception as e:
        logger.debug("_load_all_registered_factors: failed to load factors: %s", e)
        return []

ALL_INDICES_SYMBOLS = _load_all_indices_symbols()
HS300_SYMBOLS = _load_hs300_symbols()

ALL_FACTORS = _load_all_registered_factors()  # 全量因子（排除分钟/日内因子）
DEFAULT_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH", "600019.SH"]  # 5只股票

POSTPROCESS = {
    "winsorize": {"enabled": True},
    "standardize": {"enabled": True},
    "rank": {"enabled": False},
}

FLATTEN_CONFIG = {
    "daily": {
        "enabled": True,
        "max_lag": 60,
        "fields": ["close", "open", "high", "low", "volume", "amount"],
    },
    "valuation": {
        "enabled": True,
        "max_lag": 30,
        "fields": ["pe_ratio", "pb_ratio", "market_cap"],
    },
    "finance_indicators": {
        "enabled": True,
        "max_lag": 0,  # 0 means latest only
        "fields": ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset",
                   "current_ratio", "quick_ratio", "asset_turnover", "inventory_turnover", "receivables_turnover"],
    },
    "money_flow": {
        "enabled": True,
        "max_lag": 20,
        "fields": ["net_inflow", "net_inflow_large", "net_inflow_super"],
    },
    "north_holdings": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["hold_shares", "hold_ratio", "hold_amount"],
    },
    "industry": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["industry", "industry_code"],
    },
    "shareholder": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["num_shareholders", "num_shareholders_change"],
    },
    "analyst_forecast": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["eps_mean", "num_analysts"],
    },
    "financial_income": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["net_profit", "operating_revenue"],
    },
    "financial_balance": {
        "enabled": True,
        "max_lag": 0,
        "fields": ["total_assets", "total_liabilities"],
    },
}

FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}
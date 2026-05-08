"""因子计算模块配置"""
from __future__ import annotations

from ..core.config import LOOKBACK_DAYS, INDICES


DEFAULT_SYMBOLS = ["002001.SZ", "002415.SZ", "002594.SZ"]


def _load_all_registered_factors(exclude_categories=None):
    from ..factors import FactorRegistry
    exclude = set(exclude_categories or [])
    result = []
    for f in FactorRegistry.list_factors():
        try:
            instance = FactorRegistry.get(f)
            if instance is not None and instance.category not in exclude:
                result.append(f)
        except ValueError:
            continue
    return result


ALL_FACTORS = [f for f in _load_all_registered_factors(exclude_categories={"intraday"})
               if not f.startswith('ai_')
               and not f.startswith('qlib_alpha')
               and not f.startswith('alpha')]


def get_dynamic_factors(exclude_categories=None) -> list:
    """运行时动态获取所有因⼦（包括 import 后注册的冠军因⼦）。
    
    与 ALL_FACTORS（import 时快照）不同，此函数每次调用都会重新查询
    FactorRegistry，因此包含运行时注册的冠军因⼦。
    """
    base = _load_all_registered_factors(exclude_categories)
    return [f for f in base if not f.startswith('ai_')
            and not f.startswith('qlib_alpha')
            and not f.startswith('alpha')]


POSTPROCESS = {
    "winsorize": {"enabled": False},
    "neutralize": {"enabled": False},
    "standardize": {"enabled": False},
    "rank": {"enabled": False},
}


FLATTEN_CONFIG = {
    "daily": {"enabled": True, "max_lag": 60, "fields": ["close", "open", "high", "low", "volume", "amount"]},
    "valuation": {"enabled": True, "max_lag": 30, "fields": ["pe_ratio", "pb_ratio", "market_cap"]},
    "finance_indicators": {
        "enabled": True, "max_lag": 0,
        "fields": ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset",
                   "current_ratio", "quick_ratio", "asset_turnover", "inventory_turnover", "receivables_turnover"],
    },
    "money_flow": {"enabled": True, "max_lag": 20, "fields": ["net_inflow", "super_large_net_inflow", "large_net_inflow"]},
    "north_holdings": {"enabled": True, "max_lag": 0, "fields": ["hold_shares", "hold_ratio", "hold_amount"]},
    "industry": {"enabled": True, "max_lag": 0, "fields": ["industry", "industry_code"]},
    "shareholder": {"enabled": True, "max_lag": 0, "fields": ["num_shareholders", "num_shareholders_change"]},
    "analyst_forecast": {"enabled": True, "max_lag": 0, "fields": ["eps_mean", "num_analysts"]},
    "financial_income": {"enabled": True, "max_lag": 0, "fields": ["net_profit", "operating_revenue"]},
    "financial_balance": {"enabled": True, "max_lag": 0, "fields": ["total_assets", "total_liabilities"]},
}


FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}

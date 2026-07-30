"""多源路由器（带缓存）

实现 AutoDataSource，根据数据类型自动选择最优数据源。
支持按优先级依次尝试，首个成功返回数据的源被使用。

核心特性：
- 方法级优先级配置
- 重试机制（指数退避）
- Circuit Breaker（连续失败3次后暂停60秒）
- 错误分类（可重试 vs API错误）
- 内存缓存（TTL + warm 预热接口）
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from enum import Enum
from typing import Any

import pandas as pd

from ..core.cache.memory import DataCache, make_cache_key
from ._error import RETRYABLE_EXCEPTIONS
from .abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
)
from .field_merge import FieldMergeEngine, MergeCache, MergeResult
from .merge_configs import get_merge_config

logger = logging.getLogger(__name__)

import os as _os

_SOURCE_CALL_TIMEOUT = float(_os.environ.get("ANALYSIS_SOURCE_CALL_TIMEOUT", "8.0"))
_INFLIGHT_RETRY_DELAY = 0.5
_INFLIGHT_MAX_WAIT = 30.0
del _os


def set_default_timeout(seconds: float) -> None:
    """Set the default per-source-call timeout for all subsequent operations."""
    global _SOURCE_CALL_TIMEOUT
    _SOURCE_CALL_TIMEOUT = max(1.0, seconds)


def get_default_timeout() -> float:
    """Get the current default per-source-call timeout."""
    return _SOURCE_CALL_TIMEOUT


# Per-method timeout overrides (seconds).
# Methods that make multiple sequential HTTP requests (e.g., financial reports)
# need more time than the default _SOURCE_CALL_TIMEOUT.
_SOURCE_CALL_TIMEOUT_OVERRIDES: dict[str, float] = {
    "get_stock_daily": 10.0,
    "get_index_daily": 15.0,
    "get_financial": 180.0,
    "get_limit_list": 120.0,
    "get_institutional_research": 30.0,
    "get_margin_trading": 120.0,
    "get_dragon_tiger_summary": 600.0,
    # 集合竞价获取 tick 数据需要更长时间（AKShare 逐笔 HTTP）
    "get_call_auction": 20.0,
    # 新闻类接口需要更长时间（akshare 5 源并发 HTTP）
    "get_news_flash": 30.0,
}


class ErrorType(Enum):
    RETRYABLE = "retryable"
    API_ERROR = "api_error"
    FATAL = "fatal"


API_ERROR_EXCEPTIONS = (KeyError, ValueError, TypeError, IndexError)


# 消息级瞬态错误特征：部分数据源抛通用 Exception 但携带可重试的错误信息
_RETRYABLE_MSG_SIGNALS = (
    "rate limit",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "too many requests",
    "429",
    "502",
    "503",
    "504",
    "频率超限",
    "超时",
    "连接",
    "重试",
)


def classify_error(e: Exception) -> ErrorType:
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return ErrorType.RETRYABLE
    msg = str(e).lower()
    if any(sig in msg for sig in _RETRYABLE_MSG_SIGNALS):
        return ErrorType.RETRYABLE
    if isinstance(e, API_ERROR_EXCEPTIONS):
        return ErrorType.API_ERROR
    return ErrorType.FATAL


class CircuitBreaker:
    failure_threshold = 3
    recovery_timeout = 60.0

    def __init__(self):
        self._failures: dict[str, int] = defaultdict(int)
        self._last_failure: dict[str, float] = {}

    def is_open(self, source: str) -> bool:
        if self._failures[source] < self.failure_threshold:
            return False
        elapsed = time.time() - self._last_failure.get(source, 0)
        if elapsed > self.recovery_timeout:
            self._failures[source] = 0
            return False
        return True

    def record_success(self, source: str):
        self._failures[source] = 0

    def record_failure(self, source: str):
        self._failures[source] += 1
        self._last_failure[source] = time.time()


_RETRY_CONFIG = {
    "get_stock_daily": {"max_retries": 0, "backoff": 0.5, "backoff_factor": 1.0},
    "get_index_daily": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_valuation": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_daily_basic": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_financial": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_finance_indicators": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_dividend": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_north_money_holdings": {
        "max_retries": 2,
        "backoff": 2.0,
        "backoff_factor": 2.0,
    },
    "get_north_money": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_money_flow": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_index_components": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_index_spot": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_index_minute": {"max_retries": 1, "backoff": 1.0, "backoff_factor": 2.0},
    "get_industry_daily": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_trading_calendar": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_industry_list": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_etf_list": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_concept_list": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_st_stocks": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_etf_hist": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_convert_bond_list": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_lof_list": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_stock_info": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_market_spot": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_industry_classification": {
        "max_retries": 1,
        "backoff": 0.5,
        "backoff_factor": 1.5,
    },
    "get_dragon_tiger_list": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_limit_list": {"max_retries": 1, "backoff": 1.0, "backoff_factor": 2.0},
    "get_institutional_research": {
        "max_retries": 1,
        "backoff": 1.0,
        "backoff_factor": 2.0,
    },
    "get_limit_up_pool": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_limit_down_pool": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_fund_nav": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_fund_portfolio": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_fund_share": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_data": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_sources": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_stock_news": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_flash": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_analyst_report": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_insider_trade": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_major_contract": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_interactive_qa": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_stock_hot_rank": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_stock_announcement": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_eco_calendar": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_policy_news": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_sentiment_daily": {
        "max_retries": 1,
        "backoff": 0.5,
        "backoff_factor": 1.5,
    },
    "get_realtime_news": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_realtime_hot": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_margin_trading": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_name_history": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "_default": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
}


def get_retry_config(func_name: str) -> dict:
    return _RETRY_CONFIG.get(func_name, _RETRY_CONFIG["_default"])


_DEFAULT_PRIORITY = {
    "daily_ohlcv": ["eastmoney", "baostock"],
    "valuation": ["eastmoney", "joinquant"],
    "financials": ["eastmoney", "joinquant"],
    "macro": ["eastmoney"],
    "trading_events": ["eastmoney"],
    "funds": ["eastmoney", "tushare"],
    "northbound": ["eastmoney", "tushare"],
    "industry": ["eastmoney"],
    "auxiliary": ["eastmoney"],
    "news": ["newsnow"],
    "news_event": ["akshare", "tushare"],
}


_METHOD_PRIORITY = {
    "get_stock_daily": [
        "tushare",
        "akshare",
        "tickflow",
        "efinance",
        "eastmoney",
        "mootdx",
    ],
    "get_stock_minute": ["eastmoney", "baostock"],
    "get_index_daily": ["eastmoney", "akshare", "baostock"],
    "get_index_spot": ["eastmoney", "akshare", "baostock"],
    "get_index_minute": ["akshare", "eastmoney", "baostock", "tushare"],
    "get_valuation": ["akshare", "eastmoney", "joinquant", "tushare", "lixinger"],
    "get_daily_basic": ["tushare", "akshare", "eastmoney"],
    "get_financial": ["joinquant", "akshare", "eastmoney", "baostock"],
    "get_finance_indicators": ["eastmoney", "akshare", "baostock"],
    "get_north_money": ["eastmoney"],
    "get_money_flow": ["eastmoney", "tushare"],
    "get_name_history": ["akshare", "eastmoney"],
    "get_margin_trading": ["akshare", "eastmoney"],
    "get_trading_calendar": ["eastmoney"],
    "get_stock_info": ["eastmoney", "akshare"],
    "get_index_components": ["eastmoney", "akshare", "tushare", "baostock", "efinance"],
    "get_industry_daily": ["eastmoney"],
    "get_industry_list": ["eastmoney"],
    "get_index_valuation": ["lixinger", "akshare", "eastmoney", "joinquant"],
    "get_index_weight": ["tushare"],
    "get_industry_classification": ["tushare", "akshare"],
    "get_dragon_tiger_list": ["eastmoney"],
    "get_dragon_tiger_summary": ["akshare", "eastmoney"],
    "get_limit_list": ["eastmoney", "akshare"],
    "get_institutional_research": ["eastmoney", "akshare"],
    "get_limit_up_pool": ["eastmoney"],
    "get_limit_down_pool": ["eastmoney"],
    "get_fund_list": ["tushare", "eastmoney"],
    "get_fund_nav": ["eastmoney", "tushare"],
    "get_etf_hist": ["eastmoney", "tushare"],
    "get_fund_portfolio": ["tushare", "eastmoney"],
    "get_fund_share": ["tushare"],
    "get_concept_list": ["eastmoney"],
    "get_concept_constituents": ["eastmoney"],
    "get_call_auction": ["eastmoney", "tushare"],
    "get_analyst_forecast": ["joinquant", "akshare", "eastmoney"],
    "get_dividend_plan": ["akshare"],
    "get_peer_comparison": ["akshare"],
    "get_management_holdings": ["akshare"],
    "get_theme_list": ["eastmoney"],
    "get_theme_basket": ["eastmoney"],
    "resolve_symbol_themes": ["eastmoney"],
    "get_share_structure": ["akshare", "tushare"],
    "get_pledge_detail": ["tushare"],
    "get_new_high_low_stat": ["akshare"],
    "get_below_net_asset_stat": ["akshare"],
    "get_market_anomalies": ["akshare"],
    "get_esg_rating": ["akshare"],
    "get_index_implied_vol": ["akshare"],
    "get_stock_comment": ["akshare"],
    "get_technical_ranking": ["akshare"],
    "get_news_data": ["newsnow"],
    "get_news_sources": ["newsnow"],
    "get_stock_news": ["akshare"],
    "get_news_flash": ["akshare", "tushare", "newsnow"],
    "get_analyst_report": ["akshare", "tushare"],
    "get_insider_trade": ["akshare"],
    "get_major_contract": ["akshare"],
    "get_interactive_qa": ["akshare", "tushare"],
    "get_stock_hot_rank": ["akshare"],
    "get_stock_announcement": ["akshare", "tushare"],
    "get_eco_calendar": ["tushare"],
    "get_policy_news": ["tushare"],
    "get_news_sentiment_daily": [],
    "get_realtime_news": ["newsnow"],
    "get_realtime_hot": ["akshare"],
    "get_commodity_futures_daily": ["akshare", "tushare"],
    "get_gold_price": ["akshare", "eastmoney", "tushare"],
    "get_macro_series": ["eastmoney", "tushare", "akshare"],
    "get_block_trade": ["tushare"],
    # 以下条目补自 R3 漂移（docs/plans/data_layer_workplan_20260729.md
    # Phase 2.3）：在 _ROUTER_CATEGORY 注册但漏了 _METHOD_PRIORITY。
    # 有 _METHOD_SOURCE_STRATEGY 的取其 primary+backup（_get_sources_for_method
    # 优先读 _METHOD_SOURCE_STRATEGY，这里补的条目对运行时零影响，只补显式
    # 记录）；没有的取 _DEFAULT_PRIORITY[对应 category]（即当前隐式兜底值，
    # 同样零行为变化，只是把隐式变显式）。
    "get_ah_premium": ["akshare", "eastmoney", "lixinger"],
    "get_block_deal": ["eastmoney", "lixinger"],
    "get_block_deal_summary": ["eastmoney"],
    "get_bond_yield": ["eastmoney"],
    "get_concept_sentiment": ["akshare", "tushare"],
    "get_convert_bond_hist": ["eastmoney", "tushare"],
    "get_convert_bond_list": ["eastmoney", "tushare"],
    "get_cpi_data": ["eastmoney"],
    "get_crude_oil": ["eastmoney"],
    "get_currency_exchange_rate": ["eastmoney"],
    "get_dividend": ["eastmoney", "joinquant"],
    "get_equity_pledge": ["eastmoney", "lixinger"],
    "get_etf_list": ["eastmoney", "tushare"],
    "get_foreign_trade": ["eastmoney"],
    "get_gdp": ["eastmoney"],
    "get_goodwill_data": ["eastmoney", "lixinger"],
    "get_industry_news_sentiment": ["akshare", "tushare"],
    "get_institution_holdings": ["eastmoney", "lixinger"],
    "get_limit_stats": ["eastmoney"],
    "get_lof_list": ["eastmoney", "tushare"],
    "get_m2_supply": ["eastmoney"],
    "get_macro_indicator": ["eastmoney"],
    "get_market_spot": ["eastmoney"],
    "get_north_money_holdings": ["tushare", "eastmoney"],
    "get_performance_express": ["eastmoney", "joinquant"],
    "get_performance_forecast": ["eastmoney", "joinquant"],
    "get_pmi_index": ["eastmoney"],
    "get_ppi_data": ["eastmoney"],
    "get_repurchase_data": ["eastmoney"],
    "get_restricted_release": ["eastmoney", "lixinger"],
    "get_shareholder_changes": ["eastmoney", "lixinger"],
    "get_shareholder_data": ["eastmoney"],
    "get_shibor_rate": ["eastmoney"],
    "get_social_financing": ["eastmoney"],
    "get_st_stocks": ["akshare", "eastmoney", "lixinger"],
    "get_stock_industry": ["eastmoney"],
    "get_stock_list": ["eastmoney"],
    "get_top10_float_shareholders": ["eastmoney"],
    "get_top_shareholders": ["eastmoney", "lixinger"],
}

# Explicit primary/backup strategy for each method.
# - primary: the trusted source for production (first tried)
# - backup: fallback sources used only when primary fails
# - degrade_gracefully: if True, log warning but continue when primary fails
_METHOD_SOURCE_STRATEGY: dict[str, dict] = {
    "get_stock_daily": {
        "primary": ["akshare", "tushare", "eastmoney"],
        "backup": ["tickflow", "efinance"],
        "degrade_gracefully": True,
    },
    "get_valuation": {
        "primary": ["akshare", "eastmoney"],
        "backup": ["joinquant", "tushare", "lixinger"],
        "degrade_gracefully": True,
    },
    "get_financial": {
        "primary": ["joinquant", "baostock"],
        "backup": ["tushare", "akshare", "eastmoney"],
        "degrade_gracefully": True,
    },
    "get_finance_indicators": {
        "primary": ["akshare"],
        "backup": ["eastmoney", "baostock"],
        "degrade_gracefully": True,
    },
    "get_index_daily": {
        "primary": ["eastmoney"],
        "backup": ["akshare", "baostock"],
        "degrade_gracefully": True,
    },
    "get_index_spot": {
        "primary": ["eastmoney", "akshare"],
        "backup": [],
        "degrade_gracefully": True,
    },
    "get_index_minute": {
        "primary": ["akshare", "eastmoney"],
        "backup": [],
        "degrade_gracefully": True,
    },
    "get_north_money": {
        "primary": ["eastmoney"],
        "backup": [],
        "degrade_gracefully": True,
    },
    "get_north_money_holdings": {
        "primary": ["tushare"],
        "backup": ["eastmoney"],
        "degrade_gracefully": True,
    },
    "get_money_flow": {
        "primary": ["eastmoney"],
        "backup": ["tushare"],
        "degrade_gracefully": True,
    },
    "get_analyst_forecast": {
        "primary": ["joinquant"],
        "backup": ["tushare", "akshare", "eastmoney"],
        "degrade_gracefully": True,
    },
    "get_name_history": {
        "primary": ["akshare", "eastmoney"],
        "backup": [],
        "degrade_gracefully": True,
    },
    # Missing tables — lixinger as fallback when eastmoney returns no data
    "get_block_deal": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_dragon_tiger_summary": {
        "primary": ["akshare", "eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_ah_premium": {
        "primary": ["akshare", "eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_equity_pledge": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_pledge_detail": {
        "primary": ["tushare"],
        "degrade_gracefully": True,
    },
    "get_restricted_release": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_shareholder_changes": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_goodwill_data": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_top_shareholders": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_institution_holdings": {
        "primary": ["eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
    "get_st_stocks": {
        "primary": ["akshare", "eastmoney"],
        "backup": ["lixinger"],
        "degrade_gracefully": True,
    },
}

# Secondary table mapping: methods that share a table but have different provider_method
_METHOD_ALIAS_TABLE: dict[str, str] = {
    "get_limit_up_pool": "limit_data",
    "get_limit_down_pool": "limit_data",
}

_ROUTER_CATEGORY: dict[str, tuple] = {
    "get_stock_daily": ("daily_ohlcv", {}),
    "get_stock_minute": ("daily_ohlcv", {}),
    "get_call_auction": ("trading_events", {}),
    "get_valuation": ("valuation", {}),
    "get_daily_basic": ("daily", {}),
    "get_index_valuation": ("valuation", {}),
    "get_financial": ("financials", {}),
    "get_finance_indicators": ("financials", {}),
    "get_dividend": ("financials", {}),
    "get_index_daily": ("daily_ohlcv", {}),
    "get_index_components": ("auxiliary", {"_result_type": list}),
    "get_index_spot": ("auxiliary", {}),
    "get_index_minute": ("daily_ohlcv", {}),
    "get_index_weight": ("auxiliary", {}),
    "get_industry_daily": ("industry", {}),
    "get_industry_list": ("industry", {"_result_type": list}),
    "get_industry_classification": ("industry", {}),
    "get_bond_yield": ("macro", {}),
    "get_market_spot": ("auxiliary", {}),
    "get_money_flow": ("northbound", {}),
    "get_north_money": ("northbound", {}),
    "get_north_money_holdings": ("northbound", {}),
    "get_analyst_forecast": ("financials", {}),
    "get_shareholder_data": ("auxiliary", {}),
    "get_macro_indicator": ("macro", {}),
    "get_trading_calendar": ("auxiliary", {"_result_type": pd.DatetimeIndex}),
    "get_stock_info": ("auxiliary", {"_result_type": dict}),
    "get_ah_premium": ("auxiliary", {}),
    "get_margin_trading": ("auxiliary", {}),
    "get_dragon_tiger_list": ("trading_events", {}),
    "get_block_trade": ("trading_events", {}),
    "get_dragon_tiger_summary": ("trading_events", {}),
    "get_limit_up_pool": ("trading_events", {}),
    "get_limit_down_pool": ("trading_events", {}),
    "get_limit_stats": ("trading_events", {}),
    "get_limit_list": ("trading_events", {}),
    "get_block_deal": ("trading_events", {}),
    "get_block_deal_summary": ("trading_events", {}),
    "get_equity_pledge": ("auxiliary", {}),
    "get_restricted_release": ("auxiliary", {}),
    "get_goodwill_data": ("financials", {}),
    "get_repurchase_data": ("auxiliary", {}),
    "get_performance_forecast": ("financials", {}),
    "get_performance_express": ("financials", {}),
    "get_institutional_research": ("auxiliary", {}),
    "get_concept_list": ("industry", {}),
    "get_concept_constituents": ("industry", {}),
    "get_stock_industry": ("auxiliary", {"_result_type": dict}),
    "get_name_history": ("auxiliary", {}),
    "get_st_stocks": ("auxiliary", {"_result_type": list}),
    "get_stock_list": ("auxiliary", {"_result_type": list}),
    "get_etf_list": ("funds", {}),
    "get_etf_hist": ("funds", {}),
    "get_fund_nav": ("funds", {}),
    "get_convert_bond_list": ("funds", {}),
    "get_convert_bond_hist": ("funds", {}),
    "get_fund_portfolio": ("funds", {}),
    "get_fund_share": ("funds", {}),
    "get_lof_list": ("funds", {}),
    "get_fund_list": ("funds", {}),
    "get_cpi_data": ("macro", {}),
    "get_ppi_data": ("macro", {}),
    "get_pmi_index": ("macro", {}),
    "get_m2_supply": ("macro", {}),
    "get_gdp": ("macro", {}),
    "get_gold_price": ("macro", {}),
    "get_crude_oil": ("macro", {}),
    "get_commodity_futures_daily": ("macro", {}),
    "get_shibor_rate": ("macro", {}),
    "get_social_financing": ("macro", {}),
    "get_foreign_trade": ("macro", {}),
    "get_currency_exchange_rate": ("macro", {}),
    "get_macro_series": ("macro", {}),
    "get_top_shareholders": ("auxiliary", {}),
    "get_top10_float_shareholders": ("auxiliary", {}),
    "get_institution_holdings": ("auxiliary", {}),
    "get_shareholder_changes": ("auxiliary", {}),
    "get_news_data": ("news", {"_result_type": pd.DataFrame}),
    "get_news_sources": ("news", {"_result_type": pd.DataFrame}),
    "get_dividend_plan": ("financials", {}),
    "get_peer_comparison": ("valuation", {}),
    "get_management_holdings": ("auxiliary", {}),
    "get_share_structure": ("auxiliary", {}),
    "get_pledge_detail": ("auxiliary", {}),
    "get_new_high_low_stat": ("auxiliary", {}),
    "get_below_net_asset_stat": ("auxiliary", {}),
    "get_market_anomalies": ("trading_events", {}),
    "get_esg_rating": ("auxiliary", {}),
    "get_index_implied_vol": ("auxiliary", {}),
    "get_stock_comment": ("auxiliary", {}),
    "get_technical_ranking": ("auxiliary", {}),
    "get_stock_news": ("news_event", {"_result_type": pd.DataFrame}),
    "get_news_flash": ("news_event", {"_result_type": pd.DataFrame}),
    "get_analyst_report": ("news_event", {"_result_type": pd.DataFrame}),
    "get_theme_list": ("industry", {}),
    "get_theme_basket": ("industry", {}),
    "resolve_symbol_themes": ("industry", {"_result_type": list}),
    "get_insider_trade": ("news_event", {"_result_type": pd.DataFrame}),
    "get_major_contract": ("news_event", {"_result_type": pd.DataFrame}),
    "get_interactive_qa": ("news_event", {"_result_type": pd.DataFrame}),
    "get_stock_hot_rank": ("news_event", {"_result_type": pd.DataFrame}),
    "get_stock_announcement": ("news_event", {"_result_type": pd.DataFrame}),
    "get_eco_calendar": ("news_event", {"_result_type": pd.DataFrame}),
    "get_policy_news": ("news_event", {"_result_type": pd.DataFrame}),
    "get_news_sentiment_daily": ("news_event", {"_result_type": pd.DataFrame}),
    "get_industry_news_sentiment": (
        "news_event",
        {"_result_type": pd.DataFrame, "_skip_cache": True},
    ),
    "get_concept_sentiment": (
        "news_event",
        {"_result_type": pd.DataFrame, "_skip_cache": True},
    ),
    "get_realtime_news": (
        "news_event",
        {"_result_type": pd.DataFrame, "_skip_cache": True},
    ),
    "get_realtime_hot": (
        "news_event",
        {"_result_type": pd.DataFrame, "_skip_cache": True},
    ),
}

# Track primary source failure rates for monitoring
_PRIMARY_FAILURE_COUNTS: dict[str, int] = {}
_PRIMARY_SUCCESS_COUNTS: dict[str, int] = {}
_PRIMARY_HEALTH_MAX_KEYS = 2048


_health_lock = threading.Lock()


def _trim_primary_health_counters() -> None:
    """Prevent unbounded growth of process-global health dicts."""
    with _health_lock:
        for store in (_PRIMARY_FAILURE_COUNTS, _PRIMARY_SUCCESS_COUNTS):
            if len(store) <= _PRIMARY_HEALTH_MAX_KEYS:
                continue
            drop = len(store) - _PRIMARY_HEALTH_MAX_KEYS // 2
            for k in list(store.keys())[:drop]:
                store.pop(k, None)


def _record_source_outcome(method_name: str, source_name: str, success: bool):
    """Record whether a primary source succeeded or failed for a method."""
    key = f"{method_name}:{source_name}"
    with _health_lock:
        if success:
            _PRIMARY_SUCCESS_COUNTS[key] = _PRIMARY_SUCCESS_COUNTS.get(key, 0) + 1
        else:
            _PRIMARY_FAILURE_COUNTS[key] = _PRIMARY_FAILURE_COUNTS.get(key, 0) + 1
    _trim_primary_health_counters()


def get_source_health(method_name: str) -> dict[str, dict]:
    """Return source health summary for a method. Used by trust matrix."""
    health = {}
    for key in set(
        list(_PRIMARY_SUCCESS_COUNTS.keys()) + list(_PRIMARY_FAILURE_COUNTS.keys())
    ):
        if not key.startswith(f"{method_name}:"):
            continue
        src = key.split(":", 1)[1]
        succ = _PRIMARY_SUCCESS_COUNTS.get(key, 0)
        fail = _PRIMARY_FAILURE_COUNTS.get(key, 0)
        total = succ + fail
        health[src] = {
            "success": succ,
            "failure": fail,
            "rate": succ / total if total > 0 else 1.0,
        }
    return health


class AutoDataSource(AbstractDataSource):
    _shared_call_pool: ThreadPoolExecutor | None = None

    @classmethod
    def _get_call_pool(cls) -> ThreadPoolExecutor:
        if cls._shared_call_pool is None:
            cls._shared_call_pool = ThreadPoolExecutor(
                max_workers=32, thread_name_prefix="source_call"
            )
        return cls._shared_call_pool

    @classmethod
    def _shutdown_call_pool(cls):
        """wait=False + cancel_futures=True：不能像 daemon 线程那样指望被进程
        退出直接杀掉——worker 卡在无法强制终止的运行中调用时，wait=True 会
        阻塞进程退出直到它跑完（unbounded 网络调用可能永不返回）。此处只丢弃
        排队中尚未开始的任务，不等待已在跑的 worker。"""
        if cls._shared_call_pool is not None:
            cls._shared_call_pool.shutdown(wait=False, cancel_futures=True)
            cls._shared_call_pool = None

    def __init__(
        self,
        priority: dict[str, list[str]] | None = None,
        cache_ttl: int = 7200,
        merge_mode: bool = False,
        merge_cache_ttl: int = 300,
    ):
        self._priority = priority or _DEFAULT_PRIORITY
        self._sources: dict[str, AbstractDataSource] = {}
        self._circuit_breaker = CircuitBreaker()
        self._init_errors = {}
        self._cache = DataCache(max_items=10000, ttl_seconds=cache_ttl)
        self._first_working_source: dict[tuple, str] = {}
        self._in_flight_lock = threading.Lock()
        self._in_flight: dict[str, tuple] = {}
        self._merge_mode = merge_mode
        self._merge_cache = MergeCache(ttl_seconds=merge_cache_ttl)
        self._init_sources()

    def is_available(self) -> bool:
        """检查至少一个数据源是否可用"""
        return any(
            src.is_available()
            for src in self._sources.values()
            if hasattr(src, "is_available")
        )

    def set_merge_mode(self, enabled: bool = True, strategy: str | None = None) -> None:
        """设置字段级合并模式（运行时生效）。

        可在 DataFetcher 启动后调用，自动影响后续所有 get_* 调用。

        Args:
            enabled: 是否启用 merge 模式。默认 True。
            strategy: 合并策略。"prefer_trust"（默认）或 "cross_validate"。
                      "cross_validate" 等价于每次调用传入 merge="strict"。
        """
        self._merge_mode = enabled

    def warm(self, entries: dict[str, Any]) -> None:
        """批量预热缓存

        Args:
            entries: Dict[cache_key, data]，由 Dataset.to_cache_entries() 生成
        """
        count = 0
        for key, data in entries.items():
            if data is not None:
                if isinstance(data, pd.DataFrame) and data.empty:
                    continue
                self._cache.put(key, data)
                count += 1
        logger.info("Warmed %d cache entries", count)

    def invalidate_cache(self, key: str | None = None) -> int:
        """清除缓存"""
        self._first_working_source.clear()
        return self._cache.invalidate(key)

    def _init_sources(self):
        all_sources = set()
        for sources in self._priority.values():
            all_sources.update(sources)
        for method_sources in _METHOD_PRIORITY.values():
            all_sources.update(method_sources)
        for strategy in _METHOD_SOURCE_STRATEGY.values():
            all_sources.update(strategy.get("primary", []))
            all_sources.update(strategy.get("backup", []))

        for source_name in all_sources:
            try:
                if source_name == "akshare":
                    import os as _os

                    if _os.environ.get("ANALYSIS_DISABLE_AKSHARE", "").lower() in (
                        "1",
                        "true",
                        "yes",
                    ):
                        logger.info(
                            "akshare adapter disabled by ANALYSIS_DISABLE_AKSHARE env"
                        )
                        continue
                    from .akshare_adapter import AKShareDataSource

                    self._sources[source_name] = AKShareDataSource()
                elif source_name == "eastmoney":
                    from .eastmoney_adapter import EastMoneyDataSource

                    self._sources[source_name] = EastMoneyDataSource()
                elif source_name == "baostock":
                    from .baostock_adapter import BaoStockDataSource

                    self._sources[source_name] = BaoStockDataSource()
                elif source_name == "tushare":
                    from .tushare_adapter import TushareDataSource

                    self._sources[source_name] = TushareDataSource()
                elif source_name == "efinance":
                    from .efinance_adapter import EFinanceDataSource

                    self._sources[source_name] = EFinanceDataSource()
                elif source_name == "lixinger":
                    from .lixinger_adapter import LixingerDataSource

                    self._sources[source_name] = LixingerDataSource()
                elif source_name == "tickflow":
                    from .tickflow_adapter import TickFlowDataSource

                    self._sources[source_name] = TickFlowDataSource()
                elif source_name == "jk2bt":
                    from .jk2bt_data_adapter import Jk2btDataAdapter

                    self._sources[source_name] = Jk2btDataAdapter()
                elif source_name == "newsnow":
                    import os

                    from .newsnow_adapter import NewsNowDataSource

                    newsnow_url = os.environ.get(
                        "NEWSNOW_BASE_URL", "http://localhost:3000"
                    )
                    self._sources[source_name] = NewsNowDataSource(base_url=newsnow_url)
                elif source_name == "mootdx":
                    from ..core.config import MOOTDX_BESTIP, MOOTDX_TIMEOUT
                    from .mootdx_adapter import MootdxDataSource

                    self._sources[source_name] = MootdxDataSource(
                        bestip=MOOTDX_BESTIP, timeout=MOOTDX_TIMEOUT
                    )
            except Exception as e:
                logger.warning("Failed to initialize %s: %s", source_name, e)
                self._init_errors[source_name] = str(e)

        # Always initialize storage source for local-first read + auto-save
        try:
            from analysis_v2.schemas import TABLES
            from .storage import StorageDataSource

            self._sources["storage"] = StorageDataSource(table_registry=TABLES)
            # Build method→table(s) mapping; one method may map to multiple tables (e.g., get_financial → 3 tables)
            _method_to_table_raw: dict[str, list[str]] = {}
            for _name, _t in TABLES.list_all().items():
                if _t is not None and _t.provider_method:
                    _method_to_table_raw.setdefault(_t.provider_method, []).append(
                        _name
                    )
            # Single table → str, multiple tables → list (skip auto-save for ambiguous case)
            self._method_to_table: dict[str, Any] = {}
            for _method, _tables in _method_to_table_raw.items():
                self._method_to_table[_method] = (
                    _tables[0] if len(_tables) == 1 else _tables
                )
        except Exception as e:
            logger.warning("Failed to initialize storage source: %s", e)
            self._method_to_table = {}

    @property
    def init_errors(self):
        return self._init_errors

    def _get_sources_for_method(self, method_name: str, data_type: str) -> list[str]:
        # Use explicit strategy if defined
        strategy = _METHOD_SOURCE_STRATEGY.get(method_name)
        if strategy:
            primary = [s for s in strategy.get("primary", []) if s in self._sources]
            backup = [
                s
                for s in strategy.get("backup", [])
                if s in self._sources and s not in primary
            ]
            return primary + backup

        # Fall back to priority list
        if method_name in _METHOD_PRIORITY:
            return _METHOD_PRIORITY[method_name]
        return self._priority.get(data_type, ["akshare"])

    def _is_valid_result(self, result: Any) -> bool:
        if result is None:
            return False
        if isinstance(result, pd.DataFrame):
            return not result.empty
        if isinstance(result, list):
            return len(result) > 0
        if isinstance(result, dict):
            if len(result) == 0:
                return False
            if all(isinstance(v, pd.DataFrame) and v.empty for v in result.values()):
                return False
            return True
        return True

    def _empty_result(self, result_type: Any):
        """Return canonical empty value for the declared _result_type.

        Convention: DataFrame -> empty DataFrame; list -> []; dict -> {};
        otherwise None. Call sites should set ``_result_type`` on routed methods
        so empties stay consistent with success-path return types.
        """
        if result_type == pd.DataFrame:
            return pd.DataFrame()
        if result_type == list:
            return []
        if result_type == dict:
            return {}
        return None

    def _try_sources(self, data_type: str, func_name: str, *args, **kwargs):
        skip_cache = kwargs.pop("_skip_cache", False)

        if not skip_cache:
            cache_key = make_cache_key(func_name, *args, **kwargs)
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

            event = self._register_inflight(cache_key)
            if event is None:
                self._wait_inflight(cache_key)
                cached = self._cache.get(cache_key)
                if cached is not None:
                    return cached
                result_type = kwargs.get("_result_type", pd.DataFrame)
                return self._empty_result(result_type)
        else:
            cache_key = None
            event = None

        t_start = time.time()
        try:
            sources = self._get_sources_for_method(func_name, data_type)
            retry_config = get_retry_config(func_name)
            max_retries = retry_config["max_retries"]
            backoff = retry_config["backoff"]
            backoff_factor = retry_config["backoff_factor"]
            kwargs = kwargs.copy()
            result_type = kwargs.pop("_result_type", pd.DataFrame)

            # Identify primary sources from strategy
            strategy = _METHOD_SOURCE_STRATEGY.get(func_name, {})
            primary_sources = set(
                strategy.get("primary", sources[:1] if sources else [])
            )

            # Always try local storage first (read-through cache)
            if "storage" in self._sources:
                result = self._try_single_source(
                    "storage",
                    func_name,
                    max_retries,
                    backoff,
                    backoff_factor,
                    *args,
                    **kwargs,
                )
                if result is not None and self._is_valid_result(result):
                    _record_source_outcome(func_name, "storage", True)
                    if cache_key is not None:
                        self._cache.put(
                            cache_key,
                            result.copy()
                            if isinstance(result, pd.DataFrame)
                            else result,
                        )
                        self._populate_individual_caches(
                            func_name, result, args, kwargs
                        )
                    elapsed = time.time() - t_start
                    if elapsed > 0.5:
                        logger.info(f"{func_name}: storage hit (%.1fs)", elapsed)
                    return result
            fast_source = self._first_working_source.get((data_type, func_name))
            if fast_source is not None and fast_source in sources:
                if not self._circuit_breaker.is_open(fast_source):
                    result = self._try_single_source(
                        fast_source,
                        func_name,
                        max_retries,
                        backoff,
                        backoff_factor,
                        *args,
                        **kwargs,
                    )
                    if result is not None and self._is_valid_result(result):
                        _record_source_outcome(func_name, fast_source, True)
                        if cache_key is not None:
                            self._cache.put(
                                cache_key,
                                result.copy()
                                if isinstance(result, pd.DataFrame)
                                else result,
                            )
                            self._populate_individual_caches(
                                func_name, result, args, kwargs
                            )
                        elapsed = time.time() - t_start
                        logger.info(f"{func_name}: {fast_source} hit (%.1fs)", elapsed)
                        return result
                    _record_source_outcome(func_name, fast_source, False)
                    del self._first_working_source[(data_type, func_name)]

            for source_name in sources:
                if source_name == fast_source:
                    continue
                if self._circuit_breaker.is_open(source_name):
                    logger.debug(f"{source_name} circuit breaker open, skipping")
                    continue

                is_primary = source_name in primary_sources
                logger.info(f"{func_name}: trying {source_name}...")
                result = self._try_single_source(
                    source_name,
                    func_name,
                    max_retries,
                    backoff,
                    backoff_factor,
                    *args,
                    **kwargs,
                )
                if result is not None and self._is_valid_result(result):
                    _record_source_outcome(func_name, source_name, True)
                    if not is_primary:
                        degrade = strategy.get("degrade_gracefully", True)
                        level = logger.debug if degrade else logger.warning
                        level(
                            f"{func_name}: primary sources {primary_sources} failed, "
                            f"using backup '{source_name}'"
                        )
                    self._first_working_source[(data_type, func_name)] = source_name
                    if cache_key is not None:
                        self._cache.put(
                            cache_key,
                            result.copy()
                            if isinstance(result, pd.DataFrame)
                            else result,
                        )
                        self._populate_individual_caches(
                            func_name, result, args, kwargs
                        )
                    elapsed = time.time() - t_start
                    logger.info(f"{func_name}: {source_name} hit (%.1fs)", elapsed)
                    return result

                _record_source_outcome(func_name, source_name, False)
            elapsed = time.time() - t_start
            logger.info(
                f"{func_name}: all sources exhausted (%.1fs), returning empty", elapsed
            )
            empty = self._empty_result(result_type)
            if cache_key is not None:
                self._cache.put(cache_key, empty)
            return empty
        finally:
            if cache_key is not None:
                self._unregister_inflight(cache_key)

    def _try_sources_field_merge(
        self,
        data_type: str,
        func_name: str,
        *args,
        **kwargs,
    ) -> pd.DataFrame:
        """字段级合并模式：从多个源分别抓取不同字段，拼成完整记录。

        触发条件：
        - kwarg ``merge="field"`` 或 ``merge="strict"``
        - 或 ``self._merge_mode`` 全局开启

        ``merge="strict"`` 等价于 ``cross_validate=True``，会检测同名字段的
        数值差异，超阈值则 log WARNING，但仍然返回 trust order 的值。

        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        validate = kwargs.pop("cross_validate", False)
        merge_arg = kwargs.pop("merge", None)  # None / "field" / "strict"

        use_merge = merge_arg in ("field", "strict") or self._merge_mode
        if merge_arg == "strict":
            validate = True
        if not use_merge:
            return self._try_sources(data_type, func_name, *args, **kwargs)

        cache_key = make_cache_key(func_name, *args, **kwargs)

        # 并发从所有源抓取（最多 6 个并发）
        sources = self._get_sources_for_method(func_name, data_type)
        results: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=min(len(sources), 6)) as ex:
            futures = {
                ex.submit(
                    self._try_single_source, src, func_name, 0, 0, 0, *args, **kwargs
                ): src
                for src in sources
            }
            for future in as_completed(futures):
                src = futures[future]
                try:
                    r = future.result(timeout=_SOURCE_CALL_TIMEOUT)
                    if self._is_valid_result(r):
                        # Normalize dict results to single DataFrame (preserve symbol + date)
                        if isinstance(r, dict):
                            dfs_with_symbol = []
                            for sym, sym_df in r.items():
                                if (
                                    isinstance(sym_df, pd.DataFrame)
                                    and not sym_df.empty
                                ):
                                    # Each symbol's DF has DatetimeIndex; keep symbol info
                                    sym_copy = sym_df.copy()
                                    sym_copy["_merge_symbol"] = sym
                                    dfs_with_symbol.append(sym_copy)
                            if dfs_with_symbol:
                                r = pd.concat(dfs_with_symbol)  # keep DatetimeIndex
                        results[src] = r
                except Exception as e:
                    logger.debug("merge: %s failed: %s", src, e)

        if not results:
            return pd.DataFrame()

        if len(results) == 1:
            # 只有一个源返回数据，直接用，无需 merge
            single = next(iter(results.values()))
            self._cache.put(cache_key, single)
            return single

        # 查表级 merge 配置
        table_name = self._method_to_table.get(func_name) or _METHOD_ALIAS_TABLE.get(
            func_name
        )
        cfg = get_merge_config(table_name) if table_name else None

        # 获取表主键用于 merge 对齐
        pk = None
        if table_name:
            from analysis_v2.schemas import TABLES

            t = TABLES.get_or_none(table_name)
            if t:
                pk = t.primary_key

        # 合并
        if cfg:
            engine = FieldMergeEngine(cfg)
            merge_result = engine.merge(results, validate=validate, primary_key=pk)
        else:
            merge_result = self._generic_field_merge(results, validate, primary_key=pk)

        # 构建最终 DataFrame
        final_df = merge_result.df.copy()
        if not final_df.empty:
            final_df["_source"] = merge_result.primary_source

            # 恢复 symbol 列（args[0] 可能是单 symbol 字符串或列表）
            if "_merge_symbol" in final_df.columns:
                final_df = final_df.rename(columns={"_merge_symbol": "symbol"})
            elif "symbol" not in final_df.columns and args:
                first_arg = args[0]
                if isinstance(first_arg, str):
                    final_df["symbol"] = first_arg
                elif isinstance(first_arg, list) and len(first_arg) > 0:
                    pass  # 多 symbol 情况在 concat 时已通过 _merge_symbol 处理

        self._cache.put(cache_key, final_df)

        if merge_result.has_conflicts:
            logger.info(
                "%s: field merge complete, %d conflicts detected (validate=%s)",
                func_name,
                len(merge_result.conflict_report),
                validate,
            )

        return final_df

    def _generic_field_merge(
        self,
        dataframes: dict[str, pd.DataFrame],
        validate: bool = False,
        primary_key: list[str] | None = None,
    ) -> MergeResult:
        """无显式配置时的通用合并：按数据字典 trust_order 拼接字段。

        逻辑：base = trust_order 第一个返回数据的源；
        其余源补充 base 中不存在的列。
        """
        if not dataframes:
            return MergeResult(df=pd.DataFrame())

        trust_order = (
            "akshare",
            "eastmoney",
            "tushare",
            "baostock",
            "joinquant",
            "efinance",
        )
        base_source = ""
        base_df = pd.DataFrame()
        merged = pd.DataFrame()
        source_map: dict[str, str] = {}

        for src in trust_order:
            if src not in dataframes or dataframes[src].empty:
                continue
            df = dataframes[src]
            if base_df.empty:
                base_df = df.copy()
                merged = df.copy()
                base_source = src
                for col in merged.columns:
                    if col not in ("_source",):
                        source_map[col] = src
            else:
                for col in df.columns:
                    if col in ("_source",) or col in merged.columns:
                        continue
                    merged[col] = df[col]
                    source_map[col] = src

        if merged.empty:
            return MergeResult(df=pd.DataFrame())

        # 统计 primary_source
        from collections import Counter

        if source_map:
            counts = Counter(source_map.values())
            base_source = counts.most_common(1)[0][0]

        conflict_report: list[dict] = []
        if validate:
            # 简单冲突检测：数值列在多源间偏差 > 1%
            for col in merged.columns:
                if col in ("_source",) or not pd.api.types.is_numeric_dtype(
                    merged[col]
                ):
                    continue
                src_vals = {}
                for src, df in dataframes.items():
                    if col not in df.columns:
                        continue
                    try:
                        val = float(df[col].dropna().mean())
                        src_vals[src] = val
                    except (ValueError, TypeError):
                        continue
                if len(src_vals) < 2:
                    continue
                avg = sum(src_vals.values()) / len(src_vals)
                if avg == 0:
                    continue
                max_div = max(abs(v - avg) / abs(avg) for v in src_vals.values())
                if max_div > 0.01:
                    conflict_report.append(
                        {
                            "field": col,
                            "values_by_source": src_vals,
                            "divergence_pct": round(max_div * 100, 4),
                        }
                    )
                    logger.warning(
                        "generic_field_merge: conflict field=%s divergence=%.2f%% values=%s",
                        col,
                        max_div * 100,
                        src_vals,
                    )

        return MergeResult(
            df=merged,
            source_map=source_map,
            conflict_report=conflict_report,
            primary_source=base_source,
        )

    def _register_inflight(self, cache_key: str):
        """Register key as in-flight. Returns Event if this thread should fetch, None if another is already fetching."""
        with self._in_flight_lock:
            existing = self._in_flight.get(cache_key)
            if existing is not None:
                _event, _thread_id = existing
                if _thread_id == threading.get_ident():
                    return _event
                return None
            event = threading.Event()
            self._in_flight[cache_key] = (event, threading.get_ident())
            return event

    def _wait_inflight(self, cache_key: str):
        with self._in_flight_lock:
            entry = self._in_flight.get(cache_key)
        if entry is None:
            return
        event, owner_tid = entry
        if owner_tid == threading.get_ident():
            return
        event.wait(timeout=_INFLIGHT_MAX_WAIT)

    def _unregister_inflight(self, cache_key: str):
        with self._in_flight_lock:
            entry = self._in_flight.pop(cache_key, None)
        if entry is not None:
            entry[0].set()

    def _try_single_source(
        self,
        source_name: str,
        func_name: str,
        max_retries: int,
        backoff: float,
        backoff_factor: float,
        *args,
        **kwargs,
    ):
        """Try a single source with retries and backup methods. Returns result or None."""
        source = self._sources.get(source_name)
        if source is None:
            return None
        _timeout = _SOURCE_CALL_TIMEOUT_OVERRIDES.get(func_name, _SOURCE_CALL_TIMEOUT)

        backup_methods = getattr(source, "_BACKUP_METHODS", {}).get(func_name, [])
        all_methods = [func_name] + backup_methods

        for method_name in all_methods:
            method = getattr(source, method_name, None)
            if method is None:
                continue

            for attempt in range(max_retries + 1):
                try:
                    if source_name == "storage":
                        result = method(*args, **kwargs)
                    else:
                        result = self._call_with_timeout(
                            method, args, kwargs, source_name, method_name
                        )

                    if self._is_valid_result(result):
                        self._circuit_breaker.record_success(source_name)
                        return result

                    if attempt == 0 and method_name == func_name:
                        logger.warning(
                            f"{source_name}.{method_name} returned empty result"
                        )

                    if method_name == func_name:
                        break

                except FutureTimeoutError:
                    logger.warning(
                        f"{source_name}.{method_name} timed out (%.1fs), "
                        f"attempt {attempt + 1}/{max_retries}",
                        _timeout,
                    )
                    if method_name == func_name:
                        continue
                    break

                except NotImplementedError:
                    if method_name == func_name:
                        continue

                except Exception as e:
                    error_type = classify_error(e)
                    if error_type == ErrorType.RETRYABLE:
                        if attempt < max_retries:
                            delay = backoff * (backoff_factor**attempt)
                            logger.warning(
                                f"{source_name}.{method_name} failed (retryable), "
                                f"attempt {attempt + 1}/{max_retries}, "
                                f"retrying in {delay:.1f}s: {e}"
                            )
                            time.sleep(delay)
                            continue
                        logger.error(
                            f"{source_name}.{method_name} failed after {max_retries} retries: {e}"
                        )
                    elif error_type == ErrorType.API_ERROR:
                        logger.error(
                            f"{source_name}.{method_name} failed (api_error): {e}"
                        )
                    elif error_type == ErrorType.FATAL:
                        logger.error(f"{source_name}.{method_name} failed (fatal): {e}")

                    if method_name == func_name:
                        _record_source_outcome(func_name, source_name, False)
                        self._circuit_breaker.record_failure(source_name)
                        break
        return None

    def _call_with_timeout(self, method, args, kwargs, source_name, method_name):
        """通过共享的、容量上限 32 的 ThreadPoolExecutor 执行调用，带超时。

        concurrent.futures.Future.cancel() 只能取消尚未开始执行的任务——Python
        无法强制终止运行中的线程，超时后仍在跑的底层 HTTP 调用会继续跑完，这点
        与旧实现一样无法根治（更彻底的修法是在 adapter 的 HTTP 调用上直接设置
        超时，见 ADR/工作方案）。但用共享池取代无界的
        threading.Thread(daemon=True)（旧实现每次超时都新起一个永不回收的
        守护线程），把"超时后线程泄漏"的规模从无界收敛到至多 32 个；排队中
        尚未开始执行的调用可以被 cancel() 干净丢弃，不再占用一个线程去跑
        注定被丢弃的结果。
        """
        timeout = _SOURCE_CALL_TIMEOUT_OVERRIDES.get(method_name, _SOURCE_CALL_TIMEOUT)
        future = self._get_call_pool().submit(method, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            cancelled = future.cancel()
            logger.warning(
                "%s.%s timed out (%.1fs)%s",
                source_name,
                method_name,
                timeout,
                ""
                if cancelled
                else " and could not be cancelled — already running in pool worker",
            )
            raise FutureTimeoutError(f"{source_name}.{method_name} timed out") from None

    def _populate_individual_caches(
        self, func_name: str, result: Any, args: tuple, kwargs: dict
    ):
        """When a batch call returns dict or DataFrame with symbol column, also cache individual symbol entries."""
        if isinstance(result, dict):
            for sym, df in result.items():
                if df is not None and not (isinstance(df, pd.DataFrame) and df.empty):
                    ind_key = make_cache_key(func_name, sym, *args[1:], **kwargs)
                    self._cache.put(
                        ind_key, df.copy() if isinstance(df, pd.DataFrame) else df
                    )
        elif isinstance(result, pd.DataFrame) and "symbol" in result.columns:
            for sym, group in result.groupby("symbol"):
                ind_key = make_cache_key(func_name, sym, *args[1:], **kwargs)
                self._cache.put(ind_key, group.copy())


def _auto_generate_router_methods():
    for method_name, (cat, extra) in _ROUTER_CATEGORY.items():

        def _make_dispatch(name, category, extra_kwargs):
            def _dispatch(self, *args, **kwargs):
                merged = {**extra_kwargs, **kwargs}
                if merged.get("merge") in ("field", "strict") or self._merge_mode:
                    if extra_kwargs.get("_result_type", pd.DataFrame) is pd.DataFrame:
                        return self._try_sources_field_merge(
                            category, name, *args, **merged
                        )
                return self._try_sources(category, name, *args, **merged)

            return _dispatch

        setattr(AutoDataSource, method_name, _make_dispatch(method_name, cat, extra))


_auto_generate_router_methods()


atexit.register(AutoDataSource._shutdown_call_pool)


def init_auto_data_source() -> None:
    DataSourceContext.set_data_source(AutoDataSource())

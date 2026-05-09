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
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from enum import Enum
from typing import Optional, List, Dict, Any

import pandas as pd

from .abstract_data_source import (
    AbstractDataSource,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
    DataSourceContext,
)
from ..core.cache.memory import DataCache, make_cache_key

logger = logging.getLogger(__name__)

_SOURCE_CALL_TIMEOUT = 10.0
_INFLIGHT_RETRY_DELAY = 0.5
_INFLIGHT_MAX_WAIT = 30.0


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
_SOURCE_CALL_TIMEOUT_OVERRIDES: Dict[str, float] = {
    "get_financial": 180.0,
    "get_limit_list": 120.0,
    "get_institutional_research": 30.0,
    "get_margin_trading": 120.0,
    "get_dragon_tiger_summary": 600.0,
}


class ErrorType(Enum):
    RETRYABLE = "retryable"
    API_ERROR = "api_error"
    FATAL = "fatal"


RETRYABLE_EXCEPTIONS = (ConnectionError, TimeoutError, OSError)
API_ERROR_EXCEPTIONS = (KeyError, ValueError, TypeError, IndexError)


def classify_error(e: Exception) -> ErrorType:
    msg = str(e)
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return ErrorType.RETRYABLE
    elif isinstance(e, API_ERROR_EXCEPTIONS):
        return ErrorType.API_ERROR
    elif "频率超限" in msg or "rate limit" in msg.lower():
        return ErrorType.RETRYABLE
    else:
        return ErrorType.FATAL


class CircuitBreaker:
    failure_threshold = 3
    recovery_timeout = 60.0

    def __init__(self):
        self._failures: Dict[str, int] = defaultdict(int)
        self._last_failure: Dict[str, float] = {}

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
    "get_stock_daily": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.0},
    "get_index_daily": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_valuation": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_financial": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_finance_indicators": {"max_retries": 3, "backoff": 2.0, "backoff_factor": 2.0},
    "get_dividend": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_north_money_holdings": {"max_retries": 2, "backoff": 2.0, "backoff_factor": 2.0},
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
    "get_industry_classification": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
    "get_dragon_tiger_list": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_limit_list": {"max_retries": 1, "backoff": 1.0, "backoff_factor": 2.0},
    "get_institutional_research": {"max_retries": 1, "backoff": 1.0, "backoff_factor": 2.0},
    "get_limit_up_pool": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_limit_down_pool": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_fund_nav": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_fund_portfolio": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_data": {"max_retries": 2, "backoff": 1.0, "backoff_factor": 2.0},
    "get_news_sources": {"max_retries": 1, "backoff": 0.5, "backoff_factor": 1.5},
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
    "funds": ["eastmoney"],
    "northbound": ["eastmoney", "tushare"],
    "industry": ["eastmoney"],
    "auxiliary": ["eastmoney"],
    "news": ["newsnow"],
}


_METHOD_PRIORITY = {
    "get_stock_daily": ["akshare", "tickflow", "efinance","eastmoney","tushare","mootdx"],
    "get_stock_minute": ["eastmoney", "baostock"],
    "get_index_daily": ["eastmoney", "akshare", "baostock"],
    "get_index_spot": ["eastmoney", "akshare", "baostock"],
    "get_index_minute": ["akshare", "eastmoney", "baostock"],

    "get_valuation": ["eastmoney", "joinquant"],
    "get_financial": ["joinquant", "akshare", "eastmoney", "baostock"],
    "get_finance_indicators": ["eastmoney", "akshare", "baostock"],

    "get_north_money": ["eastmoney"],
    "get_money_flow": ["eastmoney"],
    "get_name_history":          ["akshare", "eastmoney"],
    "get_margin_trading":       ["akshare", "eastmoney"],

    "get_trading_calendar": ["eastmoney"],
    "get_stock_info": ["eastmoney", "akshare"],

    "get_index_components": ["eastmoney", "akshare", "tushare", "baostock", "efinance"],
    "get_industry_daily": ["eastmoney"],
    "get_industry_list": ["eastmoney"],
    "get_industry_classification": ["eastmoney"],

    "get_dragon_tiger_list": ["eastmoney"],
    "get_dragon_tiger_summary":  ["akshare", "eastmoney"],
    "get_limit_list": ["eastmoney", "akshare"],
    "get_institutional_research": ["eastmoney", "akshare"],
    "get_limit_up_pool": ["eastmoney"],
    "get_limit_down_pool": ["eastmoney"],
    "get_concept_list": ["eastmoney"],
    "get_concept_constituents": ["eastmoney"],

    "get_call_auction": ["eastmoney"],

    "get_analyst_forecast": ["joinquant", "akshare", "eastmoney"],

    "get_dividend_plan": ["akshare"],
    "get_peer_comparison": ["akshare"],
    "get_management_holdings": ["akshare"],
    "get_share_structure": ["akshare"],
    "get_new_high_low_stat": ["akshare"],
    "get_below_net_asset_stat": ["akshare"],
    "get_market_anomalies": ["akshare"],
    "get_esg_rating": ["akshare"],
    "get_stock_hot_rank": ["akshare"],
    "get_stock_comment": ["akshare"],
    "get_technical_ranking": ["akshare"],

    "get_news_data": ["newsnow"],
    "get_news_sources": ["newsnow"],
}

# Explicit primary/backup strategy for each method.
# - primary: the trusted source for production (first tried)
# - backup: fallback sources used only when primary fails
# - degrade_gracefully: if True, log warning but continue when primary fails
_METHOD_SOURCE_STRATEGY: Dict[str, dict] = {
    "get_stock_daily": {
        "primary": ["akshare", "tushare", "eastmoney"],
        "backup": ["tickflow", "efinance"],
        "degrade_gracefully": True,
    },
    "get_valuation": {
        "primary": ["eastmoney"],
        "backup": ["joinquant", "tushare", "lixinger"],
        "degrade_gracefully": True,
    },
    "get_financial": {
        "primary": ["joinquant", "baostock"],
        "backup": ["akshare", "eastmoney"],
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
        "backup": [],
        "degrade_gracefully": True,
    },
    "get_analyst_forecast": {
        "primary": ["joinquant"],
        "backup": ["akshare", "eastmoney"],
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
_METHOD_ALIAS_TABLE: Dict[str, str] = {
    "get_limit_up_pool": "limit_data",
    "get_limit_down_pool": "limit_data",
}

# Track primary source failure rates for monitoring
_PRIMARY_FAILURE_COUNTS: Dict[str, int] = {}
_PRIMARY_SUCCESS_COUNTS: Dict[str, int] = {}


def _record_source_outcome(method_name: str, source_name: str, success: bool):
    """Record whether a primary source succeeded or failed for a method."""
    key = f"{method_name}:{source_name}"
    if success:
        _PRIMARY_SUCCESS_COUNTS[key] = _PRIMARY_SUCCESS_COUNTS.get(key, 0) + 1
    else:
        _PRIMARY_FAILURE_COUNTS[key] = _PRIMARY_FAILURE_COUNTS.get(key, 0) + 1


def get_source_health(method_name: str) -> Dict[str, dict]:
    """Return source health summary for a method. Used by trust matrix."""
    health = {}
    for key in set(list(_PRIMARY_SUCCESS_COUNTS.keys()) + list(_PRIMARY_FAILURE_COUNTS.keys())):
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
    _shared_call_pool: Optional[ThreadPoolExecutor] = None

    @classmethod
    def _get_call_pool(cls) -> ThreadPoolExecutor:
        if cls._shared_call_pool is None:
            cls._shared_call_pool = ThreadPoolExecutor(max_workers=32, thread_name_prefix="source_call")
        return cls._shared_call_pool

    @classmethod
    def _shutdown_call_pool(cls):
        if cls._shared_call_pool is not None:
            cls._shared_call_pool.shutdown(wait=True)
            cls._shared_call_pool = None

    def __init__(self, priority: Optional[Dict[str, List[str]]] = None, cache_ttl: int = 7200):
        self._priority = priority or _DEFAULT_PRIORITY
        self._sources: Dict[str, AbstractDataSource] = {}
        self._circuit_breaker = CircuitBreaker()
        self._init_errors = {}
        self._cache = DataCache(max_items=10000, ttl_seconds=cache_ttl)
        self._first_working_source: Dict[tuple, str] = {}
        self._in_flight_lock = threading.Lock()
        self._in_flight: Dict[str, tuple] = {}
        self._init_sources()

    def is_available(self) -> bool:
        """检查至少一个数据源是否可用"""
        return any(
            src.is_available()
            for src in self._sources.values()
            if hasattr(src, 'is_available')
        ) or len(self._sources) > 0

    def warm(self, entries: Dict[str, Any]) -> None:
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

    def invalidate_cache(self, key: Optional[str] = None) -> int:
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
                    from .newsnow_adapter import NewsNowDataSource
                    import os
                    newsnow_url = os.environ.get("NEWSNOW_BASE_URL", "http://localhost:3000")
                    self._sources[source_name] = NewsNowDataSource(base_url=newsnow_url)
                elif source_name == "mootdx":
                    from .mootdx_adapter import MootdxDataSource
                    from ..core.config import MOOTDX_BESTIP, MOOTDX_TIMEOUT
                    self._sources[source_name] = MootdxDataSource(bestip=MOOTDX_BESTIP, timeout=MOOTDX_TIMEOUT)
            except Exception as e:
                logger.warning("Failed to initialize %s: %s", source_name, e)
                self._init_errors[source_name] = str(e)

        # Always initialize storage source for local-first read + auto-save
        try:
            from .storage import StorageDataSource
            from ..data_fetch.schemas import TABLES
            self._sources["storage"] = StorageDataSource(table_registry=TABLES)
            # Build method→table(s) mapping; one method may map to multiple tables (e.g., get_financial → 3 tables)
            _method_to_table_raw: Dict[str, List[str]] = {}
            for _name, _t in TABLES.list_all().items():
                if _t is not None and _t.provider_method:
                    _method_to_table_raw.setdefault(_t.provider_method, []).append(_name)
            # Single table → str, multiple tables → list (skip auto-save for ambiguous case)
            self._method_to_table: Dict[str, Any] = {}
            for _method, _tables in _method_to_table_raw.items():
                self._method_to_table[_method] = _tables[0] if len(_tables) == 1 else _tables
        except Exception as e:
            logger.warning("Failed to initialize storage source: %s", e)
            self._method_to_table = {}

    @property
    def init_errors(self):
        return self._init_errors

    def _get_sources_for_method(self, method_name: str, data_type: str) -> List[str]:
        # Use explicit strategy if defined
        strategy = _METHOD_SOURCE_STRATEGY.get(method_name)
        if strategy:
            primary = [s for s in strategy.get("primary", [])
                       if s in self._sources]
            backup = [s for s in strategy.get("backup", [])
                      if s in self._sources and s not in primary]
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
        if result_type == pd.DataFrame:
            return pd.DataFrame()
        elif result_type == list:
            return []
        elif result_type == dict:
            return {}
        return None

    def _try_sources(self, data_type: str, func_name: str, *args, **kwargs):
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
            primary_sources = set(strategy.get("primary", sources[:1] if sources else []))

            # Always try local storage first (read-through cache)
            if "storage" in self._sources:
                result = self._try_single_source("storage", func_name, max_retries, backoff, backoff_factor, *args, **kwargs)
                if result is not None and self._is_valid_result(result):
                    _record_source_outcome(func_name, "storage", True)
                    self._cache.put(cache_key, result.copy() if isinstance(result, pd.DataFrame) else result)
                    self._populate_individual_caches(func_name, result, args, kwargs)
                    elapsed = time.time() - t_start
                    if elapsed > 0.5:
                        logger.info(f"{func_name}: storage hit (%.1fs)", elapsed)
                    return result
            fast_source = self._first_working_source.get((data_type, func_name))
            if fast_source is not None and fast_source in sources:
                if not self._circuit_breaker.is_open(fast_source):
                    result = self._try_single_source(fast_source, func_name, max_retries, backoff, backoff_factor, *args, **kwargs)
                    if result is not None and self._is_valid_result(result):
                        _record_source_outcome(func_name, fast_source, True)
                        self._cache.put(cache_key, result.copy() if isinstance(result, pd.DataFrame) else result)
                        self._populate_individual_caches(func_name, result, args, kwargs)
                        self._maybe_save_to_store(fast_source, func_name, result, *args, **kwargs)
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
                result = self._try_single_source(source_name, func_name, max_retries, backoff, backoff_factor, *args, **kwargs)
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
                    self._cache.put(cache_key, result.copy() if isinstance(result, pd.DataFrame) else result)
                    self._populate_individual_caches(func_name, result, args, kwargs)
                    self._maybe_save_to_store(source_name, func_name, result, *args, **kwargs)
                    elapsed = time.time() - t_start
                    logger.info(f"{func_name}: {source_name} hit (%.1fs)", elapsed)
                    return result

                _record_source_outcome(func_name, source_name, False)
                self._circuit_breaker.record_failure(source_name)

            elapsed = time.time() - t_start
            logger.info(f"{func_name}: all sources exhausted (%.1fs), returning empty", elapsed)
            empty = self._empty_result(result_type)
            self._cache.put(cache_key, empty)
            return empty
        finally:
            self._unregister_inflight(cache_key)

    def _register_inflight(self, cache_key: str):
        """Register key as in-flight. Returns Event if this thread should fetch, None if another is already fetching."""
        with self._in_flight_lock:
            existing = self._in_flight.get(cache_key)
            if existing is not None:
                _event, _thread_id = existing
                if _thread_id == threading.get_ident():
                    return None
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

    def _try_single_source(self, source_name: str, func_name: str, max_retries: int, backoff: float, backoff_factor: float, *args, **kwargs):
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
                        result = self._call_with_timeout(method, args, kwargs, source_name, method_name)

                    if self._is_valid_result(result):
                        self._circuit_breaker.record_success(source_name)
                        return result

                    if attempt == 0 and method_name == func_name:
                        logger.warning(f"{source_name}.{method_name} returned empty result")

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
                        break

                except Exception as e:
                    error_type = classify_error(e)

                    if error_type == ErrorType.RETRYABLE:
                        if attempt < max_retries:
                            delay = backoff * (backoff_factor ** attempt)
                            logger.warning(
                                f"{source_name}.{method_name} failed (retryable), "
                                f"attempt {attempt + 1}/{max_retries}, "
                                f"retrying in {delay:.1f}s: {e}"
                            )
                            time.sleep(delay)
                            continue
                        else:
                            logger.error(
                                f"{source_name}.{method_name} failed after {max_retries} retries: {e}"
                            )
                            if method_name == func_name:
                                break

                    elif error_type == ErrorType.API_ERROR:
                        logger.error(f"{source_name}.{method_name} failed (api_error): {e}")
                        if method_name == func_name:
                            break

                    else:
                        logger.error(f"{source_name}.{method_name} failed (fatal): {e}")
                        if method_name == func_name:
                            break

        return None

    def _call_with_timeout(self, method, args, kwargs, source_name, method_name):
        """Call a method with a timeout using the shared thread pool."""
        timeout = _SOURCE_CALL_TIMEOUT_OVERRIDES.get(method_name, _SOURCE_CALL_TIMEOUT)
        future = self._get_call_pool().submit(method, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            cancelled = future.cancel()
            if not cancelled:
                logger.warning(
                    "%s.%s timed out (%.1fs) and could not be cancelled — thread still running",
                    source_name, method_name, timeout,
                )
            raise

    def _populate_individual_caches(self, func_name: str, result: Any, args: tuple, kwargs: dict):
        """When a batch call returns dict or DataFrame with symbol column, also cache individual symbol entries."""
        if isinstance(result, dict):
            for sym, df in result.items():
                if df is not None and not (isinstance(df, pd.DataFrame) and df.empty):
                    ind_key = make_cache_key(func_name, sym, *args[1:], **kwargs)
                    self._cache.put(ind_key, df.copy() if isinstance(df, pd.DataFrame) else df)
        elif isinstance(result, pd.DataFrame) and "symbol" in result.columns:
            for sym, group in result.groupby("symbol"):
                ind_key = make_cache_key(func_name, sym, *args[1:], **kwargs)
                self._cache.put(ind_key, group.copy())

    def _maybe_save_to_store(self, source_name: str, func_name: str, result: Any, *args, **kwargs):
        if source_name == "storage":
            return
        try:
            storage = self._sources.get("storage")
            if storage is None:
                return
            table_name = self._method_to_table.get(func_name)
            # Resolve multi-table methods (e.g., get_financial → income/balance/cashflow)
            if isinstance(table_name, list):
                if func_name == "get_financial" and len(args) > 1:
                    _FINA_MAP = {"income": "financial_income", "balance": "financial_balance", "cashflow": "financial_cashflow"}
                    table_name = _FINA_MAP.get(args[1])
                    if table_name is None:
                        return
                else:
                    return
            # Resolve via alias mapping (e.g., get_limit_up_pool → limit_data)
            if table_name is None:
                table_name = _METHOD_ALIAS_TABLE.get(func_name)
            if table_name is None:
                return
            df = self._result_to_df(result)
            if df is None or df.empty:
                return
            context = {}
            if args and isinstance(args[0], str):
                try:
                    schema_def = storage._manager._get_table_meta(table_name)
                except ValueError:
                    schema_def = None
                if schema_def:
                    _date_pks = {"date", "report_date", "announce_date", "release_date", "survey_date"}
                    # First non-date PK comes from args[0] (e.g. symbol, index_code)
                    for pk_col in schema_def.primary_key:
                        if pk_col not in _date_pks:
                            context[pk_col] = args[0]
                            break
                    # Also add date PK from args[1] if it looks like a date (e.g. for index_components)
                    if len(args) > 1 and isinstance(args[1], str):
                        val = args[1]
                        if len(val) == 10 and val[4] == "-" and val[7] == "-":
                            for pk_col in schema_def.primary_key:
                                if pk_col in _date_pks:
                                    context[pk_col] = val
                                    break
            from ..data_fetch.normalizers import DataNormalizer
            df = DataNormalizer.normalize(table_name, df, context=context)
            if df is None or df.empty:
                return
            storage._write_upsert(table_name, df)
        except Exception as e:
            logger.debug("Auto-save failed for %s: %s", func_name, e)

    @staticmethod
    def _result_to_df(result: Any) -> pd.DataFrame | None:
        if isinstance(result, pd.DataFrame):
            if isinstance(result.index, pd.DatetimeIndex):
                flat = result.reset_index()
                if "date" not in flat.columns and "index" in flat.columns:
                    flat = flat.rename(columns={"index": "date"})
                return flat
            if result.index.name and result.index.name not in result.columns:
                return result.reset_index()
            return result
        if isinstance(result, dict) and result:
            first_val = next(iter(result.values()))
            if isinstance(first_val, pd.DataFrame):
                frames = []
                for sym, df in result.items():
                    if df is None or df.empty:
                        continue
                    if isinstance(df.index, pd.DatetimeIndex):
                        flat = df.reset_index()
                        if "date" not in flat.columns and "index" in flat.columns:
                            flat = flat.rename(columns={"index": "date"})
                    else:
                        flat = df
                    flat["symbol"] = sym
                    frames.append(flat)
                return pd.concat(frames, ignore_index=True) if frames else None
        if isinstance(result, list) and all(isinstance(x, str) for x in result):
            return pd.DataFrame({"symbol": result})
        return None

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        return self._try_sources("daily_ohlcv", "get_stock_daily", symbol, start_date, end_date, count, adjust)

    def get_stock_minute(self, symbol, date, freq="5min"):
        return self._try_sources("daily_ohlcv", "get_stock_minute", symbol, date, freq)

    def get_call_auction(self, symbol, date):
        return self._try_sources("trading_events", "get_call_auction", symbol, date)

    def get_valuation(self, symbol, start_date=None, end_date=None):
        return self._try_sources("valuation", "get_valuation", symbol, start_date, end_date)

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        return self._try_sources("valuation", "get_index_valuation", index_symbol, start_date, end_date)

    def get_financial(self, symbol, table, period="quarterly"):
        return self._try_sources("financials", "get_financial", symbol, table, period)

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_finance_indicators", symbol, start_date, end_date)

    def get_dividend(self, symbol):
        return self._try_sources("financials", "get_dividend", symbol)

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        return self._try_sources("daily_ohlcv", "get_index_daily", symbol, start_date, end_date, count)

    def get_index_components(self, index_symbol, date):
        return self._try_sources("auxiliary", "get_index_components", index_symbol, date)

    def get_index_spot(self, symbol=None):
        return self._try_sources("auxiliary", "get_index_spot", symbol)

    def get_index_minute(self, symbol, freq="5min", start_date=None, end_date=None):
        return self._try_sources("daily_ohlcv", "get_index_minute", symbol, freq, start_date, end_date)

    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        return self._try_sources("industry", "get_industry_daily", industry_name, start_date, end_date)

    def get_industry_list(self, level="sw_l1"):
        return self._try_sources("industry", "get_industry_list", level)

    def get_industry_classification(self, symbols, level="sw_l1"):
        return self._try_sources("industry", "get_industry_classification", symbols, level)

    def get_bond_yield(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_bond_yield", start_date, end_date)

    def get_market_spot(self, date):
        return self._try_sources("auxiliary", "get_market_spot", date)

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_money_flow", symbol, start_date, end_date)

    def get_north_money(self, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_north_money", start_date, end_date)

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        return self._try_sources("northbound", "get_north_money_holdings", symbol, start_date, end_date)

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_analyst_forecast", symbol, start_date, end_date)

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_shareholder_data", symbol, start_date, end_date)

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None):
        return self._try_sources("macro", "get_macro_indicator", indicator_type, start_date, end_date)

    def get_trading_calendar(self, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_trading_calendar", start_date, end_date)

    def get_stock_info(self, symbol):
        return self._try_sources("auxiliary", "get_stock_info", symbol, _result_type=dict)

    def get_ah_premium(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_ah_premium", symbol, start_date, end_date)

    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_margin_trading", symbol, start_date, end_date)

    def get_dragon_tiger_list(self, date):
        return self._try_sources("trading_events", "get_dragon_tiger_list", date)

    def get_dragon_tiger_summary(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_dragon_tiger_summary", symbol, start_date, end_date)

    def get_limit_up_pool(self, date, pool_type="today"):
        return self._try_sources("trading_events", "get_limit_up_pool", date, pool_type)

    def get_limit_down_pool(self, date):
        return self._try_sources("trading_events", "get_limit_down_pool", date)

    def get_limit_stats(self, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_limit_stats", start_date, end_date)

    def get_limit_list(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_limit_list", symbol, start_date, end_date)

    def get_block_deal(self, symbol, start_date=None, end_date=None):
        return self._try_sources("trading_events", "get_block_deal", symbol, start_date, end_date)

    def get_block_deal_summary(self, date):
        return self._try_sources("trading_events", "get_block_deal_summary", date)

    def get_equity_pledge(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_equity_pledge", symbol, start_date, end_date)

    def get_restricted_release(self, symbol=None, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_restricted_release", symbol, start_date, end_date)

    def get_goodwill_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_goodwill_data", symbol, start_date, end_date)

    def get_repurchase_data(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_repurchase_data", symbol, start_date, end_date)

    def get_performance_forecast(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_performance_forecast", symbol, start_date, end_date)

    def get_performance_express(self, symbol, start_date=None, end_date=None):
        return self._try_sources("financials", "get_performance_express", symbol, start_date, end_date)

    def get_institutional_research(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_institutional_research", symbol, start_date, end_date)

    def get_concept_list(self):
        return self._try_sources("industry", "get_concept_list")

    def get_concept_constituents(self, concept_code):
        return self._try_sources("industry", "get_concept_constituents", concept_code)

    def get_stock_industry(self, symbol):
        return self._try_sources("auxiliary", "get_stock_industry", symbol, _result_type=dict)

    def get_name_history(self, symbol):
        return self._try_sources("auxiliary", "get_name_history", symbol)

    def get_st_stocks(self):
        return self._try_sources("auxiliary", "get_st_stocks", _result_type=list)

    def get_etf_list(self):
        return self._try_sources("funds", "get_etf_list")

    def get_etf_hist(self, symbol, start_date=None, end_date=None):
        return self._try_sources("funds", "get_etf_hist", symbol, start_date, end_date)

    def get_fund_nav(self, symbol, start_date=None, end_date=None):
        return self._try_sources("funds", "get_fund_nav", symbol, start_date, end_date)

    def get_convert_bond_list(self):
        return self._try_sources("funds", "get_convert_bond_list")

    def get_convert_bond_hist(self, symbol, start_date=None, end_date=None):
        return self._try_sources("funds", "get_convert_bond_hist", symbol, start_date, end_date)

    def get_fund_portfolio(self, fund_code):
        return self._try_sources("funds", "get_fund_portfolio", fund_code)

    def get_lof_list(self):
        return self._try_sources("funds", "get_lof_list")

    def get_cpi_data(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_cpi_data", start_date, end_date)

    def get_ppi_data(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_ppi_data", start_date, end_date)

    def get_pmi_index(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_pmi_index", start_date, end_date)

    def get_m2_supply(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_m2_supply", start_date, end_date)

    def get_gdp(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_gdp", start_date, end_date)

    def get_gold_price(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_gold_price", start_date, end_date)

    def get_crude_oil(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_crude_oil", start_date, end_date)

    def get_shibor_rate(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_shibor_rate", start_date, end_date)

    def get_social_financing(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_social_financing", start_date, end_date)

    def get_foreign_trade(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_foreign_trade", start_date, end_date)

    def get_currency_exchange_rate(self, start_date=None, end_date=None):
        return self._try_sources("macro", "get_currency_exchange_rate", start_date, end_date)

    def get_macro_series(self, indicators, start_date=None, end_date=None):
        return self._try_sources("macro", "get_macro_series", indicators, start_date, end_date)

    def get_top_shareholders(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_top_shareholders", symbol, start_date, end_date)

    def get_top10_float_shareholders(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_top10_float_shareholders", symbol, start_date, end_date)

    def get_institution_holdings(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_institution_holdings", symbol, start_date, end_date)

    def get_shareholder_changes(self, symbol, start_date=None, end_date=None):
        return self._try_sources("auxiliary", "get_shareholder_changes", symbol, start_date, end_date)

    def get_news_data(self, source_id, limit=50):
        return self._try_sources("news", "get_news_data", source_id, limit, _result_type=pd.DataFrame)

    def get_news_sources(self):
        return self._try_sources("news", "get_news_sources", _result_type=pd.DataFrame)

    def get_dividend_plan(self, symbol=None, year=None):
        return self._try_sources("financials", "get_dividend_plan", symbol, year)

    def get_peer_comparison(self, symbol, comparison_type="growth"):
        return self._try_sources("valuation", "get_peer_comparison", symbol, comparison_type)

    def get_management_holdings(self, symbol):
        return self._try_sources("auxiliary", "get_management_holdings", symbol)

    def get_share_structure(self, symbol):
        return self._try_sources("auxiliary", "get_share_structure", symbol)

    def get_new_high_low_stat(self):
        return self._try_sources("auxiliary", "get_new_high_low_stat")

    def get_below_net_asset_stat(self):
        return self._try_sources("auxiliary", "get_below_net_asset_stat")

    def get_market_anomalies(self):
        return self._try_sources("trading_events", "get_market_anomalies")

    def get_esg_rating(self, source="sina"):
        return self._try_sources("auxiliary", "get_esg_rating", source)

    def get_stock_hot_rank(self):
        return self._try_sources("auxiliary", "get_stock_hot_rank")

    def get_stock_comment(self, symbol=None):
        return self._try_sources("auxiliary", "get_stock_comment", symbol)

    def get_technical_ranking(self, ranking_type="cxg"):
        return self._try_sources("auxiliary", "get_technical_ranking", ranking_type)


atexit.register(AutoDataSource._shutdown_call_pool)


def init_auto_data_source() -> None:
    DataSourceContext.set_data_source(AutoDataSource())
"""财务因子计算中间结果缓存

在单次 SessionDataSource 计算会话期间，
对同一 (symbol, table) 的 normalize/_get_col/_ttm 操作只执行一次，
消除跨因子重复的 DataFrame copy + 列映射 + TTM rolling 开销。

缓存以 raw/normalized DataFrame 的 Python 对象 id 作为 key，
SessionDataSource 初始化时调用 clear() 清空上一轮缓存，
避免跨批次内存累积。
"""

from __future__ import annotations

import logging
import threading

import pandas as pd

logger = logging.getLogger(__name__)

_norm_income_cache: dict[int, pd.DataFrame] = {}
_norm_balance_cache: dict[int, pd.DataFrame] = {}
_norm_cashflow_cache: dict[int, pd.DataFrame] = {}
_col_cache: dict[tuple, pd.Series] = {}
_ttm_cache: dict[int, pd.Series] = {}
_cache_lock = threading.Lock()


def clear():
    """清空所有中间结果缓存（SessionDataSource 初始化时调用）"""
    with _cache_lock:
        n_income = len(_norm_income_cache)
        n_balance = len(_norm_balance_cache)
        n_cashflow = len(_norm_cashflow_cache)
        n_col = len(_col_cache)
        n_ttm = len(_ttm_cache)
        _norm_income_cache.clear()
        _norm_balance_cache.clear()
        _norm_cashflow_cache.clear()
        _col_cache.clear()
        _ttm_cache.clear()
    if n_income or n_balance or n_cashflow or n_col or n_ttm:
        logger.info(
            "financial cache cleared: income=%d, balance=%d, cashflow=%d, col=%d, ttm=%d",
            n_income,
            n_balance,
            n_cashflow,
            n_col,
            n_ttm,
        )

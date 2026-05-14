"""财务因子计算中间结果缓存

在单次 SessionDataSource 计算会话期间，
对同一 (symbol, table) 的 normalize/_get_col/_ttm 操作只执行一次，
消除跨因子重复的 DataFrame copy + 列映射 + TTM rolling 开销。

缓存以 (id(obj), len(obj)) 作为 key，相比单独用 id() 可避免
对象回收后 id 复用导致的错误缓存命中。
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

_norm_income_cache: dict[tuple[int, int], Any] = {}
_norm_balance_cache: dict[tuple[int, int], Any] = {}
_norm_cashflow_cache: dict[tuple[int, int], Any] = {}
_col_cache: dict[tuple[int, int, tuple], Any] = {}
_ttm_cache: dict[tuple[int, int], Any] = {}
_cache_lock = threading.Lock()


def clear() -> None:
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
            "fin cache cleared: income=%d balance=%d cashflow=%d col=%d ttm=%d",
            n_income,
            n_balance,
            n_cashflow,
            n_col,
            n_ttm,
        )

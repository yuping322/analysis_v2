"""统一缓存层

提供进程内数据缓存 (DataCache) 和磁盘因子存储 (FactorStore)两大机制。

使用方式:
    # 内存缓存 (进程内)
    from core.cache import cached_fetch, get_data_cache

    @cached_fetch
    def get_stock_daily(symbol, ...):
        ...

    cache = get_data_cache()
    cache.invalidate("key")  # 清除特定key
    print(cache.stats())      # 查看命中率

    # 磁盘存储 (跨进程)
    from core.cache import FactorCacheManager

    manager = FactorCacheManager("/data/factor_cache")
    manager.put("2026-04-25", "technical", data)
    df = manager.get("2026-04-25", "technical", symbols=["000001.SZ"])
"""

from __future__ import annotations

from .manager import FactorCacheManager

# 兼容别名：部分测试/代码引用 CacheManager 而非 FactorCacheManager
CacheManager = FactorCacheManager
from .memory import (
    DataCache,
    cached_fetch,
    get_data_cache,
    make_cache_key,
)
from .store import FactorStore, FileLock

__all__ = [
    "CacheManager",
    "DataCache",
    "FactorCacheManager",
    "FactorStore",
    "FileLock",
    "cached_fetch",
    "get_data_cache",
    "make_cache_key",
]

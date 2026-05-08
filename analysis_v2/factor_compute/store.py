"""因子结果存储封装"""
from __future__ import annotations

from ..core.config import FACTOR_CACHE_DIR
from ..core.cache import FactorStore


def get_factor_store(cache_dir: str = None) -> FactorStore:
    return FactorStore(cache_dir or FACTOR_CACHE_DIR)

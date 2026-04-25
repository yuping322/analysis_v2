"""因子缓存层（已迁移到 core.cache）

向后兼容导出。请使用 core.cache 代替。
"""

from analysis_v2.core.cache import FactorCacheManager, FactorStore

__all__ = ["FactorCacheManager", "FactorStore"]
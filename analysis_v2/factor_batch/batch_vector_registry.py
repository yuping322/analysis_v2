"""兼容入口：向量化组请用 batch_vector_engine.get_engine_batch_groups()。

保留 all_vector_batch_factor_names() 供旧代码与探测逻辑使用。
"""

from __future__ import annotations

import contextlib
import functools

from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups
from analysis_v2.factor_batch.engine_group_specs import ENGINE_GROUP_SPECS

VECTOR_BATCH_SPECS = ENGINE_GROUP_SPECS

get_vector_batch_groups = get_engine_batch_groups


@functools.lru_cache(maxsize=1)
def all_vector_batch_factor_names() -> frozenset[str]:
    """VECTOR 清单内全部列名（解析规范名）。"""
    from analysis_v2.factors import FactorRegistry

    raw = frozenset(n for _, _, names in ENGINE_GROUP_SPECS for n in names)
    expanded: set[str] = set(raw)
    for n in raw:
        with contextlib.suppress(ValueError):
            expanded.add(FactorRegistry.get(n).name)
    return frozenset(expanded)


def invalidate_vector_batch_cache() -> None:
    all_vector_batch_factor_names.cache_clear()

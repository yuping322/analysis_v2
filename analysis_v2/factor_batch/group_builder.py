"""统一因子分组构建器

基于 Factor.batch_input_map() 声明的 inputs，自动将共享相同数据源的因子归入同一计算组。
消除 ENGINE_GROUP_SPECS 手工维护的需求。

输出分组类型:
  - "engine_{gid}"       — 向量化引擎组（原 ENGINE_GROUP_SPECS）
  - "group_{source}_*"   — 共享 batch_input_map 的 evaluate 组
  - "expressions"        — 表达式因子（需拓扑排序）
  - "lazy"               — 直接从 DataCube 映射
  - "individual"         — 无 inputs 或无法自动分组的因子
  - "size_derived"       — size 衍生因子（cube_of_size / non_linear_size）
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from .engine_group_specs import ENGINE_GROUP_SPECS

logger = logging.getLogger(__name__)


def _match_engine_group(factor_name: str) -> str | None:
    """因子名是否由某个向量化引擎组产出，返回组 id 或 None。"""
    for gid, _fn, names in ENGINE_GROUP_SPECS:
        if factor_name in names:
            return gid
    return None


def make_group_key(inputs: dict[str, tuple[str, str, str]]) -> str:
    """基于 inputs 声明生成唯一分组键。

    相同 (source, subkey) 集合 → 同一组 → 共享 DataContext → 一次遍历计算。

    Example:
        >>> make_group_key({"close": ("ohlcv", "close", "qfq")})
        'group_ohlcv_qfq'
        >>> make_group_key({"close": ("ohlcv", "close", "qfq"),
        ...                 "roe": ("financial", "roe", "quarterly")})
        'group_financial_quarterly_ohlcv_qfq'
    """
    if not inputs:
        return "individual"
    source_pairs = tuple(sorted(
        {(src, subkey or "") for src, _, subkey in inputs.values()}
    ))
    if not source_pairs:
        return "individual"
    return "group_" + "_".join(f"{s}_{k}" for s, k in source_pairs if s)


def build_unified_groups(
    factor_names: list[str],
) -> dict[str, list[Any]]:
    """一次调用返回所有自动分组。

    Returns:
        dict with keys like "engine_ma_ema", "group_ohlcv_qfq", "expressions", etc.
    """
    from ..factors import FactorRegistry
    from ..factors.base import ExpressionFactor, Factor

    groups: dict[str, list[Any]] = defaultdict(list)

    for name in factor_names:
        try:
            fac = FactorRegistry.get(name)
        except (ValueError, KeyError):
            logger.debug("Factor '%s' not in registry, skipping", name)
            continue

        # Engine group (原 ENGINE_GROUP_SPECS 向量化引擎)
        engine_gid = _match_engine_group(name)
        if engine_gid:
            groups[f"engine_{engine_gid}"].append(fac)
            continue

        # Vector bridge factors → 也归入引擎组
        if getattr(type(fac), "_is_vector_bridge", False):
            engine_gid = _match_engine_group(fac.name)
            if engine_gid:
                groups[f"engine_{engine_gid}"].append(fac)
                continue

        # Expression factors (need topological sort)
        if isinstance(fac, ExpressionFactor):
            groups["expressions"].append(fac)
            continue

        # Lazy factors (direct data mapping, no computation)
        if getattr(fac, "is_lazy", lambda: False)():
            groups["lazy"].append(fac)
            continue

        # Factor subclasses with inputs → auto-group by make_group_key
        if isinstance(fac, Factor):
            input_map = fac.batch_input_map() if callable(getattr(fac, "batch_input_map", None)) else {}
            if input_map:
                key = make_group_key(input_map)
                groups[key].append(fac)
                continue

        # Fallback: individual computation
        groups["individual"].append(fac)

    logger.info(
        "Unified groups: %d groups for %d factors",
        len(groups), sum(len(v) for v in groups.values()),
    )
    return dict(groups)

"""合成变体 —— 各调用点历史口径的独立算子（ADR-0014）。

**收敛的是算法库，不是调用点的行为。** 各处的默认标准化口径本就不同——
黄金快照里 ``compose_factors::equal_weight`` 与 ``strategies_compose::equal``
的 sum_sq 分别是 1741.46 与 1951.03，强行统一就是偷偷改数值。所以每种变体
在这里注册成**独立算子**，老调用点按名字选到自己那一个，数值逐值不变。

已收编：

    rank_weighted    ← factors/cross_section_ops.py::build_composite
                       0.5 基线 + (rank - 0.5) * w 的加权，缺失因子跳过并告警
    zscore_weighted  ← evaluation/statistics/composite/builder.py::build_composite
                       对**已 z-score** 的面板做加权平均（除以权重和）

尚未收编（见 docs/plans/single_strategy_execution_plan_20260901.md §S1 的
"未完成"）：backtesting/strategy_compose.py 的五个 composer、
backtesting/multi_factor.py 的 weight_scheme、ml/platform 的三个 causal
combiner——它们都依赖 ``evaluation.statistics.FactorEval.ic``，而 tach 声明的
方向是 ``evaluation → factors``（tach.toml:80），反向依赖会成环。收编它们需要
先决定"IC 口径的唯一来源"，那是一个可能改变数值的决策。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)


def rank_weighted(
    factors: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
    close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """截面 rank 加权合成（原 ``cross_section_ops.build_composite``）。

    以 0.5 为基线，逐因子加 ``(rank_pct - 0.5) * w``。权重里点名但面板缺失的
    因子跳过并告警——这是原实现的行为，保留。

    Args:
        factors: 因子名 → 宽表（date × symbol）
        weights: 因子名 → 权重
        close: 可选的收盘价面板，用于对齐索引

    Returns:
        合成分数宽表。
    """
    from analysis_v2.factors.cross_section_ops import safe_rank

    if not factors:
        if close is not None:
            return pd.DataFrame(0.5, index=close.index, columns=close.columns)
        return pd.DataFrame()

    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    missing = [
        n for n in weights if n not in factors or factors[n] is None or factors[n].empty
    ]
    if missing:
        logger.warning(
            "rank_weighted: %d/%d weighted factors missing from panels, skipped: %s",
            len(missing),
            len(weights),
            missing,
        )
    for name, w in weights.items():
        if name in missing:
            continue
        rk = safe_rank(factors[name])
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    if close is not None:
        comp = comp.reindex(index=close.index, columns=close.columns).sort_index()
    else:
        comp = comp.sort_index()
    return comp


def zscore_weighted(
    combo: Sequence[str],
    scheme: str,
    zscore_panels: Mapping[str, pd.DataFrame],
    weights: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """对**已 z-score** 的面板做加权平均（原 evaluation composite builder）。

    注意入参口径与 :func:`rank_weighted` 不同：这里的面板必须是调用方已经
    标准化好的，本函数只做 ``Σ(z_i · w_i) / Σw_i``。

    Args:
        combo: 参与合成的因子名
        scheme: 从 ``weights[name]`` 里取哪一套权重
        zscore_panels: 因子名 → 已 z-score 的宽表
        weights: 因子名 → {scheme: 权重}

    Returns:
        合成分数宽表。
    """
    ws = [weights[n][scheme] for n in combo]
    total_w = sum(ws)
    result: pd.DataFrame | None = None
    for name, w in zip(combo, ws, strict=False):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    if result is None:
        return pd.DataFrame()
    return result / total_w


__all__ = ["rank_weighted", "zscore_weighted"]

"""一组参数 → 一行结果（ADR-0014 §S3）。

这是本项目**对外唯一的出口形态**：给定一份 ``StrategySpec``，跑出一行绩效
数字；给定一份参数网格，跑出一张表，一行一个参数组合。到此为止——
下单、实盘风控、组合优化都不在本项目范围内（ADR-0014 §3）。

结果表固定带一列 ``in_sample``。这不是装饰：``ic_weighted`` / ``ir_weighted``
的 docstring 自己写明权重用了整段窗口的 IC（``factors/combine/ops.py``），
不标出来就会拿样本内的数去和样本外的比。
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from analysis_v2.strategies.context import StrategyContext
    from analysis_v2.strategies.spec import StrategySpec

#: 结果表的列顺序——固定，好让不同次扫描的输出可以直接拼接比较。
RESULT_COLUMNS: tuple[str, ...] = (
    "name",
    "params",
    "annual_return",
    "sharpe_ratio",
    "max_drawdown",
    "turnover",
    "in_sample",
)


def eval_strategy(
    spec: StrategySpec,
    ctx: StrategyContext,
    benchmark: pd.Series | None = None,
) -> dict[str, Any]:
    """跑一条策略，返回 ``{"spec", "metrics", "weights", "nav", "alpha"}``。

    ``spec`` 原样带回——任何一行结果都能追回是哪组参数跑出来的。
    """
    from analysis_v2.strategies.build import run as _run

    return _run(spec, ctx, benchmark)


def _row(
    spec: StrategySpec,
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "name": spec.name,
        "params": ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "-",
        "annual_return": metrics["annual_return"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "max_drawdown": metrics["max_drawdown"],
        "turnover": metrics["turnover"],
        "in_sample": metrics["in_sample"],
    }


def sweep(
    spec: StrategySpec,
    grid: Mapping[str, Sequence[Any]],
    ctx: StrategyContext,
    benchmark: pd.Series | None = None,
) -> pd.DataFrame:
    """参数网格扫描 —— 一行一个参数组合。

    Args:
        spec: 基准配置。
        grid: ``{"selection.top_k": (10, 20, 30), ...}``，键是
            ``StrategySpec.with_params`` 的路径形式（``段.字段``，可多层）。
            空网格等价于只跑一次基准配置。
        ctx: 数据上下文。
        benchmark: 可选的基准日收益序列。

    Returns:
        DataFrame，列见 :data:`RESULT_COLUMNS`，按夏普降序。
    """
    if not grid:
        out = eval_strategy(spec, ctx, benchmark)
        return pd.DataFrame(
            [_row(spec, {}, out["metrics"])], columns=list(RESULT_COLUMNS)
        )

    keys = list(grid)
    rows: list[dict[str, Any]] = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        variant = spec.with_params(**params)
        out = eval_strategy(variant, ctx, benchmark)
        rows.append(_row(variant, params, out["metrics"]))

    table = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    return table.sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)


__all__ = ["RESULT_COLUMNS", "eval_strategy", "sweep"]

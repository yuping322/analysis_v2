"""三段装配：alpha → 权重 → 收益（ADR-0014 §S2）。

``generate()`` 从"策略作者手写的算法"降级为"三段装配的固定实现"。三段可以
单独调用，这是与现状最大的差别——现在想验证"打分对不对"必须跑完整回测。

    build_alpha(spec.alpha, ctx)          只想看分数
    build_weights(alpha, spec.selection)  只想看权重
    execute(weights, spec.run, close)     只想看收益

**分层纪律**（ADR-0005）：前两段允许百花齐放（选股规则、配权方式、调仓频率
是策略的本质差异），第三段只有一个实现——"权重表 → 收益/成本/换手/指标"是
纯数学，两份实现只会给出两个不同答案，其中至少一个是错的。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.factors.combine import combine
from analysis_v2.strategies._runtime.selection import (
    apply_rebalance_mask,
    topk_equal_weights,
)
from analysis_v2.strategies.spec import (
    AlphaSpec,
    ModelSpec,
    RunSpec,
    SelectionSpec,
    StrategySpec,
)

if TYPE_CHECKING:
    from analysis_v2.backtesting.strategy_runner import StrategyBacktest
    from analysis_v2.strategies.context import StrategyContext


# ═══════════════════════════════════════════════════════════════════════════
# 第 1 段：打分
# ═══════════════════════════════════════════════════════════════════════════


def build_alpha(spec: AlphaSpec, ctx: StrategyContext) -> pd.DataFrame:
    """因子面板 → date × symbol 打分。

    公式口径走 ``factors.combine.combine()``；模型口径（``ModelSpec``）按
    ADR-0009 由 ``ml`` 侧产出 ScorePanel，本函数只负责取到那张表。

    Raises:
        NotImplementedError: 模型口径尚未接线（S2 只落公式口径；模型口径的
            滚动训练接线见施工图 §4.2）。
    """
    if isinstance(spec.combine, ModelSpec):
        msg = (
            "模型口径的 alpha（ModelSpec）尚未接线。契约已定：ml/models/ 训练后"
            "产出 ScorePanel（date × symbol 打分，ADR-0009），本函数负责取表。"
            "接线前请用 CombineSpec 的公式口径。"
        )
        raise NotImplementedError(msg)

    panels = {
        name: ctx.factor_panels[name]
        for name in spec.factors
        if name in ctx.factor_panels
    }
    if not panels:
        return pd.DataFrame(
            0.0, index=ctx.close_panel.index, columns=ctx.close_panel.columns
        )
    return combine(
        panels,
        spec=spec.combine,
        returns=ctx.derived_returns(),
        close=ctx.close_panel,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 第 2 段：个股（选股 + 配权）
# ═══════════════════════════════════════════════════════════════════════════


def build_weights(
    alpha: pd.DataFrame,
    spec: SelectionSpec,
    ctx: StrategyContext | None = None,
) -> pd.DataFrame:
    """打分表 → date × symbol 权重表。

    ``spec.weighting`` 当前唯一实现是 ``"equal"``（top-k 等权）。这个参数
    **就是将来接约束求解的插座**：加一个 ``"optimized"` 实现即可，上游两段
    的签名一个字不改。ADR-0014 把组合优化列为范围外，所以本期只有等权。
    """
    if spec.weighting != "equal":
        msg = (
            f"weighting={spec.weighting!r} 尚无实现。当前只支持 'equal'"
            "（top-k 等权）。约束求解按 ADR-0014 已移出主链到 portfolio_lab/，"
            "接回来时在这里加一个分支即可，不改 AlphaSpec/SelectionSpec 签名。"
        )
        raise NotImplementedError(msg)

    masked = alpha
    if ctx is not None and ctx.close_panel is not None and not ctx.close_panel.empty:
        masked = alpha.reindex(
            index=ctx.close_panel.index, columns=ctx.close_panel.columns
        )
    weights = topk_equal_weights(masked, spec.top_k)
    if weights.empty:
        return weights
    return apply_rebalance_mask(weights, spec.rebalance_days).astype(float)


# ═══════════════════════════════════════════════════════════════════════════
# 第 3 段：执行（唯一实现，ADR-0005）
# ═══════════════════════════════════════════════════════════════════════════


def execute(
    weights: pd.DataFrame,
    spec: RunSpec,
    close: pd.DataFrame,
    benchmark: pd.Series | None = None,
) -> StrategyBacktest:
    """权重表 → 收益/成本/换手/指标。委托 ``run_strategy_backtest``。"""
    from analysis_v2.backtesting.strategy_runner import run_strategy_backtest

    return run_strategy_backtest(
        weights,
        close,
        costs=spec.costs,
        initial_capital=spec.initial_capital,
        enforce_t_plus_1=spec.execution_lag >= 1,
        benchmark=benchmark,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 一把梭
# ═══════════════════════════════════════════════════════════════════════════


def run(
    spec: StrategySpec,
    ctx: StrategyContext,
    benchmark: pd.Series | None = None,
) -> dict[str, Any]:
    """跑完三段，返回可溯源的结果。

    Returns:
        ``{"spec": ..., "metrics": ..., "weights": ..., "nav": ..., "alpha": ...}``
        —— ``spec`` 原样带回，保证任何一行结果都能追回是哪组参数跑出来的。
    """
    alpha = build_alpha(spec.alpha, ctx)
    weights = build_weights(alpha, spec.selection, ctx)
    bt = execute(weights, spec.run, ctx.close_panel, benchmark)
    result = bt.result
    return {
        "spec": spec,
        "metrics": {
            "annual_return": float(result.annual_return),
            "sharpe_ratio": float(result.sharpe_ratio),
            "max_drawdown": float(result.max_drawdown),
            "win_rate": float(result.win_rate),
            "turnover": float(bt.turnover.sum()),
            "in_sample": spec.alpha.is_in_sample,
        },
        "weights": bt.weights,
        "nav": pd.Series(result.equity_curve or [], dtype=float),
        "alpha": alpha,
    }


__all__ = ["build_alpha", "build_weights", "execute", "run"]

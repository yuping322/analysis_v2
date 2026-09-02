"""ADR-0014 回归：StrategyMeta 不再有 constraints 字段。

T3 给 ``StrategyMeta`` 加了 ``constraints: ConstraintSet | None`` 字段，
但主链上从未有任何代码读过它——`grep -rn "\\.constraints" analysis_v2/strategies/`
只命中声明与字段注册。ADR-0014 把组合构建层整体移入 ``portfolio_lab/``，
该字段一并删除。

留这条测试是为了拦住"顺手加回来"：若将来单策略要接约束求解，
按 ``docs/design/single_strategy_consolidation_design_20260901.md`` §2.2 走
``SelectionSpec.weighting`` 这个插座，不要恢复本字段。
"""

from __future__ import annotations

import dataclasses


def test_strategy_meta_has_no_constraints_field() -> None:
    from analysis_v2.strategies.config import StrategyMeta

    names = {f.name for f in dataclasses.fields(StrategyMeta)}
    assert "constraints" not in names, (
        "StrategyMeta.constraints 已随 ADR-0014 移除；组合约束属于 portfolio_lab"
    )


def test_existing_strategy_registry_still_loads() -> None:
    """删除字段后 ALL_STRATEGIES 仍须全部可构造（原 T3 §5 判据 4 的回归）。"""
    from analysis_v2.strategies.registry import ALL_STRATEGIES

    assert len(ALL_STRATEGIES) >= 100

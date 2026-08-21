"""
Contract tests: ConstraintSet (T3).

Validates:
- the nine managers' product-line configs (T3_constraint_set.md §3.4) each
  construct and pass validate_constraint_set() — this is the task's
  acceptance bar, not an optional example set;
- the mutual-exclusion rules in validate_constraint_set() each have at
  least one violating case that raises ContractError;
- ConstraintSet is immutable (frozen dataclass);
- StrategyMeta gained the constraints field without breaking the existing
  strategy registry.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.constraints import (
    ConstraintSet,
    validate_constraint_set,
)
from analysis_v2.core.contracts import ContractError

# ═══════════════════════════════════════════════════════════════════════════
# §3.4 — 九家配置映射（本任务的验收标准）
# ═══════════════════════════════════════════════════════════════════════════


def _mengxi_a500() -> ConstraintSet:
    """蒙玺 A500 指增."""
    return ConstraintSet(
        benchmark="csi_a500",
        active_stock_dev=0.01,
        style_bounds=0.3,
        industry_dev=0.02,
        constituent_min=0.80,
        min_holdings=300,
        max_holdings=600,
    )


def _lianghui_300_neutral_long_leg() -> ConstraintSet:
    """量派 300 中性多头腿."""
    return ConstraintSet(
        benchmark="csi300",
        style_bounds=0.1,
        industry_dev=0.02,
        abs_stock_cap=0.01,
        constituent_min=0.80,
        objective="sharpe",
    )


def _yanfu_csi_allshare() -> ConstraintSet:
    """衍复 中证全指指增."""
    return ConstraintSet(
        benchmark="csi_allshare",
        active_stock_dev=0.02,
        style_bounds=0.3,
        bucket_fit=0.25,
        min_holdings=4000,
    )


def _longqi_dual_innovation() -> ConstraintSet:
    """龙旗 双创精选 — 分层市值 cap，绝对收益模式（无 benchmark）."""
    tiered_cap = pd.Series(
        {
            "688981.SH": 0.05,  # 1000亿以上
            "300750.SZ": 0.03,  # 500-1000亿
            "300059.SZ": 0.01,  # 其余
        }
    )
    return ConstraintSet(
        benchmark=None,
        abs_stock_cap=tiered_cap,
        style_penalty=0.5,
    )


def _juejin_csi2000() -> ConstraintSet:
    """聚宽 2000 指增."""
    return ConstraintSet(
        benchmark="csi2000",
        abs_stock_cap=0.005,
        style_bounds={"Size": 0.2, "*": 0.5},
        industry_dev=0.05,
        mcap_bounds=(20e8, math.inf),
    )


def _mingxi_csi300() -> ConstraintSet:
    """明汯 300 指增."""
    return ConstraintSet(
        benchmark="csi300",
        abs_stock_cap=0.05,
        industry_dev=0.02,
        industry_overrides={
            "银行": (-0.05, 0.02),
            "非银金融": (-0.05, 0.02),
        },
        constituent_min=0.90,
    )


def _chengqi_csi500() -> ConstraintSet:
    """诚奇 500 指增."""
    return ConstraintSet(
        benchmark="csi500",
        abs_stock_cap=0.001,
        industry_dev=0.08,
        style_bounds=0.3,
        constituent_min=0.70,
    )


def _luminto_dividend() -> ConstraintSet:
    """鲁民投 红利指增."""
    return ConstraintSet(
        benchmark="csi_dividend",
        industry_dev=0.03,
        style_bounds=0.5,
        constituent_min=0.70,
        min_holdings=180,
        te_target=0.015,
    )


def _lianghui_cta() -> ConstraintSet:
    """量派 CTA — 绝对收益、允许做空.

    T3_constraint_set.md §3.4 的字面配置只写了
    ``allow_short=True, abs_stock_cap=0.06, benchmark=None``，没有提到
    abs_stock_floor。但 abs_stock_floor 默认值是 0.0（多头下限），如果
    allow_short=True 却保留这个默认值，floor 仍然禁止任何负仓位，
    allow_short 形同虚设 —— 这与 validate_constraint_set 的方向一致性
    检查（§3.2 第 4 条 "allow_short=True 时 abs_stock_floor 必须为负"）
    直接冲突。判定这是示例表的省略而非本意，据此在 fixture 里补上对称的
    负 floor（-0.06），并在任务总结里报告这个发现。
    """
    return ConstraintSet(
        benchmark=None,
        allow_short=True,
        abs_stock_cap=0.06,
        abs_stock_floor=-0.06,
    )


NINE_MANAGER_CONFIGS = {
    "蒙玺 A500 指增": _mengxi_a500,
    "量派 300 中性多头腿": _lianghui_300_neutral_long_leg,
    "衍复 中证全指指增": _yanfu_csi_allshare,
    "龙旗 双创精选": _longqi_dual_innovation,
    "聚宽 2000 指增": _juejin_csi2000,
    "明汯 300 指增": _mingxi_csi300,
    "诚奇 500 指增": _chengqi_csi500,
    "鲁民投 红利指增": _luminto_dividend,
    "量派 CTA": _lianghui_cta,
}


@pytest.mark.parametrize(
    "name", list(NINE_MANAGER_CONFIGS), ids=list(NINE_MANAGER_CONFIGS)
)
def test_nine_manager_configs_construct_and_validate(name):
    cs = NINE_MANAGER_CONFIGS[name]()
    assert isinstance(cs, ConstraintSet)
    validated = validate_constraint_set(cs)
    assert validated is cs


def test_nine_manager_configs_cover_all_nine():
    assert len(NINE_MANAGER_CONFIGS) == 9


# ═══════════════════════════════════════════════════════════════════════════
# 互斥规则 — 每条规则至少一个违反用例
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"active_stock_dev": 0.01}, id="benchmark_none+active_stock_dev"),
        pytest.param({"industry_dev": 0.02}, id="benchmark_none+industry_dev"),
        pytest.param({"constituent_min": 0.5}, id="benchmark_none+constituent_min"),
        pytest.param({"bucket_fit": 0.1}, id="benchmark_none+bucket_fit"),
    ],
)
def test_benchmark_none_rejects_relative_fields(kwargs):
    cs = ConstraintSet(benchmark=None, **kwargs)
    with pytest.raises(ContractError, match="benchmark"):
        validate_constraint_set(cs)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"allow_short": True, "abs_stock_floor": 0.0},
            id="allow_short+non_negative_floor",
        ),
        pytest.param(
            {"allow_short": False, "abs_stock_floor": -0.01},
            id="no_short+negative_floor",
        ),
    ],
)
def test_allow_short_and_floor_direction_must_agree(kwargs):
    cs = ConstraintSet(**kwargs)
    with pytest.raises(ContractError):
        validate_constraint_set(cs)


def test_min_holdings_must_not_exceed_max_holdings():
    cs = ConstraintSet(min_holdings=600, max_holdings=300)
    with pytest.raises(ContractError, match="min_holdings"):
        validate_constraint_set(cs)


def test_constituent_min_out_of_unit_interval_rejected():
    cs = ConstraintSet(benchmark="csi300", constituent_min=1.5)
    with pytest.raises(ContractError, match="constituent_min"):
        validate_constraint_set(cs)


def test_invalid_objective_rejected():
    # Literal["utility", "sharpe", "alpha_max"] is not runtime-enforced by
    # dataclasses, so validate_constraint_set is the actual gate.
    cs = ConstraintSet(objective="min_variance")  # type: ignore[arg-type]
    with pytest.raises(ContractError, match="objective"):
        validate_constraint_set(cs)


# ═══════════════════════════════════════════════════════════════════════════
# 不可变性
# ═══════════════════════════════════════════════════════════════════════════


def test_constraint_set_is_frozen():
    cs = ConstraintSet(benchmark="csi300", active_stock_dev=0.01)
    with pytest.raises(AttributeError):
        cs.active_stock_dev = 0.05  # type: ignore[misc]


# ═══════════════════════════════════════════════════════════════════════════
# StrategyMeta 回归：新增 constraints 字段不影响既有策略注册表
# ═══════════════════════════════════════════════════════════════════════════


def test_strategy_meta_constraints_field_defaults_to_none():
    from analysis_v2.strategies.config import StrategyMeta

    meta = StrategyMeta(name="unit_test_dummy", weights={"factor_a": 1.0})
    assert meta.constraints is None


def test_strategy_meta_accepts_constraint_set():
    from analysis_v2.strategies.config import StrategyMeta

    cs = ConstraintSet(benchmark="csi300", active_stock_dev=0.01)
    meta = StrategyMeta(
        name="unit_test_dummy_with_constraints",
        weights={"factor_a": 1.0},
        constraints=cs,
    )
    assert meta.constraints is cs


def test_existing_strategy_registry_still_loads():
    """ALL_STRATEGIES must still construct every StrategyMeta after the
    constraints field was added (backward compatibility, T3 §5 判据 4)."""
    from analysis_v2.strategies.registry import ALL_STRATEGIES

    assert len(ALL_STRATEGIES) >= 100
    for meta in ALL_STRATEGIES.values():
        assert meta.constraints is None

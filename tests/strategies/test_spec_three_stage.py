"""StrategySpec 三段装配的契约测试（ADR-0014 §S2）。

重点验证的不是"跑得通"，而是三段**可以分别调用**——这是与
``protocol.generate()`` 把打分/选股/配权焊在一起最大的差别。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.combine.spec import CombineSpec, WeightComposeSpec
from analysis_v2.strategies.build import build_alpha, build_weights, execute, run
from analysis_v2.strategies.context import StrategyContext
from analysis_v2.strategies.spec import (
    AlphaSpec,
    ModelSpec,
    RunSpec,
    SelectionSpec,
    StrategySpec,
    from_meta,
)


def _ctx() -> StrategyContext:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2024-01-02", periods=80)
    cols = [f"S{i:03d}.SZ" for i in range(25)]
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0003, 0.015, (80, 25)), axis=0)) * 10.0,
        index=idx,
        columns=cols,
    )
    panels = {
        name: pd.DataFrame(rng.normal(0, 1, (80, 25)), index=idx, columns=cols)
        for name in ("f_a", "f_b")
    }
    return StrategyContext(factor_panels=panels, close_panel=close)


def _spec(**selection_kwargs) -> StrategySpec:
    return StrategySpec(
        name="unit",
        alpha=AlphaSpec(
            name="unit",
            factors={"f_a": 1.0, "f_b": -1.0},
            combine=CombineSpec(
                directional_weights={"f_a": 1.0, "f_b": -1.0},
                standardize="zscore",
                weight_compose=WeightComposeSpec(op="equal"),
            ),
        ),
        selection=SelectionSpec(
            **{"top_k": 5, "rebalance_days": 1, **selection_kwargs}
        ),
        run=RunSpec(),
    )


class TestThreeStagesAreSeparable:
    def test_alpha_alone(self) -> None:
        ctx = _ctx()
        alpha = build_alpha(_spec().alpha, ctx)
        assert alpha.shape == ctx.close_panel.shape
        assert np.isfinite(alpha.to_numpy()).any()

    def test_weights_alone(self) -> None:
        ctx = _ctx()
        alpha = build_alpha(_spec().alpha, ctx)
        weights = build_weights(alpha, _spec().selection, ctx)
        row_sums = weights.sum(axis=1)
        nonzero = row_sums[row_sums > 0]
        assert not nonzero.empty
        assert np.allclose(nonzero.to_numpy(), 1.0)
        assert (weights > 0).sum(axis=1).max() <= 5

    def test_execute_alone(self) -> None:
        ctx = _ctx()
        weights = build_weights(build_alpha(_spec().alpha, ctx), _spec().selection, ctx)
        bt = execute(weights, RunSpec(), ctx.close_panel)
        assert bt.turnover.sum() > 0


class TestRunIsTraceable:
    def test_result_carries_spec_and_in_sample_flag(self) -> None:
        out = run(_spec(), _ctx())
        assert out["spec"] is not None
        assert out["metrics"]["in_sample"] is False
        assert set(out["metrics"]) >= {
            "annual_return",
            "sharpe_ratio",
            "max_drawdown",
            "turnover",
            "in_sample",
        }

    def test_in_sample_flag_set_for_full_period_ic(self) -> None:
        """ic_weighted 的 docstring 自己写明是 IN-SAMPLE，结果表必须标出来。"""
        spec = _spec()
        flagged = spec.with_params(**{"alpha.combine.weight_compose.op": "ic_weighted"})
        assert flagged.alpha.is_in_sample is True


class TestPlugPointsAreExplicit:
    def test_optimized_weighting_raises_with_pointer(self) -> None:
        """约束求解的插座留着，但本期没实现——报错要说清去哪找。"""
        ctx = _ctx()
        alpha = build_alpha(_spec().alpha, ctx)
        with pytest.raises(NotImplementedError, match="portfolio_lab"):
            build_weights(alpha, SelectionSpec(weighting="optimized"), ctx)

    def test_model_based_alpha_raises_with_contract(self) -> None:
        ctx = _ctx()
        spec = AlphaSpec(name="m", factors={"f_a": 1.0}, combine=ModelSpec())
        with pytest.raises(NotImplementedError, match="ScorePanel"):
            build_alpha(spec, ctx)


class TestParamSweepSurface:
    def test_with_params_is_pure(self) -> None:
        spec = _spec()
        changed = spec.with_params(
            **{"selection.top_k": 12, "alpha.combine.weight_compose.window": 90}
        )
        assert changed.selection.top_k == 12
        assert changed.alpha.combine.weight_compose.window == 90
        # 原对象不变——参数扫描要能安全地并发展开
        assert spec.selection.top_k == 5
        assert spec.alpha.combine.weight_compose.window == 60

    def test_unknown_section_rejected(self) -> None:
        with pytest.raises(ValueError, match="未知的段"):
            _spec().with_params(**{"nope.top_k": 1})

    def test_bare_path_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"段\.字段"):
            _spec().with_params(top_k=1)


class TestFromMeta:
    def test_maps_existing_strategy_meta(self) -> None:
        from analysis_v2.strategies.config import StrategyMeta

        spec = from_meta(StrategyMeta(name="legacy", weights={"f_a": 1.0}, top_k=17))
        assert spec.name == "legacy"
        assert spec.selection.top_k == 17
        assert spec.alpha.factors == {"f_a": 1.0}

    def test_registry_strategies_all_convertible(self) -> None:
        """107 个存量 StrategyMeta 必须全都能机械映射过去。"""
        from analysis_v2.strategies.registry import ALL_STRATEGIES

        converted = [from_meta(meta) for meta in ALL_STRATEGIES.values()]
        assert len(converted) == len(ALL_STRATEGIES)
        assert all(s.name for s in converted)

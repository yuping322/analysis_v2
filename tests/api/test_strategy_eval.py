"""参数 → 一行结果的出口契约（ADR-0014 §S3）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.api.strategy_eval import RESULT_COLUMNS, eval_strategy, sweep
from analysis_v2.factors.combine.spec import CombineSpec, WeightComposeSpec
from analysis_v2.strategies.context import StrategyContext
from analysis_v2.strategies.spec import AlphaSpec, SelectionSpec, StrategySpec


def _ctx() -> StrategyContext:
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2024-01-02", periods=90)
    cols = [f"S{i:03d}.SZ" for i in range(30)]
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0003, 0.015, (90, 30)), axis=0)) * 10.0,
        index=idx,
        columns=cols,
    )
    panels = {
        n: pd.DataFrame(rng.normal(0, 1, (90, 30)), index=idx, columns=cols)
        for n in ("f_a", "f_b")
    }
    return StrategyContext(factor_panels=panels, close_panel=close)


def _spec() -> StrategySpec:
    return StrategySpec(
        name="sweep_unit",
        alpha=AlphaSpec(
            name="sweep_unit",
            factors={"f_a": 1.0, "f_b": 1.0},
            combine=CombineSpec(
                directional_weights={"f_a": 1.0, "f_b": 1.0},
                standardize="zscore",
                weight_compose=WeightComposeSpec(op="equal"),
            ),
        ),
        selection=SelectionSpec(top_k=5, rebalance_days=5),
    )


def test_eval_strategy_returns_traceable_result() -> None:
    out = eval_strategy(_spec(), _ctx())
    assert out["spec"].name == "sweep_unit"
    assert "sharpe_ratio" in out["metrics"]


def test_sweep_one_row_per_combination() -> None:
    table = sweep(
        _spec(),
        {"selection.top_k": (5, 10), "selection.rebalance_days": (1, 5)},
        _ctx(),
    )
    assert list(table.columns) == list(RESULT_COLUMNS)
    assert len(table) == 4
    assert table["params"].nunique() == 4


def test_sweep_sorted_by_sharpe() -> None:
    table = sweep(_spec(), {"selection.top_k": (5, 10, 15)}, _ctx())
    assert table["sharpe_ratio"].is_monotonic_decreasing


def test_empty_grid_runs_baseline_once() -> None:
    table = sweep(_spec(), {}, _ctx())
    assert len(table) == 1
    assert table.loc[0, "params"] == "-"


def test_in_sample_column_is_present_and_correct() -> None:
    """全样本 IC 的口径必须在结果表里标出来。"""
    table = sweep(
        _spec(),
        {"alpha.combine.weight_compose.op": ("equal", "ic_weighted")},
        _ctx(),
    )
    flags = dict(zip(table["params"], table["in_sample"], strict=True))
    assert flags["alpha.combine.weight_compose.op=equal"] is False
    assert flags["alpha.combine.weight_compose.op=ic_weighted"] is True


class TestCliGridParser:
    """`strategy eval --params` 的网格解析（ADR-0014 §S3）。"""

    def test_parses_paths_and_casts_values(self) -> None:
        from analysis_v2.cli_commands.strategy_commands import _parse_grid

        grid = _parse_grid(
            "selection.top_k=10,20;alpha.combine.weight_compose.window=30,60.5,auto"
        )
        assert grid["selection.top_k"] == (10, 20)
        assert grid["alpha.combine.weight_compose.window"] == (30, 60.5, "auto")

    def test_empty_means_baseline_only(self) -> None:
        from analysis_v2.cli_commands.strategy_commands import _parse_grid

        assert _parse_grid(None) == {}
        assert _parse_grid("") == {}

    def test_malformed_chunk_rejected(self) -> None:
        import pytest

        from analysis_v2.cli_commands.strategy_commands import _parse_grid

        with pytest.raises(ValueError, match="路径=值"):
            _parse_grid("selection.top_k")

    def test_subcommand_is_registered(self) -> None:
        import argparse

        from analysis_v2.cli_commands.strategy_commands import register

        parser = argparse.ArgumentParser()
        register(parser.add_subparsers())
        args = parser.parse_args(
            ["strategy", "eval", "--alpha", "x", "--start", "a", "--end", "b"]
        )
        assert args.handler.__name__ == "_cmd_eval"

"""ComposeOp contract — improvement I2 §接口契约单元测试.

For each registered op:

  - 可重入 (re-entrant): two calls with identical inputs produce identical outputs
  - 输出 shape = close_panel.shape
  - 无副作用: factor_panels not mutated
  - 不依赖 close 之外的隐藏状态

Also covers drift detector (fusion vs runtime formula consistency).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies._runtime.registry import (
    list_compose_ops,
    get_compose_op,
)
from analysis_v2.strategies._runtime.weight.compose import (
    _ParamWrapper,
    resolve_compose_op,
)
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec


def _panels(n_dates: int = 40, n_symbols: int = 30, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor_panels = {
        "f1": pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        ),
        "f2": pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        ),
    }
    close = pd.DataFrame(
        rng.normal(100, 1, (n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    returns = close.pct_change(fill_method=None).shift(-1)
    return factor_panels, returns, close


def _meta(op: str, **kwargs) -> StrategyMeta:
    spec = WeightComposeSpec.parse(op) if ":" in op else WeightComposeSpec(op=op)
    return StrategyMeta(
        name=f"test_{op}",
        directional_weights={"f1": 1.0, "f2": -0.5},
        standardize="zscore",
        weight_compose=spec,
        **kwargs,
    )


OPS_NEEDING_RETURNS = {"ic_weighted", "ir_weighted", "rolling_ic"}
ALL_REGISTERED_OPS = sorted(set(list_compose_ops()))

# T9: return_drawdown_ratio raises unless the caller explicitly opts into
# either a real `signal_equity_curves` kwarg or the IC-proxy degrade path
# (T9 §7: never a silent fallback); cap_weights' registry default (cap=0.3)
# is mathematically infeasible for the 2-factor fixture panel below (need
# cap >= 1/2 = 0.5) — the generic sweep calls every op with no extra
# kwargs, so both need an op-specific kwarg to run at all.
EXTRA_KWARGS: dict[str, dict[str, object]] = {
    "return_drawdown_ratio": {"use_ic_proxy": True},
    "cap_weights": {"cap": 0.6},
}


def _kwargs_for(op_name: str) -> dict[str, object]:
    return EXTRA_KWARGS.get(op_name, {})


class TestRegisteredOps:
    @pytest.mark.parametrize("op_name", ALL_REGISTERED_OPS)
    def test_op_is_registered(self, op_name: str) -> None:
        op = get_compose_op(op_name)
        # Protocol sanity check
        assert op is not None

    @pytest.mark.parametrize(
        "op_name",
        sorted(set(ALL_REGISTERED_OPS) - {"ic_weighted", "ir_weighted", "rolling_ic"}),
    )
    def test_no_returns_ops_have_correct_shape(self, op_name: str) -> None:
        factor_panels, returns, close = _panels()
        meta = _meta(op_name)
        op = get_compose_op(op_name)
        out = op(factor_panels, returns, close, meta, **_kwargs_for(op_name))
        assert out.shape == close.shape

    @pytest.mark.parametrize("op_name", sorted(OPS_NEEDING_RETURNS))
    def test_returns_ops_have_correct_shape(self, op_name: str) -> None:
        factor_panels, returns, close = _panels()
        meta = _meta(op_name)
        op = get_compose_op(op_name)
        out = op(factor_panels, returns, close, meta)
        assert out.shape == close.shape

    @pytest.mark.parametrize("op_name", ALL_REGISTERED_OPS)
    def test_re_entrant(self, op_name: str) -> None:
        factor_panels, returns, close = _panels()
        meta = _meta(op_name)
        op = get_compose_op(op_name)
        kwargs = _kwargs_for(op_name)
        out1 = op(factor_panels, returns, close, meta, **kwargs)
        out2 = op(factor_panels, returns, close, meta, **kwargs)
        pd.testing.assert_frame_equal(out1, out2)

    @pytest.mark.parametrize("op_name", ALL_REGISTERED_OPS)
    def test_no_input_mutation(self, op_name: str) -> None:
        factor_panels, returns, close = _panels()
        snapshot = {k: v.copy(deep=True) for k, v in factor_panels.items()}
        snapshot_close = close.copy(deep=True)
        meta = _meta(op_name)
        op = get_compose_op(op_name)
        op(factor_panels, returns, close, meta, **_kwargs_for(op_name))
        for k, v in factor_panels.items():
            pd.testing.assert_frame_equal(v, snapshot[k])
        pd.testing.assert_frame_equal(close, snapshot_close)

    @pytest.mark.parametrize("op_name", ALL_REGISTERED_OPS)
    def test_close_copy_independence(self, op_name: str) -> None:
        """Re-running with a deep copy of close must produce identical output."""
        factor_panels, returns, close = _panels()
        meta = _meta(op_name)
        op = get_compose_op(op_name)
        kwargs = _kwargs_for(op_name)
        out1 = op(factor_panels, returns, close, meta, **kwargs)
        out2 = op(factor_panels, returns, close.copy(deep=True), meta, **kwargs)
        pd.testing.assert_frame_equal(out1, out2)


class TestParamWrapper:
    def test_param_wrapper_for_rolling_ic(self) -> None:
        op = resolve_compose_op("rolling_ic:60d")
        # _ParamWrapper delegates to base op with window param
        assert isinstance(op, _ParamWrapper)

    def test_simple_resolve(self) -> None:
        op = resolve_compose_op("equal")
        assert not isinstance(op, _ParamWrapper)


class TestDriftDetector:
    """Drift detector skeleton: runs all 4 main ops on synthetic data."""

    def test_run_all_drift_checks_returns_list(self) -> None:
        from analysis_v2.strategies._runtime.weight._fusion_adapter import (
            run_all_drift_checks,
        )

        results = run_all_drift_checks()
        assert isinstance(results, list)
        assert len(results) >= 4
        for r in results:
            assert "op" in r
            assert "status" in r

"""Foundation contract freeze — the strategy base is sealed.

The strategy foundation (StrategyMeta fields, compose ops, overlays,
protocol, seam entry points) is frozen as of 2026-07-17. New strategies
either express themselves with this surface or live as standalone
algorithm classes — the base itself does not grow incrementally.

Any change that fails these tests is a deliberate foundation revision:
it requires updating this file AND docs/tasks/add_strategy.md in the
same commit, with the rationale in the commit message.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

# ── 1. StrategyMeta field surface (I7 freeze) ───────────────────────────

FROZEN_META_FIELDS = frozenset(
    {
        # base (16)
        "name",
        "display",
        "group",
        "weights",
        "description",
        "factors_needed",
        "holding_periods",
        "version",
        "strategy_class",
        "author",
        "tags",
        "config",
        "created_at",
        "updated_at",
        "status",
        "stop_loss_config",
        # P0 declarative shell (8)
        "directional_weights",
        "negate_factors",
        "cross_section_weighting",
        "standardize",
        "weight_compose",
        "top_k",
        "rebalance_days",
        "min_factors_required",
        # T3 (2026-08-21) — declared foundation revision, see
        # docs/plans/backend_tasks/T3_constraint_set.md and
        # docs/tasks/add_strategy.md. Optional (default None); does not
        # touch the sealed P0 declarative shell or the compile/execute/
        # compare seam — it is inert metadata until a T4 consumer reads it.
        "constraints",
    }
)


def test_strategy_meta_fields_frozen() -> None:
    from dataclasses import fields

    from analysis_v2.strategies.config import StrategyMeta

    actual = {f.name for f in fields(StrategyMeta)}
    assert actual == FROZEN_META_FIELDS, (
        f"StrategyMeta field surface changed.\n"
        f"  added:   {sorted(actual - FROZEN_META_FIELDS)}\n"
        f"  removed: {sorted(FROZEN_META_FIELDS - actual)}\n"
        "The foundation is sealed (I7). Overlay/strategy-specific options "
        "go in the `config` dict, not new top-level fields."
    )


# ── 2. Compose op set ───────────────────────────────────────────────────

FROZEN_COMPOSE_OPS = frozenset(
    {
        "equal",
        "ic_weighted",
        "ir_weighted",
        "rolling_ic",
        "risk_parity",
        "inverse_vol",
        # T9 (docs/plans/backend_tasks/T9_fusion_ops.md, 2026-08-21): fusion
        # ops requested by 龙旗/鸣石/诚奇 profiles — corr-penalized IC
        # weighting, return/drawdown-ratio weighting, and two decorators
        # (weight cap, decay-tier gating) also registered by name so
        # ``resolve_compose_op`` resolves them directly.
        "corr_penalized",
        "return_drawdown_ratio",
        "cap_weights",
        "decay_gated",
    }
)


def test_compose_ops_frozen() -> None:
    from analysis_v2.strategies._runtime.registry import (
        get_compose_op,
        list_compose_ops,
    )
    from analysis_v2.strategies.config import VALID_WEIGHT_COMPOSE_OPS

    assert frozenset(VALID_WEIGHT_COMPOSE_OPS) == FROZEN_COMPOSE_OPS
    get_compose_op("equal")  # forces self-registration
    assert frozenset(list_compose_ops()) == FROZEN_COMPOSE_OPS


# ── 3. Overlay set, order, and config keys ─────────────────────────────

FROZEN_OVERLAY_ORDER = (
    "calendar_cash",
    "regime_cash",
    "breadth",
    "universe",
    "industry_cap",
    "near_limit_up",
)

FROZEN_OVERLAY_CONFIG_KEYS = {
    "calendar_cash": "calendar_cash_months",
    "regime_cash": "regime_cash_gate",
    "breadth": "breadth_gate",
    "universe": "universe_filter",
    "industry_cap": "industry_cap_pct",
    "near_limit_up": "near_limit_up_filter",
}


def test_overlays_frozen() -> None:
    from analysis_v2.strategies._runtime.overlays import (
        OVERLAY_CONFIG_KEYS,
        OVERLAY_ORDER,
    )
    from analysis_v2.strategies._runtime.registry import get_overlay, list_overlays

    assert OVERLAY_ORDER == FROZEN_OVERLAY_ORDER
    assert OVERLAY_CONFIG_KEYS == FROZEN_OVERLAY_CONFIG_KEYS
    get_overlay("regime_cash")  # forces self-registration
    assert frozenset(list_overlays()) == frozenset(FROZEN_OVERLAY_ORDER)


# ── 4. Seam entry points keep their shapes ─────────────────────────────


def test_seam_signatures_frozen() -> None:
    from analysis_v2.backtesting.strategy_runner import (
        execute_weights,
        run_strategy_backtest,
    )
    from analysis_v2.strategies.compiler import (
        apply_overlays,
        build_strategy,
        run_registered_strategy,
    )

    assert list(inspect.signature(build_strategy).parameters) == ["meta", "providers"]
    assert list(inspect.signature(run_registered_strategy).parameters) == [
        "name",
        "context",
        "backtest",
    ]
    assert list(inspect.signature(apply_overlays).parameters) == [
        "weights",
        "meta",
        "context",
    ]
    assert list(inspect.signature(run_strategy_backtest).parameters) == [
        "weights",
        "close",
        "costs",
        "initial_capital",
        "enforce_t_plus_1",
        "benchmark",
    ]
    assert list(inspect.signature(execute_weights).parameters) == [
        "weights",
        "returns",
        "costs",
        "execution_lag",
    ]


def test_strategy_protocol_frozen() -> None:
    from analysis_v2.strategies.protocol import Strategy

    sig = inspect.signature(Strategy.generate)
    assert list(sig.parameters) == ["self", "factor_panels", "close_panel", "kwargs"]


# ── 5. Overlays work on the pure-declarative path (post-mask, daily) ───


@pytest.fixture
def declarative_setup():
    from analysis_v2.strategies._runtime.selection import apply_rebalance_mask
    from analysis_v2.strategies.compiler import apply_overlays, build_strategy
    from analysis_v2.strategies.config import StrategyMeta
    from analysis_v2.strategies.context import RuntimeProviders, StrategyContext

    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=40)
    syms = [f"S{i}" for i in range(12)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (40, 12)), axis=0)),
        index=dates,
        columns=syms,
    )
    f1 = pd.DataFrame(rng.normal(size=(40, 12)), index=dates, columns=syms)

    def run(config: dict | None, **ctx_extras):
        meta = StrategyMeta(
            name="t",
            directional_weights={"f1": 1.0},
            min_factors_required=1,
            top_k=3,
            rebalance_days=1,
            config=config or {},
        )
        ctx = StrategyContext(factor_panels={"f1": f1}, close_panel=close, **ctx_extras)
        strategy = build_strategy(meta, RuntimeProviders(context=ctx))
        w = strategy.generate(
            {"f1": f1}, close, context=ctx, returns_panel=ctx.derived_returns()
        )
        w = apply_rebalance_mask(w, 5)
        return apply_overlays(w, meta, ctx)

    return run, dates


def test_declarative_overlays_noop_without_config(declarative_setup) -> None:
    run, _ = declarative_setup
    w_plain = run(None)
    w_chained = run({})
    pd.testing.assert_frame_equal(w_plain, w_chained)
    assert (w_plain.sum(axis=1).iloc[5:] > 0.99).all()


def test_declarative_regime_gate_acts_daily(declarative_setup) -> None:
    """A regime gate configured via meta.config must zero a NON-rebalance day."""
    run, dates = declarative_setup
    bear_day = dates[7]  # 5d grid anchored at dates[0] -> 7 is mid-holding
    labels = pd.Series("bull", index=dates)
    labels.loc[bear_day] = "bear"

    gated = run(
        {"regime_cash_gate": {"cash_pct_by_label": {"bear": 1.0}}},
        regime_labels=labels,
    )
    ungated = run(None, regime_labels=labels)

    assert gated.loc[bear_day].sum() == pytest.approx(0.0), (
        "regime gate must act daily on held positions (post-mask)"
    )
    assert ungated.loc[bear_day].sum() == pytest.approx(1.0)
    # All other days untouched
    other = [d for d in dates if d != bear_day]
    pd.testing.assert_frame_equal(gated.loc[other], ungated.loc[other])


def test_declarative_calendar_gate_via_config(declarative_setup) -> None:
    run, dates = declarative_setup
    gated = run({"calendar_cash_months": [1]})  # all fixture dates are Jan/Feb
    jan = dates[dates.month == 1]
    feb = dates[dates.month == 2]
    assert (gated.loc[jan].sum(axis=1) == 0).all()
    if len(feb):
        assert gated.loc[feb].sum(axis=1).iloc[-1] > 0.99

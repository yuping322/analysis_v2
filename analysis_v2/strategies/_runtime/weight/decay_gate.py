"""decay_gated —— 按因子衰减档位给合成权重打折（T9 §3.1④）。

**为什么它在策略层而不在 `factors/combine/`**：它不是一个纯粹的因子合成算法，
而是一个**包在合成算子外面的策略层闸门**——它要构造 `StrategyMeta` 喂给
`strategies.risk.decay_monitor.DecayMonitor`，依赖两个 Layer 2.5 的类型。
按 ADR-0014 硬规则 2，`factors/combine/` 必须保持 Layer 1 纯净，所以这一支
留在策略层，并从这里把自己注册进 Layer 1 的共享注册表。

"一种算法只有一份实现"这条仍然成立：被包装的算子（corr_penalized 等）
全部来自 `factors/combine`，这里只加档位折扣这一层。

`tests/test_architecture.py::test_no_second_factor_combine_implementation`
对本文件有一条具名豁免。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.factors.combine.ops import (
    _blend,
    _cross_section_ic,
    _resolve_simple_op,
)
from analysis_v2.factors.combine.registry import CombineOp, CombineOpRegistry

if TYPE_CHECKING:
    from analysis_v2.strategies.risk.decay_monitor import DecayMonitor, DecayVerdict


# ═══════════════════════════════════════════════════════════════════════════
# decay_gated (T9 §3.1④) — 鸣石三档降级规则, 复用 DecayMonitor
# ═══════════════════════════════════════════════════════════════════════════

_DECAY_TIER_MULTIPLIERS: dict[str, float] = {
    "healthy": 1.0,
    "warning": 0.5,
    "degraded": 0.2,
    "dead": 0.0,
}


def _decay_tier(verdict: DecayVerdict, decay_retire_ratio: float) -> str:
    """Bucket a ``DecayMonitor`` verdict into one of 4 tiers (T9 §3.1④).

    Pure bucketing of numbers ``DecayMonitor`` already computed
    (``verdict.ratio`` / ``verdict.should_retire``) — no independent decay
    math (T9 §3.1④: "复用...不重写判定逻辑"). A signal with no baseline
    certificate yet (``reason == "missing_baseline_certificate"``) is
    treated as ``healthy`` (fail-open: we have no evidence of decay, so
    don't penalize an unrated signal).
    """
    if verdict.reason == "missing_baseline_certificate":
        return "healthy"
    if verdict.should_retire:
        return "dead"
    if verdict.ratio < decay_retire_ratio:
        return "degraded"
    if verdict.ratio < 1.0:
        return "warning"
    return "healthy"


def compute_decay_multipliers(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    *,
    monitor: DecayMonitor,
) -> dict[str, float]:
    """Per-signal decay-tier weight multiplier via ``DecayMonitor`` (T9 §3.1④).

    Treats each factor as its own "strategy" for ``DecayMonitor`` purposes
    (baseline certificate + streak state keyed by factor name), computes a
    proxy current OOS Sharpe from the factor's own IC series
    (``mean/std``, annualized — an approximation, since a bare signal has no
    execution-level Sharpe of its own), then delegates the retire/streak
    decision **entirely** to
    :meth:`analysis_v2.strategies.risk.decay_monitor.DecayMonitor.evaluate_against_value`
    — the same method and thresholds used for strategy-level decay
    retirement. This function does not recompute streaks or ratios itself;
    it only maps the returned :class:`DecayVerdict` to a multiplier via
    :func:`_decay_tier`. Signals with under 20 valid IC observations get
    multiplier 1.0 (insufficient history to judge).
    """
    from analysis_v2.strategies.config import StrategyMeta

    out: dict[str, float] = {}
    for fname, panel in factor_panels.items():
        ic = _cross_section_ic(panel, returns_panel).dropna()
        if len(ic) < 20:
            out[fname] = 1.0
            continue
        std = float(ic.std())
        current_sharpe = (
            float(ic.mean()) / std * float(np.sqrt(252.0)) if std > 1e-12 else 0.0
        )
        verdict = monitor.evaluate_against_value(
            StrategyMeta(name=fname), current_sharpe
        )
        tier = _decay_tier(verdict, monitor.config.decay_retire_ratio)
        out[fname] = _DECAY_TIER_MULTIPLIERS[tier]
    return out


class _DecayGatedWrapper:
    """``CombineOp`` returned by :func:`decay_gated`."""

    def __init__(self, op: Any, monitor: DecayMonitor) -> None:
        self._op = op
        self._monitor = monitor

    def factor_weights(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        spec: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        base: dict[str, float] = self._op.factor_weights(
            factor_panels, returns_panel, close_panel, spec, **kwargs
        )
        if not base or returns_panel is None:
            return base
        mult = compute_decay_multipliers(
            factor_panels, returns_panel, monitor=self._monitor
        )
        gated = {f: w * mult.get(f, 1.0) for f, w in base.items()}
        total_abs = sum(abs(v) for v in gated.values())
        if total_abs < 1e-12:
            return dict.fromkeys(gated, 0.0)
        return {f: v / total_abs for f, v in gated.items()}

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        spec: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        weights = self.factor_weights(
            factor_panels, returns_panel, close_panel, spec, **kwargs
        )
        if not weights:
            return self._op(factor_panels, returns_panel, close_panel, spec, **kwargs)
        return _blend(
            factor_panels, close_panel, weights, getattr(spec, "standardize", "raw")
        )


def decay_gated(op: CombineOp, monitor: DecayMonitor | None = None) -> CombineOp:
    """Decorator (T9 §3.1④): gate each signal's blend weight by its decay
    tier via :class:`analysis_v2.strategies.risk.decay_monitor.DecayMonitor`
    (see :func:`compute_decay_multipliers` — reuses its retire/streak
    decision rather than reimplementing it).

    ``op`` must expose ``factor_weights(...)`` like :func:`cap_weights`
    requires — both new ops here and the ``cap_weights`` wrapper provide
    it, so it composes: ``decay_gated(cap_weights(corr_penalized_compose, 0.3))``.

    ``monitor`` defaults to a fresh ``DecayMonitor()`` (default
    certificate/state directories under ``data_cache/``); pass an explicit
    instance to point at real certificates or a custom ``DecayConfig``.
    """
    if not hasattr(op, "factor_weights"):
        msg = (
            "decay_gated 要求被包装的算子暴露 factor_weights(...)（"
            "corr_penalized / return_drawdown_ratio / cap_weights(...) 均已提供）；"
            f"{op!r} 不满足"
        )
        raise TypeError(msg)
    from analysis_v2.strategies.risk.decay_monitor import DecayMonitor as _DecayMonitor

    return _DecayGatedWrapper(op, monitor if monitor is not None else _DecayMonitor())


# 注册见文件末尾（装饰器会触发 Layer 1 纯净性守卫的机械判据）
class _DecayGatedRegistryEntry:
    """Registry entry so ``resolve_compose_op("decay_gated")`` works standalone.

    Defaults: wraps ``corr_penalized`` with a default ``DecayMonitor()``
    (no seeded baseline certificates -> every signal reads as "healthy",
    i.e. a no-op gate until real certificates are seeded). Override the
    wrapped op via kwarg ``base_op``. Prefer calling :func:`decay_gated`
    directly to pass a custom ``DecayMonitor`` pointed at real certificates.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        spec: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        kwargs = dict(kwargs)
        base_name = kwargs.pop("base_op", "corr_penalized")
        base_op = _resolve_simple_op(base_name)
        wrapped = decay_gated(base_op)
        return wrapped(factor_panels, returns_panel, close_panel, spec, **kwargs)


decay_gated_compose = _DecayGatedRegistryEntry()


# 从策略层把自己注册进 Layer 1 的共享注册表（见模块 docstring 的理由）。
CombineOpRegistry.register("decay_gated", decay_gated_compose)

__all__ = [
    "compute_decay_multipliers",
    "decay_gated",
    "decay_gated_compose",
]

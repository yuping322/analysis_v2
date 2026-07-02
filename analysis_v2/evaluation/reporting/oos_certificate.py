from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.panel_utils import build_returns_panel

if TYPE_CHECKING:
    import pandas as pd
    from analysis_v2.backtesting.walk_forward import (
        PurgedWalkForwardConfig,
        PurgedWalkForwardResult,
    )


@dataclass
class OOSGateConfig:
    min_windows: int = 3
    min_oos_sharpe: float = 0.3
    max_decay: float = 0.7
    min_direction_consistency: float = 0.6


@dataclass
class OOSValidationConfig:
    horizon: int = 1
    walk_forward_config: Any = None  # PurgedWalkForwardConfig, lazily imported
    gate_config: OOSGateConfig = field(default_factory=OOSGateConfig)

    def __post_init__(self):
        if self.walk_forward_config is None:
            from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig
            self.walk_forward_config = PurgedWalkForwardConfig(
                n_splits=5, n_test=63, n_train=252, embargo=5, purge=5
            )


@dataclass
class _OOSStats:
    n_windows: int
    oos_sharpe: float
    sharpe_decay: float
    ic_decay: float
    direction: float


@dataclass
class OOSCertificate:
    pass_gate: bool
    n_windows: int
    oos_sharpe: float
    oos_return: float
    oos_sharpe_std: float
    is_sharpe: float
    sharpe_decay_rate: float
    oos_rank_ic: float
    ic_decay_rate: float
    direction_consistency: float
    oos_data_insufficient: bool = False
    failure_reasons: list[str] = field(default_factory=list)
    window_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_oos_certificate(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    *,
    config: OOSValidationConfig | None = None,
    backtest_fn: Any | None = None,
    **backtest_kwargs: Any,
) -> OOSCertificate:
    from analysis_v2.backtesting.walk_forward import (
        PurgedWalkForwardConfig,
        purged_walk_forward_backtest,
    )

    validation = config or OOSValidationConfig()
    horizon = validation.horizon
    cfg = validation.walk_forward_config or PurgedWalkForwardConfig(
        n_splits=5, n_test=63, n_train=252,
        embargo=max(horizon, 5), purge=horizon,
    )
    gates = validation.gate_config
    wf = purged_walk_forward_backtest(
        close_panel,
        factor_panel,
        config=cfg,
        backtest_fn=backtest_fn,
        **backtest_kwargs,
    )
    if not wf.window_results:
        return OOSCertificate(
            pass_gate=False,
            n_windows=0,
            oos_sharpe=0.0,
            oos_return=0.0,
            oos_sharpe_std=0.0,
            is_sharpe=0.0,
            sharpe_decay_rate=1.0,
            oos_rank_ic=0.0,
            ic_decay_rate=1.0,
            direction_consistency=0.0,
            oos_data_insufficient=True,
            failure_reasons=["OOS 数据不足"],
            window_results=[],
        )

    is_sharpes = [_metric(w, "in_sample_metrics", "sharpe_ratio") for w in wf.window_results]
    oos_sharpes = [_metric(w, "out_of_sample_metrics", "sharpe_ratio") for w in wf.window_results]
    is_sharpe = _safe_mean(is_sharpes)
    oos_sharpe = _safe_mean(oos_sharpes)
    sharpe_decay = _decay_rate(is_sharpe, oos_sharpe)
    window_ics = _window_oos_ics(factor_panel, close_panel, wf, horizon)
    oos_ic = _safe_mean(window_ics)
    full_ic = _full_ic(factor_panel, close_panel, horizon)
    ic_decay = _decay_rate(abs(full_ic), abs(oos_ic))
    direction = float(np.mean([x > 0 for x in window_ics])) if window_ics else 0.0

    failures = _failure_reasons(
        _OOSStats(
            n_windows=len(wf.window_results),
            oos_sharpe=oos_sharpe,
            sharpe_decay=sharpe_decay,
            ic_decay=ic_decay,
            direction=direction,
        ),
        gates,
    )

    return OOSCertificate(
        pass_gate=not failures,
        n_windows=len(wf.window_results),
        oos_sharpe=oos_sharpe,
        oos_return=float(wf.avg_oos_return),
        oos_sharpe_std=float(wf.oos_sharpe_std),
        is_sharpe=is_sharpe,
        sharpe_decay_rate=sharpe_decay,
        oos_rank_ic=oos_ic,
        ic_decay_rate=ic_decay,
        direction_consistency=direction,
        failure_reasons=failures,
        window_results=wf.window_results,
    )


def _failure_reasons(stats: _OOSStats, gates: OOSGateConfig) -> list[str]:
    failures = []
    if stats.n_windows < gates.min_windows:
        failures.append(f"OOS 窗口 {stats.n_windows} < {gates.min_windows}")
    if stats.oos_sharpe < gates.min_oos_sharpe:
        failures.append(f"OOS Sharpe {stats.oos_sharpe:.2f} < {gates.min_oos_sharpe}")
    if stats.sharpe_decay > gates.max_decay:
        failures.append(f"Sharpe 衰减 {stats.sharpe_decay:.1%} > {gates.max_decay:.0%}")
    if stats.ic_decay > gates.max_decay:
        failures.append(f"IC 衰减 {stats.ic_decay:.1%} > {gates.max_decay:.0%}")
    if stats.direction < gates.min_direction_consistency:
        failures.append(f"方向一致率 {stats.direction:.1%} < {gates.min_direction_consistency:.0%}")
    return failures


def _metric(window: dict[str, Any], section: str, key: str) -> float:
    value = window.get(section, {}).get(key, 0.0)
    return float(value) if np.isfinite(value) else 0.0


def _safe_mean(values: list[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(vals)) if vals else 0.0


def _decay_rate(is_value: float, oos_value: float) -> float:
    if abs(is_value) < 1e-12:
        return 0.0 if abs(oos_value) < 1e-12 else 1.0
    return float(max(0.0, 1.0 - abs(oos_value) / abs(is_value)))


def _full_ic(factor_panel: pd.DataFrame, close_panel: pd.DataFrame, horizon: int) -> float:
    returns = build_returns_panel(close_panel, periods=[horizon])[horizon]
    ic = cross_sectional_ic(factor_panel, returns, method="rank")
    return float(ic.mean()) if len(ic) else 0.0


def _window_oos_ics(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    wf: Any,
    horizon: int,
) -> list[float]:
    returns = build_returns_panel(close_panel, periods=[horizon])[horizon]
    common = factor_panel.index.intersection(returns.index).intersection(close_panel.index)
    factor = factor_panel.loc[common]
    rets = returns.loc[common]
    values = []
    for window in wf.window_results:
        test_start = window.get("test_start", 0)
        test_end = window.get("test_end", 0)
        # test_start/test_end may be date strings (from purged_walk_forward) or int indices
        if isinstance(test_start, str):
            try:
                start_dt = pd.Timestamp(test_start)
                end_dt = pd.Timestamp(test_end)
                idx = common[(common >= start_dt) & (common < end_dt)]
            except Exception:
                continue
        else:
            start = int(test_start)
            end = int(test_end)
            if end <= start or start >= len(common):
                continue
            idx = common[start:min(end, len(common))]
        if len(idx) < 5:
            continue
        ic = cross_sectional_ic(factor.loc[idx], rets.loc[idx], method="rank")
        if len(ic):
            values.append(float(ic.mean()))
    return values

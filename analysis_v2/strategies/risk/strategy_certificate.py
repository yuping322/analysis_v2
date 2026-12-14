"""Strategy OOS certificates measured by the ADR-0005 execution core."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS, TradingCosts
from analysis_v2.backtesting.strategy_runner import execute_weights
from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig
from analysis_v2.evaluation.reporting.oos_certificate import (
    OOSCertificate,
    OOSGateConfig,
)
from analysis_v2.strategies.protocol import Strategy


@dataclass
class StrategyCertificateConfig:
    walk_forward: PurgedWalkForwardConfig = field(
        default_factory=PurgedWalkForwardConfig
    )
    gates: OOSGateConfig = field(default_factory=OOSGateConfig)
    costs: TradingCosts = DEFAULT_COSTS
    execution_lag: int = 1


def _metrics(returns: pd.Series) -> dict[str, float]:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {"sharpe_ratio": 0.0, "annual_return": 0.0}
    std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    sharpe = float(clean.mean()) / std * math.sqrt(252.0) if std > 1e-12 else 0.0
    cumulative = float((1.0 + clean).prod())
    annual_return = cumulative ** (252.0 / len(clean)) - 1.0 if cumulative > 0 else -1.0
    return {"sharpe_ratio": sharpe, "annual_return": annual_return}


def _execute_slice(
    weights: pd.DataFrame,
    close_panel: pd.DataFrame,
    dates: pd.Index,
    config: StrategyCertificateConfig,
) -> dict[str, float]:
    close = close_panel.loc[dates]
    returns = close.pct_change(fill_method=None)
    result = execute_weights(
        weights.reindex(index=dates, columns=close.columns).fillna(0.0),
        returns,
        costs=config.costs,
        execution_lag=config.execution_lag,
    )
    return _metrics(result.net_returns)


def generate_strategy_oos_certificate(
    strategy: Strategy,
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    *,
    config: StrategyCertificateConfig | None = None,
    generate_kwargs: dict[str, Any] | None = None,
) -> OOSCertificate:
    """Generate an OOS certificate from strategy weights via execute_weights."""
    cfg = config or StrategyCertificateConfig()
    wf = cfg.walk_forward
    dates = close_panel.index.sort_values()
    weights = (
        strategy.generate(
            factor_panels,
            close_panel,
            **(generate_kwargs or {}),
        )
        .reindex(index=dates, columns=close_panel.columns)
        .fillna(0.0)
    )

    windows: list[dict[str, Any]] = []
    is_sharpes: list[float] = []
    oos_sharpes: list[float] = []
    oos_returns: list[float] = []
    for window in range(wf.n_splits):
        train_end = wf.n_train + window * wf.n_test
        train_start = 0 if wf.expanding else window * wf.n_test
        if not wf.expanding:
            train_end = train_start + wf.n_train
        test_start = train_end + wf.purge
        test_end = min(test_start + wf.n_test, len(dates))
        effective_train_end = train_end - wf.embargo
        if effective_train_end <= train_start or test_end - test_start < 5:
            continue
        if test_start >= len(dates):
            continue

        train_dates = dates[train_start:effective_train_end]
        test_dates = dates[test_start:test_end]
        if len(train_dates) < 10 or len(test_dates) < 5:
            continue
        is_metrics = _execute_slice(weights, close_panel, train_dates, cfg)
        oos_metrics = _execute_slice(weights, close_panel, test_dates, cfg)
        is_sharpes.append(is_metrics["sharpe_ratio"])
        oos_sharpes.append(oos_metrics["sharpe_ratio"])
        oos_returns.append(oos_metrics["annual_return"])
        windows.append(
            {
                "window": window,
                "train_start": str(train_dates[0])[:10],
                "train_end": str(train_dates[-1])[:10],
                "test_start": str(test_dates[0])[:10],
                "test_end": str(test_dates[-1])[:10],
                "in_sample_metrics": is_metrics,
                "out_of_sample_metrics": oos_metrics,
            }
        )

    n_windows = len(windows)
    is_sharpe = float(np.mean(is_sharpes)) if is_sharpes else 0.0
    oos_sharpe = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
    # Sign-aware Sharpe decay: sign flip (IS > 0 -> OOS <= 0) must yield >= 1.0 decay
    if is_sharpe > 1e-12:
        decay = max(0.0, 1.0 - oos_sharpe / is_sharpe)
    elif is_sharpe < -1e-12:
        decay = 1.0 if oos_sharpe <= 0.0 else 0.0
    else:
        decay = 0.0 if oos_sharpe >= 0.0 else 1.0
    direction = (
        float(np.mean([value > 0 for value in oos_sharpes])) if oos_sharpes else 0.0
    )

    failures: list[str] = []
    if n_windows < cfg.gates.min_windows:
        failures.append(f"OOS windows {n_windows} < {cfg.gates.min_windows}")
    if oos_sharpe < cfg.gates.min_oos_sharpe:
        failures.append(f"OOS Sharpe {oos_sharpe:.3f} < {cfg.gates.min_oos_sharpe:.3f}")
    if decay > cfg.gates.max_decay:
        failures.append(f"Sharpe decay {decay:.3f} > {cfg.gates.max_decay:.3f}")
    if direction < cfg.gates.min_direction_consistency:
        failures.append(
            "direction consistency "
            f"{direction:.3f} < {cfg.gates.min_direction_consistency:.3f}"
        )

    return OOSCertificate(
        pass_gate=not failures,
        n_windows=n_windows,
        oos_sharpe=oos_sharpe,
        oos_return=float(np.mean(oos_returns)) if oos_returns else 0.0,
        oos_sharpe_std=float(np.std(oos_sharpes)) if oos_sharpes else 0.0,
        is_sharpe=is_sharpe,
        sharpe_decay_rate=decay,
        oos_rank_ic=0.0,
        ic_decay_rate=0.0,
        direction_consistency=direction,
        oos_data_insufficient=n_windows == 0,
        failure_reasons=failures,
        window_results=windows,
    )


def dump_strategy_oos_certificate(
    strategy_name: str,
    certificate: OOSCertificate,
    *,
    certificate_dir: Path = Path("data_cache/strategy_certificates"),
) -> Path:
    """Persist a versioned strategy certificate for deployment checks."""
    certificate_dir.mkdir(parents=True, exist_ok=True)
    path = certificate_dir / f"{strategy_name}.json"
    payload = {"manifest_version": 2, **certificate.to_dict()}
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


__all__ = [
    "StrategyCertificateConfig",
    "dump_strategy_oos_certificate",
    "generate_strategy_oos_certificate",
]

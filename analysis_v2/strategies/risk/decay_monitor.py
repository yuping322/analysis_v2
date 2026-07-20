"""DecayMonitor — periodic OOS decay evaluator.

A strategy is considered decayed when its rolling out-of-sample Sharpe has
fallen below ``decay_retire_ratio × baseline_oos_sharpe`` for ``decay_retire_streak``
consecutive checks.

State (streak counter) is persisted under ``state_dir/<strategy_name>.json``
so the monitor survives restarts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.strategies.config import StrategyMeta
    from analysis_v2.strategies.protocol import Strategy


logger = logging.getLogger(__name__)


@dataclass
class DecayConfig:
    """Decay monitoring thresholds.

    Attributes:
        decay_retire_ratio: retire when current_oos_sharpe / baseline_oos_sharpe
            falls below this ratio.
        decay_retire_streak: require the threshold breach for this many
            consecutive checks before retiring.
    """

    decay_retire_ratio: float = 0.3
    decay_retire_streak: int = 2
    min_oos_window_days: int = 252
    reeval_cadence_days: int = 7


@dataclass
class DecayVerdict:
    """Per-strategy verdict from one decay check."""

    strategy_name: str
    baseline_oos_sharpe: float
    current_oos_sharpe: float
    ratio: float
    streak: int
    should_retire: bool
    reason: str = ""
    checked_at: str = ""

    def format(self) -> str:
        marker = "RETIRE" if self.should_retire else "OK"
        return (
            f"[DecayMonitor] {self.strategy_name} {marker} "
            f"ratio={self.ratio:.3f} streak={self.streak} "
            f"(current={self.current_oos_sharpe:.3f} "
            f"baseline={self.baseline_oos_sharpe:.3f})"
        )


@dataclass
class DecayMonitor:
    """Periodic decay monitor.

    Attributes:
        certificate_dir: directory holding strategy OOS certificates.
        state_dir: directory holding per-strategy streak JSON.
        config: thresholds.
    """

    certificate_dir: Path = field(
        default_factory=lambda: Path("data_cache/strategy_certificates")
    )
    state_dir: Path = field(
        default_factory=lambda: Path("data_cache/temp/decay_state")
    )
    config: DecayConfig = field(default_factory=DecayConfig)

    def _state_path(self, strategy_name: str) -> Path:
        return self.state_dir / f"{strategy_name}.json"

    def _load_state(self, strategy_name: str) -> dict[str, Any]:
        path = self._state_path(strategy_name)
        if not path.exists():
            return {"streak": 0}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return {"streak": 0}
            payload.setdefault("streak", 0)
            return payload
        except (json.JSONDecodeError, OSError):
            return {"streak": 0}

    def _save_state(self, strategy_name: str, state: dict[str, Any]) -> None:
        path = self._state_path(strategy_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    def _load_baseline(self, strategy_name: str) -> float | None:
        from analysis_v2.evaluation.reporting.oos_certificate import (
            OOSCertificate,
        )

        cert_path = self.certificate_dir / f"{strategy_name}.json"
        if not cert_path.exists():
            return None
        try:
            payload = json.loads(cert_path.read_text(encoding="utf-8"))
            payload.pop("manifest_version", None)
            cert = OOSCertificate(**payload)
            return float(cert.oos_sharpe)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def evaluate_against_value(
        self,
        strategy_meta: "StrategyMeta",
        current_oos_sharpe: float,
        *,
        ratio_override: float | None = None,
        streak_override: int | None = None,
    ) -> DecayVerdict:
        """Pure-decision verdict (no backtest call).

        Used by tests and CLI drivers that already have a fresh OOS Sharpe
        measurement in hand. The full :meth:`evaluate` wraps this with a
        walk-forward call.

        Args:
            strategy_meta: strategy being evaluated.
            current_oos_sharpe: latest rolling-window OOS Sharpe.
            ratio_override: test-only override of
                ``DecayConfig.decay_retire_ratio``.
            streak_override: test-only override of
                ``DecayConfig.decay_retire_streak``.
        """
        cfg_dict: dict[str, Any] = dict(self.config.__dict__)
        if ratio_override is not None:
            cfg_dict["decay_retire_ratio"] = float(ratio_override)
        if streak_override is not None:
            cfg_dict["decay_retire_streak"] = int(streak_override)
        ratio_threshold = float(cfg_dict["decay_retire_ratio"])
        streak_threshold = int(cfg_dict["decay_retire_streak"])

        baseline = self._load_baseline(strategy_meta.name)
        if baseline is None:
            return DecayVerdict(
                strategy_name=strategy_meta.name,
                baseline_oos_sharpe=0.0,
                current_oos_sharpe=float(current_oos_sharpe),
                ratio=0.0,
                streak=0,
                should_retire=False,
                reason="missing_baseline_certificate",
                checked_at=_utc_now_iso(),
            )

        if abs(baseline) < 1e-9:
            ratio = 0.0 if current_oos_sharpe < 0 else 1.0
        else:
            ratio = float(current_oos_sharpe) / baseline

        state = self._load_state(strategy_meta.name)
        is_below = ratio < ratio_threshold
        new_streak = int(state.get("streak", 0)) + 1 if is_below else 0

        state["streak"] = new_streak
        state["last_ratio"] = ratio
        state["last_check"] = _utc_now_iso()
        state["last_current_oos_sharpe"] = float(current_oos_sharpe)
        state["last_baseline_oos_sharpe"] = float(baseline)
        self._save_state(strategy_meta.name, state)

        should_retire = new_streak >= streak_threshold
        return DecayVerdict(
            strategy_name=strategy_meta.name,
            baseline_oos_sharpe=baseline,
            current_oos_sharpe=float(current_oos_sharpe),
            ratio=ratio,
            streak=new_streak,
            should_retire=should_retire,
            reason=(
                f"ratio<{ratio_threshold:.2f} for {new_streak} consecutive "
                f"checks"
                if should_retire
                else ""
            ),
            checked_at=state["last_check"],
        )

    def evaluate(
        self,
        strategy_meta: "StrategyMeta",
        strategy: "Strategy",
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        *,
        registry: Any | None = None,
    ) -> DecayVerdict:
        """Recompute rolling OOS Sharpe through ``execute_weights``."""
        from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
        from analysis_v2.backtesting.strategy_runner import execute_weights

        try:
            weights = strategy.generate(factor_panels, close_panel)
            dates = close_panel.index.intersection(weights.index).sort_values()
            dates = dates[-self.config.min_oos_window_days :]
            close = close_panel.loc[dates]
            result = execute_weights(
                weights.reindex(index=dates, columns=close.columns).fillna(0.0),
                close.pct_change(fill_method=None),
                costs=DEFAULT_COSTS,
                execution_lag=1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("decay execution failed for %s", strategy_meta.name)
            return DecayVerdict(
                strategy_name=strategy_meta.name,
                baseline_oos_sharpe=0.0,
                current_oos_sharpe=0.0,
                ratio=0.0,
                streak=0,
                should_retire=False,
                reason=f"execute_weights_error: {exc!r}",
                checked_at=_utc_now_iso(),
            )

        net = result.net_returns.replace([np.inf, -np.inf], np.nan).dropna()
        std = float(net.std(ddof=1)) if len(net) > 1 else 0.0
        current = (
            float(net.mean()) / std * float(np.sqrt(252.0))
            if std > 1e-12
            else 0.0
        )
        verdict = self.evaluate_against_value(strategy_meta, current)
        if verdict.should_retire and registry is not None:
            registry.set_production_status(strategy_meta.name, "retired")
        return verdict


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

"""
CalibrationGate — Local→Cloud IC 校准 + 漂移检测。

将本地 IC 映射到预计 Cloud IC, 并检测校准是否过期。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

logger = logging.getLogger(__name__)


def _default_calibration() -> dict:
    """Fallback calibration params, used when no real snapshot has been fit.

    fit_date is generated at call time (today) rather than hardcoded: this is
    not a real calibration event, so it must not be treated as an increasingly
    stale one by _check_drift. The distinct staleness signal for "we've never
    actually calibrated" is calibrator_found=False in the evidence, not a
    fabricated old fit_date.
    """
    import time
    from datetime import date

    return {
        "slope": 0.7,
        "intercept": 0.01,
        "r2": 0.65,
        "fit_date": date.today().isoformat(),
        "timestamp": time.time(),
        "calibrator_found": False,
    }


class CalibrationGate(Gate):
    """Local→Cloud IC 校准 Gate。

    protocol/v1.yaml 未涵盖 Local→Cloud 校准，定为 advisory。
    """

    severity = "advisory"

    def __init__(self, db_path: str | None = None, min_cloud_ic: float = 0.015):
        if db_path is None:
            from analysis_v2.core.config import TEMP_CALIBRATION_DIR  # noqa: PLC0415

            db_path = str(TEMP_CALIBRATION_DIR / "calibration_drift.db")
        self.db_path = db_path
        self.min_cloud_ic = min_cloud_ic

    @property
    def name(self) -> str:
        return "calibration"

    def evaluate(self, ctx: GateContext) -> GateResult:
        # 1. 计算本地 IC 均值
        local_ic = self._compute_local_ic(ctx)
        if local_ic is None:
            from analysis_v2.evaluation.unified_types import GateResult
            return GateResult(
                gate_name=self.name,
                passed=False,
                score=0.0,
                warnings=["无法计算本地 IC"],
            )

        # 2. 加载校准参数
        calibrator = self._load_calibrator()
        if calibrator is None:
            calibrator = _default_calibration()

        # 3. 预测 Cloud IC
        predicted_cloud = self._predict_cloud(local_ic, calibrator)

        # 4. 检查校准漂移
        drift = self._check_drift(calibrator)

        # 5. 汇总
        passed = predicted_cloud >= self.min_cloud_ic and drift.get("healthy", True)

        score = max(0.0, min(1.0, predicted_cloud / 0.05))

        evidence = {
            "local_ic_mean": round(float(local_ic), 6),
            "predicted_cloud_ic": round(float(predicted_cloud), 6),
            "min_cloud_ic": self.min_cloud_ic,
            "calibration_params": {
                "slope": calibrator.get("slope"),
                "intercept": calibrator.get("intercept"),
                "r2": calibrator.get("r2"),
                "fit_date": calibrator.get("fit_date", "unknown"),
                "calibrator_found": calibrator.get("calibrator_found", True),
            },
            "drift_status": drift.get("status", "unknown"),
            "drift_details": drift,
        }

        recommendations: list[str] = []
        if predicted_cloud < self.min_cloud_ic:
            recommendations.append(
                f"预计 Cloud IC {predicted_cloud:.4f} 低于阈值 {self.min_cloud_ic}，"
                f"本地 IC {local_ic:.4f} 在 Cloud 环境可能不显著"
            )
        if not drift.get("healthy", True):
            recommendations.append(
                f"校准漂移: {drift.get('reason', 'unknown')}，建议重新拟合"
            )
        if predicted_cloud >= self.min_cloud_ic:
            recommendations.append(
                f"Local→Cloud IC 映射通过 (预计 {predicted_cloud:.4f})"
            )

        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=bool(passed),
            score=float(score),
            evidence=evidence,
            recommendations=recommendations,
        )

    def _compute_local_ic(self, ctx: GateContext) -> float | None:
        factor_panel = ctx.factor_panel
        close_data = ctx.close_data

        if factor_panel is None or close_data is None:
            return None

        import pandas as pd

        factor_df = factor_panel if isinstance(factor_panel, pd.DataFrame) else None
        close_df = close_data if isinstance(close_data, pd.DataFrame) else None

        if factor_df is None or close_df is None:
            return None

        common_dates = factor_df.index.intersection(close_df.index)
        common_symbols = factor_df.columns.intersection(close_df.columns)

        if len(common_dates) < 10 or len(common_symbols) < 10:
            return None

        # H 期收益
        import numpy as np

        horizon = ctx.config.get("horizon", 1)
        fwd_returns = close_df.shift(-horizon) / close_df - 1

        align_dates = common_dates.intersection(fwd_returns.index)
        # 去掉最后 horizon 天
        if len(align_dates) < 10:
            return None

        ic_series = cross_sectional_ic(
            factor_df.loc[align_dates, common_symbols],
            fwd_returns.loc[align_dates, common_symbols],
            method="rank",
        )
        if ic_series.empty:
            return None
        return float(ic_series.mean())

    def _load_calibrator(self) -> dict | None:
        """Load a real persisted calibration snapshot, if one has been fit.

        Returns None (not a fabricated success) when no snapshot exists yet —
        the caller falls back to _default_calibration() and reports
        calibrator_found=False honestly instead of pretending one was found.
        """
        try:
            from analysis_v2.evaluation.statistics.calibration.drift import (
                load_latest_snapshot,
            )

            snapshot = load_latest_snapshot(self.db_path)
            if snapshot is None:
                return None
            snapshot = dict(snapshot)
            snapshot["calibrator_found"] = True
            if snapshot.get("timestamp") is not None and "fit_date" not in snapshot:
                from datetime import datetime

                snapshot["fit_date"] = datetime.fromtimestamp(
                    snapshot["timestamp"]
                ).date().isoformat()
            return snapshot
        except Exception:
            return None

    def _predict_cloud(self, local_ic: float, calibrator: dict) -> float:
        defaults = _default_calibration()
        slope = calibrator.get("slope", defaults["slope"])
        intercept = calibrator.get("intercept", defaults["intercept"])
        return float(slope * local_ic + intercept)

    def _check_drift(self, calibrator: dict) -> dict:
        try:
            from analysis_v2.evaluation.statistics.calibration.drift import (
                check_calibration_health,
            )

            result = check_calibration_health(calibrator)
            # check_calibration_health() returns healthy/stale/slope_drift/
            # ic_drift/messages, not the status/reason keys evaluate() reads
            # for evidence and recommendations — normalize here so a real
            # drift result actually surfaces instead of always showing
            # "unknown".
            if result.get("stale"):
                status = "stale"
            elif result.get("slope_drift") or result.get("ic_drift"):
                status = "drifted"
            elif result.get("healthy", True):
                status = "fresh"
            else:
                status = "unhealthy"
            result.setdefault("status", status)
            result.setdefault(
                "reason", "; ".join(result.get("messages", [])) or status
            )
            return result
        except Exception:
            pass

        # Fallback 简单检查: fit_date 是否太旧
        fit_date_str = calibrator.get("fit_date", "")
        if not fit_date_str:
            return {"healthy": True, "status": "unknown", "reason": "no fit date"}

        try:
            from datetime import datetime

            fit_date = datetime.strptime(fit_date_str, "%Y-%m-%d")
            age_days = (datetime.now() - fit_date).days
            if age_days > 30:
                return {
                    "healthy": False,
                    "status": "stale",
                    "reason": f"校准已 {age_days} 天 (阈值 30 天)",
                    "age_days": age_days,
                }
            return {
                "healthy": True,
                "status": "fresh",
                "reason": f"校准 {age_days} 天前更新",
                "age_days": age_days,
            }
        except Exception:
            return {"healthy": True, "status": "unknown", "reason": "cannot parse fit_date"}

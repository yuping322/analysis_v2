"""Explicit candidate-to-champion promotion gates."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from analysis_v2.ml.exceptions import MLPromotionRejected


class PromotionSpec(BaseModel):
    min_oof_dates: int = Field(default=252, ge=1)
    min_coverage: float = Field(default=0.8, gt=0, le=1)
    min_mean_ic: float = 0.0
    min_icir_annual: float = 0.0


def validate_promotion(
    metrics: dict[str, object], spec: PromotionSpec | None = None
) -> None:
    """Reject incomplete or invalid candidates; never silently promote them."""
    gate = spec or PromotionSpec()
    required = ("oof_dates", "mean_ic", "icir_annual")
    missing = [key for key in required if key not in metrics]
    if missing:
        raise MLPromotionRejected(f"missing promotion metrics: {missing}")
    oof_dates = float(metrics["oof_dates"])
    mean_ic = float(metrics["mean_ic"])
    icir = float(metrics["icir_annual"])
    coverage = float(metrics.get("coverage", 1.0))
    if not all(math.isfinite(value) for value in (oof_dates, mean_ic, icir, coverage)):
        msg = "promotion metrics contain non-finite values"
        raise MLPromotionRejected(msg)
    if oof_dates < gate.min_oof_dates:
        raise MLPromotionRejected(f"OOF dates {oof_dates} < {gate.min_oof_dates}")
    if coverage < gate.min_coverage:
        raise MLPromotionRejected(f"coverage {coverage} < {gate.min_coverage}")
    if mean_ic < gate.min_mean_ic:
        raise MLPromotionRejected(f"mean IC {mean_ic} < {gate.min_mean_ic}")
    if icir < gate.min_icir_annual:
        raise MLPromotionRejected(f"annual ICIR {icir} < {gate.min_icir_annual}")

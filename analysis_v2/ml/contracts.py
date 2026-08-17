"""Public contracts for the causal ML factor pipeline.

The contracts deliberately keep the first production path small: a
cross-sectional regression model produces a score panel from existing factors.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class LabelSpec(BaseModel):
    """Definition of the forward label and its execution convention."""

    horizon: int = Field(default=5, ge=1)
    execution_delay: int = Field(default=1, ge=0)
    price_field: Literal["open", "close", "vwap"] = "close"
    transform: Literal["raw", "cross_section_rank", "zscore"] = "cross_section_rank"
    clip_quantiles: tuple[float, float] | None = (0.01, 0.99)

    @field_validator("clip_quantiles")  # type: ignore[untyped-decorator]
    @classmethod
    def validate_clip_quantiles(
        cls,
        value: tuple[float, float] | None,
    ) -> tuple[float, float] | None:
        if value is not None and not 0 <= value[0] < value[1] <= 1:
            msg = "clip_quantiles must satisfy 0 <= low < high <= 1"
            raise ValueError(msg)
        return value


class DatasetSpec(BaseModel):
    """Input data contract."""

    factors: list[str] = Field(min_length=1)
    start: date
    end: date
    universe: str = "all_a_share_tradable"
    label: LabelSpec = Field(default_factory=LabelSpec)
    min_feature_coverage: float = Field(default=0.80, gt=0, le=1)
    min_cross_section_size: int = Field(default=30, ge=2)
    forward_fill_days: int = Field(default=0, ge=0)

    @field_validator("end")  # type: ignore[untyped-decorator]
    @classmethod
    def validate_date_range(cls, value: date, info: Any) -> date:
        start = info.data.get("start")
        if start is not None and value <= start:
            msg = "end must be after start"
            raise ValueError(msg)
        return value


class SplitSpec(BaseModel):
    """Chronological expanding/rolling split contract."""

    mode: Literal["expanding", "rolling"] = "expanding"
    min_train_days: int = Field(default=504, ge=2)
    test_days: int = Field(default=63, ge=1)
    step_days: int = Field(default=63, ge=1)
    max_train_days: int | None = Field(default=None, ge=2)
    purge_days: int | None = Field(default=None, ge=0)
    embargo_days: int = Field(default=0, ge=0)
    min_folds: int = Field(default=1, ge=1)


class EstimatorSpec(BaseModel):
    """Supported estimators for the mainline."""

    kind: Literal["ridge", "lightgbm"] = "ridge"
    params: dict[str, Any] = Field(default_factory=dict)
    random_seed: int = 42


class TrainingSpec(BaseModel):
    """Complete reproducible training request."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    dataset: DatasetSpec
    split: SplitSpec = Field(default_factory=SplitSpec)
    estimator: EstimatorSpec = Field(default_factory=EstimatorSpec)
    min_train_rows: int = Field(default=100, ge=10)
    min_test_rows: int = Field(default=10, ge=2)
    min_stocks_for_ic: int = Field(default=30, ge=2)


class FoldBoundary(BaseModel):
    """Auditable boundaries and counts for one chronological fold."""

    fold_id: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    purged_rows: int = 0
    train_rows: int = 0
    test_rows: int = 0


class FeatureSchema(BaseModel):
    """Model input schema saved with every artifact."""

    version: int = 1
    features: list[str] = Field(min_length=1)
    dtype: str = "float64"
    transform: str
    fitted_rows: int
    global_medians: dict[str, float]


class MLTrainResult(BaseModel):
    """Serializable summary returned by the training service."""

    run_id: str
    name: str
    status: Literal["success", "failed"]
    fold_count: int = 0
    oof_start: date | None = None
    oof_end: date | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_dir: str | None = None
    candidate_version: str | None = None

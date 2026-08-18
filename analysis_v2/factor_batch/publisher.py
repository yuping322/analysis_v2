"""Publish materialized ML scores without defining factors in ``ml``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_v2.core.config import ML_DATA_DIR


def publish_ml_score(
    panel: pd.DataFrame,
    name: str,
    version: str,
    base_dir: str | Path | None = None,
) -> Path:
    """Write a versioned score panel for downstream factor/backtest consumers."""
    if panel.empty:
        msg = "cannot publish an empty ML score panel"
        raise ValueError(msg)
    root = Path(base_dir) if base_dir is not None else ML_DATA_DIR
    output_dir = root / "predictions" / name / version
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "scores.parquet"
    panel.to_parquet(output)
    return output

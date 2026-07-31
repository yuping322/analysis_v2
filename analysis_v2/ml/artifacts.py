"""Standard ML run artifacts: result, report, manifest, and OOF data."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analysis_v2.core.config import TEMP_ML_DIR
from analysis_v2.core.run_context import get_run_context, has_run_context
from analysis_v2.ml.contracts import TrainingSpec
from analysis_v2.ml.trainer import TrainingOutput


def current_git_sha() -> str:
    try:
        return subprocess.check_output(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_training_artifacts(
    output: TrainingOutput,
    spec: TrainingSpec,
    *,
    run_id: str,
    command: str = "ml train",
    base_dir: Path | None = None,
) -> Path:
    """Write the mandatory machine/human/audit files for one run."""
    if base_dir is not None:
        out_dir = base_dir / run_id
    elif has_run_context():
        out_dir = get_run_context().output_dir(TEMP_ML_DIR)
    else:
        out_dir = TEMP_ML_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "config.json").write_text(
        spec.model_dump_json(indent=2),
        encoding="utf-8",
    )
    output.oof.to_parquet(out_dir / "oof_predictions.parquet", index=False)
    (out_dir / "folds.json").write_text(
        json.dumps([fold.model_dump(mode="json") for fold in output.folds], indent=2),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(output.metrics, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    result = {
        "run_id": run_id,
        "name": spec.name,
        "status": "success",
        "fold_count": len(output.folds),
        "metrics": output.metrics,
        "oof_rows": len(output.oof),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    report = (
        f"# ML 训练报告\n\n"
        f"- run_id: `{run_id}`\n"
        f"- model: `{spec.name}` / `{spec.estimator.kind}`\n"
        f"- folds: {len(output.folds)}\n"
        f"- OOF rows: {len(output.oof)}\n\n"
        f"## Metrics\n\n```json\n"
        f"{json.dumps(output.metrics, indent=2, ensure_ascii=False, default=str)}"
        "\n```\n"
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    finished_at = datetime.now(timezone.utc)
    if has_run_context():
        ctx = get_run_context()
        started_at = datetime.fromtimestamp(ctx.started_at, timezone.utc)
    else:
        started_at = finished_at
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "domain": "ml",
        "command": command,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "exit_code": 0,
        "git_sha": current_git_sha(),
        "artifact_schema": 1,
        "config": spec.model_dump(mode="json"),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return out_dir

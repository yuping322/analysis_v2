"""Pipeline — formal task orchestration layer."""

from __future__ import annotations

from ._core import PipelineResult, Stage, StageResult, StageStatus, Task, TaskResult
from ._runner import run_stage, run_stage_parallel, run_stage_sequential

__all__ = [
    "PipelineResult",
    "Stage",
    "StageResult",
    "StageStatus",
    "Task",
    "TaskResult",
    "run_stage",
    "run_stage_parallel",
    "run_stage_sequential",
]

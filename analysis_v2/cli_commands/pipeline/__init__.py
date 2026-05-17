"""Pipeline — task orchestration and background execution infrastructure.

Usage::

    from analysis_v2.cli_commands.pipeline import submit_callable, get_task

    task = submit_callable(fn=my_fn, kwargs={}, name="my_task")
    print(task.task_id)

    # Stages and workflows
    from analysis_v2.cli_commands.pipeline import Stage, Step, run_stage
    from analysis_v2.cli_commands.pipeline import WorkflowPlan, run_workflow
"""

from __future__ import annotations

from ._background import (
    cancel_task,
    get_task,
    list_tasks,
    submit_argv,
    submit_callable,
    wait_for,
)
from ._handle import TaskHandle, TaskStatus
from ._stage import (
    PipelineResult,
    Stage,
    StageResult,
    StageStatus,
    Step,
    StepResult,
    run_stage,
    run_stage_parallel,
    run_stage_sequential,
)
from ._workflow import WorkflowPlan, run_workflow

__all__ = [
    "PipelineResult",
    "Stage",
    "StageResult",
    "StageStatus",
    "Step",
    "StepResult",
    "TaskHandle",
    "TaskStatus",
    "WorkflowPlan",
    "cancel_task",
    "get_task",
    "list_tasks",
    "run_stage",
    "run_stage_parallel",
    "run_stage_sequential",
    "run_workflow",
    "submit_argv",
    "submit_callable",
    "wait_for",
]

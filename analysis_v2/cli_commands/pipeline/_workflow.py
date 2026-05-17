"""Workflow orchestration — compose multi-step workflows from Stages.

Direction A: lightweight builder that resolves dependency order and
executes stages sequentially with ``run_stage``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from ._stage import (
    PipelineResult,
    Stage,
    StageResult,
    StageStatus,
    Step,
    run_stage,
)


@dataclass
class WorkflowStage:
    """A single stage in a workflow plan."""

    name: str
    tasks: list[Step]
    runner: Literal["sequential", "parallel"] = "parallel"
    depends_on: list[str] = field(default_factory=list)
    on_failure: Literal["stop", "continue"] = "stop"


class WorkflowPlan:
    """Build a multi-stage execution plan with dependency tracking.

    Usage::

        plan = WorkflowPlan("full-research")
        plan.add("data",     tasks=[sync_step],            runner="sequential")
        plan.add("factors",  tasks=[compute_step],          runner="parallel", depends_on=["data"])
        plan.add("eval",     tasks=[ic_step],               runner="sequential", depends_on=["factors"])
        plan.add("backtest", tasks=[bt_step],               runner="parallel", depends_on=["factors"])
        plan.add("report",   tasks=[report_step],           runner="sequential", depends_on=["eval", "backtest"])

        result = run_workflow(plan)
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._stages: list[WorkflowStage] = []

    def add(
        self,
        name: str,
        *,
        tasks: list[Step],
        runner: Literal["sequential", "parallel"] = "parallel",
        depends_on: list[str] | None = None,
        on_failure: Literal["stop", "continue"] = "stop",
    ) -> None:
        self._stages.append(
            WorkflowStage(
                name=name,
                tasks=tasks,
                runner=runner,
                depends_on=depends_on or [],
                on_failure=on_failure,
            )
        )

    def resolve(self) -> list[Stage]:
        """Topological sort: return stages in execution order."""
        resolved: list[Stage] = []
        added: set[str] = set()
        remaining = list(self._stages)

        while remaining:
            batch = [
                s
                for s in remaining
                if all(d in added for d in s.depends_on)
            ]
            if not batch:
                names = [s.name for s in remaining]
                msg = f"Circular dependency in workflow: {names}"
                raise ValueError(msg)
            for ws in batch:
                resolved.append(
                    Stage(
                        name=ws.name,
                        tasks=ws.tasks,
                        runner=ws.runner,
                        on_failure=ws.on_failure,
                    )
                )
                added.add(ws.name)
                remaining.remove(ws)

        return resolved


def run_workflow(plan: WorkflowPlan) -> PipelineResult:
    """Execute a WorkflowPlan and return aggregated results."""
    stages = plan.resolve()
    stage_results: list[StageResult] = []
    total_elapsed = 0.0
    failed = 0
    succeeded = 0

    t0 = time.perf_counter()
    for stage in stages:
        results, elapsed, status = run_stage(stage)
        stage_results.append(
            StageResult(stage=stage, status=status, results=results, elapsed=elapsed)
        )
        for r in results:
            if r.ok:
                succeeded += 1
            else:
                failed += 1
        if status == StageStatus.FAILED and stage.on_failure == "stop":
            break
    total_elapsed = time.perf_counter() - t0

    return PipelineResult(
        pipeline_name=plan.name,
        stages=stage_results,
        total_elapsed=total_elapsed,
        failed_count=failed,
        succeeded_count=succeeded,
    )

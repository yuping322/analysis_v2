"""Pipeline runner — sequential and parallel execution engines."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._core import Stage, StageStatus, Task, TaskResult


def run_stage_sequential(
    tasks: list[Task],
    cwd: Path | None = None,
    on_failure: str = "stop",
) -> tuple[list[TaskResult], float]:
    """Run tasks one by one, optionally stopping on first failure."""
    results = []
    t0 = time.perf_counter()
    for task in tasks:
        r = task.run(cwd=cwd)
        results.append(r)
        if not r.ok and on_failure == "stop":
            break
    return results, time.perf_counter() - t0


def run_stage_parallel(
    tasks: list[Task],
    max_workers: int = 10,
    cwd: Path | None = None,
    timeout: int = 600,
) -> tuple[list[TaskResult], float]:
    """Run tasks in parallel with ThreadPoolExecutor."""
    results: list[TaskResult] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(task.run, cwd): task for task in tasks}
        for fut in as_completed(futures, timeout=timeout):
            task = futures[fut]
            try:
                results.append(fut.result(timeout=timeout))
            except FutureTimeout:
                # Build a timeout result manually
                from ._core import TaskResult

                results.append(
                    TaskResult(
                        task_id=task.id,
                        argv=task.argv,
                        exit_code=124,
                        elapsed_seconds=float(timeout),
                        output="",
                        error=f"timeout after {timeout}s",
                    )
                )
    return results, time.perf_counter() - t0


def run_stage(
    stage: Stage,
    cwd: Path | None = None,
) -> tuple[list[TaskResult], float, StageStatus]:
    """Run a Stage and return (results, elapsed, status)."""
    from ._core import StageStatus

    if stage.runner == "sequential":
        results, elapsed = run_stage_sequential(
            stage.tasks, cwd=cwd, on_failure=stage.on_failure
        )
    elif stage.runner == "parallel":
        results, elapsed = run_stage_parallel(
            stage.tasks,
            max_workers=stage.max_workers,
            cwd=cwd,
        )
    else:
        raise ValueError(f"Unknown runner: {stage.runner!r}")

    ok_count = sum(1 for r in results if r.ok)
    if ok_count == len(results):
        status = StageStatus.SUCCESS
    elif ok_count == 0:
        status = StageStatus.FAILED
    else:
        status = StageStatus.SUCCESS  # partial success

    return results, elapsed, status

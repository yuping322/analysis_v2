"""Pipeline stages — Step, Stage, and execution engines.

Originally split across _core.py and _runner.py; merged here with
``Task`` renamed to ``Step`` for clarity vs background tasks.
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal


class StageStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StepResult:
    step_id: str
    argv: list[str]
    exit_code: int
    elapsed_seconds: float
    output: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


@dataclass
class Step:
    """A single executable step (CLI subprocess call) within a stage."""

    id: str
    argv: list[str]
    timeout: int = 600
    dependencies: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: Path | None = None

    def run(self, cwd: Path | None = None) -> StepResult:
        import os

        env = self.env or os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                self.argv,
                check=False,
                cwd=str(cwd or self.cwd or Path.cwd()),
                capture_output=True,
                text=True,
                env=env,
                timeout=self.timeout,
            )
            exit_code = proc.returncode
            stderr = proc.stderr or ""
            stdout = proc.stdout or ""
        except subprocess.TimeoutExpired as e:
            exit_code = 124

            def _txt(x: object | None) -> str:
                if x is None:
                    return ""
                if isinstance(x, bytes):
                    return x.decode(errors="replace")
                return str(x)

            stdout = _txt(getattr(e, "stdout", None))
            stderr = (
                _txt(getattr(e, "stderr", None)) + f"\n[timeout after {self.timeout}s]"
            )
        elapsed = time.perf_counter() - t0
        out = stdout + (("\n--- stderr ---\n" + stderr) if stderr else "")
        MAX_OUT = 12000
        if len(out) > MAX_OUT:
            out = out[: MAX_OUT - 20] + "\n... [truncated]"
        return StepResult(
            step_id=self.id,
            argv=self.argv,
            exit_code=exit_code,
            elapsed_seconds=round(elapsed, 3),
            output=out,
            error=None if exit_code == 0 else (stderr.strip() or "non-zero exit"),
        )


@dataclass
class Stage:
    """A pipeline stage containing one or more steps."""

    name: str
    tasks: list[Step]
    runner: Literal["sequential", "parallel", "dag"] = "parallel"
    max_workers: int = 10
    on_failure: Literal["stop", "continue", "skip-dependents"] = "stop"


@dataclass
class StageResult:
    stage: Stage
    status: StageStatus
    results: list[StepResult]
    elapsed: float


@dataclass
class PipelineResult:
    pipeline_name: str
    stages: list[StageResult]
    total_elapsed: float
    failed_count: int
    succeeded_count: int
    meta: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "pipeline": self.pipeline_name,
            "meta": self.meta,
            "total_elapsed_s": round(self.total_elapsed, 3),
            "failed_count": self.failed_count,
            "succeeded_count": self.succeeded_count,
            "stages": [
                {
                    "name": sr.stage.name,
                    "runner": sr.stage.runner,
                    "status": sr.status.value,
                    "elapsed_s": round(sr.elapsed, 3),
                    "tasks": [
                        {
                            "id": r.step_id,
                            "exit_code": r.exit_code,
                            "elapsed_s": r.elapsed_seconds,
                            "ok": r.ok,
                        }
                        for r in sr.results
                    ],
                }
                for sr in self.stages
            ],
        }


# ── runners ──────────────────────────────────────────────────────────


def run_stage_sequential(
    tasks: list[Step],
    cwd: Path | None = None,
    on_failure: str = "stop",
) -> tuple[list[StepResult], float]:
    results = []
    t0 = time.perf_counter()
    for task in tasks:
        r = task.run(cwd=cwd)
        results.append(r)
        if not r.ok and on_failure == "stop":
            break
    return results, time.perf_counter() - t0


def run_stage_parallel(
    tasks: list[Step],
    max_workers: int = 10,
    cwd: Path | None = None,
    timeout: int = 600,
) -> tuple[list[StepResult], float]:
    results: list[StepResult] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(task.run, cwd): task for task in tasks}
        for fut in as_completed(futures, timeout=timeout):
            task = futures[fut]
            try:
                results.append(fut.result(timeout=timeout))
            except FutureTimeout:
                results.append(
                    StepResult(
                        step_id=task.id,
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
) -> tuple[list[StepResult], float, StageStatus]:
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
        status = StageStatus.PARTIAL

    return results, elapsed, status

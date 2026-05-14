"""Pipeline core — Task, Stage, PipelineResult dataclasses."""

from __future__ import annotations

import subprocess
import time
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
class TaskResult:
    task_id: str
    argv: list[str]
    exit_code: int
    elapsed_seconds: float
    output: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


@dataclass
class Task:
    """A single executable task (CLI subprocess call)."""

    id: str
    argv: list[str]
    timeout: int = 600
    dependencies: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: Path | None = None

    def run(self, cwd: Path | None = None) -> TaskResult:
        """Execute the task as a subprocess."""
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
        return TaskResult(
            task_id=self.id,
            argv=self.argv,
            exit_code=exit_code,
            elapsed_seconds=round(elapsed, 3),
            output=out,
            error=None if exit_code == 0 else (stderr.strip() or "non-zero exit"),
        )


@dataclass
class Stage:
    """A pipeline stage containing one or more tasks."""

    name: str
    tasks: list[Task]
    runner: Literal["sequential", "parallel", "dag"] = "parallel"
    max_workers: int = 10
    on_failure: Literal["stop", "continue", "skip-dependents"] = "stop"


@dataclass
class StageResult:
    """Result of a single stage execution."""

    stage: Stage
    status: StageStatus
    results: list[TaskResult]
    elapsed: float


@dataclass
class PipelineResult:
    """Aggregated result of a full pipeline run."""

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
                            "id": r.task_id,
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

"""Pipeline — formal task orchestration layer + background task management.

Core workflow::

    from analysis_v2.pipeline import submit_callable, get_task

    # Submit a Python function to run in the background
    task = submit_callable(fn=my_long_running_fn, kwargs={"param": 42},
                           name="my_task")
    print(f"Task submitted: {task.task_id}")

    # Later, check status
    task = get_task(task.task_id)
    if task.status.name == "SUCCEEDED":
        print(f"Done in {task.elapsed:.1f}s")

    # Or block until done
    task.wait()
"""

from __future__ import annotations

import contextlib
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._core import PipelineResult, Stage, StageResult, StageStatus, Task, TaskResult
from ._handle import TaskHandle, TaskStatus
from ._runner import run_stage, run_stage_parallel, run_stage_sequential
from ._serialize import assert_json_serializable, serialize_callable
from ._store import (
    init_status,
    list_task_ids,
    read_spec,
    read_status,
    task_path,
    update_status,
    write_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = [
    "PipelineResult",
    "Stage",
    "StageResult",
    "StageStatus",
    "Task",
    "TaskHandle",
    "TaskResult",
    "TaskStatus",
    "cancel_task",
    "get_task",
    "list_tasks",
    "run_stage",
    "run_stage_parallel",
    "run_stage_sequential",
    "submit_argv",
    "submit_callable",
    "wait_for",
]

# ── task_id generation ───────────────────────────────────────────────


def _new_task_id() -> str:
    """Generate a compact, sortable task ID.

    Format: ``{unix_ts_hex}_{8_random_hex}``
    Example: ``1a2b3c4d5e_6f7a8b9c``
    """
    ts_hex = f"{int(time.time()):08x}"
    rand_hex = secrets.token_hex(4)
    return f"{ts_hex}_{rand_hex}"


# ── submit ───────────────────────────────────────────────────────────


def submit_callable(
    *,
    name: str = "",
    fn: Callable[..., Any],
    args: Sequence[Any] = (),
    kwargs: dict[str, Any] | None = None,
    timeout: int = 7200,
) -> TaskHandle:
    """Submit a Python callable as a background task.

    The callable must be a module-level function or class — lambdas,
    closures and ``functools.partial`` are **not** supported because the
    function reference is serialised by module path and imported in a
    fresh subprocess.

    *args* and *kwargs* must be JSON-serializable.

    Returns a :class:`TaskHandle` whose ``.task_id`` can be used to
    check status later via :func:`get_task`.
    """
    task_id = _new_task_id()
    spec = {
        "type": "callable",
        **serialize_callable(fn),
        "name": name,
        "args": list(args),
        "kwargs": dict(kwargs) if kwargs else {},
        "timeout": timeout,
    }
    assert_json_serializable(spec)

    write_spec(task_id, spec)
    _spawn_worker(task_id)

    return TaskHandle(task_id=task_id, name=name)


def submit_argv(
    *,
    name: str = "",
    argv: Sequence[str],
    timeout: int = 7200,
) -> TaskHandle:
    """Submit a CLI command as a background task.

    The command runs as a subprocess managed by the pipeline worker.
    stdout/stderr are streamed to per-task log files.

    Returns a :class:`TaskHandle`.
    """
    task_id = _new_task_id()
    spec = {
        "type": "argv",
        "name": name,
        "argv": list(argv),
        "timeout": timeout,
    }
    write_spec(task_id, spec)
    _spawn_worker(task_id)

    return TaskHandle(task_id=task_id, name=name)


def _spawn_worker(task_id: str) -> subprocess.Popen:
    """Start the worker subprocess for *task_id*.

    The worker is a fresh Python process that runs
    ``analysis_v2.pipeline._worker`` with ``--task-id``.
    stdout/stderr are not captured here — the worker redirects them
    to log files itself.
    """
    worker_argv = [
        sys.executable,
        "-m",
        "analysis_v2.pipeline._worker",
        "--task-id",
        task_id,
    ]
    proc = subprocess.Popen(  # noqa: S603 — controlled argv (sys.executable + fixed args)
        worker_argv,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    init_status(task_id, status="SUBMITTED", pid=proc.pid)
    return proc


# ── query ────────────────────────────────────────────────────────────


def get_task(task_id: str) -> TaskHandle | None:
    """Return a :class:`TaskHandle` for *task_id*, or ``None`` if unknown.

    The handle lazily loads state from disk on first property access.
    Call ``.refresh()`` to reload.
    """
    if not task_path(task_id).exists():
        return None
    spec = read_spec(task_id)
    name = spec.get("name", "") if spec else ""
    return TaskHandle(task_id=task_id, name=name)


def list_tasks(
    status_filter: str | TaskStatus | None = None,
    limit: int = 50,
) -> list[TaskHandle]:
    """List known background tasks, most recent first.

    If *status_filter* is provided, only tasks whose status matches are
    returned.
    """
    filter_str = (
        status_filter.value if isinstance(status_filter, TaskStatus) else status_filter
    )

    result: list[TaskHandle] = []
    for tid in list_task_ids()[:limit]:
        spec = read_spec(tid)
        s = read_status(tid)
        st = (s or {}).get("status", "")
        if filter_str and st != filter_str:
            continue
        name = spec.get("name", "") if spec else ""
        result.append(TaskHandle(task_id=tid, name=name, _status=s, _spec=spec))
    return result


def cancel_task(task_id: str) -> bool:
    """Cancel a running task.

    Writes ``CANCELLED`` to the status file and sends ``SIGTERM`` to the
    worker process.  The worker's heartbeat thread polls for external
    cancellations, so this works even if ``SIGTERM`` does not interrupt
    the running callable.

    Returns ``True`` if the cancellation was recorded successfully.
    """
    handle = get_task(task_id)
    if handle is None:
        return False

    update_status(task_id, status="CANCELLED")

    handle.refresh()
    with contextlib.suppress(ProcessLookupError, PermissionError, TypeError):
        os.kill(handle.pid, signal.SIGTERM)

    return True


def wait_for(task_id: str, timeout: float | None = None) -> TaskHandle:
    """Block until the task finishes or *timeout* seconds elapse.

    Convenience wrapper around ``get_task(id).wait()``.
    """
    handle = get_task(task_id)
    if handle is None:
        msg = f"Unknown task: {task_id}"
        raise ValueError(msg)
    return handle.wait(timeout=timeout)

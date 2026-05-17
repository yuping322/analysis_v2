"""Background task submission and management.

Core workflow::

    from analysis_v2.cli_commands.pipeline import submit_callable, get_task

    task = submit_callable(fn=my_long_running_fn, kwargs={"param": 42},
                           name="my_task")
    print(f"Task submitted: {task.task_id}")

    task = get_task(task.task_id)
    if task.status.name == "SUCCEEDED":
        print(f"Done in {task.elapsed:.1f}s")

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
from typing import TYPE_CHECKING, Any

from ._handle import TaskHandle, TaskStatus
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


# ── task_id generation ───────────────────────────────────────────────


def _new_task_id() -> str:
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
    worker_argv = [
        sys.executable,
        "-m",
        "analysis_v2.cli_commands.pipeline._worker",
        "--task-id",
        task_id,
    ]
    proc = subprocess.Popen(
        worker_argv,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    init_status(task_id, status="SUBMITTED", pid=proc.pid)
    return proc


# ── query ────────────────────────────────────────────────────────────


def get_task(task_id: str) -> TaskHandle | None:
    if not task_path(task_id).exists():
        return None
    spec = read_spec(task_id)
    name = spec.get("name", "") if spec else ""
    return TaskHandle(task_id=task_id, name=name)


def list_tasks(
    status_filter: str | TaskStatus | None = None,
    limit: int = 50,
) -> list[TaskHandle]:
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
    handle = get_task(task_id)
    if handle is None:
        return False

    update_status(task_id, status="CANCELLED")

    handle.refresh()
    with contextlib.suppress(ProcessLookupError, PermissionError, TypeError):
        os.kill(handle.pid, signal.SIGTERM)

    return True


def wait_for(task_id: str, timeout: float | None = None) -> TaskHandle:
    handle = get_task(task_id)
    if handle is None:
        msg = f"Unknown task: {task_id}"
        raise ValueError(msg)
    return handle.wait(timeout=timeout)

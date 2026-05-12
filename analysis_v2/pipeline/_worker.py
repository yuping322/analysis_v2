"""Background worker — runs a submitted task in an isolated subprocess.

Invoked as::

    python -m analysis_v2.pipeline._worker --task-id <task_id>

The worker:
1. Redirects its own stdout/stderr to per-task log files.
2. Loads the task specification (``spec.json``).
3. Updates status to ``RUNNING`` and starts a heartbeat thread.
4. Executes the task (imports & calls the function, or runs the CLI argv).
5. Writes the final status (``SUCCEEDED`` / ``FAILED`` / ``TIMED_OUT``).
6. Registers a ``SIGTERM`` handler so that ``cancel`` sets ``CANCELLED``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

from analysis_v2.pipeline._serialize import resolve_callable
from analysis_v2.pipeline._store import (
    heartbeat as _heartbeat,
)
from analysis_v2.pipeline._store import (
    read_spec,
    read_status,
    status_path,
    stderr_path,
    stdout_path,
    update_status,
)

HEARTBEAT_INTERVAL = 30.0  # seconds


# ── I/O redirection ──────────────────────────────────────────────────


def _redirect_stdio(task_id: str) -> None:
    """Redirect stdout/stderr to the task's log files.

    This is done once at worker startup so that any ``print()`` or
    logging output from the target callable ends up in the task logs.
    """
    out_path = stdout_path(task_id)
    err_path = stderr_path(task_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out_fh = open(out_path, "a", encoding="utf-8", buffering=1)
    err_fh = open(err_path, "a", encoding="utf-8", buffering=1)

    os.dup2(out_fh.fileno(), sys.stdout.fileno())
    os.dup2(err_fh.fileno(), sys.stderr.fileno())

    # Keep the file objects alive (they own the dupped fd)
    _worker_io = (out_fh, err_fh)


# ── heartbeat ────────────────────────────────────────────────────────


def _heartbeat_loop(task_id: str, stop_event: list[bool]) -> None:
    """Update heartbeat every *HEARTBEAT_INTERVAL* seconds.

    Also checks whether the task has been externally cancelled and exits.

    Runs in a daemon thread.  The *stop_event* list (mutable sentinel)
    signals the loop to exit.
    """
    while not stop_event[0]:
        try:
            _heartbeat(task_id)
            st = read_status(task_id)
            if st and st.get("status") == "CANCELLED":
                stop_event[0] = True
                os._exit(0)
        except OSError:
            pass  # best-effort
        time.sleep(HEARTBEAT_INTERVAL)


# ── signal handling ──────────────────────────────────────────────────


def _handle_sigterm(signum: int, frame: object) -> None:  # noqa: ARG001
    """Mark the task as cancelled."""
    global _cancelled  # noqa: PLW0603
    _cancelled = True


_cancelled = False


# ── execution ────────────────────────────────────────────────────────


def _run_callable(spec: dict) -> Any:
    """Import and call the function described by *spec*."""
    fn = resolve_callable(spec)
    args = spec.get("args", ())
    kwargs = spec.get("kwargs", {})
    return fn(*args, **kwargs)


def _run_argv(spec: dict) -> int:
    """Run the CLI command described by *spec* as a subprocess."""
    argv = spec["argv"]
    proc = subprocess.Popen(  # noqa: S603 — argv comes from spec.json written by submit_argv
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert proc.stdout is not None  # noqa: S101 — PIPE guarantees non-None
    assert proc.stderr is not None
    for line in iter(proc.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    for line in iter(proc.stderr.readline, ""):
        sys.stderr.write(line)
        sys.stderr.flush()
    proc.wait()
    return proc.returncode


def _log(msg: str, *, is_error: bool = False) -> None:
    """Write a log line to the redirected stdout or stderr."""
    stream = sys.stderr if is_error else sys.stdout
    stream.write(msg + "\n")
    stream.flush()


# ── main entry point ─────────────────────────────────────────────────


def run_worker(task_id: str) -> int:  # noqa: PLR0915 — lifecycle method, intentionally verbose
    """Execute the task identified by *task_id* in-process.

    This is the function called when the worker subprocess starts.
    It handles all lifecycle (status updates, heartbeat, signals,
    error capture) and returns an exit code.
    """
    _redirect_stdio(task_id)
    signal.signal(signal.SIGTERM, _handle_sigterm)

    spec = read_spec(task_id)
    if spec is None:
        _log(f"[pipeline] ERROR: no spec.json for task {task_id}", is_error=True)
        update_status(task_id, status="FAILED", error="spec.json not found")
        return 1

    task_type = spec.get("type", "callable")

    update_status(task_id, status="RUNNING")

    stop = [False]
    hb_thread = threading.Thread(
        target=_heartbeat_loop, args=(task_id, stop), daemon=True
    )
    hb_thread.start()

    _log(f"[pipeline] starting task {task_id} (type={task_type})")
    t0 = time.time()
    exit_code: int = 0

    try:
        if task_type == "callable":
            _run_callable(spec)
            exit_code = 0
        elif task_type == "argv":
            exit_code = _run_argv(spec)
        else:
            err = f"Unknown task type: {task_type!r}"
            raise ValueError(err)

        if _cancelled:
            update_status(task_id, status="CANCELLED", exit_code=exit_code)
            _log("[pipeline] task cancelled")
            return 0

        elapsed = time.time() - t0
        if exit_code == 0:
            update_status(task_id, status="SUCCEEDED", exit_code=0)
            _log(f"[pipeline] task completed in {elapsed:.1f}s")
        else:
            update_status(task_id, status="FAILED", exit_code=exit_code)
            _log(
                f"[pipeline] task failed with exit code {exit_code}"
                f" after {elapsed:.1f}s"
            )

    except Exception as exc:  # noqa: BLE001 — must catch all to report failure
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        error_msg = f"{type(exc).__name__}: {exc}"
        _log(f"[pipeline] task failed after {elapsed:.1f}s:\n{tb}", is_error=True)
        try:
            update_status(task_id, status="FAILED", exit_code=1, error=error_msg)
        except OSError:
            try:
                p = status_path(task_id)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(
                    json.dumps(
                        {"status": "FAILED", "exit_code": 1, "error": error_msg},
                        default=str,
                    )
                )
            except OSError:
                pass
        return 1

    finally:
        stop[0] = True

    return 0


def main() -> int:
    """CLI entry point for ``python -m analysis_v2.pipeline._worker``."""
    parser = argparse.ArgumentParser(prog="_worker")
    parser.add_argument("--task-id", required=True)
    args = parser.parse_args()
    return run_worker(args.task_id)


if __name__ == "__main__":
    sys.exit(main())

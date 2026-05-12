"""TaskHandle — lightweight handle to a background task.

A handle is obtained via ``get_task(task_id)`` and supports
:meth:`refresh`, :meth:`cancel`, :meth:`wait` and :meth:`read_logs`.
All state is loaded lazily from the filesystem on first access.
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass
from enum import Enum

from ._store import read_logs as _read_logs
from ._store import read_spec, read_status


class TaskStatus(Enum):
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


@dataclass
class TaskHandle:
    """Handle to a submitted background task.

    The handle is backed by files in ``data_cache/temp/pipeline/tasks/{task_id}/``.
    Call :meth:`refresh` to reload state from disk.
    """

    task_id: str
    name: str = ""

    # ── cached state (load on first access) ──────────────────────────
    _spec: dict | None = None
    _status: dict | None = None

    # ── public helpers ───────────────────────────────────────────────

    @property
    def status(self) -> TaskStatus:
        d = self._get_status()
        return TaskStatus(d.get("status", "SUBMITTED"))

    @property
    def exit_code(self) -> int | None:
        return self._get_status().get("exit_code")

    @property
    def error(self) -> str | None:
        return self._get_status().get("error")

    @property
    def pid(self) -> int | None:
        return self._get_status().get("pid")

    @property
    def created_at(self) -> float | None:
        return self._get_status().get("created_at")

    @property
    def started_at(self) -> float | None:
        return self._get_status().get("started_at")

    @property
    def finished_at(self) -> float | None:
        return self._get_status().get("finished_at")

    @property
    def elapsed(self) -> float | None:
        d = self._get_status()
        start = d.get("started_at") or d.get("created_at")
        end = d.get("finished_at") or time.time()
        if start is None:
            return None
        return end - start

    @property
    def is_running(self) -> bool:
        return self.status in (TaskStatus.SUBMITTED, TaskStatus.RUNNING)

    def refresh(self) -> TaskHandle:
        """Reload state from disk and return self."""
        self._status = None
        self._spec = None
        return self

    def cancel(self) -> bool:
        """Send SIGTERM to the worker process.

        Returns True if the process was found and signalled.
        """
        pid = self.pid
        if pid is None or pid <= 0:
            return False
        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except ProcessLookupError:
            # already dead
            pass
        except PermissionError:
            pass
        return False

    def cancel_hard(self, grace: float = 5.0) -> bool:
        """Send SIGTERM, wait *grace* seconds, then SIGKILL.

        Returns True if the process was successfully killed.
        """
        pid = self.pid
        if pid is None or pid <= 0:
            return False
        self.cancel()
        deadline = time.time() + grace
        while time.time() < deadline:
            try:
                os.kill(pid, 0)  # check if alive
                time.sleep(0.5)
            except ProcessLookupError:
                return True
        # still alive → SIGKILL
        try:
            os.kill(pid, signal.SIGKILL)
            return True
        except ProcessLookupError:
            return True
        except PermissionError:
            return False

    def wait(
        self, timeout: float | None = None, poll_interval: float = 1.0
    ) -> TaskHandle:
        """Block until the task finishes or *timeout* seconds elapse.

        Returns self (caller should check ``.status``).
        """
        deadline = (time.time() + timeout) if timeout else None
        while True:
            self.refresh()
            if not self.is_running:
                break
            if deadline is not None and time.time() >= deadline:
                break
            time.sleep(poll_interval)
        return self

    def read_logs(self, tail: int = 100) -> str:
        """Return the last *tail* lines of stdout/stderr."""
        return _read_logs(self.task_id, tail=tail)

    # ── internal ─────────────────────────────────────────────────────

    def _get_status(self) -> dict:
        if self._status is None:
            self._status = read_status(self.task_id) or {}
        return self._status

    def _get_spec(self) -> dict | None:
        if self._spec is None:
            self._spec = read_spec(self.task_id)
        return self._spec

    def __repr__(self) -> str:
        return (
            f"TaskHandle(task_id={self.task_id!r}, name={self.name!r}, "
            f"status={self.status.value})"
        )

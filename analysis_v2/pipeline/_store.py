"""TaskStore — persistent storage for background task state.

Layout per task:
  data_cache/temp/pipeline/tasks/{task_id}/
    spec.json      — task specification (written once at submit time)
    status.json    — current status, updated by the worker
    stdout.log     — stdout stream (appended by worker)
    stderr.log     — stderr stream (appended by worker)
"""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING

from analysis_v2.core.config import TEMP_PIPELINE_DIR

if TYPE_CHECKING:
    from pathlib import Path

TASKS_DIR = TEMP_PIPELINE_DIR / "tasks"

# ── status encoding helpers ──────────────────────────────────────────


def _now() -> float:
    return time.time()


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


# ── low-level I/O (atomic tmp + rename) ──────────────────────────────


def _atomic_write(path: Path, data: str) -> None:
    """Write *data* to *path* atomically via tmp + rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw = path.read_text(encoding="utf-8")
    raw = raw.strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # File was written partially (crash during write).  Try to
        # recover by re-parsing with 1-chunk (raw_decode).
        try:
            decoder = json.JSONDecoder()
            doc, _ = decoder.raw_decode(raw)
            if isinstance(doc, dict):
                return doc
        except json.JSONDecodeError:
            pass
        return None


# ── public helpers ───────────────────────────────────────────────────


def task_path(task_id: str) -> Path:
    """Return the directory for *task_id* (may not exist yet)."""
    return TASKS_DIR / task_id


def ensure_dir(task_id: str) -> Path:
    """Create the task directory if missing and return it."""
    p = task_path(task_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def spec_path(task_id: str) -> Path:
    return task_path(task_id) / "spec.json"


def status_path(task_id: str) -> Path:
    return task_path(task_id) / "status.json"


def stdout_path(task_id: str) -> Path:
    return task_path(task_id) / "stdout.log"


def stderr_path(task_id: str) -> Path:
    return task_path(task_id) / "stderr.log"


# ── spec ─────────────────────────────────────────────────────────────


def write_spec(task_id: str, spec: dict) -> None:
    """Persist a task specification (written once at submit time)."""
    ensure_dir(task_id)
    _atomic_write(spec_path(task_id), json.dumps(spec, ensure_ascii=False, indent=2))


def read_spec(task_id: str) -> dict | None:
    return _read_json(spec_path(task_id))


# ── status ───────────────────────────────────────────────────────────


def write_status(task_id: str, status: dict) -> None:
    ensure_dir(task_id)
    raw = json.dumps(status, default=str, ensure_ascii=False)
    _atomic_write(status_path(task_id), raw)


def read_status(task_id: str) -> dict | None:
    return _read_json(status_path(task_id))


def init_status(
    task_id: str, status: str = "SUBMITTED", pid: int | None = None
) -> dict:
    """Create a fresh status dict, write it, and return it."""
    now = _now()
    s: dict = {
        "status": status,
        "exit_code": None,
        "pid": pid,
        "error": None,
        "created_at": now,
        "started_at": None,
        "finished_at": None,
        "heartbeat_at": None,
    }
    write_status(task_id, s)
    return s


def update_status(
    task_id: str,
    *,
    status: str | None = None,
    exit_code: int | None = None,
    error: str | None = None,
) -> dict:
    """Read-modify-write a single field in the status file."""
    cur = read_status(task_id) or {}
    if status is not None:
        cur["status"] = status
    if exit_code is not None:
        cur["exit_code"] = exit_code
    if error is not None:
        cur["error"] = error
    if status == "SUBMITTED":
        cur.setdefault("created_at", _now())
    elif status == "RUNNING":
        if cur.get("started_at") is None:
            cur["started_at"] = _now()
        cur["heartbeat_at"] = _now()
    elif status in ("SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"):
        cur["finished_at"] = _now()
        cur["heartbeat_at"] = _now()
    write_status(task_id, cur)
    return cur


def heartbeat(task_id: str) -> None:
    """Update the heartbeat timestamp in a running task."""
    cur = read_status(task_id) or {}
    if cur.get("status") in ("SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"):
        return
    cur["heartbeat_at"] = _now()
    write_status(task_id, cur)


# ── listing ──────────────────────────────────────────────────────────


def list_task_ids() -> list[str]:
    """Return all known task IDs, most recently created first."""
    if not TASKS_DIR.exists():
        return []
    entries = []
    for d in TASKS_DIR.iterdir():
        if d.is_dir():
            entries.append(d.name)
    # rough sort: prefer hex-timestamp prefix when possible
    entries.sort(reverse=True)
    return entries


# ── log append ───────────────────────────────────────────────────────


def append_stdout(task_id: str, line: str) -> None:
    """Append a line to stdout.log."""
    p = stdout_path(task_id)
    ensure_dir(task_id)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)


def append_stderr(task_id: str, line: str) -> None:
    """Append a line to stderr.log."""
    p = stderr_path(task_id)
    ensure_dir(task_id)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)


def read_logs(task_id: str, tail: int = 100) -> str:
    """Read the last *tail* lines from stdout.log (and stderr if present)."""
    lines: list[str] = []
    out_p = stdout_path(task_id)
    err_p = stderr_path(task_id)
    if out_p.exists():
        all_lines = out_p.read_text(encoding="utf-8").splitlines()
        lines.extend(all_lines[-tail:])
    if err_p.exists():
        err_lines = err_p.read_text(encoding="utf-8").splitlines()
        if err_lines:
            if lines:
                lines.append("--- stderr ---")
            lines.extend(err_lines[-tail // 2 :])
    return "\n".join(lines)


# ── cleanup ──────────────────────────────────────────────────────────


def clean_old_tasks(max_age_days: int = 7) -> int:
    """Remove task directories that finished more than *max_age_days* ago.

    Returns the number of directories removed.
    """
    import shutil

    deadline = _now() - max_age_days * 86400
    removed = 0
    for tid in list_task_ids():
        st = read_status(tid)
        if st is None:
            continue
        finished = st.get("finished_at")
        if finished is not None and finished < deadline:
            shutil.rmtree(task_path(tid), ignore_errors=True)
            removed += 1
    return removed

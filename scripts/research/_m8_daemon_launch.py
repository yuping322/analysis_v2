#!/usr/bin/env python3
"""M8 full grid 后台启动器 — 双 fork 完全脱离 PTY, 解决 macOS sandbox 杀子进程问题."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("data_cache/temp/research/_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
TS = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"m8_full_{TS}.log"
PID_FILE = LOG_DIR / "m8_full.pid"

pid = os.fork()
if pid > 0:
    time.sleep(3)
    try:
        with open(PID_FILE) as f:
            child_pid = int(f.read().strip())
        os.kill(child_pid, 0)
        alive = True
    except (OSError, ValueError, FileNotFoundError):
        alive = False
    print(f"LAUNCHED_PID={pid}")
    print(f"LOG={LOG_FILE}")
    print(f"CHILD_PID={child_pid if alive else UNKNOWN}")
    print(f"ALIVE={alive}")
    sys.exit(0 if alive else 1)

os.setsid()
pid = os.fork()
if pid > 0:
    os._exit(0)

sys.stdout.flush()
sys.stderr.flush()
log_fd = os.open(str(LOG_FILE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(log_fd, 1)
os.dup2(log_fd, 2)
os.close(log_fd)
devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(devnull, 0)
os.close(devnull)
with open(PID_FILE, "w") as f:
    f.write(str(os.getpid()))
os.execvp(
    "uv", ["uv", "run", "python", "scripts/research/industry_oos_locked_recheck.py"]
)

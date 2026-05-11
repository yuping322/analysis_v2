"""跨进程文件锁

Unix: 使用 fcntl.flock()
Windows: 使用 msvcrt (仅支持独占锁)
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class LockTimeoutError(Exception):
    """Raised when file lock acquisition times out."""


class FileLock:
    """跨进程文件锁，基于 .lock 文件"""

    def __init__(self, lock_path: str | Path, timeout: float = 30.0):
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self._lock_file = None
        self._is_windows = sys.platform == "win32"

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        while True:
            try:
                if self._is_windows:
                    import msvcrt

                    try:
                        self._lock_file = open(self.lock_path, "w")
                        msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        self._lock_file.write(str(os.getpid()))
                        self._lock_file.flush()
                        return True
                    except OSError:
                        if self._lock_file:
                            self._lock_file.close()
                        self._lock_file = None
                else:
                    import fcntl

                    try:
                        self._lock_file = open(self.lock_path, "w")
                        fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self._lock_file.write(str(os.getpid()))
                        self._lock_file.flush()
                        return True
                    except OSError:
                        if self._lock_file:
                            self._lock_file.close()
                        self._lock_file = None
            except OSError:
                if self._lock_file:
                    self._lock_file.close()
                    self._lock_file = None

            if time.time() - start > self.timeout:
                logger.error("Failed to acquire lock: %s (timeout)", self.lock_path)
                return False
            time.sleep(0.1)

    def release(self):
        if self._lock_file:
            if self._is_windows:
                import msvcrt

                try:
                    msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl

                try:
                    fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            self._lock_file.close()
            self._lock_file = None
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass

    def __enter__(self):
        if not self.acquire():
            raise LockTimeoutError(
                f"Failed to acquire lock: {self.lock_path} (timeout={self.timeout}s)"
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


__all__ = ["FileLock", "LockTimeoutError"]

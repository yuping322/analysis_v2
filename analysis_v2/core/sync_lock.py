"""Sync 进程单例锁

防止两个 `analysis-v2 data sync` 进程同时跑导致：
- tushare token 配额共享超限（500 次/分）
- 同 partition parquet 写入冲突 → corrupted parquet
- _should_skip 看到对方中间状态误判全量重拉

实现：fcntl.flock 独占锁 + PID 元数据文件（仅 POSIX；Windows 不支持）。
锁文件位置: data_cache/temp/audit/sync.lock

注意：release() 不删除锁文件。flock 绑定 inode 而非路径，删除会让等待在
旧 inode 上的进程与新创建文件的进程同时"持锁"（互斥失效）。staleness 交给
flock + PID 元数据判断。
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, TYPE_CHECKING

from typing_extensions import Self

from analysis_v2.core.config import TEMP_AUDIT_DIR

if TYPE_CHECKING:
    from types import TracebackType

logger = logging.getLogger(__name__)

LOCK_PATH = Path(TEMP_AUDIT_DIR) / "sync.lock"


def _is_process_alive(pid: int) -> bool:
    """检查 PID 是否还活着。None/<=0 直接返回 False。"""
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # PID 存在但属于其他用户——仍视为占用中
        return True
    except OSError:
        return False


def _read_lock_metadata(lock_file: IO[str]) -> dict[str, str]:
    """从已打开的锁文件读元数据。返回 dict（空文件 → 空 dict）。"""
    lock_file.seek(0)
    content = lock_file.read()
    meta: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        k, _, v = line.partition("=")
        meta[k.strip()] = v.strip()
    return meta


def _parse_pid(meta: dict[str, str]) -> int:
    """从元数据解析 PID，损坏时返回 0（视为 stale）。"""
    try:
        return int(meta.get("PID", "0") or 0)
    except ValueError:
        return 0


def _write_lock_metadata(lock_file: IO[str], cmd: str) -> None:
    """写入当前进程的元数据到锁文件。"""
    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(f"PID={os.getpid()}\n")
    lock_file.write(f"CMD={cmd}\n")
    lock_file.write(f"STARTED_AT={datetime.now(timezone.utc).isoformat()}\n")
    lock_file.flush()


class SyncSingleInstance:
    """Sync 命令的单例锁。

    用法::

        with SyncSingleInstance("data sync daily") as guard:
            if not guard.acquired:
                # 已有其他 sync 进程在跑，退出
                return 1
            # 正常执行 sync
            ...

    或显式 acquire/release::

        guard = SyncSingleInstance("data sync daily")
        if not guard.acquire():
            return 1
        try:
            ...
        finally:
            guard.release()
    """

    def __init__(self, cmd: str, lock_path: Path | str = LOCK_PATH):
        self.cmd = cmd
        self.lock_path = Path(lock_path)
        self._lock_file: IO[str] | None = None
        self.acquired: bool = False

    def acquire(self) -> bool:
        """尝试拿锁。成功返回 True；已被占用且对方活着返回 False。"""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)

        # 先以 read 模式打开尝试拿锁；如果失败，能在不破坏元数据的情况下读出原持有者
        try:
            self._lock_file = self.lock_path.open("r+")
        except FileNotFoundError:
            try:
                self._lock_file = self.lock_path.open("w+")
            except OSError as e:
                logger.error("Cannot create sync lock file %s: %s", self.lock_path, e)
                return False
        except OSError as e:
            logger.error("Cannot open sync lock file %s: %s", self.lock_path, e)
            return False

        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # 已被其他进程持有——读元数据判断对方是否还活
            meta = _read_lock_metadata(self._lock_file)
            other_pid = _parse_pid(meta)
            other_cmd = meta.get("CMD", "<unknown>")
            other_started = meta.get("STARTED_AT", "<unknown>")
            if other_pid and _is_process_alive(other_pid):
                logger.error(
                    "Another data sync is already running (PID=%d, cmd='%s', started=%s). "
                    "Aborting to avoid tushare rate-limit / parquet write conflict.",
                    other_pid,
                    other_cmd,
                    other_started,
                )
                print(
                    f"Error: another data sync is running (PID={other_pid}, "
                    f"cmd='{other_cmd}', started={other_started}).\n"
                    f"If you are sure it is dead, kill it: kill {other_pid}",
                    file=sys.stderr,
                )
                self._lock_file.close()
                self._lock_file = None
                return False
            # 对方已死——接管锁（死进程的 flock 已自动释放，阻塞等待会立即返回）
            logger.warning(
                "Stale sync lock found (PID=%d not alive); taking over.", other_pid
            )
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_EX)
            except OSError as e:
                logger.error("Cannot acquire stale sync lock: %s", e)
                self._lock_file.close()
                self._lock_file = None
                return False

        self._write_metadata()
        self.acquired = True
        logger.info(
            "Acquired sync lock (PID=%d, cmd='%s', path=%s)",
            os.getpid(),
            self.cmd,
            self.lock_path,
        )
        return True

    def _write_metadata(self) -> None:
        if self._lock_file is None:
            return
        _write_lock_metadata(self._lock_file, self.cmd)

    def release(self) -> None:
        if self._lock_file is not None:
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            except OSError:
                pass
            self._lock_file.close()
            self._lock_file = None
            # 不删除锁文件：flock 绑定 inode，unlink 会让等在旧 inode 上的进程
            # 与新建文件的进程同时持锁。文件残留由下次 acquire 的 stale 检测接管。
        self.acquired = False

    def __enter__(self) -> Self:
        if not self.acquired:
            self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()


__all__ = ["LOCK_PATH", "SyncSingleInstance"]

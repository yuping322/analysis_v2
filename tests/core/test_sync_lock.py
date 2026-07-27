"""SyncSingleInstance 单例锁回归测试。

覆盖：
- 单进程 acquire/release
- 双进程互斥（对方活着 → 拒绝）
- stale lock 接管（持有进程死亡）
- release 后锁文件保留（P0 回归：unlink 会破坏 flock 互斥）
- context manager 协议
- 损坏元数据的兜底
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from analysis_v2.core.sync_lock import (
    SyncSingleInstance,
    _is_process_alive,
    _parse_pid,
    _read_lock_metadata,
)


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    return tmp_path / "sync.lock"


def _hold_lock(path: str, ready: mp.Queue, release: mp.Event) -> None:
    """子进程：拿锁后通知父进程，等待 release 信号再退出（异常退出模拟崩溃）。"""
    guard = SyncSingleInstance("test", lock_path=path)
    if guard.acquire():
        ready.put(os.getpid())
        release.wait(timeout=30)
        # 不 release，直接退出 → 模拟崩溃（fcntl 随进程退出自动释放）
    else:
        ready.put(None)


class TestSingleProcess:
    def test_acquire_release(self, lock_path: Path) -> None:
        guard = SyncSingleInstance("data sync daily", lock_path=lock_path)
        assert guard.acquire() is True
        assert guard.acquired is True
        assert lock_path.exists()
        meta = _read_lock_metadata(lock_path.open())
        assert meta["PID"] == str(os.getpid())
        assert meta["CMD"] == "data sync daily"
        guard.release()
        assert guard.acquired is False

    def test_double_acquire_rejected_same_process(self, lock_path: Path) -> None:
        g1 = SyncSingleInstance("a", lock_path=lock_path)
        g2 = SyncSingleInstance("b", lock_path=lock_path)
        assert g1.acquire() is True
        assert g2.acquire() is False
        g1.release()

    def test_reacquire_after_release(self, lock_path: Path) -> None:
        g1 = SyncSingleInstance("a", lock_path=lock_path)
        assert g1.acquire() is True
        g1.release()
        g2 = SyncSingleInstance("b", lock_path=lock_path)
        assert g2.acquire() is True
        g2.release()

    def test_release_keeps_lock_file(self, lock_path: Path) -> None:
        """P0 回归：release 不得 unlink 锁文件（flock 绑定 inode）。"""
        guard = SyncSingleInstance("a", lock_path=lock_path)
        guard.acquire()
        inode_before = lock_path.stat().st_ino
        guard.release()
        assert lock_path.exists(), "release() must not unlink the lock file"
        assert lock_path.stat().st_ino == inode_before

    def test_context_manager(self, lock_path: Path) -> None:
        with SyncSingleInstance("a", lock_path=lock_path) as guard:
            assert guard.acquired is True
        assert guard.acquired is False

    def test_context_manager_contention(self, lock_path: Path) -> None:
        with SyncSingleInstance("a", lock_path=lock_path) as g1:
            with SyncSingleInstance("b", lock_path=lock_path) as g2:
                assert g1.acquired is True
                assert g2.acquired is False


class TestCrossProcess:
    def test_second_process_rejected(self, lock_path: Path) -> None:
        ctx = mp.get_context("spawn")
        ready: mp.Queue = ctx.Queue()
        release: mp.Event = ctx.Event()
        proc = ctx.Process(target=_hold_lock, args=(str(lock_path), ready, release))
        proc.start()
        holder_pid = ready.get(timeout=30)
        assert holder_pid is not None, "child failed to acquire lock"
        try:
            g2 = SyncSingleInstance("b", lock_path=lock_path)
            assert g2.acquire() is False
            assert g2.acquired is False
        finally:
            release.set()
            proc.join(timeout=30)

    def test_stale_takeover_after_holder_death(self, lock_path: Path) -> None:
        """持有进程崩溃（未 release）后，新进程检测到 PID 已死并接管。"""
        ctx = mp.get_context("spawn")
        ready: mp.Queue = ctx.Queue()
        release: mp.Event = ctx.Event()
        proc = ctx.Process(target=_hold_lock, args=(str(lock_path), ready, release))
        proc.start()
        holder_pid = ready.get(timeout=30)
        assert holder_pid is not None
        # 直接 kill，模拟崩溃（finally/release 都不会跑）
        proc.terminate()
        proc.join(timeout=30)
        assert not _is_process_alive(holder_pid)

        g2 = SyncSingleInstance("b", lock_path=lock_path)
        assert g2.acquire() is True
        meta = _read_lock_metadata(lock_path.open())
        assert meta["PID"] == str(os.getpid())
        g2.release()

    def test_no_dual_ownership_after_crash_and_recreate(self, lock_path: Path) -> None:
        """P0 回归：崩溃接管后，第三个进程不得与接管者同时持锁。"""
        ctx = mp.get_context("spawn")
        ready: mp.Queue = ctx.Queue()
        release: mp.Event = ctx.Event()
        proc = ctx.Process(target=_hold_lock, args=(str(lock_path), ready, release))
        proc.start()
        assert ready.get(timeout=30) is not None
        proc.terminate()
        proc.join(timeout=30)

        g2 = SyncSingleInstance("b", lock_path=lock_path)
        assert g2.acquire() is True, "stale takeover should succeed"
        try:
            g3 = SyncSingleInstance("c", lock_path=lock_path)
            assert g3.acquire() is False, (
                "dual ownership: flock mutual exclusion broken"
            )
        finally:
            g2.release()


class TestHelpers:
    def test_is_process_alive_self(self) -> None:
        assert _is_process_alive(os.getpid()) is True

    def test_is_process_alive_invalid(self) -> None:
        assert _is_process_alive(0) is False
        assert _is_process_alive(-1) is False

    def test_parse_pid_corrupt(self) -> None:
        assert _parse_pid({"PID": "not-a-number"}) == 0
        assert _parse_pid({}) == 0
        assert _parse_pid({"PID": ""}) == 0
        assert _parse_pid({"PID": "12345"}) == 12345

    def test_corrupt_metadata_treated_as_stale(self, lock_path: Path) -> None:
        """元数据损坏 → PID 解析为 0 → 视为 stale，可接管。

        注意：此时无 flock 持有者，走 fast path 直接拿锁。
        """
        lock_path.write_text("garbage\nPID=???\n")
        guard = SyncSingleInstance("a", lock_path=lock_path)
        assert guard.acquire() is True
        guard.release()

    def test_acquire_timeout_free(self, lock_path: Path) -> None:
        """acquire 在有活持有者时应快速返回 False（非阻塞）。"""
        g1 = SyncSingleInstance("a", lock_path=lock_path)
        assert g1.acquire() is True
        try:
            t0 = time.monotonic()
            g2 = SyncSingleInstance("b", lock_path=lock_path)
            assert g2.acquire() is False
            assert time.monotonic() - t0 < 5
        finally:
            g1.release()

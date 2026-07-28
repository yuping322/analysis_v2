"""core/lock.py::FileLock 回归测试。

覆盖：
- 单进程 acquire/release/重入
- release 后锁文件保留（P0 回归：unlink 会破坏 flock 互斥，见 core/lock.py::release）
- 跨进程互斥：release 后立即被第三方进程接管不产生双重持锁
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from analysis_v2.core.lock import FileLock, LockTimeoutError


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    return tmp_path / "test.lock"


def _hold_then_release(path: str, ready: mp.Queue, release: mp.Event) -> None:
    lock = FileLock(lock_path=path, timeout=5.0)
    ok = lock.acquire()
    ready.put(os.getpid() if ok else None)
    release.wait(timeout=30)
    lock.release()


class TestSingleProcess:
    def test_acquire_release(self, lock_path: Path) -> None:
        lock = FileLock(lock_path=lock_path)
        assert lock.acquire() is True
        lock.release()

    def test_release_keeps_lock_file(self, lock_path: Path) -> None:
        """P0 回归：release 不得 unlink 锁文件（flock 绑定 inode，见 core/lock.py）。"""
        lock = FileLock(lock_path=lock_path)
        lock.acquire()
        inode_before = lock_path.stat().st_ino
        lock.release()
        assert lock_path.exists(), "release() must not unlink the lock file"
        assert lock_path.stat().st_ino == inode_before

    def test_reacquire_after_release(self, lock_path: Path) -> None:
        l1 = FileLock(lock_path=lock_path)
        assert l1.acquire() is True
        l1.release()
        l2 = FileLock(lock_path=lock_path)
        assert l2.acquire() is True
        l2.release()

    def test_context_manager(self, lock_path: Path) -> None:
        with FileLock(lock_path=lock_path) as lock:
            assert lock is not None
        # 再次拿锁应成功（context manager 已释放）
        l2 = FileLock(lock_path=lock_path)
        assert l2.acquire() is True
        l2.release()

    def test_timeout_raises_when_held(self, lock_path: Path) -> None:
        l1 = FileLock(lock_path=lock_path)
        assert l1.acquire() is True
        try:
            l2 = FileLock(lock_path=lock_path, timeout=0.3)
            with pytest.raises(LockTimeoutError):
                with l2:
                    pass
        finally:
            l1.release()


class TestCrossProcess:
    def test_second_process_blocks_until_release(self, lock_path: Path) -> None:
        ctx = mp.get_context("spawn")
        ready: mp.Queue = ctx.Queue()
        release: mp.Event = ctx.Event()
        proc = ctx.Process(
            target=_hold_then_release, args=(str(lock_path), ready, release)
        )
        proc.start()
        try:
            holder_pid = ready.get(timeout=30)
            assert holder_pid is not None, "child failed to acquire lock"

            # 子进程仍持锁：本进程应拿不到（短超时探测）
            probe = FileLock(lock_path=lock_path, timeout=0.3)
            assert probe.acquire() is False
        finally:
            release.set()
            proc.join(timeout=30)

        # 子进程已 release：现在应能立刻拿到锁，且不与任何残留状态冲突
        after = FileLock(lock_path=lock_path, timeout=2.0)
        assert after.acquire() is True
        after.release()

    def test_no_dual_ownership_after_release_and_recreate(
        self, lock_path: Path
    ) -> None:
        """P0 回归：release 后第三方立刻 acquire，不得出现双重持锁窗口。"""
        ctx = mp.get_context("spawn")
        ready: mp.Queue = ctx.Queue()
        release: mp.Event = ctx.Event()
        proc = ctx.Process(
            target=_hold_then_release, args=(str(lock_path), ready, release)
        )
        proc.start()
        assert ready.get(timeout=30) is not None
        release.set()
        proc.join(timeout=30)

        l2 = FileLock(lock_path=lock_path, timeout=5.0)
        assert l2.acquire() is True
        try:
            l3 = FileLock(lock_path=lock_path, timeout=0.3)
            assert l3.acquire() is False, (
                "dual ownership: flock mutual exclusion broken"
            )
        finally:
            l2.release()

    def test_stress_sequential_holders(self, lock_path: Path) -> None:
        """连续多轮跨进程持锁/释放，锁文件常驻不应导致互斥失效或计数错乱。"""
        ctx = mp.get_context("spawn")
        for _ in range(5):
            ready: mp.Queue = ctx.Queue()
            release: mp.Event = ctx.Event()
            proc = ctx.Process(
                target=_hold_then_release, args=(str(lock_path), ready, release)
            )
            proc.start()
            assert ready.get(timeout=30) is not None
            probe = FileLock(lock_path=lock_path, timeout=0.2)
            assert probe.acquire() is False
            release.set()
            proc.join(timeout=30)
            time.sleep(0.05)

        final = FileLock(lock_path=lock_path, timeout=2.0)
        assert final.acquire() is True
        final.release()

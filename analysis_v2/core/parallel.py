"""集中式线程池/进程池管理

避免各模块独立创建导致资源竞争与 MAX_WORKERS 不一致。
所有池按需创建，通过 ``MAX_WORKERS`` 统一控制并发上限。
"""

from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from .config import MAX_WORKERS

_lock = threading.Lock()
_thread_pool: ThreadPoolExecutor | None = None
_process_pool: ProcessPoolExecutor | None = None


def _default_workers() -> int:
    return max(1, min(MAX_WORKERS if MAX_WORKERS > 0 else 4, os.cpu_count() or 8))


def get_thread_pool(max_workers: int | None = None) -> ThreadPoolExecutor:
    """返回全局共享的 ThreadPoolExecutor 单例。"""
    global _thread_pool
    if _thread_pool is None:
        with _lock:
            if _thread_pool is None:
                nw = max_workers or _default_workers()
                _thread_pool = ThreadPoolExecutor(
                    max_workers=nw, thread_name_prefix="shared_pool"
                )
                atexit.register(_shutdown_all)
    return _thread_pool


def get_process_pool(max_workers: int | None = None) -> ProcessPoolExecutor:
    """返回全局共享的 ProcessPoolExecutor 单例（spawn 模式）。"""
    global _process_pool
    if _process_pool is None:
        with _lock:
            if _process_pool is None:
                import multiprocessing as mp

                nw = max_workers or _default_workers()
                _process_pool = ProcessPoolExecutor(
                    max_workers=nw, mp_context=mp.get_context("spawn")
                )
                atexit.register(_shutdown_all)
    return _process_pool


def _shutdown_all() -> None:
    """atexit 注册，进程退出时清理。"""
    global _thread_pool, _process_pool
    t, p = _thread_pool, _process_pool
    _thread_pool = _process_pool = None
    if t is not None:
        t.shutdown(wait=True)
    if p is not None:
        p.shutdown(wait=True)


def shutdown_thread_pool(wait: bool = True) -> None:
    global _thread_pool
    with _lock:
        if _thread_pool is not None:
            _thread_pool.shutdown(wait=wait)
            _thread_pool = None


def shutdown_process_pool(wait: bool = True) -> None:
    global _process_pool
    with _lock:
        if _process_pool is not None:
            _process_pool.shutdown(wait=wait)
            _process_pool = None

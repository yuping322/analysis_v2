"""Shared error handling utilities for data adapters."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    ConnectionError,
    TimeoutError,
    OSError,
)

API_EXCEPTIONS = (
    ArithmeticError,  # ZeroDivisionError, FloatingPointError, OverflowError
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    RuntimeError,
    ConnectionError,
    TimeoutError,
    OSError,
    ImportError,
    AttributeError,
)

# 必须传播的异常（不可被 API_EXCEPTIONS 吞没）
_MUST_RERAISE = (
    KeyboardInterrupt,
    SystemExit,
    MemoryError,
)

# 共享线程池，避免每次调用创建新线程
_EXECUTOR = ThreadPoolExecutor(max_workers=4)


def log_api_error(action: str, e: Exception, level: str = "error") -> None:
    """统一记录 API 调用错误日志"""
    log_fn = getattr(logger, level)
    msg = str(e)
    try:
        if "429" in msg:
            log_fn("%s failed (rate limit): %s", action, e)
        elif "timeout" in msg.lower() or "timed out" in msg.lower():
            log_fn("%s failed (timeout): %s", action, e)
        else:
            log_fn("%s failed (unknown, %s): %s", action, type(e).__name__, e)
    except Exception:  # noqa: BLE001
        log_fn("%s failed (unknown, %s): %s", action, type(e).__name__, e)


def call_with_timeout(fn, timeout: float = 30.0, *args, **kwargs):
    """带超时的函数调用，使用共享线程池"""
    future = _EXECUTOR.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except FutureTimeoutError:
        logger.warning(
            "%s timed out after %.0fs",
            getattr(fn, "__name__", "unknown"),
            timeout,
        )
        return None

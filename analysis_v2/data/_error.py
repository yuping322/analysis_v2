"""Shared error handling utilities for data adapters."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from enum import Enum
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    ConnectionError,
    TimeoutError,
    OSError,
)


class ErrorType(Enum):
    """P6-B1（2026-08-07）从 `router.py` 搬来——`classify_error` 判断异常是
    否可重试，跟 router.py 本身的路由/分发逻辑无关，是被路由决策和多个
    adapter 共用的独立小工具，router.py 删除后继续留在 `_error.py`（跟
    `RETRYABLE_EXCEPTIONS`/`log_api_error` 等既有工具同类）。
    """

    RETRYABLE = "retryable"
    API_ERROR = "api_error"
    FATAL = "fatal"


# router.py::API_ERROR_EXCEPTIONS——跟本文件已有的 API_EXCEPTIONS 是两个
# 不同用途的元组（API_EXCEPTIONS 给 CLI 顶层 try/except 兜底用，覆盖面更
# 宽；这个只给 classify_error 判断"参数/数据错误"用，原样保留 router.py
# 的窄集合，不合并，避免改变 classify_error 的既有分类行为）。
_API_ERROR_EXCEPTIONS = (KeyError, ValueError, TypeError, IndexError)

# 消息级瞬态错误特征：部分数据源抛通用 Exception 但携带可重试的错误信息
_RETRYABLE_MSG_SIGNALS = (
    "rate limit",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "too many requests",
    "429",
    "502",
    "503",
    "504",
    "频率超限",
    "超时",
    "连接",
    "重试",
)


def classify_error(e: Exception) -> ErrorType:
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return ErrorType.RETRYABLE
    msg = str(e).lower()
    if any(sig in msg for sig in _RETRYABLE_MSG_SIGNALS):
        return ErrorType.RETRYABLE
    if isinstance(e, _API_ERROR_EXCEPTIONS):
        return ErrorType.API_ERROR
    return ErrorType.FATAL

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
    except Exception:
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


_SUBPROCESS_CALL_SCRIPT = (
    "import pickle, sys\n"
    "import akshare as ak\n"
    "fn = getattr(ak, sys.argv[1])\n"
    "kwargs = pickle.load(open(sys.argv[2], 'rb'))\n"
    "try:\n"
    "    result = fn(**kwargs)\n"
    "except Exception as e:\n"
    "    result = e\n"
    "pickle.dump(result, open(sys.argv[3], 'wb'))\n"
)


def call_akshare_in_subprocess(func_name: str, timeout: float = 20.0, **kwargs):
    """在独立子进程调用 akshare 函数，返回 DataFrame 或 None（超时/崩溃）。

    部分 akshare 接口（如 *_ths 系列）内部用 py_mini_racer（内嵌 V8）解密页面。
    V8 isolate 的创建/销毁必须限定在单一进程生命周期内——通过共享线程池
    （call_with_timeout）调用这类接口，在进程退出阶段清理线程时会与 V8
    的 isolate 销毁产生跨线程冲突，触发 SIGSEGV（"Disposing the isolate
    that is entered by a thread"），且无法被 Python 异常捕获。子进程隔离
    彻底规避此问题：V8 isolate 随子进程一起创建和销毁，互不干扰。
    """
    import os
    import pickle
    import subprocess
    import sys
    import tempfile

    with (
        tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as kwf,
        tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as outf,
    ):
        kwargs_path, out_path = kwf.name, outf.name
    try:
        pickle.dump(kwargs, open(kwargs_path, "wb"))
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_CALL_SCRIPT, func_name, kwargs_path, out_path],
            timeout=timeout,
            capture_output=True,
        )
        if proc.returncode != 0 or not os.path.exists(out_path):
            logger.warning(
                "%s subprocess call failed (returncode=%s)", func_name, proc.returncode
            )
            return None
        with open(out_path, "rb") as f:
            result = pickle.load(f)
        if isinstance(result, Exception):
            raise result
        return result
    except subprocess.TimeoutExpired:
        logger.warning("%s subprocess call timed out after %.0fs", func_name, timeout)
        return None
    finally:
        for p in (kwargs_path, out_path):
            try:
                os.unlink(p)
            except OSError:
                pass


_T = TypeVar("_T")


def collect_per_symbol(
    symbols: Sequence[str] | None,
    fetch_one: Callable[[str], _T | None],
    *,
    table: str,
) -> list[_T]:
    """逐 symbol 取数，**单个 symbol 失败不拖垮整批**。

    2026-08-14 加。`data/sources/` 里的逐 symbol 取数循环原本都是裸的
    ``for symbol in symbols: frames.append(fetch(symbol))``，没有任何
    per-symbol 兜底。上层 `download_and_write` 的编排是
    ``fetch_table() → write_table()``——**先把整批取完再一次性落盘**，
    所以循环里任意一个 symbol 抛异常，这批**已经取到的结果全部作废**。

    实测代价（akshare，本环境约 4.9s/symbol）：一批 8 只在中途撞上
    ``ConnectionResetError(104)`` → ``0 ok, 1 fail``，8 只一只没落盘；
    `production.py::_call_with_retry` 的重试又是**整批重来**，把已经成功的
    symbol 重新拉一遍，再撞一次就全丢。默认 ``batch_size=500`` 时，
    倒数第二个 symbol 报错等于丢掉 40 分钟的成功请求。

    这也让 `production.py` 那句「部分 symbol 失败不影响整体」的承诺
    （该函数 docstring）在 symbol 粒度上并不成立——它只在**批**粒度成立。
    本函数把粒度补齐到 symbol。

    语义：
    - 有成功也有失败 → 返回成功的部分，失败的 symbol 打 WARNING 列出来
      （**不静默**：调用方能从日志看出这批数据是不完整的）
    - 全部失败 → 抛第一个异常，保持上层 `is_retryable()` 分类和
      `production.py` 「所有批次都失败才向上抛」的既有语义
    - ``fetch_one`` 返回 ``None`` 表示这个 symbol 没数据（不是错误），跳过
    """
    collected: list[_T] = []
    failed: list[tuple[str, Exception]] = []

    for symbol in symbols or []:
        try:
            item = fetch_one(symbol)
        except Exception as exc:  # 逐 symbol 隔离本就要吃掉所有异常
            failed.append((symbol, exc))
            continue
        if item is not None:
            collected.append(item)

    if failed:
        logger.warning(
            "table=%s: %d/%d 个 symbol 取数失败，本批数据不完整；失败示例 %s: %s",
            table,
            len(failed),
            len(symbols or []),
            ", ".join(s for s, _ in failed[:5]),
            failed[0][1],
        )
        if not collected:
            raise failed[0][1]

    return collected

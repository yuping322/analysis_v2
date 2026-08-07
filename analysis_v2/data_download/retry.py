"""可重试异常判定——从 `analysis_v2.data._error` 精简搬来，不 import 那个
模块本身（`data_download_v2` 不依赖旧 `data/` 包，见包头部注释）。只保留
"这个异常该不该重试"这一个判断，不带旧模块里 CircuitBreaker/子进程隔离等
跟这里无关的东西。
"""

from __future__ import annotations

RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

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


def is_retryable(e: Exception) -> bool:
    """瞬态错误（网络/限频）值得重试；解析类错误（KeyError/ValueError 等）
    重试没有意义，直接放弃。"""
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return True
    msg = str(e).lower()
    return any(sig in msg for sig in _RETRYABLE_MSG_SIGNALS)

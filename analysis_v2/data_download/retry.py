"""可重试异常判定——从 `analysis_v2.data._error` 精简搬来，不 import 那个
模块本身（`data_download` 不依赖旧 `data/` 包，见包头部注释）。只保留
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
    "每分钟最多访问",
    "超时",
    "连接",
    "重试",
)

# 环境/配额类错误：重试无意义（换多少次都是同一个结果），需要人工介入
# （换固定出口 IP 的环境 / 升级 token 权限档位），必须优先于
# _RETRYABLE_MSG_SIGNALS 判断——"IP数量超限"这类文案会被误当成瞬态限频。
_ENVIRONMENT_MSG_SIGNALS = (
    "ip数量超限",
    "没有接口访问权限",
    "每日调取次数超过限制",
    # Tushare 在 token 失效、以及（实测）出口 IP 漂移到未授权地址时，都会
    # 返回这条措辞。两种情况都不是重试能解决的，需要人工换固定 IP 环境或
    # 更换 token。
    "token不对",
)


def is_environment_error(e: Exception) -> bool:
    """环境/配额类错误（IP 超限、无权限、日配额耗尽）——重试没有意义。"""
    msg = str(e).lower()
    return any(sig in msg for sig in _ENVIRONMENT_MSG_SIGNALS)


def is_retryable(e: Exception) -> bool:
    """瞬态错误（网络/限频）值得重试；解析类错误（KeyError/ValueError 等）
    和环境/配额类错误（见 is_environment_error）重试没有意义，直接放弃。"""
    if is_environment_error(e):
        return False
    if isinstance(e, RETRYABLE_EXCEPTIONS):
        return True
    msg = str(e).lower()
    return any(sig in msg for sig in _RETRYABLE_MSG_SIGNALS)

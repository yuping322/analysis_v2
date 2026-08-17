"""Log notifier — 把告警写到标准 logger (stdout / 日志文件)。

零依赖, 总是可用, 适合作为兜底通道。
"""

from __future__ import annotations

import logging

from .base import AlertLevel, Notifier

_LOG_LEVEL = {
    AlertLevel.INFO: logging.INFO,
    AlertLevel.WARNING: logging.WARNING,
    AlertLevel.CRITICAL: logging.CRITICAL,
}


class LogNotifier(Notifier):
    """把告警写到 logging 模块 — 默认 name 'analysis_v2.notify'。

    测试 / 干跑场景必用, 不会真的发邮件 / 推送。
    """

    name = "log"

    def __init__(self, logger_name: str = "analysis_v2.notify") -> None:
        self.logger = logging.getLogger(logger_name)

    def send(
        self,
        message: str,
        level: AlertLevel = AlertLevel.INFO,
        **meta: object,
    ) -> bool:
        meta_str = "".join(f" | {k}={v}" for k, v in meta.items())
        self.logger.log(
            _LOG_LEVEL[level],
            f"[{level.value.upper()}] {message}{meta_str}",
        )
        return True


__all__ = ["LogNotifier"]

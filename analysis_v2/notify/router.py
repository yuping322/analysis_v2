"""Router — 多个通道并发广播告警, 单通道失败不影响其它。

典型用法:
    router = Router([
        LogNotifier(),
        WebhookNotifier(url=os.environ["SLACK_URL"], channel="slack"),
    ])
    router.send("回撤超阈值", level=AlertLevel.CRITICAL, strategy="topk_mom")

返回: {notifier_name: bool} - 每通道独立成功标志。
"""
from __future__ import annotations

import logging
from typing import Any

from .base import AlertLevel, Notifier

logger = logging.getLogger(__name__)


class Router:
    """多通道告警路由器。"""

    def __init__(self, notifiers: list[Notifier] | None = None) -> None:
        self.notifiers: list[Notifier] = list(notifiers or [])

    def add(self, notifier: Notifier) -> None:
        self.notifiers.append(notifier)

    def send(
        self,
        message: str,
        level: AlertLevel = AlertLevel.INFO,
        **meta: Any,
    ) -> dict[str, bool]:
        """广播给所有通道。"""
        results: dict[str, bool] = {}
        for n in self.notifiers:
            try:
                ok = n.send(message, level, **meta)
                results[n.name] = bool(ok)
            except Exception as e:  # noqa: BLE001 — 单通道失败不应阻断其它
                logger.error(
                    "notifier %s failed: %s",
                    getattr(n, "name", n.__class__.__name__),
                    e,
                )
                results[n.name] = False
        return results

    def __len__(self) -> int:
        return len(self.notifiers)


__all__ = ["Router"]

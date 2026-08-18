"""告警通道统一接口。

公开 API:
    AlertLevel          告警级别枚举
    Notifier            抽象基类
    LogNotifier         日志通道 (兜底, 零依赖)
    WebhookNotifier     Slack / 飞书 / 钉钉 webhook
    Router              多通道路由器 (单通道失败不影响其它)

CLI:
    analysis-v2 notify send --channel log --level warning --message "..."
    analysis-v2 notify send --channel webhook --url $URL --webhook-channel slack --message "..."

用法 (Python):
    from analysis_v2.notify import Router, LogNotifier, WebhookNotifier, AlertLevel
    router = Router([LogNotifier(), WebhookNotifier(url="...", channel="slack")])
    router.send("回撤超阈值", level=AlertLevel.CRITICAL, drawdown=0.25)
"""

from __future__ import annotations

from .base import AlertLevel, Notifier
from .log import LogNotifier
from .router import Router
from .webhook import WebhookChannel, WebhookNotifier

__all__ = [
    "AlertLevel",
    "LogNotifier",
    "Notifier",
    "Router",
    "WebhookChannel",
    "WebhookNotifier",
]

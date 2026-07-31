"""Webhook notifier — 支持 Slack / 飞书 / 钉钉 三种格式。

格式约定:
    slack    -> {"text": "[LEVEL] message", ...meta}
    feishu   -> {"msg_type": "interactive", "card": {...}}
    dingtalk -> {"msgtype": "markdown", "markdown": {...}}

HTTP 失败 (非 2xx / 超时) 抛异常, 由 Router 捕获。
"""
from __future__ import annotations

from typing import Any, Literal

import requests

from .base import AlertLevel, Notifier

WebhookChannel = Literal["slack", "feishu", "dingtalk", "raw"]


class WebhookNotifier(Notifier):
    """通用 webhook 通道, 自动适配三种主流 IM 的消息格式。"""

    name = "webhook"

    def __init__(
        self,
        url: str,
        channel: WebhookChannel = "slack",
        timeout: float = 10.0,
    ) -> None:
        if not url:
            empty_msg = "webhook url is required"
            raise ValueError(empty_msg)
        self.url = url
        self.channel = channel
        self.timeout = timeout

    def send(
        self,
        message: str,
        level: AlertLevel = AlertLevel.INFO,
        **meta: object,
    ) -> bool:
        payload = self._format(message, level, meta)
        resp = requests.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return True

    def _format(
        self, message: str, level: AlertLevel, meta: dict[str, object]
    ) -> dict[str, Any]:
        prefix = f"[{level.value.upper()}]"
        if self.channel == "slack":
            return {"text": f"{prefix} {message}", **meta}
        if self.channel == "feishu":
            return {
                "msg_type": "interactive",
                "card": {
                    "header": {
                        "title": {"tag": "plain_text", "content": prefix}
                    },
                    "elements": [{"tag": "markdown", "content": message}],
                },
            }
        if self.channel == "dingtalk":
            return {
                "msgtype": "markdown",
                "markdown": {"title": prefix, "text": message},
            }
        # raw: 直传 {message, level, ...meta}
        return {"message": message, "level": level.value, **meta}


__all__ = ["WebhookNotifier", "WebhookChannel"]

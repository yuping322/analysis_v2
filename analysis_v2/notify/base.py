"""告警抽象层 — 定义 AlertLevel 和 Notifier 接口。

公开 API:
    AlertLevel          - 告警级别 (info / warning / critical)
    Notifier            - 抽象基类; 实现 send() 即接入新通道
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum


class AlertLevel(str, Enum):
    """告警级别 — 与 loguru / stdlib logging 兼容。"""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Notifier(ABC):
    """通知器抽象基类。子类必须实现 send()。

    约定:
      - send() 返回 True 表示成功; False / 抛异常 表示失败
      - 不要在 send() 内阻塞太久 (默认 webhook timeout=10s)
      - 失败应被 Router 捕获, 不要让单个通道失败影响其它通道
    """

    name: str = "base"

    @abstractmethod
    def send(
        self,
        message: str,
        level: AlertLevel = AlertLevel.INFO,
        **meta: object,
    ) -> bool:
        """发送一条告警。

        Args:
            message: 告警正文
            level: 告警级别
            **meta: 附加元数据 (e.g. strategy="xxx", drawdown=0.25)
        """


__all__ = ["AlertLevel", "Notifier"]

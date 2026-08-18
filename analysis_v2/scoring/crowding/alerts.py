"""
CrowdingAlerts — 拥挤度三级警报系统

L1 注意 / L2 警告 / L3 行动
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Literal

from .config import CrowdingConfig
from .dashboard import CrowdingScore


class CrowdingAlertLevel(Enum):
    NONE = "none"
    WATCH = "watch"
    WARNING = "warning"
    ACTION = "action"


@dataclass
class EscalationAction:
    level: CrowdingAlertLevel
    action: Literal["none", "reduce_50", "pause", "retire", "hedge", "increase_cash"]
    reason: str
    recovery_condition: str
    timestamp: str = ""


@dataclass
class CrowdingAlert:
    level: CrowdingAlertLevel
    dimension: str
    message: str
    value: float
    threshold: float
    timestamp: str = ""


class CrowdingAlertEngine:
    def __init__(self, config: CrowdingConfig | None = None):
        self.config = config or CrowdingConfig()

    def evaluate(self, score: CrowdingScore) -> list[CrowdingAlert]:
        alerts: list[CrowdingAlert] = []
        comp = score.components

        thresholds = {
            "weight_concentration": (30, 60, 80),
            "style_exposure": (30, 60, 80),
            "correlation_inflation": (30, 60, 80),
            "volatility_expansion": (30, 60, 80),
            "liquidity_crowding": (30, 60, 80),
        }

        now_str = datetime.now().isoformat(timespec="minutes")
        for dim_name, (green, yellow, red) in thresholds.items():
            val = comp.get(dim_name, 0)
            if val >= red:
                level = CrowdingAlertLevel.ACTION
            elif val >= yellow:
                level = CrowdingAlertLevel.WARNING
            elif val >= green:
                level = CrowdingAlertLevel.WATCH
            else:
                continue

            alerts.append(
                CrowdingAlert(
                    level=level,
                    dimension=dim_name,
                    message=f"{_dim_label(dim_name)} 得分 {val:.0f}/100",
                    value=val,
                    threshold=red
                    if level == CrowdingAlertLevel.ACTION
                    else (yellow if level == CrowdingAlertLevel.WARNING else green),
                    timestamp=now_str,
                )
            )

        if score.total >= 80:
            alerts.append(
                CrowdingAlert(
                    level=CrowdingAlertLevel.ACTION,
                    dimension="overall",
                    message=f"整体拥挤度 {score.total:.0f}/100, 需要立即行动",
                    value=score.total,
                    threshold=80,
                    timestamp=now_str,
                )
            )
        elif score.total >= 60:
            alerts.append(
                CrowdingAlert(
                    level=CrowdingAlertLevel.WARNING,
                    dimension="overall",
                    message=f"整体拥挤度 {score.total:.0f}/100, 建议降杠杆",
                    value=score.total,
                    threshold=60,
                    timestamp=now_str,
                )
            )

        return alerts

    def should_auto_respond(self, score: CrowdingScore) -> bool:
        return score.total >= 60


def determine_escalation_action(
    score: CrowdingScore, alerts: list[CrowdingAlert]
) -> EscalationAction:
    has_action = any(a.level == CrowdingAlertLevel.ACTION for a in alerts)
    has_warning = any(a.level == CrowdingAlertLevel.WARNING for a in alerts)
    action_dimensions = {
        a.dimension for a in alerts if a.level == CrowdingAlertLevel.ACTION
    }

    if has_action:
        if (
            "weight_concentration" in action_dimensions
            or "style_exposure" in action_dimensions
        ):
            return EscalationAction(
                level=CrowdingAlertLevel.ACTION,
                action="reduce_50",
                reason=f"权重/风格极度集中 (整体评分{score.total:.0f})",
                recovery_condition="整体评分<60 连续5日",
            )
        return EscalationAction(
            level=CrowdingAlertLevel.ACTION,
            action="hedge",
            reason=f"多维度拥挤 (整体评分{score.total:.0f})",
            recovery_condition="整体评分<50",
        )

    if has_warning:
        c = score.components
        if (
            c.get("volatility_expansion", 0) > 60
            and c.get("correlation_inflation", 0) > 60
        ):
            return EscalationAction(
                level=CrowdingAlertLevel.WARNING,
                action="increase_cash",
                reason="相关性+波动率双重膨胀",
                recovery_condition="单一指标重回绿区",
            )
        return EscalationAction(
            level=CrowdingAlertLevel.WARNING,
            action="none",
            reason="需关注但无需自动操作",
            recovery_condition="持续监控",
        )

    return EscalationAction(
        level=CrowdingAlertLevel.NONE,
        action="none",
        reason="正常",
        recovery_condition="",
    )


def _dim_label(name: str) -> str:
    labels = {
        "weight_concentration": "权重集中度",
        "style_exposure": "风格暴露",
        "correlation_inflation": "相关性膨胀",
        "volatility_expansion": "波动率膨胀",
        "liquidity_crowding": "流动性拥挤",
    }
    return labels.get(name, name)

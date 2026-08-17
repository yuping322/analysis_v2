"""
CrowdingDashboard — 拥挤度综合评分 + ASCII 仪表盘
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from .config import CrowdingConfig
from .metrics import CrowdingMetrics


@dataclass
class CrowdingScore:
    total: float
    level: Literal["low", "medium", "high", "critical"]
    components: dict[str, float]
    region_scores: dict[str, float] = field(default_factory=dict)
    alerts: list[dict[str, str]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    report_date: str = ""


def _level_from_score(score: float) -> Literal["low", "medium", "high", "critical"]:
    if score < 30:
        return "low"
    if score < 60:
        return "medium"
    if score < 80:
        return "high"
    return "critical"


def compute_crowding_score(
    metrics: CrowdingMetrics,
    config: CrowdingConfig | None = None,
    region_scores: dict[str, float] | None = None,
) -> CrowdingScore:
    cfg = config or CrowdingConfig()

    w_score = metrics.weight_concentration_score(cfg)
    s_score = metrics.style_exposure_score(cfg)
    c_score = metrics.correlation_score(cfg)
    v_score = metrics.volatility_score(cfg)
    l_score = metrics.liquidity_score(cfg)

    weights = cfg.component_weights
    total = (
        weights[0] * w_score
        + weights[1] * s_score
        + weights[2] * c_score
        + weights[3] * v_score
        + weights[4] * l_score
    )

    alerts: list[dict[str, str]] = []
    recommendations: list[str] = []

    if w_score > 60:
        level = "high" if w_score > 80 else "yellow"
        alerts.append(
            {
                "dimension": "weight",
                "severity": level,
                "message": f"HHI={metrics.hhi:.3f}, 前3权重{metrics.cr3:.1%}",
            }
        )
        recommendations.append("检查权重上限约束, 考虑再平衡")
    if s_score > 60:
        alerts.append(
            {
                "dimension": "style",
                "severity": "high" if s_score > 80 else "yellow",
                "message": f"最高风格暴露={metrics.max_style_exposure:.2f}",
            }
        )
        recommendations.append("对暴露最高的风格做对冲或减仓")
    if c_score > 60:
        alerts.append(
            {
                "dimension": "correlation",
                "severity": "high" if c_score > 80 else "yellow",
                "message": f"平均相关性={metrics.r_avg:.3f}, 膨胀={metrics.r_inflate:.1f}x",
            }
        )
        recommendations.append("检查近期市场风格是否切换, 降低杠杆")
    if v_score > 60:
        alerts.append(
            {
                "dimension": "volatility",
                "severity": "high" if v_score > 80 else "yellow",
                "message": f"波动率膨胀VE={metrics.ve:.2f}",
            }
        )
        recommendations.append("增加现金比例, 考虑尾部对冲")
    if l_score > 60:
        alerts.append(
            {
                "dimension": "liquidity",
                "severity": "high" if l_score > 80 else "yellow",
                "message": f"持仓重叠度={metrics.overlap_ratio:.2f}",
            }
        )
        recommendations.append("检查共享持仓, 制定退出顺序")

    return CrowdingScore(
        total=round(total, 1),
        level=_level_from_score(total),
        components={
            "weight_concentration": round(w_score, 1),
            "style_exposure": round(s_score, 1),
            "correlation_inflation": round(c_score, 1),
            "volatility_expansion": round(v_score, 1),
            "liquidity_crowding": round(l_score, 1),
        },
        region_scores=region_scores or {},
        alerts=alerts,
        recommendations=recommendations,
        report_date=str(date.today()),
    )


_COLOR_MAP = {
    "low": "🟢",
    "medium": "🟡",
    "high": "🟠",
    "critical": "🔴",
}


def _bar(value: float, width: int = 30) -> str:
    filled = int(value / 100 * width)
    return "█" * filled + "░" * (width - filled)


def render_dashboard_ascii(score: CrowdingScore, metrics: CrowdingMetrics) -> str:
    clr = _COLOR_MAP.get(score.level, "⚪")
    lines = []
    lines.append("┌─────────────────────────────────────────────────────────────┐")
    lines.append(
        f"│  策略拥挤度仪表盘                     {score.report_date}         {clr} {score.total:.0f}/100 │"
    )
    lines.append(
        f"│  整体拥挤度评分: {score.total:.0f}  ── {_level_label(score.level)} ── 警报级别: [{_alert_label(score.level)}] │"
    )
    lines.append("├─────────────────────────────────────────────────────────────┤")

    comp = score.components
    lines.append(
        "│ ┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐ │"
    )
    lines.append(
        "│ │ 权重集中度           │ │ 风格暴露集中度       │ │ 相关性膨胀           │ │"
    )
    lines.append(
        f"│ │ {_color_dot(comp['weight_concentration'])} HHI = {metrics.hhi:.3f}         │ │ {_color_dot(comp['style_exposure'])} 最高暴露 = {metrics.max_style_exposure:.2f}      │ │ {_color_dot(comp['correlation_inflation'])} R_avg = {metrics.r_avg:.2f}       │ │"
    )
    lines.append(
        f"│ │     前3: {metrics.cr3:.0%}               │ │     风格: {_top_style(metrics.style_exposures)} │ │     R_inflate = {metrics.r_inflate:.1f}x  │ │"
    )
    lines.append(
        f"│ │     前5: {metrics.cr5:.0%}               │ │     得分: {comp['style_exposure']:.0f}/100       │ │     得分: {comp['correlation_inflation']:.0f}/100 │ │"
    )
    lines.append(
        "│ └──────────────────────┘ └──────────────────────┘ └──────────────────────┘ │"
    )

    lines.append(
        "│ ┌──────────────────────┐ ┌──────────────────────┐                          │"
    )
    lines.append(
        "│ │ 波动率膨胀           │ │ 流动性拥挤           │                          │"
    )
    lines.append(
        f"│ │ {_color_dot(comp['volatility_expansion'])} VE = {metrics.ve:.2f}           │ │ {_color_dot(comp['liquidity_crowding'])} 重叠度 = {metrics.overlap_ratio:.2f}      │                          │"
    )
    lines.append(
        f"│ │     得分: {comp['volatility_expansion']:.0f}/100       │ │     得分: {comp['liquidity_crowding']:.0f}/100       │                          │"
    )
    lines.append(
        "│ └──────────────────────┘ └──────────────────────┘                          │"
    )

    lines.append("├─────────────────────────────────────────────────────────────┤")
    lines.append("│ ┌─── 高风险区域监控 ─────────────────────────────────────┐ │")
    if score.region_scores:
        for region_name, region_val in sorted(
            score.region_scores.items(), key=lambda x: -x[1]
        ):
            rclr = (
                "🔴"
                if region_val > 70
                else ("🟠" if region_val > 50 else ("🟡" if region_val > 30 else "🟢"))
            )
            trend = "↑↑" if region_val > 70 else ("→" if region_val > 40 else "↓")
            level_word = (
                "行动"
                if region_val > 70
                else (
                    "关注"
                    if region_val > 50
                    else ("注意" if region_val > 30 else "正常")
                )
            )
            lines.append(
                f"│  {region_name:<20s}  {region_val:>3.0f}/100  {trend}  {rclr} {level_word}         │"
            )
    else:
        lines.append("│  无区域评分数据                                              │")
    lines.append("│ └─────────────────────────────────────────────────────────┘ │")

    lines.append("├─────────────────────────────────────────────────────────────┤")
    lines.append("│ ┌─── 拥挤度历史趋势 ─────────────────────────────────────┐ │")
    lines.append("│ │                                                        │ │")
    lines.append(f"│ │ 整体评分 {_bar(score.total)} {score.total:.0f}           │ │")
    for dim_name, dim_score in sorted(comp.items(), key=lambda x: -x[1]):
        short = dim_name.replace("_", " ")[:12]
        trend = "↑" if dim_score > 50 else ("→" if dim_score > 20 else "↓")
        lines.append(
            f"│ │ {short:<12s} {_bar(dim_score)} {dim_score:.0f}  {trend}     │ │"
        )
    lines.append("│ └─────────────────────────────────────────────────────────┘ │")

    lines.append("├─────────────────────────────────────────────────────────────┤")
    lines.append(f"│ 警报: {len(score.alerts)}条活跃 ")
    for _i, alert in enumerate(score.alerts[:3]):
        icon = (
            "🔴"
            if alert["severity"] == "critical"
            else ("🟠" if alert["severity"] == "high" else "🟡")
        )
        lines.append(
            f"│   {icon} [{alert['severity'].upper()}] {alert['message']:<50s} │"
        )
    if len(score.alerts) > 3:
        lines.append(
            f"│   ... 另有 {len(score.alerts) - 3} 条警报                               │"
        )

    lines.append("├─────────────────────────────────────────────────────────────┤")
    lines.append("│ 建议: ")
    for rec in score.recommendations[:3]:
        lines.append(f"│   · {rec}")
    lines.append("└─────────────────────────────────────────────────────────────┘")

    return "\n".join(lines)


def render_dashboard_compact(score: CrowdingScore) -> str:
    comp = score.components
    parts = (
        f"权重{comp['weight_concentration']:.0f}|"
        f"风格{comp['style_exposure']:.0f}|"
        f"相关{comp['correlation_inflation']:.0f}|"
        f"波动{comp['volatility_expansion']:.0f}|"
        f"流动{comp['liquidity_crowding']:.0f}"
    )
    clr = _COLOR_MAP.get(score.level, "⚪")
    top_region = ""
    if score.region_scores:
        worst = max(score.region_scores, key=score.region_scores.get)
        top_region = f" | {worst}={score.region_scores[worst]:.0f}↑"
    return (
        f"拥挤度 {score.total:.0f} {clr} | {parts}"
        f"{top_region}"
        f" | 警报[{len(score.alerts)}]"
    )


def _level_label(level: str) -> str:
    return {
        "low": "低拥挤",
        "medium": "中度拥挤",
        "high": "高度拥挤",
        "critical": "极度拥挤",
    }.get(level, level)


def _alert_label(level: str) -> str:
    return {"low": "正常", "medium": "注意", "high": "警告", "critical": "行动"}.get(
        level, level
    )


def _color_dot(score: float) -> str:
    if score > 60:
        return "🔴"
    if score > 30:
        return "🟡"
    return "🟢"


def _top_style(exposures: dict[str, float]) -> str:
    if not exposures:
        return "-"
    top = max(exposures, key=exposures.get)
    return f"{top}={exposures[top]:.2f}"

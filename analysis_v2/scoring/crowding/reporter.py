"""
CrowdingReporter — 拥挤度报告生成
"""

from __future__ import annotations

from dataclasses import dataclass

from .dashboard import CrowdingScore, render_dashboard_ascii, render_dashboard_compact
from .metrics import CrowdingMetrics
from .smallcap import SmallCapCrowdingReport


@dataclass
class CrowdingReport:
    score: CrowdingScore
    metrics: CrowdingMetrics
    smallcap: SmallCapCrowdingReport | None = None


def generate_crowding_report(
    score: CrowdingScore,
    metrics: CrowdingMetrics,
    smallcap: SmallCapCrowdingReport | None = None,
) -> CrowdingReport:
    return CrowdingReport(score=score, metrics=metrics, smallcap=smallcap)


def render_report_ascii(report: CrowdingReport) -> str:
    parts = [render_dashboard_ascii(report.score, report.metrics)]

    if report.smallcap:
        sc = report.smallcap
        parts.append("")
        parts.append("┌─── 小盘低波拥挤专项 ───────────────────────────────────┐")
        parts.append(
            f"│  当前相关: {sc.current_correlation:.3f}  |  历史均值: {sc.avg_correlation:.3f}  |  最大: {sc.max_correlation:.3f} │"
        )
        parts.append(
            f"│  拥挤天数占比: {sc.crowding_days_pct:.0f}%  |  极度拥挤占比: {sc.extreme_crowding_days_pct:.0f}% │"
        )
        parts.append(
            f"│  当前评级: {sc.current_level}                                    │"
        )
        parts.append("│                                                       │")
        if sc.historical_scenarios:
            parts.append("│  ── 历史崩溃情景 ──")
            for s in sc.historical_scenarios:
                parts.append(
                    f"│  {s['period']:<18s} {s['description']:<12s} 收益{s['equal_weight_return']:>6.1f}%  Vol{s['annualized_vol']:>5.1f}%  │"
                )
        parts.append("│                                                       │")
        parts.append("│  ── 缓解措施 ──")
        for m in sc.mitigation_plan:
            parts.append(f"│  · {m}")
        parts.append("└────────────────────────────────────────────────────────┘")

    parts.append("")
    parts.append(f"[缩略版] {render_dashboard_compact(report.score)}")

    return "\n".join(parts)

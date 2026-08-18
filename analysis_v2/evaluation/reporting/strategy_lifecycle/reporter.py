"""
LifecycleReporter — 生命周期报告生成
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Stage, stage_label
from .funnel import FunnelReport, compute_funnel, render_funnel_ascii
from .tracker import StrategyLifecycleEntry, StrategyLifecycleTracker


@dataclass
class LifecycleReport:
    funnel: FunnelReport
    tracker: StrategyLifecycleTracker
    stuck_strategies: list[StrategyLifecycleEntry]
    bottleneck: dict[str, float | str | None]


def generate_lifecycle_report(tracker: StrategyLifecycleTracker) -> LifecycleReport:
    entries = tracker.all()
    funnel = compute_funnel(entries)
    stuck = tracker.stuck_strategies()
    bottleneck = {
        "stage": tracker.bottleneck_analysis(),
        "stuck_count": len(stuck),
    }
    return LifecycleReport(
        funnel=funnel,
        tracker=tracker,
        stuck_strategies=stuck,
        bottleneck=bottleneck,
    )


def _check_tier(entry: StrategyLifecycleEntry) -> tuple[str, str]:
    if entry.profit_potential >= 4 and entry.is_stuck:
        return "🔴", "高潜力滞留"
    if entry.profit_potential >= 4:
        return "🟢", "高潜力正常推进"
    if entry.stuck_since is not None:
        return "🟡", "低潜力滞留"
    return "⚪", "低潜力正常"


def render_report_ascii(report: LifecycleReport) -> str:
    parts = ["策略生命周期分析报告", ""]
    parts.append(render_funnel_ascii(report.funnel))
    parts.append("")

    stages = [Stage.RESEARCH, Stage.VERIFIED, Stage.PRODUCTION, Stage.LIVE]
    parts.append("各阶段明细:")
    for stage in stages:
        entries = report.tracker.get_by_stage(stage)
        if not entries:
            parts.append(f"\n{stage_label(stage)}阶段 (0个):")
            continue
        parts.append(f"\n{stage_label(stage)}阶段 ({len(entries)}个):")
        for e in sorted(entries, key=lambda x: -x.profit_potential):
            tier, _note = _check_tier(e)
            stuck_info = (
                f" [滞留{e.stuck_days}d: {e.stuck_reason}]" if e.stuck_since else ""
            )
            parts.append(
                f"  {tier} {e.name:<30s} 潜力{e.profit_potential}/5{stuck_info}"
            )

    if report.stuck_strategies:
        parts.append("")
        parts.append(f"滞留策略汇总 ({len(report.stuck_strategies)} 个):")
        for e in sorted(report.stuck_strategies, key=lambda x: -x.stuck_days):
            parts.append(f"  {e.name:<30s} 滞留{e.stuck_days}d, {e.stuck_reason}")

    return "\n".join(parts)

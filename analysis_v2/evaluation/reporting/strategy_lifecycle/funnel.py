"""
LifecycleFunnel — 生命周期漏斗计算

将策略按当前阶段统计，计算各阶段转化率和流失率，生成漏斗图。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Stage, stage_label
from .tracker import StrategyLifecycleEntry


@dataclass
class StageBreakdown:
    stage: Stage
    count: int
    percentage: float
    cumulative_loss_rate: float
    entries: list[StrategyLifecycleEntry] = field(default_factory=list)


@dataclass
class FunnelReport:
    stages: dict[Stage, StageBreakdown]
    total: int
    conversion_rates: dict[tuple[Stage, Stage], float]
    bottleneck_analysis: dict[str, list[str]]
    stuck_entries: list[StrategyLifecycleEntry]
    recommendations: list[str]


_BAR_WIDTH = 40


def compute_funnel(entries: list[StrategyLifecycleEntry]) -> FunnelReport:
    total = len(entries)
    stages_ordered = [Stage.RESEARCH, Stage.VERIFIED, Stage.PRODUCTION, Stage.LIVE]

    stage_map: dict[Stage, list[StrategyLifecycleEntry]] = {}
    for s in stages_ordered:
        stage_map[s] = [e for e in entries if e.stage == s]

    max_count = max(len(v) for v in stage_map.values()) or 1

    breakdowns: dict[Stage, StageBreakdown] = {}
    for i, s in enumerate(stages_ordered):
        cnt = len(stage_map[s])
        pct = cnt / total * 100 if total > 0 else 0.0
        cumulative_loss = 1.0 - cnt / total if total > 0 else 0.0
        breakdowns[s] = StageBreakdown(
            stage=s,
            count=cnt,
            percentage=round(pct, 1),
            cumulative_loss_rate=round(cumulative_loss * 100, 1),
            entries=stage_map[s],
        )

    conversion_rates: dict[tuple[Stage, Stage], float] = {}
    for i in range(len(stages_ordered) - 1):
        frm = stages_ordered[i]
        to = stages_ordered[i + 1]
        from_count = len(stage_map[frm])
        to_count = sum(len(stage_map[s]) for s in stages_ordered[i + 1 :])
        total_from = from_count + to_count
        if total_from == 0:
            conversion_rates[(frm, to)] = 0.0
        else:
            conversion_rates[(frm, to)] = round(to_count / total_from * 100, 1)

    bottleneck_analysis: dict[str, list[str]] = {}
    for e in entries:
        key = e.bottleneck or "unknown"
        bottleneck_analysis.setdefault(key, []).append(e.name)

    stuck = [e for e in entries if e.stuck_since is not None]

    recommendations = _generate_recommendations(breakdowns, bottleneck_analysis)

    return FunnelReport(
        stages=breakdowns,
        total=total,
        conversion_rates=conversion_rates,
        bottleneck_analysis=bottleneck_analysis,
        stuck_entries=stuck,
        recommendations=recommendations,
    )


def find_bottleneck(report: FunnelReport) -> dict[str, Any]:
    conversion_rates = report.conversion_rates
    if not conversion_rates:
        return {"bottleneck": None, "rate": 0.0}

    bottleneck_pair = min(conversion_rates, key=conversion_rates.get)
    return {
        "bottleneck": f"{stage_label(bottleneck_pair[0])} → {stage_label(bottleneck_pair[1])}",
        "rate": conversion_rates[bottleneck_pair],
        "from_stage": bottleneck_pair[0].value,
        "to_stage": bottleneck_pair[1].value,
    }


def render_funnel_ascii(report: FunnelReport) -> str:
    stages_ordered = [Stage.RESEARCH, Stage.VERIFIED, Stage.PRODUCTION, Stage.LIVE]
    max_count = max(report.stages[s].count for s in stages_ordered) or 1
    lines = []
    lines.append("策略生命周期漏斗")
    lines.append("")

    for i, s in enumerate(stages_ordered):
        bd = report.stages[s]
        bar_len = max(1, int(bd.count / max_count * _BAR_WIDTH))
        bar = "█" * bar_len
        pct = f"{bd.percentage:.0f}%"

        lines.append(
            f"  {stage_label(s):<8s} │{bar:<{_BAR_WIDTH}}│ {bd.count:>3d} 个 ({pct})"
        )

        if i < len(stages_ordered) - 1:
            next_s = stages_ordered[i + 1]
            rate = report.conversion_rates.get((s, next_s), 0)
            loss = 100 - rate
            arrow_line = " " * 11 + "│"
            lines.append(arrow_line)
            if loss > 50:
                lines.append(f"{' ' * 9} 流失 {loss:.0f}% ◄── 最大断流点")
            else:
                lines.append(f"{' ' * 9} 流失 {loss:.0f}%")
            lines.append(arrow_line)

    lines.append("")
    lines.append(f"总策略数: {report.total}")
    lines.append("")

    bottleneck = find_bottleneck(report)
    if bottleneck.get("bottleneck"):
        lines.append(
            f"断流点: {bottleneck['bottleneck']} (转化率 {bottleneck['rate']:.0f}%)"
        )

    if report.bottleneck_analysis:
        lines.append("")
        lines.append("瓶颈分类:")
        for reason, names in sorted(report.bottleneck_analysis.items()):
            lines.append(f"  {reason}: {', '.join(names)}")

    if report.recommendations:
        lines.append("")
        lines.append("建议:")
        for rec in report.recommendations:
            lines.append(f"  · {rec}")

    return "\n".join(lines)


def _generate_recommendations(
    breakdowns: dict[Stage, StageBreakdown],
    bottleneck_analysis: dict[str, list[str]],
) -> list[str]:
    recs = []
    verified = breakdowns.get(Stage.VERIFIED, StageBreakdown(Stage.VERIFIED, 0, 0, 0))
    production = breakdowns.get(
        Stage.PRODUCTION, StageBreakdown(Stage.PRODUCTION, 0, 0, 0)
    )

    if verified.count > production.count and verified.count > 0:
        ratio = production.count / verified.count
        if ratio < 0.5:
            recs.append(
                f"验证→生产转化率仅{ratio:.0%}, 建议建立AlphaZoo→Pipeline自动晋升机制"
            )

    if "no_pipeline" in bottleneck_analysis:
        count = len(bottleneck_analysis["no_pipeline"])
        recs.append(f"{count}个策略缺少pipeline集成, 建议创建自动配置生成通道")

    if "data_infra" in bottleneck_analysis:
        count = len(bottleneck_analysis["data_infra"])
        recs.append(f"{count}个策略受数据基础设施阻塞, 建议优先修复PIT对齐和数据源接入")

    if "no_live_channel" in bottleneck_analysis:
        recs.append("生产→实盘通道缺失, 建议集成券商API后建立纸面交易层")

    if not recs:
        recs.append("漏斗状态健康, 持续监控即可")

    return recs

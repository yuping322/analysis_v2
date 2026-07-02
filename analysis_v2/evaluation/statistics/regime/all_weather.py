"""
AllWeather — 全天候策略检测

基于 RegimeHeatmap 输出，识别:
1. 全天候策略 (4个regime均 >= 阈值)
2. 极端依赖策略 (仅1-2个regime有效)
"""

from __future__ import annotations

from .heatmap import RegimeHeatmap


def identify_all_weather_strategies(
    heatmap: RegimeHeatmap,
    threshold: float = 0.0,
) -> list[tuple[str, float]]:
    result: list[tuple[str, float]] = []
    for s_name, scores in heatmap.matrix.items():
        values = list(scores.values())
        if all(v >= threshold for v in values):
            avg = sum(values) / len(values)
            result.append((s_name, round(avg, 3)))
    return sorted(result, key=lambda x: -x[1])


def identify_extreme_dependent(
    heatmap: RegimeHeatmap,
    effective_threshold: float = 0.5,
) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for s_name, scores in heatmap.matrix.items():
        effective = {r: v for r, v in scores.items() if v >= effective_threshold}
        if len(effective) <= 1:
            best = max(scores, key=scores.get) if scores else "unknown"
            result.append((s_name, best))
    return result

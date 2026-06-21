"""
RegimeHeatmap — Regime × Strategy 热力图

评估每个策略在四种市场状态下的适应度，
结合回测数据、策略逻辑推断和因子暴露分析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .classifier import Regime, RegimeConfig, classify_regime, regime_label


@dataclass
class StrategyRegimeScore:
    strategy_name: str
    scores: dict[Regime, float]
    logic_based: bool = False


@dataclass
class RegimeHeatmap:
    matrix: dict[str, dict[str, float]]
    strategy_types: dict[str, str]
    all_weather: list[str]
    extreme_dependent: list[str]
    top5_portfolio: dict[str, float] | None = None
    regime_descriptions: dict[str, str] = field(default_factory=dict)


def _score_to_symbol(score: float) -> str:
    if score >= 1.5:
        return "++"
    if score >= 0.5:
        return "+"
    if score >= -0.5:
        return "0"
    if score >= -1.5:
        return "-"
    return "--"


def compute_regime_heatmap(
    strategy_returns: dict[str, pd.Series],
    market_returns: pd.Series,
    strategy_styles: dict[str, list[str]] | None = None,
    regime_config: RegimeConfig | None = None,
    min_obs: int = 20,
) -> RegimeHeatmap:
    cfg = regime_config or RegimeConfig()
    regimes = classify_regime(market_returns, cfg)
    all_regimes = [Regime.BULL, Regime.BEAR, Regime.SIDEWAYS, Regime.HIGH_VOL]

    matrix: dict[str, dict[str, float]] = {}
    strategy_types: dict[str, str] = {}

    for s_name, s_ret in strategy_returns.items():
        common = s_ret.dropna().index.intersection(regimes.index)
        if len(common) < min_obs:
            continue

        s_aligned = s_ret.loc[common]
        r_aligned = regimes.loc[common]

        scores: dict[Regime, float] = {}
        for regime in all_regimes:
            mask = r_aligned == regime
            sub = s_aligned.loc[mask]
            if len(sub) < min_obs:
                scores[regime] = 0.0
            else:
                sharpe = float(sub.mean() / max(sub.std(), 1e-10) * np.sqrt(252))
                scores[regime] = round(sharpe, 3)

        matrix[s_name] = {regime_label(r): v for r, v in scores.items()}

        ss = strategy_styles.get(s_name, []) if strategy_styles else []
        strategy_types[s_name] = _infer_strategy_type(s_name, ss)

    result = RegimeHeatmap(
        matrix=matrix,
        strategy_types=strategy_types,
        all_weather=[],
        extreme_dependent=[],
        regime_descriptions={regime_label(r): _regime_desc(r) for r in all_regimes},
    )

    result.all_weather = identify_all_weather(result, threshold=0.0)
    result.extreme_dependent = identify_extreme_dependent(result)

    return result


def _infer_strategy_type(name: str, styles: list[str]) -> str:
    if "lowvol" in name.lower() or "低波" in name:
        return "低波"
    if "momentum" in name.lower() or "动量" in name or "趋势" in name:
        return "动量"
    if "value" in name.lower() or "价值" in name or "pb" in name.lower():
        return "价值"
    if "small" in name.lower() or "小市值" in name or "小盘" in name:
        return "小盘"
    if "orthogonal" in name.lower() or "正交" in name or "anti_beta" in name.lower():
        return "对冲"
    if "月" in name or "calendar" in name.lower():
        return "日历"
    if "板块" in name or "sector" in name.lower() or "sw6" in name.lower():
        return "板块轮动"
    if styles:
        return styles[0]
    return "复合"


def _regime_desc(r: Regime) -> str:
    descs = {
        Regime.BULL: "市场年化涨幅>20%, 动量因子占优",
        Regime.BEAR: "市场年化跌幅>15%, 防御因子占优",
        Regime.SIDEWAYS: "市场在±15%内波动, alpha能力关键",
        Regime.HIGH_VOL: "波动率>历史80%分位, 低波因子占优",
    }
    return descs.get(r, "")


def identify_all_weather(
    heatmap: RegimeHeatmap,
    threshold: float = 0.0,
) -> list[str]:
    result = []
    for s_name, scores in heatmap.matrix.items():
        if all(v >= threshold for v in scores.values()):
            result.append(s_name)
    return result


def render_heatmap_ascii(heatmap: RegimeHeatmap) -> str:
    header_names = [str(k) for k in heatmap.regime_descriptions.keys()]
    lines = []
    lines.append("Regime × 策略热力图")
    lines.append("")

    strategy_names = list(heatmap.matrix.keys())
    if not strategy_names:
        lines.append("(无数据)")
        return "\n".join(lines)

    col_w = max(len(n) for n in header_names) + 2
    name_w = max(len(n) for n in strategy_names) + 2
    name_w = min(name_w, 28)

    header = "策略\\Regime".ljust(name_w)
    for h in header_names:
        header += h.ljust(col_w)
    lines.append(header)
    lines.append("─" * len(header))

    for s_name in strategy_names:
        scores = heatmap.matrix[s_name]
        row = s_name[:name_w - 2].ljust(name_w)
        for r_name in header_names:
            val = scores.get(r_name, 0.0)
            sym = _score_to_symbol(val)
            row += sym.center(col_w)
        lines.append(row)

    lines.append("")
    lines.append("图例: ++ 很好(Sh≥1.5)  + 好(Sh≥0.5)  0 中性  - 差  -- 很差")

    if heatmap.all_weather:
        lines.append("")
        lines.append("全天候策略 (所有regime均 >= 0):")
        for s in heatmap.all_weather:
            types = heatmap.strategy_types.get(s, "")
            lines.append(f"  · {s} ({types})")

    if heatmap.extreme_dependent:
        lines.append("")
        lines.append("极端依赖策略 (仅1个regime有效):")
        for s in heatmap.extreme_dependent:
            scores = heatmap.matrix[s]
            best = max(scores, key=scores.get)
            lines.append(f"  · {s} → 仅 {best} 有效")

    return "\n".join(lines)


def identify_extreme_dependent(
    heatmap: RegimeHeatmap,
    effective_threshold: float = 0.5,
) -> list[str]:
    result = []
    for s_name, scores in heatmap.matrix.items():
        effective = sum(1 for v in scores.values() if v >= effective_threshold)
        if effective <= 1:
            result.append(s_name)
    return result

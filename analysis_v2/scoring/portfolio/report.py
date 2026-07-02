"""四维度评估结果 → Markdown 报告

输入: list[EvaluateResult]（或单一 EvaluateResult）
输出: 渲染好的 Markdown 文本
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .types import EvaluateResult


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.{digits}f}"


def render_report(
    results: Iterable[EvaluateResult], title: str = "四维度组合评估报告"
) -> str:
    rows = list(results)
    lines: list[str] = [f"# {title}\n"]

    summary_rows: list[dict] = []
    for r in rows:
        summary_rows.append(
            {
                "维度": r.dimension,
                "n_dates": r.n_dates,
                "n_symbols": r.n_symbols,
                "IC_mean": _fmt(r.ic_mean, 4),
                "IC_IR": _fmt(r.ic_ir, 3),
                "IC_pos": _fmt(r.ic_pos_ratio, 3),
                "spread_d": _fmt(r.spread_mean * 100, 3),
                "spread_ann": _fmt(r.annualized_spread, 3),
                "t_stat": _fmt(r.spread_t_stat, 2),
                "max_dd": _fmt(r.max_drawdown, 3),
                "turnover": _fmt(r.turnover, 3),
                "score": _fmt(r.score, 1),
            }
        )

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        lines.append("## 概览\n")
        lines.append(df.to_markdown(index=False))
        lines.append("\n")

    for r in rows:
        lines.append(f"## {r.dimension}\n")
        lines.append(
            f"- 区间: {r.n_dates} 个交易日 × {r.n_symbols} 只股票\n"
            f"- IC 均值: **{_fmt(r.ic_mean)}** | IR: **{_fmt(r.ic_ir, 3)}** | "
            f"IC > 0 占比: {_fmt(r.ic_pos_ratio, 3)}\n"
            f"- 日均多空利差: {_fmt(r.spread_mean)} ({_fmt(r.spread_mean * 100, 3)} bps)\n"
            f"- 年化利差: {_fmt(r.annualized_spread)} | t-stat: {_fmt(r.spread_t_stat, 2)}\n"
            f"- 最大回撤: {_fmt(r.max_drawdown)} | turnover: {_fmt(r.turnover)} | score: {_fmt(r.score, 1)}\n"
        )
        if r.subfactor_correlation is not None and not r.subfactor_correlation.empty:
            corr = r.subfactor_correlation
            high = [
                (a, b, corr.loc[a, b])
                for a in corr.columns
                for b in corr.columns
                if a < b and abs(corr.loc[a, b]) > 0.7
            ]
            if high:
                lines.append("\n### 子因子高相关（|corr| > 0.7）\n")
                for a, b, c in sorted(high, key=lambda x: -abs(x[2]))[:10]:
                    lines.append(f"- `{a}` ↔ `{b}`: {_fmt(c, 3)}\n")
        lines.append("\n")

    return "".join(lines)


__all__ = ["render_report"]

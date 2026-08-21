"""归因链 + 持仓结构诊断标准化报表（T10 §3.4）。

格式对齐尽调问法——目标是拿着这张表能直接回答档案里的披露项（市值分层、
成分内外、宽基桶拟合度、行业偏离、风格暴露、有效持仓数、超额修复天数、
超额月/周胜率、Pure Alpha 占比）。报表落 `core/config.py::TEMP_REPORTS_DIR`
（不硬编码路径，见 CLAUDE.md 数据存储规范）。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.backtesting.attribution import MultiPeriodAttribution
    from analysis_v2.backtesting.holdings_diagnostics import HoldingsDiagnostics


def _fmt_pct(v: float) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:+.2%}"


def _fmt_days(v: float) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:.0f}"


def generate_multi_period_attribution_report(
    multi_period: MultiPeriodAttribution,
    diagnostics: HoldingsDiagnostics,
    output_dir: Path | str | None = None,
    filename: str | None = None,
) -> Path:
    """生成归因链 + 持仓结构诊断 Markdown 报表，写入 `output_dir`。

    Args:
        multi_period: `link_multi_period_attribution` / `compute_multi_period_attribution`
            的产出。
        diagnostics: `compute_holdings_diagnostics` 的产出。
        output_dir: 输出目录，默认 `TEMP_REPORTS_DIR/attribution`（不传时才
            读取 config 常量，方便测试用 tmp_path 覆盖，不硬编码路径）。
        filename: 输出文件名，默认按生成时刻打时间戳。

    Returns:
        报表文件路径。
    """
    if output_dir is None:
        from analysis_v2.core.config import TEMP_REPORTS_DIR

        output_dir = Path(TEMP_REPORTS_DIR) / "attribution"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"multi_period_attribution_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.md"
    path = out_dir / filename

    lines = _build_report_lines(multi_period, diagnostics)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _build_report_lines(m: MultiPeriodAttribution, d: HoldingsDiagnostics) -> list[str]:
    lines: list[str] = []
    lines.append("# 日频超额多期归因链 + 持仓结构诊断报表")
    lines.append("")
    lines.append(f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"多期链接方法: **{m.linking_method}**（Carino 1999，算术收益口径）")
    lines.append(f"期数: {len(m.periods)}")
    lines.append("")

    # ── 归因恒等式 ──
    lines.append("## 归因恒等式")
    lines.append("")
    lines.append(
        "`Σ_t 各项贡献 == 总超额（几何累积，净口径）` — "
        f"误差 = {m.identity_error:.3e}（判据: < 1e-8）"
    )
    lines.append("")

    # ── 超额收益汇总 ──
    lines.append("## 超额收益汇总")
    lines.append("")
    lines.append("| 口径 | 组合累计收益 | 基准累计收益 | 总超额（几何累积） |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| gross（不含成本） | {_fmt_pct(m.total_portfolio_return_gross)} | "
        f"{_fmt_pct(m.total_benchmark_return)} | {_fmt_pct(m.total_excess_gross)} |"
    )
    lines.append(
        f"| net（含成本） | {_fmt_pct(m.total_portfolio_return_net)} | "
        f"{_fmt_pct(m.total_benchmark_return)} | {_fmt_pct(m.total_excess_net)} |"
    )
    lines.append("")

    # ── 多期归因链（Carino 链接） ──
    lines.append("## 多期归因链（Carino 链接后累计贡献）")
    lines.append("")
    lines.append("| 分项 | 累计贡献 |")
    lines.append("|---|---:|")
    for name, contrib in sorted(m.linked_style_contributions.items()):
        lines.append(f"| 风格 · {name} | {_fmt_pct(contrib)} |")
    for name, contrib in sorted(m.linked_industry_contributions.items()):
        lines.append(f"| 行业 · {name} | {_fmt_pct(contrib)} |")
    lines.append(f"| 特异收益 | {_fmt_pct(m.linked_specific_contribution)} |")
    lines.append(f"| 交易成本 | {_fmt_pct(m.linked_cost_contribution)} |")
    lines.append("")

    # ── Pure Alpha ──
    lines.append("## Pure Alpha 口径")
    lines.append("")
    lines.append("`Pure Alpha 占比 = 特异收益累计 / 总超额累计`")
    lines.append("")
    lines.append("| 分母口径 | Pure Alpha 占比 |")
    lines.append("|---|---:|")
    lines.append(f"| net（含成本） | {_fmt_pct(m.pure_alpha_ratio_net)} |")
    lines.append(f"| gross（不含成本） | {_fmt_pct(m.pure_alpha_ratio_gross)} |")
    lines.append("")

    # ── 持仓结构诊断八项 ──
    lines.append("## 持仓结构诊断八项")
    lines.append("")

    lines.append("### 1. 市值分层分布（最新一期）")
    lines.append("")
    if not d.market_cap_tiers.empty:
        latest = d.market_cap_tiers.iloc[-1]
        lines.append(
            " | ".join(f"{k}: {_fmt_pct(float(v))}" for k, v in latest.items())
        )
    lines.append("")

    lines.append("### 2. 成分内外分布（最新一期）")
    lines.append("")
    if not d.benchmark_membership.empty:
        latest = d.benchmark_membership.iloc[-1]
        lines.append(
            " | ".join(f"{k}: {_fmt_pct(float(v))}" for k, v in latest.items())
        )
    lines.append("")

    lines.append("### 3. 宽基桶权重拟合度（时序均值）")
    lines.append("")
    if not d.broad_bucket_fit.empty:
        lines.append(f"平均偏差标准差: {d.broad_bucket_fit.mean():.4f}")
    lines.append("")

    lines.append("### 4. 行业分布与偏离（最新一期，绝对偏离最大的 5 个行业）")
    lines.append("")
    if not d.industry_distribution.empty:
        latest_date = d.industry_distribution["date"].max()
        latest = d.industry_distribution[
            d.industry_distribution["date"] == latest_date
        ].copy()
        latest["abs_dev"] = latest["deviation"].abs()
        top = latest.sort_values("abs_dev", ascending=False).head(5)
        lines.append("| 行业 | 组合权重 | 基准权重 | 偏离 |")
        lines.append("|---|---:|---:|---:|")
        for _, row in top.iterrows():
            lines.append(
                f"| {row['industry']} | {_fmt_pct(row['portfolio_weight'])} | "
                f"{_fmt_pct(row['benchmark_weight'])} | {_fmt_pct(row['deviation'])} |"
            )
    lines.append("")

    lines.append("### 5. 风格暴露时序（时序均值）")
    lines.append("")
    if not d.style_exposure.empty:
        means = d.style_exposure.mean()
        lines.append(" | ".join(f"{k}: {v:+.3f}" for k, v in means.items()))
    lines.append("")

    lines.append("### 6. 有效持仓数（权重 > 1‰）")
    lines.append("")
    if not d.effective_holdings.empty:
        lines.append(
            f"最新: {d.effective_holdings.iloc[-1]:.0f}  |  "
            f"均值: {d.effective_holdings.mean():.1f}"
        )
    lines.append("")

    lines.append("### 7. 超额修复天数")
    lines.append("")
    lines.append(_fmt_days(d.excess_recovery_days))
    lines.append("")

    lines.append("### 8. 超额月/周胜率")
    lines.append("")
    lines.append(
        f"月胜率: {_fmt_pct(d.excess_win_rate_monthly)}  |  "
        f"周胜率: {_fmt_pct(d.excess_win_rate_weekly)}"
    )
    lines.append("")

    return lines


__all__ = ["generate_multi_period_attribution_report"]


"""
市场评估报告 — 端到端流水线: 加载因子 → 合成得分 → 报告生成。

核心 API:
- assess_market(): 完整流水线，支持 4d / 15d 双模式
- report_to_markdown(): 格式化为 Markdown 报告
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def assess_market(
    preset: str = "4d",
    cache_dir: str = "data_cache",
    start_date: str = "2026-01-01",
    end_date: str = "2026-06-30",
    out_dir: str | None = None,
    use_rank: bool = False,
) -> dict[str, Any]:
    """
    完整流水线: 加载因子 → 合成得分 → 快照 → 趋势 → 报告。

    Args:
        preset: "4d" 或 "15d"
        cache_dir: 数据缓存根目录
        start_date, end_date: 日期范围
        out_dir: 输出目录，None 则自动生成
        use_rank: 是否使用百分位排名代替 z-score

    Returns:
        dict with keys: scores, latest, trends, percentiles, report_md, ...
    """
    from .factor_loader import load_dimensions, get_preset, DIMENSION_FACTOR_MAP
    from .dim_scorer import (
        compute_dim_scores,
        get_latest_scores,
        get_dim_trend,
        compute_score_percentile,
        get_dim_interpretation,
    )

    t0 = time.time()

    # 1. Load factors
    dims = get_preset(preset)
    logger.info("Market assessment [%s]: %s", preset, dims)

    factors = load_dimensions(
        dims, cache_dir=cache_dir,
        start_date=start_date, end_date=end_date,
    )

    # 2. Compute scores
    scores = compute_dim_scores(factors, use_rank=use_rank)
    if scores.empty:
        logger.error("No scores computed — check data availability")
        return {"error": "No scores computed", "status": "failed"}

    # 3. Latest snapshot
    latest = get_latest_scores(scores, n_days=5)

    # 4. Trends
    trends = get_dim_trend(scores, windows=[5, 20, 60])

    # 5. Percentiles
    percentiles = compute_score_percentile(scores)

    # 6. Data quality stats
    last_good_date = scores.index[-1] if len(scores) > 0 else None
    n_dates = len(scores)
    n_dims = len(scores.columns)

    # Check for data gaps (single-row dates)
    dates_with_data = pd.to_datetime(scores.index)
    if n_dates > 1:
        date_range = (dates_with_data[-1] - dates_with_data[0]).days
        coverage_pct = n_dates / max(date_range, 1) * 100
    else:
        coverage_pct = 0.0

    # 7. Interpretations
    interpretations: dict[str, str] = {}
    for dim in scores.columns:
        last_val = float(latest[dim].iloc[-1]) if dim in latest.columns else 0.0
        last_pct = float(percentiles[dim].iloc[-1]) if dim in percentiles.columns else 0.5
        trend_5d = float(trends.loc[5, dim]) if 5 in trends.index and dim in trends.columns else 0.0
        interpretations[dim] = get_dim_interpretation(
            last_val, last_pct, trend_5d, dim
        )

    # 8. Generate report
    report_md = report_to_markdown(
        scores=scores,
        latest=latest,
        trends=trends,
        percentiles=percentiles,
        interpretations=interpretations,
        factors=factors,
        preset=preset,
        data_quality={
            "n_dates": n_dates,
            "n_dims": n_dims,
            "last_good_date": str(last_good_date.date()) if last_good_date is not None else "N/A",
            "coverage_pct": round(coverage_pct, 1),
        },
    )

    # 9. Save outputs
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        scores.to_csv(out_path / f"dim_scores_{preset}.csv")
        latest.T.to_csv(out_path / f"dim_scores_latest_{preset}.csv")
        trends.to_csv(out_path / f"dim_trends_{preset}.csv")
        percentiles.tail(20).to_csv(out_path / f"dim_percentiles_{preset}.csv")

        with open(out_path / f"report_{preset}.md", "w") as f:
            f.write(report_md)

        manifest = {
            "preset": preset,
            "start_date": start_date,
            "end_date": end_date,
            "n_dates": n_dates,
            "n_dims": n_dims,
            "elapsed_seconds": round(time.time() - t0, 1),
            "timestamp": datetime.now().isoformat(),
            "run_id": uuid.uuid4().hex[:8],
        }
        with open(out_path / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        logger.info("Output saved to %s", out_path)

    elapsed = time.time() - t0
    logger.info("Market assessment complete in %.1fs", elapsed)

    return {
        "scores": scores,
        "latest": latest,
        "trends": trends,
        "percentiles": percentiles,
        "interpretations": interpretations,
        "report_md": report_md,
        "data_quality": {
            "n_dates": n_dates,
            "n_dims": n_dims,
            "last_good_date": str(last_good_date.date()) if last_good_date is not None else "N/A",
            "coverage_pct": round(coverage_pct, 1),
        },
        "elapsed_seconds": round(elapsed, 1),
        "out_dir": str(out_path) if out_dir is not None else None,
        "status": "success",
    }


def report_to_markdown(
    scores: pd.DataFrame,
    latest: pd.DataFrame,
    trends: pd.DataFrame,
    percentiles: pd.DataFrame,
    interpretations: dict[str, str],
    factors: dict[str, dict[str, pd.DataFrame]] | None = None,
    preset: str = "4d",
    data_quality: dict | None = None,
) -> str:
    """
    将评估结果格式化为 Markdown 报告。
    """
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    preset_label = {"4d": "四维度", "15d": "十五维度"}.get(preset, preset)

    # Header
    lines.append(f"# {preset_label}市场评估报告")
    lines.append(f"")
    lines.append(f"生成时间: {now}")

    # Data quality banner
    if data_quality:
        dq = data_quality
        lines.append(f"")
        lines.append(f"> **数据质量**: {dq['n_dates']} 个交易日 | {dq['n_dims']} 个维度 | "
                      f"最后可用日期: {dq['last_good_date']} | "
                      f"覆盖度: {dq['coverage_pct']}%")

    # 1. Core snapshot
    lines.append(f"")
    lines.append(f"## 1. 核心维度快照 (最近交易日)")
    lines.append(f"")
    lines.append(f"| 维度 | 当前值 | 5d变动 | 20d变动 | 历史% | 解读 |")
    lines.append(f"|------|--------|--------|---------|-------|------|")

    for dim in scores.columns:
        if dim not in latest.columns:
            continue
        last_val = latest[dim].iloc[-1] if len(latest) > 0 else 0.0
        trend_5d = trends.loc[5, dim] if 5 in trends.index and dim in trends.columns else 0.0
        trend_20d = trends.loc[20, dim] if 20 in trends.index and dim in trends.columns else 0.0
        pct_val = percentiles[dim].iloc[-1] if dim in percentiles.columns else 0.5
        interp = interpretations.get(dim, "")

        lines.append(
            f"| {dim} | {last_val:+.3f} | {trend_5d:+.3f} | "
            f"{trend_20d:+.3f} | {pct_val:.0%} | {interp} |"
        )

    # 2. Time series summary
    lines.append(f"")
    lines.append(f"## 2. 维度得分趋势")
    lines.append(f"")
    lines.append(f"| 日期 | " + " | ".join(scores.columns) + " |")
    lines.append(f"|------|" + "|".join([":---:"] * len(scores.columns)) + "|")

    for date, row in latest.iterrows():
        date_str = pd.to_datetime(date).strftime("%m-%d")
        vals = " | ".join(f"{row[c]:+.3f}" for c in scores.columns)
        lines.append(f"| {date_str} | {vals} |")

    # 3. Trends detail
    lines.append(f"")
    lines.append(f"## 3. 维度趋势 (窗口均值变化)")
    lines.append(f"")
    lines.append(f"| 维度 | 5d趋势 | 20d趋势 | 60d趋势 | 方向 |")
    lines.append(f"|------|--------|---------|---------|------|")

    for dim in scores.columns:
        t5 = trends.loc[5].get(dim, 0) if 5 in trends.index else 0
        t20 = trends.loc[20].get(dim, 0) if 20 in trends.index else 0
        t60 = trends.loc[60].get(dim, 0) if 60 in trends.index else 0
        direction = "↑" if t20 > 0.01 else ("↓" if t20 < -0.01 else "→")
        lines.append(
            f"| {dim} | {t5:+.3f} | {t20:+.3f} | {t60:+.3f} | {direction} |"
        )

    # 4. Market assessment
    lines.append(f"")
    lines.append(f"## 4. 市场状态判断")
    lines.append(f"")
    lines.extend(_generate_market_judgment(scores, latest, interpretations))

    # 5. Factor availability (if 4d)
    if factors and preset == "4d":
        lines.append(f"")
        lines.append(f"## 5. 子因子状态")
        lines.append(f"")
        lines.append(f"| 维度 | 有效/总因子数 | 因子列表 |")
        lines.append(f"|------|--------------|----------|")
        for dim, panels in factors.items():
            if panels:
                fnames = ", ".join(sorted(panels.keys()))
                lines.append(f"| {dim} | {len(panels)} | {fnames} |")
            else:
                lines.append(f"| {dim} | **0** (无数据) | — |")

    # 6. Configuration suggestion
    lines.append(f"")
    lines.append(f"## 6. 配置建议")
    lines.append(f"")
    lines.extend(_generate_config_suggestion(scores, latest, trends))

    return "\n".join(lines)


def _generate_market_judgment(
    scores: pd.DataFrame,
    latest: pd.DataFrame,
    interpretations: dict[str, str],
) -> list[str]:
    """生成市场状态判断。"""
    lines = []

    if len(latest) == 0 or len(scores.columns) == 0:
        lines.append("数据不足，无法判断市场状态。")
        return lines

    # Defense score
    defense = float(latest["Defense"].iloc[-1]) if "Defense" in latest.columns else 0.0
    alpha = float(latest["Alpha"].iloc[-1]) if "Alpha" in latest.columns else 0.0
    smb = float(latest["SMB"].iloc[-1]) if "SMB" in latest.columns else 0.0
    theme = float(latest["Theme"].iloc[-1]) if "Theme" in latest.columns else 0.0

    # Regime classification based on relative positioning
    if defense > 0.3 and alpha < -0.2:
        regime = "**防御模式** — 资金偏好低波+高分红，进攻因子走弱"
        suggestion = "建议降低仓位，增加高股息+低波动配置"
    elif alpha > 0.3 and theme > 0.3:
        regime = "**进攻模式** — 动量+题材双强，风险偏好高"
        suggestion = "可适度加仓，聚焦趋势+题材"
    elif alpha > 0.3 and smb > 0.2:
        regime = "**小盘成长模式** — 小盘+动量共振"
        suggestion = "可关注小盘成长风格"
    elif defense > 0.2 and smb < -0.2:
        regime = "**大盘防御模式** — 大盘低波+分红走强，小盘受压制"
        suggestion = "抱团大盘蓝筹，回避小盘"
    elif defense < -0.2 and alpha < -0.2 and smb < -0.2 and theme < -0.2:
        regime = "**普跌模式** — 所有维度同步走弱"
        suggestion = "现金为王，等待信号反转"
    elif theme > 0.3 and smb < -0.2:
        regime = "**题材分化模式** — 题材活跃但小盘承压"
        suggestion = "短线参与题材，注意快进快出"
    else:
        regime = "**均衡模式** — 各维度无显著偏离"
        suggestion = "维持中性配置，均衡暴露"

    lines.append(f"- **市场状态**: {regime}")
    lines.append(f"- **配置方向**: {suggestion}")
    lines.append(f"- **核心观测**: Defense={defense:+.2f}, Alpha={alpha:+.2f}, "
                 f"SMB={smb:+.2f}, Theme={theme:+.2f}")

    return lines


def _generate_config_suggestion(
    scores: pd.DataFrame,
    latest: pd.DataFrame,
    trends: pd.DataFrame,
) -> list[str]:
    """基于当前维度位置和趋势给出建议。"""
    lines = []

    dim_strengths: dict[str, float] = {}
    for dim in scores.columns:
        if dim not in latest.columns:
            continue
        last_val = float(latest[dim].iloc[-1])
        trend_5 = float(trends.loc[5].get(dim, 0)) if 5 in trends.index else 0.0
        dim_strengths[dim] = last_val * 0.6 + trend_5 * 0.4  # blended score

    sorted_dims = sorted(dim_strengths.items(), key=lambda x: x[1], reverse=True)

    lines.append("**维度强度排序 (综合当前值+趋势):**")
    for dim, val in sorted_dims:
        direction = "↑" if val > 0.05 else ("↓" if val < -0.05 else "→")
        weight = "超配" if val > 0.15 else ("标配" if val > -0.15 else "低配")
        lines.append(f"- {dim}: {val:+.3f} {direction} → {weight}")

    return lines


def plot_dim_scores(
    scores: pd.DataFrame,
    out_dir: str | Path,
    title: str = "维度得分时间序列",
) -> list[str]:
    """
    生成维度得分时间序列图。
    返回保存的文件路径列表。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        logger.warning("matplotlib not available, skipping charts")
        return []

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []

    # 1. Line chart
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in scores.columns:
        ax.plot(scores.index, scores[col], label=col, linewidth=1.5)

    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Z-score")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    line_path = out_path / "dim_score_timeline.png"
    fig.savefig(line_path, dpi=150)
    plt.close(fig)
    saved.append(str(line_path))

    # 2. Heatmap (if multiple dimensions)
    if len(scores.columns) >= 4:
        try:
            import seaborn as sns

            # Use last 20 days
            recent = scores.tail(20).T
            fig, ax = plt.subplots(figsize=(10, max(4, len(recent) * 0.5)))
            sns.heatmap(
                recent, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, cbar_kws={"label": "Z-score"},
            )
            ax.set_title(f"{title} — 热力图 (最近{len(recent.columns)}天)")
            fig.tight_layout()

            heat_path = out_path / "dim_score_heatmap.png"
            fig.savefig(heat_path, dpi=150)
            plt.close(fig)
            saved.append(str(heat_path))
        except ImportError:
            logger.warning("seaborn not available, skipping heatmap")

    return saved


if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        result = assess_market(
            preset="4d",
            start_date="2026-05-01",
            end_date="2026-05-30",
            out_dir=tmpdir,
        )

        if result.get("status") == "success":
            print(result["report_md"])
        else:
            print("Error:", result.get("error", "Unknown"))

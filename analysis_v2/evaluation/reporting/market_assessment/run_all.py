"""
市场评估统一入口 — 多模式支持

用法:
    uv run python3 -c "from analysis_v2.evaluation.reporting.market_assessment.run_all import run; run()"

    # 预设模式
    run()                    # 默认 4d
    run(preset="8d")        # 8 维度
    run(preset="15d")       # 15 维度

    # 查看可用因子
    run(mode="avail")       # 只看因子可用性

输出: data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/
     report.md + result.json + manifest.json + dim_daily_alpha.csv
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from . import create_output_dir

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("market_assessment")


def run(
    preset: str = "4d",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    mode: str = "assess",
) -> dict:
    """
    统一入口。

    Args:
        preset: "4d" | "8d" | "15d" | 自定义维度列表
        start_date, end_date: 日期范围
        out_dir: 输出目录
        mode: "assess" — 完整评估
              "avail"  — 只输出因子可用性 (不运算)
    """
    if mode == "avail":
        return _run_factor_availability(preset, start_date, end_date)

    from .four_dim_report import assess_market

    if out_dir is None:
        out_dir = create_output_dir("market_analysis")

    logger.info(
        "Running full market assessment (preset=%s, %s → %s)",
        preset,
        start_date,
        end_date,
    )
    return assess_market(
        preset=preset,
        start_date=start_date,
        end_date=end_date,
        out_dir=out_dir,
    )


def _run_factor_availability(
    preset: str = "4d",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
) -> dict:
    """只输出因子可用性，不计算维度收益。"""
    from .factor_loader import get_preset, summarize_availability

    if isinstance(preset, str):
        dims = get_preset(preset)
    else:
        dims = list(preset)

    logger.info(
        "Factor availability check (preset=%s, %s → %s)", preset, start_date, end_date
    )

    summary = summarize_availability(dims, start_date=start_date, end_date=end_date)
    for dim, info in summary.items():
        matched = info["matched_factors"]
        missing = info["missing_factors"]
        logger.info("  %s: %d/%d factors", dim, info["matched"], info["wanted"])
        if matched:
            logger.info("    Available: %s", matched)
        if missing:
            logger.info("    Missing:   %s", missing)

    return {"preset": preset, "availability": summary}


if __name__ == "__main__":
    # Default: run 4d assessment
    import sys

    args = sys.argv[1:]
    preset = args[0] if args else "4d"
    run(preset=preset)

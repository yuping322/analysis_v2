"""
v4 实盘预测器 — v2(周级) + v3(天级) 联合择时

用法::

    python -m analysis_v2.ml.v4.predictor                              # 最新数据
    python -m analysis_v2.ml.v4.predictor --weekly-date 20260427        # 指定周
    python -m analysis_v2.ml.v4.predictor --daily-date 20260509         # 指定日
    python -m analysis_v2.ml.v4.predictor --v2-percentile 0.7 --v3-percentile 0.8 --top-k 30
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.ml.v4.config import V4Config
from analysis_v2.ml.v4.strategy import CombinedStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def save_output(
    selected_df: pd.DataFrame,
    daily_date: str,
    output_dir: Path,
    config: V4Config,
) -> Path:
    """保存选股结果 CSV。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"v4_combined_{daily_date}.csv"
    selected_df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("选股结果已保存: %s", path)

    # 同时保存全市场评分供分析
    return path


def print_summary(selected: pd.DataFrame, config: V4Config):
    """终端打印摘要。"""
    sep = "=" * 70

    print(f"\n{sep}")
    print(f"  v4 联合择时: v2(周级) + v3(天级)")
    print(f"  v2 阈值 ≥ {config.v2_percentile:.0%}  |  v3 阈值 ≥ {config.v3_percentile:.0%}  |  Top {config.top_k}")
    print(sep)

    if selected.empty:
        print("  无候选股票通过双阈值过滤。")
        return

    print(f"\n最终选股: {len(selected)} 支  权重方案: {config.weighting}")
    print()

    cols = [
        "rank",
        "instrument",
        "v2_pct_rank",
        "score_pct",
        "combined_score",
        "weight",
    ]
    extra = [
        "ml_score",
        "v2_prediction",
        "circulating_market_cap_亿",
        "eps_ttm",
        "roe_ttm",
    ]
    display_cols = cols + [c for c in extra if c in selected.columns]
    display_cols = [c for c in display_cols if c in selected.columns]

    print(selected[display_cols].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    # 统计
    v2_pass = (selected["v2_pct_rank"] >= config.v2_percentile).sum()
    v3_pass = (selected["score_pct"] >= config.v3_percentile).sum()
    print(f"\n  v2 通过: {v2_pass} 支")
    print(f"  v3 通过: {v3_pass} 支")
    print(f"  共识分区间: [{selected['combined_score'].min():.4f}, {selected['combined_score'].max():.4f}]")
    print(f"{sep}\n")


def main():
    parser = argparse.ArgumentParser(
        description="v4 联合择时: v2(周级) + v3(天级) 双阈值选股",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weekly-date", type=str, help="周度因子日期 YYYYMMDD")
    parser.add_argument("--daily-date", type=str, help="天度因子日期 YYYYMMDD")
    parser.add_argument("--v2-percentile", type=float, default=0.7, help="v2 百分位阈值 (默认 0.7)")
    parser.add_argument("--v3-percentile", type=float, default=0.8, help="v3 百分位阈值 (默认 0.8)")
    parser.add_argument("--top-k", type=int, default=30, help="最终选股数量 (默认 30)")
    parser.add_argument("--weighting", choices=["equal", "score_weighted"], default="equal")
    parser.add_argument("--output", type=str, help="输出目录 (默认 output/v4/live)")
    args = parser.parse_args()

    config = V4Config(
        v2_percentile=args.v2_percentile,
        v3_percentile=args.v3_percentile,
        top_k=args.top_k,
        weighting=args.weighting,
    )

    output_dir = Path(args.output) if args.output else Path(config.output_dir) / "live"

    strategy = CombinedStrategy(config)
    result, daily_date_str = strategy.run(weekly_date=args.weekly_date, daily_date=args.daily_date)

    if not result.empty:
        save_output(result, daily_date_str, output_dir, config)
    print_summary(result, config)


if __name__ == "__main__":
    main()

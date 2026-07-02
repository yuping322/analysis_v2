"""market-4d CLI domain — `analysis-v2 market-4d` 命令。

全新 4 维度市场评估流水线：
  factor_loader → dim_metrics → four_dim_report

支持 4D/8D/15D 预设和自定义维度列表。
输出统一到 data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/。
"""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> None:
    """Main entry for `analysis-v2 market-4d`."""
    from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import assess_market
    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import list_available_presets

    start = args.start or "2026-06-01"
    end = args.end or "2026-07-01"
    preset = args.preset or "4d"

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║    四维度市场评估 4-Dimension Assessment     ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"  预设: {preset} | {start} → {end}")

    if args.presets:
        presets = list_available_presets()
        print("\n可用预设:")
        for name, dims in presets.items():
            print(f"  {name}: {', '.join(dims)}")
        return

    result = assess_market(
        preset=preset,
        start_date=start,
        end_date=end,
    )

    if result.get("error"):
        print(f"\n❌ 错误: {result['error']}")
        sys.exit(1)

    print(f"\n✅ 完成: {result['elapsed_seconds']:.1f}s")
    print(f"  输出: {result['output_dir']}")
    print()


def register(subparsers) -> None:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "market-4d", help="4维度市场评估：因子加载 → 维度收益 → 显著性检验"
    )
    parser.add_argument(
        "--preset", type=str, default="4d",
        choices=["4d", "8d", "15d"],
        help="预设维度集 (4d/8d/15d, 默认: 4d)",
    )
    parser.add_argument(
        "--presets", action="store_true",
        help="列出可用预设",
    )
    parser.add_argument("--start", type=str, default="2026-06-01", help="起始日期 (默认: 2026-06-01)")
    parser.add_argument("--end", type=str, default="2026-07-01", help="结束日期 (默认: 2026-07-01)")
    parser.set_defaults(handler=run)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    args = parser.parse_args()
    args.handler(args)

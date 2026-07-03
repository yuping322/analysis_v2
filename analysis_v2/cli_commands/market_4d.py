"""market CLI domain — `analysis-v2 market` 命令。

标准化市场评估流水线：
  factor_loader → dim_metrics → four_dim_report

支持预设：
  - 4d:     四维度核心（Defense, Alpha, SMB, Theme）
  - 8d:     八维度精简
  - 15d:    十五维度（全因子有效维度）
  - 18d:    十八维度全量（所有注册维度）
  - all:    同 18d
  - active: 自动检测有实际因子的维度

输出: data_cache/evaluation/market_analysis/YYYYMMDD_RANDOM6/
     report.md + result.json + manifest.json + dim_daily_alpha.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> None:
    """Main entry for `analysis-v2 market`."""

    start = args.start or "2026-05-01"
    end = args.end or "2026-07-01"
    preset = args.preset or "4d"

    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║        标准化市场评估  Market Assessment             ║")
    print("╚══════════════════════════════════════════════════════╝")

    # ── 列出可用预设 ──
    if args.presets:
        from analysis_v2.evaluation.statistics.market_assessment import list_presets
        presets = list_presets()
        print(f"\n可用预设 ({len(presets)}):")
        print(f"  {'名称':<12s} 说明")
        print(f"  {'-'*50}")
        for name, desc in presets.items():
            print(f"  {name:<12s} {desc}")
        return

    # ── 打印配置 ──
    print(f"  预设: {preset}")
    print(f"  区间: {start} → {end}")
    print(f"  模式: {'verbose' if not args.quiet else 'quiet'}")
    print()

    t0 = time.time()

    # ── 选择引擎 ──
    # 优先使用标准化模块 statistics/market_assessment
    # 回退到 reporting/market_assessment
    try:
        from analysis_v2.evaluation.statistics.market_assessment import (
            assess,
            print_summary,
        )
        from analysis_v2.evaluation.statistics.market_assessment._presets import (
            PRESET_NAMES,
        )
        engine = "statistics (standardized)"
        result = assess(
            preset=preset,
            start_date=start,
            end_date=end,
            verbose=not args.quiet,
        )
    except ImportError as e:
        from analysis_v2.evaluation.reporting.market_assessment.four_dim_report import (
            assess_market,
        )
        engine = "reporting (legacy)"
        result = assess_market(
            preset=preset,
            start_date=start,
            end_date=end,
        )

    elapsed = time.time() - t0

    if result.get("error"):
        print(f"\n❌ 错误: {result['error']}")
        sys.exit(1)

    # ── 输出摘要 ──
    print()
    if not args.no_summary:
        summary = print_summary(result)
        print(summary)

    print(f"\n  引擎: {engine}")
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  输出: {result['output_dir']}\n")


def register(subparsers) -> None:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "market", help="标准化市场评估：多预设维度收益 + 显著性检验 + 市场状态"
    )
    parser.add_argument(
        "--preset", type=str, default="4d",
        choices=["4d", "8d", "15d", "18d", "all", "active"],
        help="预设维度集 (默认: 4d)",
    )
    parser.add_argument(
        "--presets", action="store_true",
        help="列出可用预设说明",
    )
    parser.add_argument("--start", type=str, default="2026-05-01",
                        help="起始日期 (默认: 2026-05-01)")
    parser.add_argument("--end", type=str, default="2026-07-01",
                        help="结束日期 (默认: 2026-07-01)")
    parser.add_argument("--quiet", action="store_true",
                        help="静默模式（减少日志输出）")
    parser.add_argument("--no-summary", action="store_true",
                        help="不打印摘要表格")
    parser.set_defaults(handler=run)

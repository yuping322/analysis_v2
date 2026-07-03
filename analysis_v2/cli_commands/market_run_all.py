"""CLI command for run_all — `analysis-v2 assess-run` 命令。

包装 run_all.run()，支持预设、日期范围、模式切换。

用法:
    analysis-v2 assess-run --preset 4d --start 2026-06-01 --end 2026-07-03
    analysis-v2 assess-run --preset 8d --avail          # 只看因子可用性
    analysis-v2 assess-run --preset 15d                  # 15 维度
    analysis-v2 assess-run --preset 4d --mode avail      # 只看因子可用性
"""

from __future__ import annotations

import argparse
import logging
import time

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> None:
    """Entry point for `analysis-v2 assess-run`."""

    start = args.start or "2026-06-01"
    end = args.end or "2026-07-03"
    preset = args.preset or "4d"
    mode = "avail" if args.avail else (args.mode or "assess")

    from analysis_v2.core import cli_output
    cli_output.header("Market Assessment — run_all")

    print(f"  预设: {preset}")
    print(f"  区间: {start} → {end}")
    print(f"  模式: {mode}")
    print()

    t0 = time.time()

    from analysis_v2.evaluation.reporting.market_assessment.run_all import run as run_all

    result = run_all(
        preset=preset,
        start_date=start,
        end_date=end,
        mode=mode,
    )

    elapsed = time.time() - t0

    if mode == "avail":
        availability = result.get("availability", {})
        for dim, info in availability.items():
            matched = info.get("matched_factors", [])
            missing = info.get("missing_factors", [])
            pct = info.get("matched", 0) / max(info.get("wanted", 1), 1) * 100
            print(f"  {dim}: {info.get('matched', 0)}/{info.get('wanted', 0)} ({pct:.0f}%)")
            if missing:
                print(f"    缺失: {', '.join(missing)}")
    else:
        output_dir = result.get("output_dir", "?")
        dim_summary = result.get("dim_summary", {})
        if dim_summary:
            print("\n维度收益摘要:")
            for dim in dim_summary:
                ret = dim_summary[dim].get("total_return", "?")
                print(f"  {dim}: return={ret}")

        print(f"\n  输出: {output_dir}")

    print(f"  耗时: {elapsed:.1f}s")


def register(subparsers) -> None:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "assess-run", help="市场评估（4d/8d/15d 预设）：四个维度收益 + 可用性检查"
    )
    parser.add_argument(
        "--preset", type=str, default="4d",
        choices=["4d", "8d", "15d", "18d", "all", "active"],
        help="预设维度集 (默认: 4d)",
    )
    parser.add_argument("--start", type=str, default="2026-06-01",
                        help="起始日期 (默认: 2026-06-01)")
    parser.add_argument("--end", type=str, default="2026-07-03",
                        help="结束日期 (默认: 2026-07-03)")
    parser.add_argument("--mode", type=str, default=None,
                        choices=["assess", "avail"],
                        help="运行模式: assess（完整评估）或 avail（仅因可性）")
    parser.add_argument("--avail", action="store_true",
                        help="快捷方式：只输出因子可用性 (同 --mode avail)")
    parser.set_defaults(handler=run)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    args = parser.parse_args()
    args.handler(args)

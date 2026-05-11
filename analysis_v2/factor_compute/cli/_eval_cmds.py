"""Factor CLI — eval commands: ic, stability, compare, diff, full."""

from __future__ import annotations

import argparse
import datetime
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ═══ eval ic ════════════════════════════════════════════════


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.factors:
        args.factors = [f.strip() for f in args.factors.split(",")]
    if args.periods:
        args.periods = [int(p.strip()) for p in args.periods.split(",")]
    if args.workers == 0:
        args.workers = "auto"
    from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate

    return cmd_evaluate(args)


# ═══ eval stability ═════════════════════════════════════════


def _cmd_stability(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.evaluation.ic_stability import run_ic_stability_analysis
    except ImportError as e:
        print(f"Error: ic_stability module not available: {e}")
        return 1

    result = run_ic_stability_analysis()
    print(
        f"IC stability analysis done: {len(result.get('ensemble', result))} candidates"
    )
    return 0


# ═══ eval compare ══════════════════════════════════════════


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.commercial_compare import (
            run_compute_and_compare,
        )
    except ImportError as e:
        print(f"Error: commercial_compare module not available: {e}")
        return 1

    dates = []
    for d in args.dates:
        if ".." in d:
            parts = d.split("..")
            start = datetime.date.fromisoformat(parts[0])
            end = datetime.date.fromisoformat(parts[1])
            cur = start
            while cur <= end:
                dates.append(cur.isoformat())
                cur += datetime.timedelta(days=1)
        else:
            dates.append(d)

    combined_metrics = []
    for date in dates:
        result = run_compute_and_compare(
            date=date,
            lookback_start=args.lookback,
            symbols_per_batch=args.batch_size,
            n_workers=args.workers,
            save=not args.no_save,
            compare=not args.no_compare,
        )
        if isinstance(result, dict) and "metrics" in result:
            combined_metrics.append(result["metrics"])

    if len(dates) > 1:
        print(f"\n{'=' * 90}")
        print(f"Multi-date summary ({len(dates)} dates):")
        print(f"{'=' * 90}")
        for m in combined_metrics:
            print(
                f"  {m['date']}: {m['symbols']} symbols, {m['elapsed_s']}s, "
                f"{m['result_rows']} rows × {m['result_cols']} cols"
            )
        cache_dir = (
            Path(__file__).resolve().parents[4] / "data_cache" / "temp" / "compare"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        pd.DataFrame(combined_metrics).to_csv(
            str(cache_dir / f"compare_metrics_{dates[0]}_{dates[-1]}.csv"), index=False
        )
    return 0


# ═══ eval diff ══════════════════════════════════════════════


def _cmd_factor_diff(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.factor_compute.validation.compare_factors import (
            run_factor_comparison,
        )
    except ImportError:
        print("Error: validation.compare_factors module not available")
        return 1

    if args.all:
        dates = None  # auto-discover
    elif args.dates:
        dates = [d.strip() for d in args.dates.split(",")]
    else:
        dates = None

    result = run_factor_comparison(dates=dates, output_path=args.output, verbose=True)
    if result.empty:
        print("No factor comparison results")
        return 1
    return 0


# ═══ eval full ═══════════════════════════════════════════════


def _cmd_full_compare(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.evaluation.full_compare import run_full_compare
    except ImportError:
        print("Error: full_compare module not available")
        return 1

    result = run_full_compare(args.date, tolerance=args.tolerance, output=args.output)
    print(f"\nFull compare for {args.date}:")
    print(f"  Overlapping: {result['total_overlapping']}")
    print(
        f"  MATCH: {result['match']} | DIFF: {result['diff']} | NO_DATA: {result['no_data']}"
    )
    print(f"  Our-only: {result['our_only']} | Comm-only: {result['comm_only']}")
    if args.output:
        print(f"  Report: {args.output}")
    return 0


# ═══ Register subparsers ════════════════════════════════════


def register(sub: argparse._SubParsersAction) -> None:
    # ── eval (with nested subparsers) ─────────────────────────
    pe = sub.add_parser("eval", help="评估因子")
    sub_e = pe.add_subparsers(dest="eval_action", required=True)

    # ── validate ─────────────────────────────────────────────
    pev = sub_e.add_parser("validate", help="因子校验（--check-type 选择类型）")
    pev.add_argument(
        "--check-type",
        choices=["default", "comprehensive", "mapping", "quality", "cleaning"],
        default="default",
        help="校验类型: default=标准校验, comprehensive=跨日稳定性+IC+分布, "
        "mapping=单日映射验证, quality=财报数据质量, cleaning=清洗前后对比",
    )
    pev.add_argument("--random", type=int, default=20, help="随机因子数 (default)")
    pev.add_argument("--dates", type=int, default=3, help="日期数 (default)")
    pev.add_argument("--stability", action="store_true", help="稳定性审计 (default)")
    pev.add_argument("--api", action="store_true", help="API 审计 (default)")
    pev.add_argument(
        "--mode",
        choices=["mock", "real", "auto"],
        default="auto",
        help="mock=模拟外部依赖, real=真实数据, auto=自动",
    )
    pev.add_argument("--date", default=None, help="日期 YYYY-MM-DD (mapping/cleaning)")
    pev.add_argument("--date1", default="2026-04-28", help="第一天 (comprehensive)")
    pev.add_argument("--date2", default="2026-04-29", help="第二天 (comprehensive)")
    pev.add_argument("--symbols", type=int, default=90, help="采样股票数量 (quality)")
    pev.add_argument("--tolerance", type=float, default=0.05, help="比对容差 (quality)")
    pev.add_argument(
        "--tables",
        nargs="+",
        choices=["income", "balance", "cashflow"],
        default=["income", "balance", "cashflow"],
        help="财报表 (quality)",
    )
    pev.add_argument(
        "--output", type=str, default=None, help="报告输出路径 (quality/cleaning)"
    )
    pev.add_argument(
        "--no-clean", action="store_true", help="跳过商业端清洗 (cleaning)"
    )
    pev.add_argument(
        "--start", type=str, default=None, help="日期范围起始 (用于并发验证)"
    )
    pev.add_argument(
        "--end", type=str, default=None, help="日期范围结束 (用于并发验证)"
    )
    pev.add_argument(
        "--workers", type=int, default=1, help="并发进程数 (默认=1=不并发)"
    )
    from ._validate_cmds import _cmd_validate_dispatch

    pev.set_defaults(handler=_cmd_validate_dispatch)

    # ── ic / evaluate ───────────────────────────────────────
    pei = sub_e.add_parser("ic", help="IC评估打分")
    pei.add_argument("--factors", type=str)
    pei.add_argument("--periods", type=str)
    pei.add_argument("--workers", type=int, default=0)
    pei.add_argument(
        "--output", type=str, choices=["csv", "json", "html", "all"], default="csv"
    )
    pei.add_argument("--start", type=str)
    pei.add_argument("--end", type=str)
    pei.add_argument("--quick", action="store_true")
    pei.add_argument("--top", type=int)
    pei.add_argument("--config", type=str)
    pei.set_defaults(handler=_cmd_evaluate)

    # ── stability ────────────────────────────────────────────
    pes = sub_e.add_parser("stability", help="多年滚动IC_IR稳定性分析")
    pes.set_defaults(handler=_cmd_stability)

    # ── compare ──────────────────────────────────────────────
    peco = sub_e.add_parser("compare", help="分批并发算因子 + 与商业数据对比")
    peco.add_argument(
        "dates",
        type=str,
        nargs="+",
        help="日期(s) 如 2026-03-04 或 2026-03-01..2026-03-07",
    )
    peco.add_argument("--lookback", default="2025-06-01", help="回看起始日期")
    peco.add_argument("--batch-size", type=int, default=400, help="每批股票数")
    peco.add_argument("--workers", type=int, default=6, help="并发进程数")
    peco.add_argument("--no-save", action="store_true", help="不保存因子结果")
    peco.add_argument("--no-compare", action="store_true", help="不与商业数据对比")
    peco.set_defaults(handler=_cmd_compare)

    # ── diff ────────────────────────────────────────────────
    ped = sub_e.add_parser("diff", help="对比A/B两套因子数据质量")
    ped.add_argument(
        "--dates",
        type=str,
        default=None,
        help='逗号分隔日期, 如 "2026-01-05,2026-03-05"',
    )
    ped.add_argument("--all", action="store_true", help="对比所有公共日期")
    ped.add_argument("--output", type=str, default=None, help="自定义CSV输出路径")
    ped.set_defaults(handler=_cmd_factor_diff)

    # ── full ────────────────────────────────────────────────
    pef = sub_e.add_parser(
        "full", help="全面因子对比（我方 vs 商业 CSV），含 Markdown 报告"
    )
    pef.add_argument("--date", default="2026-04-29", help="日期 YYYY-MM-DD")
    pef.add_argument("--tolerance", type=float, default=0.01, help="匹配容差")
    pef.add_argument("--output", default=None, help="报告输出路径")
    pef.set_defaults(handler=_cmd_full_compare)

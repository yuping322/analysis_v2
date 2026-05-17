"""CLI test CLI — thin adapter, delegates to pipeline/_cli_test/_runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from ._builder import CliTestOptions
from ._runner import OUT_JSON_DEFAULT, run_cli_test_pipeline


def _cmd_run(args: argparse.Namespace) -> int:
    opts = CliTestOptions(
        include_heavy=args.include_heavy,
        include_slow=args.include_slow,
        include_data_fetch_test=args.data_fetch_test,
        include_full_compare=args.full_compare,
        max_workers=args.workers,
        cmd_timeout=args.timeout,
    )
    output_path = Path(args.output) if args.output else None
    result = run_cli_test_pipeline(opts, output_path=output_path)
    return 1 if result.failed_count else 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "cli-test",
        help="并发 CLI 自检工具 — 批量执行代表性命令并生成报告",
    )
    sub = p.add_subparsers(dest="cli_test_action", required=True)

    pr = sub.add_parser("run", help="执行自检命令并输出 JSON 报告")
    pr.add_argument(
        "--workers",
        "-w",
        type=int,
        default=10,
        help="并发线程数（默认 10）",
    )
    pr.add_argument(
        "--timeout",
        "-t",
        type=int,
        default=600,
        help="单命令超时秒数（默认 600）",
    )
    pr.add_argument(
        "--include-heavy",
        action="store_true",
        help="增加 GA/全管道/因子池等重任务",
    )
    pr.add_argument(
        "--include-slow",
        action="store_true",
        help="增加 spot-check / stability / timing scan / ensemble 等长耗时",
    )
    pr.add_argument(
        "--data-fetch-test",
        action="store_true",
        help="执行 data fetch --test（可能极慢）",
    )
    pr.add_argument(
        "--full-compare",
        action="store_true",
        help="增加 factor eval full 全量因子对比",
    )
    pr.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(OUT_JSON_DEFAULT),
        help=f"输出 JSON 路径（默认 {OUT_JSON_DEFAULT}）",
    )
    pr.set_defaults(handler=_cmd_run)

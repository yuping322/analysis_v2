"""Pipeline domain — background task orchestration exposed as CLI.

Wraps the existing pipeline/ infrastructure (WorkflowPlan, Stage, submit_callable, etc.)
so users can manage multi-step research workflows from the command line.

Usage:
    analysis-v2 pipeline run --steps data,factor,eval,backtest --start 2025-01-01 --end 2025-12-31 --pool HS300
    analysis-v2 pipeline status --run-id <id>
    analysis-v2 pipeline logs   --run-id <id>
    analysis-v2 pipeline list
    analysis-v2 pipeline cancel --run-id <id>
    analysis-v2 pipeline wait   --run-id <id>
"""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("pipeline", help="流水线编排：后台任务提交/状态/日志/取消")
    sub = p.add_subparsers(dest="action", required=True)

    # ── run ──
    pr = sub.add_parser("run", help="一键运行多阶段流水线")
    pr.add_argument("--steps", type=str, default="data,factor,eval,backtest",
                    help="流水线步骤，逗号分隔（默认: data,factor,eval,backtest）")
    pr.add_argument("--start", type=str, default=None, help="起始日期")
    pr.add_argument("--end", type=str, default=None, help="结束日期")
    pr.add_argument("--pool", type=str, default="HS300", help="股票池")
    pr.add_argument("--name", type=str, default="pipeline-run", help="任务名称")
    pr.add_argument("--timeout", type=int, default=7200, help="超时秒数")
    pr.set_defaults(handler=_cmd_run)

    # ── status ──
    ps = sub.add_parser("status", help="查看任务状态")
    ps.add_argument("--run-id", type=str, required=False, help="任务 ID")
    ps.set_defaults(handler=_cmd_status)

    # ── logs ──
    pl = sub.add_parser("logs", help="查看任务日志")
    pl.add_argument("--run-id", type=str, required=True, help="任务 ID")
    pl.set_defaults(handler=_cmd_logs)

    # ── list ──
    pls = sub.add_parser("list", help="列出所有历史任务")
    pls.set_defaults(handler=_cmd_list)

    # ── cancel ──
    pc = sub.add_parser("cancel", help="取消运行中的任务")
    pc.add_argument("--run-id", type=str, required=True, help="任务 ID")
    pc.set_defaults(handler=_cmd_cancel)

    # ── wait ──
    pw = sub.add_parser("wait", help="等待任务完成")
    pw.add_argument("--run-id", type=str, required=True, help="任务 ID")
    pw.add_argument("--timeout", type=int, default=7200, help="等待超时秒数")
    pw.set_defaults(handler=_cmd_wait)


def _cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import submit_callable

    steps = [s.strip() for s in args.steps.split(",")]

    def _run_steps(start: str | None, end: str | None, pool: str, steps: list[str]) -> int:
        print(f"Pipeline: {', '.join(steps)} on {pool} ({start} ~ {end})")
        for i, step in enumerate(steps):
            print(f"  [{i + 1}/{len(steps)}] {step}...")
            if step == "data":
                from analysis_v2.data_download.downloader import DataDownloader
                DataDownloader().sync_daily()
            elif step == "factor":
                from analysis_v2.factor_batch import FactorBatchEngine
                engine = FactorBatchEngine()
                engine.compute_all(start=start, end=end)
            elif step == "eval":
                from analysis_v2.evaluation.statistics import FactorEval
                from analysis_v2.core import FactorCache
                cache = FactorCache()
                factors = cache.list_available(start, end)
                if factors:
                    factor = factors[0]
                    panel = cache.get(factor, start, end)
                    ohlcv = cache.load_market_panel(start, end)
                    ret = ohlcv["close"].pct_change(5).shift(-5)
                    ic = FactorEval.ic(panel, ret)
                    print(f"    IC mean: {ic.mean():.4f}")
            elif step == "backtest":
                import subprocess as sp
                result = sp.run(
                    ["analysis-v2", "backtest", "run",
                     "--start", start or "",
                     "--end", end or "",
                     "--pool", pool],
                    capture_output=True, text=True,
                )
                print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
            print(f"  [{i + 1}/{len(steps)}] {step} done")
        print("Pipeline complete")
        return 0

    kwargs = dict(start=args.start, end=args.end, pool=args.pool, steps=steps)
    task = submit_callable(name=args.name, fn=_run_steps, kwargs=kwargs,
                           timeout=args.timeout)
    print(f"Task submitted: {task.task_id}")
    print(f"  check: analysis-v2 pipeline status --run-id {task.task_id}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from .pipeline import get_task, list_tasks

    if args.run_id:
        task = get_task(args.run_id)
        if task is None:
            print(f"Task not found: {args.run_id}")
            return 1
        _print_task(task)
    else:
        tasks = list_tasks()
        if not tasks:
            print("No tasks found")
            return 0
        for t in tasks[:20]:
            _print_task(t)
        if len(tasks) > 20:
            print(f"... and {len(tasks) - 20} more")
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    from .pipeline._store import task_path

    tp = task_path(args.run_id)
    if not tp.exists():
        print(f"Task not found: {args.run_id}")
        return 1

    stdout_file = tp / "stdout.log"
    stderr_file = tp / "stderr.log"
    if stdout_file.exists():
        print(stdout_file.read_text())
    if stderr_file.exists():
        print(stderr_file.read_text(), file=sys.stderr)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from .pipeline import list_tasks

    tasks = list_tasks()
    if not tasks:
        print("No tasks found")
        return 0

    print(f"Tasks ({len(tasks)}):")
    for t in tasks:
        _print_task(t)
    return 0


def _cmd_cancel(args: argparse.Namespace) -> int:
    from .pipeline import cancel_task, get_task

    task = get_task(args.run_id)
    if task is None:
        print(f"Task not found: {args.run_id}")
        return 1
    result = cancel_task(args.run_id)
    if result:
        print(f"Cancelled: {args.run_id}")
    else:
        print(f"Failed to cancel: {args.run_id}")
    return 0


def _cmd_wait(args: argparse.Namespace) -> int:
    from .pipeline import get_task, wait_for

    task = get_task(args.run_id)
    if task is None:
        print(f"Task not found: {args.run_id}")
        return 1
    result = wait_for(task, timeout=args.timeout)
    if result:
        print(f"Task {args.run_id}: {task.status.name}")
    else:
        print(f"Wait timeout for {args.run_id}")
    return 0


def _print_task(task) -> None:
    name = getattr(task, "name", "?")
    status = task.status.name if hasattr(task, "status") else "?"
    elapsed = getattr(task, "elapsed", 0)
    task_id = getattr(task, "task_id", "?")
    print(f"  {task_id}  {name:<20}  {status:<10}  {elapsed:.1f}s")

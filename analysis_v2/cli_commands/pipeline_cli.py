"""Pipeline domain — 后台任务查询 CLI（不是编排引擎）。

包装既有的 pipeline/ 基础设施（submit_callable/get_task/list_tasks/...），
让"任何命令用 --background 提交的后台任务"都能被查询到——这套基础设施
本身已被 data.py/backtest.py/factor/_compute_cmds.py 等大量复用，本模块
只是把查询能力接成 CLI。

不提供"一键跑多阶段流水线"的 run 子命令：多步骤之间需要人/agent 判断
（这一步失败了还要不要跑下一步？），写死成代码 = 把判断固化，
每次判断变化都要改代码。编排请走 docs/tasks/daily_routine.md，
由 agent 按当天情况组装现成的 CLI 命令。
见 docs/research/code_config_doc_boundary_20260728.md §3.4（C1）。

Usage:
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
    p = subparsers.add_parser("pipeline", help="后台任务查询：状态/日志/列表/取消/等待")
    sub = p.add_subparsers(dest="action", required=True)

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

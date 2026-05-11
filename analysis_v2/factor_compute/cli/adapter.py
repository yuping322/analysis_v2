"""Factor CLI — thin adapter, all logic lives in factor_compute/."""

from __future__ import annotations

import argparse


def register(subparsers: argparse._SubParsersAction) -> None:
    """Entry point called by main cli.py."""
    from ._compute_cmds import register as r1
    from ._eval_cmds import register as r2
    from ._meta_cmds import register as r3

    p = subparsers.add_parser("factor", help="因子管理：列出/计算/评估/验证/回填")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    r1(
        sub
    )  # compute (with nested run/recompute/pool/composite/backfill/api/series/expr)
    r2(sub)  # eval (with nested ic/stability/validate/compare/diff/full)
    r3(sub)  # list / agents / perf / audit

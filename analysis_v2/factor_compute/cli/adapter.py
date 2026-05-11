"""Factor CLI — thin adapter, all logic lives in factor_compute/."""
from __future__ import annotations

import argparse


def register(subparsers: argparse._SubParsersAction) -> None:
    """Entry point called by main cli.py."""
    from ._compute_cmds import register as r1
    from ._eval_cmds import register as r2
    from ._meta_cmds import register as r3
    from ._validate_cmds import register as r4
    from ._backfill_cmds import register as r5

    p = subparsers.add_parser("factor", help="因子管理：列出/计算/评估/验证/回填")
    sub = p.add_subparsers(dest="action", required=True)

    r1(sub)   # run / recompute / pool / composite / expr
    r5(sub)   # backfill
    r2(sub)   # ic / stability / compare / diff / full
    r4(sub)   # validate
    r3(sub)   # list / agents / perf / audit

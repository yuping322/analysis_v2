"""Factor CLI — 精简版 adapter（移除了依赖 factor_compute 的命令）。"""

from __future__ import annotations

import argparse


def register(subparsers: argparse._SubParsersAction) -> None:
    from ._compute_cmds import register as r1
    from ._eval_cmds import register as r2
    from ._meta_cmds import register as r3

    p = subparsers.add_parser("factor", help="因子管理：列出/评估/验证/表达式")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    r1(sub)  # pool / composite / api / series / expr
    r2(sub)  # eval (ic / stability / compare / diff / full / validate)
    r3(sub)  # list / audit

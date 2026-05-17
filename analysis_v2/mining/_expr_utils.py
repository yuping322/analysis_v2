"""Shared expression utilities — count_nodes, expr_depth.

Used by: genetic.py, robust_miner.py, backtest.py
"""

from __future__ import annotations

import re


def count_nodes(expr: str) -> int:
    tokens = re.findall(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*", expr)
    return len(tokens)


def expr_depth(expr: str) -> int:
    d = 0
    m = 0
    for ch in expr:
        if ch == "(":
            d += 1
            m = max(m, d)
        elif ch == ")":
            d -= 1
    return m

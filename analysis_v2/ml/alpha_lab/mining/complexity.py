"""complexity — 表达式复杂度评分。"""

from __future__ import annotations

import re

import analysis_v2.mining._expr_utils as _eu

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[+\-*/()\[\],]|\d+\.?\d*")


def count_expression_complexity(expr: str) -> int:
    """粗略 token 数（identifier + 运算符 + 括号）。"""
    if not expr:
        return 0
    return len(_TOKEN_RE.findall(expr))


def expr_depth(expr: str) -> int:
    """括号嵌套深度。"""
    if not expr:
        return 0
    try:
        return _eu.expr_depth(expr)
    except Exception:
        return 0


def is_simple_expression(expr: str, max_complexity: int = 20) -> bool:
    """是否简单表达式（token 数 <= max_complexity）。"""
    return count_expression_complexity(expr) <= max_complexity


__all__ = ["count_expression_complexity", "expr_depth", "is_simple_expression"]

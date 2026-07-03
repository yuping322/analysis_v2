"""complexity — 表达式复杂度评分。"""

from __future__ import annotations

import re


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[+\-*/()\[\],]|\d+\.?\d*")

_EXPR_TOKENS_RE = re.compile(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*")


def count_nodes(expr: str) -> int:
    """Count AST-like nodes in an expression string (vendored from mining._expr_utils)."""
    if not expr:
        return 0
    tokens = _EXPR_TOKENS_RE.findall(expr)
    return len(tokens)


def expr_depth(expr: str) -> int:
    """Max parenthesis nesting depth.

    Vendored from mining._expr_utils — no longer depends on the mining module.
    """
    if not expr:
        return 0
    try:
        d = 0
        m = 0
        for ch in expr:
            if ch == '(':
                d += 1
                m = max(m, d)
            elif ch == ')':
                d -= 1
        return m
    except Exception:
        return 0




def count_expression_complexity(expr: str) -> int:
    """粗略 token 数（identifier + 运算符 + 括号）。"""
    if not expr:
        return 0
    return len(_TOKEN_RE.findall(expr))


def is_simple_expression(expr: str, max_complexity: int = 20) -> bool:
    """是否简单表达式（token 数 <= max_complexity）。"""
    return count_expression_complexity(expr) <= max_complexity


__all__ = ["count_expression_complexity", "count_nodes", "expr_depth", "is_simple_expression"]

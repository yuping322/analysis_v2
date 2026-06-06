"""统一表达式引擎 — 共享函数库、AST 求值器、MyLanguage 公式编译器。

组合了原 formula/ 包的全部功能：词法分析、语法解析、编译和求值。
"""

from __future__ import annotations

from .compiler import compile_formula, get_available_functions, validate_formula
from .compute import compute_formula
from .evaluator import (
    build_context,
    evaluate_expression,
    evaluate_formula,
    evaluate_panel_expression,
    is_safe,
)
from .functions import EXPRESSION_FUNCS
from .lexer import FUNCTIONS, tokenize
from .parser import FormulaNode, parse

__all__ = [
    "EXPRESSION_FUNCS",
    "FUNCTIONS",
    "FormulaNode",
    "build_context",
    "compile_formula",
    "compute_formula",
    "evaluate_expression",
    "evaluate_formula",
    "evaluate_panel_expression",
    "get_available_functions",
    "is_safe",
    "parse",
    "tokenize",
    "validate_formula",
]

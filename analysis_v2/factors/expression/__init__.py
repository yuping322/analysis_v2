"""统一表达式引擎 — 共享函数库、AST 求值器、MyLanguage 公式编译器。

组合了原 formula/ 包的全部功能：词法分析、语法解析、编译和求值。
"""
from __future__ import annotations


from .functions import EXPRESSION_FUNCS

from .lexer import FUNCTIONS, tokenize
from .parser import FormulaNode, parse
from .compiler import compile_formula, validate_formula, get_available_functions
from .compute import compute_formula
from .evaluator import build_context, evaluate_expression, evaluate_formula

__all__ = [
    "EXPRESSION_FUNCS",
    "FUNCTIONS",
    "tokenize",
    "FormulaNode",
    "parse",
    "compile_formula",
    "validate_formula",
    "get_available_functions",
    "compute_formula",
    "build_context",
    "evaluate_expression",
    "evaluate_formula",
]

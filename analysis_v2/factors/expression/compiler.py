"""MyLanguage formula compiler — validate and compile formula expressions."""
from __future__ import annotations

from .lexer import FUNCTIONS, tokenize
from .parser import FormulaNode, parse


def compile_formula(expression: str) -> FormulaNode:
    """Compile a MyLanguage formula string into an AST.

    Args:
        expression: Formula string (e.g. "SMA(CLOSE, 5)")

    Returns:
        FormulaNode: Root of the AST
    """
    tokens = tokenize(expression)
    return parse(tokens)


def validate_formula(expression: str) -> tuple[bool, list[str], list[str]]:
    """Validate a formula expression, returning (is_valid, errors, warnings).

    Args:
        expression: Formula string

    Returns:
        Tuple of (is_valid, error_messages, warning_messages)
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not expression or not expression.strip():
        errors.append("Expression is empty")
        return False, errors, warnings

    try:
        tokens = tokenize(expression)
        parse(tokens)
    except (ValueError, IndexError) as e:
        errors.append(str(e))

    return len(errors) == 0, errors, warnings


def get_available_functions() -> set[str]:
    return FUNCTIONS

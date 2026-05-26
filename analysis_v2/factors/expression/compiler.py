"""MyLanguage formula compiler — validate and compile formula expressions."""

from __future__ import annotations

from .lexer import FUNCTIONS, tokenize
from .parser import FormulaNode, parse

_KNOWN_COLUMNS = {"CLOSE", "OPEN", "HIGH", "LOW", "VOLUME", "AMOUNT"}


def _collect_column_refs(node: FormulaNode) -> set[str]:
    """Recursively collect all column references in an AST."""
    refs: set[str] = set()
    if node.node_type == "column":
        refs.add(node.value)
    for child in node.children:
        refs.update(_collect_column_refs(child))
    return refs


def compile_formula(expression: str) -> FormulaNode:
    """Compile a MyLanguage formula string into an AST.

    Args:
        expression: Formula string (e.g. "SMA(CLOSE, 5)")

    Returns:
        FormulaNode: Root of the AST
    """
    tokens = tokenize(expression)
    return parse(tokens)


def validate_formula(
    expression: str,
    strict: bool = False,
    known_columns: set[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    """Validate a formula expression, returning (is_valid, errors, warnings).

    Args:
        expression: Formula string
        strict: If True, validate that column references are known.
        known_columns: Extra column names to accept (besides standard OHLCV names).

    Returns:
        Tuple of (is_valid, error_messages, warning_messages)
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not expression or not expression.strip():
        errors.append("Expression is empty")
        return False, errors, warnings

    ast: FormulaNode | None = None
    try:
        tokens = tokenize(expression)
        ast = parse(tokens)
    except (ValueError, IndexError) as e:
        errors.append(str(e))

    if strict and ast is not None:
        allowed = _KNOWN_COLUMNS | (known_columns or set())
        col_refs = _collect_column_refs(ast)
        unknown = col_refs - allowed
        is_bare_column = ast.node_type == "column" and len(ast.children) == 0

        if is_bare_column and unknown:
            errors.append(
                f"'{ast.value}' is not a valid formula. "
                f"Use a function call (e.g. MA(CLOSE, 5)) or a known column: "
                f"{', '.join(sorted(_KNOWN_COLUMNS))}."
            )
        else:
            for col in sorted(unknown):
                errors.append(
                    f"Unknown column reference '{col}'. "
                    f"Known columns: {', '.join(sorted(allowed))}"
                )

    return len(errors) == 0, errors, warnings


def get_available_functions() -> set[str]:
    from .functions import EXPRESSION_FUNCS

    upper_from_registry = {k for k in EXPRESSION_FUNCS if k.isupper() and k.isascii()}
    return FUNCTIONS | upper_from_registry

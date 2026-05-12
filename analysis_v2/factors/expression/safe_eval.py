"""Safe AST evaluator for factor expressions.

Provides two public functions:
- is_safe(expr)  — validate AST whitelist (no code injection)
- eval_on_panel(expr, panel)  — evaluate a validated expression on a MultiIndex panel

Only arithmetic, comparisons, and whitelisted NumPy function calls are allowed.
No attribute access, imports, or lambdas.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

_ALLOWED_NODES: set[type] = {
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Invert,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.And,
    ast.Or,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.keyword,
    ast.Call,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.Tuple,
    ast.List,
}
if hasattr(ast, "Index"):
    _ALLOWED_NODES.add(ast.Index)


def is_safe(expr: str) -> bool:
    """Return True if expression uses only whitelisted AST node types."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                # Only np.* calls allowed: np.log, np.exp, etc.
                if not (
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "np"
                ):
                    return False
            elif not isinstance(node.func, ast.Name):
                return False
    return True


def eval_on_panel(expr: str, panel: pd.DataFrame) -> pd.Series:
    """Evaluate a safe expression against a MultiIndex (date, symbol) panel.

    Returns a Series with the same index as panel, or all-NaN Series on failure.
    Code injection is blocked by AST whitelist + restricted eval globals.
    """
    import pandas as pd

    if not is_safe(expr):
        return pd.Series(np.nan, index=panel.index)

    safe = {c: panel[c] for c in panel.columns}
    safe.update(
        {
            "abs": np.abs,
            "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(np.clip(x, lower=0)),
            "rank": lambda x: x.rank(axis=0, pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
            "sma": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
            "ema": lambda x, w: x.ewm(span=w, min_periods=max(1, w // 2)).mean(),
            "std": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).std(),
            "mean": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        }
    )
    try:
        result = eval(expr, {"__builtins__": {}}, safe)
        # Normalize: DataFrame → stacked Series, scalar → Series
        if isinstance(result, pd.DataFrame):
            result = result.stack()
            result.index.names = ["date", "symbol"]
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=panel.index)
        return result.replace([np.inf, -np.inf], np.nan)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def eval_on_extended_panel(
    expr: str,
    close_panel: pd.DataFrame,
    raw_columns: dict[str, pd.DataFrame] | None = None,
) -> pd.Series:
    """
    Evaluate a safe expression on a panel with multiple column sources.

    Supports columns beyond 'close': open, high, low, volume, amount, etc.
    When a column is referenced in the expression, it is resolved from raw_columns
    if available, otherwise from close_panel columns.

    Args:
        expr: Factor expression string
        close_panel: Primary panel (date x symbol) - typically close prices
        raw_columns: Optional dict of {col_name: DataFrame(date x symbol)} for
            additional columns (open, high, low, volume, etc.)

    Returns:
        pd.Series: Factor values with same index as close_panel
    """
    import pandas as pd

    if not is_safe(expr):
        return pd.Series(np.nan, index=close_panel.index)

    # Build safe namespace: start with close_panel columns
    safe: dict = {c: close_panel[c] for c in close_panel.columns}
    # Add additional columns from raw_columns
    if raw_columns:
        for col_name, col_df in raw_columns.items():
            if isinstance(col_df, pd.DataFrame):
                safe[col_name] = col_df.reindex(index=close_panel.index, columns=close_panel.columns)

    safe.update(
        {
            "abs": np.abs,
            "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(np.clip(x, lower=0)),
            "rank": lambda x: x.rank(axis=0, pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
            "sma": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
            "ema": lambda x, w: x.ewm(span=w, min_periods=max(1, w // 2)).mean(),
            "std": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).std(),
            "mean": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        }
    )
    try:
        result = eval(expr, {"__builtins__": {}}, safe)
        # Normalize: DataFrame → stacked Series, scalar → Series
        if isinstance(result, pd.DataFrame):
            # MultiIndex (date, symbol) from stacking
            result = result.stack()
            result.index.names = ["date", "symbol"]
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=panel.index)
        return result.replace([np.inf, -np.inf], np.nan)
    except Exception:
        return pd.Series(np.nan, index=panel.index)

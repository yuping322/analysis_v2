"""MyLanguage formula evaluator — compute formula results against OHLCV data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .compiler import compile_formula
from .parser import FormulaNode
from ..expression.functions import EXPRESSION_FUNCS, _to_scalar


def _resolve_column(name: str, ohlcv: pd.DataFrame) -> pd.Series:
    name_lower = name.lower()
    if name_lower in ("close", "open", "high", "low", "volume", "amount"):
        if isinstance(ohlcv.columns, pd.MultiIndex):
            if name_lower in ohlcv.columns.get_level_values(0):
                return ohlcv[name_lower]
            col_map = {
                "open": "open", "high": "high", "low": "low", "close": "close",
                "volume": "volume", "amount": "amount",
            }
            return ohlcv[col_map[name_lower]]
        return ohlcv[name_lower]
    raise ValueError(f"Unknown column: {name}")


def _eval_node(node: FormulaNode, ohlcv: pd.DataFrame) -> pd.Series | pd.DataFrame:
    if node.node_type == "number":
        return pd.Series(node.value, index=ohlcv.index if isinstance(ohlcv.index, pd.MultiIndex) else ohlcv.index)
    if node.node_type == "column":
        return _resolve_column(node.value, ohlcv)
    if node.node_type == "op":
        left = _eval_node(node.children[0], ohlcv)
        right = _eval_node(node.children[1], ohlcv)
        op = node.value
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right.replace(0, np.nan)
        if op == ">":
            return (left > right).astype(float)
        if op == "<":
            return (left < right).astype(float)
        if op == ">=":
            return (left >= right).astype(float)
        if op == "<=":
            return (left <= right).astype(float)
        if op == "==":
            return (left == right).astype(float)
        raise ValueError(f"Unknown operator: {op}")
    if node.node_type == "func":
        func_name = node.value
        args = [_eval_node(c, ohlcv) for c in node.children]
        return _apply_function(func_name, args, ohlcv)
    raise ValueError(f"Unknown node type: {node.node_type}")


def _apply_function(name: str, args: list, ohlcv: pd.DataFrame) -> pd.Series | pd.DataFrame:
    func = EXPRESSION_FUNCS.get(name)

    if name == "LOG":
        series = args[0]
        return np.log(series.clip(lower=0).replace(0, np.nan))

    if name == "MACD":
        series = args[0]
        fast = int(_to_scalar(args[1])) if len(args) > 1 else 12
        slow = int(_to_scalar(args[2])) if len(args) > 2 else 26
        signal = int(_to_scalar(args[3])) if len(args) > 3 else 9
        dif, dea, hist = EXPRESSION_FUNCS["MACD"](series, fast, slow, signal)
        return hist

    if name == "BBANDS":
        series = args[0]
        period = int(_to_scalar(args[1])) if len(args) > 1 else 20
        upper, middle, lower = EXPRESSION_FUNCS["BBANDS"](series, period)
        return (series - lower) / (upper - lower).replace(0, np.nan)

    if func is not None:
        return func(*args)

    try:
        import talib
        return talib.__dict__[name](*args)
    except (ImportError, KeyError):
        raise ValueError(f"Unsupported function: {name}")


def compute_formula(expression: str, ohlcv: pd.DataFrame) -> pd.Series:
    """Compile and evaluate a formula against OHLCV data.

    Args:
        expression: MyLanguage formula string
        ohlcv: MultiIndex (date, symbol) DataFrame with OHLCV columns

    Returns:
        Series of computed factor values
    """
    ast = compile_formula(expression)
    result = _eval_node(ast, ohlcv)
    if isinstance(result, pd.DataFrame):
        return result.iloc[:, 0]
    return result

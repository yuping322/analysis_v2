"""统一表达式求值器 — 支持 Python 语法和 MyLanguage 语法两种前端。"""

from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np
import pandas as pd

from .functions import EXPRESSION_FUNCS

logger = logging.getLogger(__name__)


class _SafeNumpyNamespace:
    log = staticmethod(np.log)
    sqrt = staticmethod(np.sqrt)
    abs = staticmethod(np.abs)
    power = staticmethod(np.power)
    maximum = staticmethod(np.maximum)
    minimum = staticmethod(np.minimum)
    exp = staticmethod(np.exp)
    sign = staticmethod(np.sign)
    clip = staticmethod(np.clip)
    where = staticmethod(np.where)
    nan = np.nan
    inf = np.inf
    isnan = staticmethod(np.isnan)
    isinf = staticmethod(np.isinf)
    mean = staticmethod(np.mean)
    std = staticmethod(np.std)
    sum = staticmethod(np.sum)
    prod = staticmethod(np.prod)
    pi = np.pi


_safe_np = _SafeNumpyNamespace()


def build_context(
    df: pd.DataFrame, extra_funcs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """构建表达式求值的上下文环境。

    Args:
        df: OHLCV 数据
        extra_funcs: 额外函数

    Returns:
        上下文字典
    """
    context: dict[str, Any] = {
        "df": df,
        "open": df["open"],
        "high": df["high"],
        "low": df["low"],
        "close": df["close"],
        "volume": df["volume"],
        "O": df["open"],
        "H": df["high"],
        "L": df["low"],
        "C": df["close"],
        "V": df["volume"],
        "OPEN": df["open"],
        "HIGH": df["high"],
        "LOW": df["low"],
        "CLOSE": df["close"],
        "VOLUME": df["volume"],
        "np": _safe_np,
        "np_log": np.log,
        "np_sqrt": np.sqrt,
        "np_abs": np.abs,
        "np_power": np.power,
        "np_maximum": np.maximum,
        "np_minimum": np.minimum,
        "np_exp": np.exp,
        "np_sign": np.sign,
        "np_clip": np.clip,
        "np_mean": np.mean,
        "np_std": np.std,
        "np_sum": np.sum,
        "np_prod": np.prod,
        "np_where": np.where,
        "np_nan": np.nan,
        "np_inf": np.inf,
        "np_isnan": np.isnan,
        "np_isinf": np.isinf,
        "np_pi": np.pi,
        "int": int,
        "float": float,
        "bool": bool,
        "str": str,
        "list": list,
        "tuple": tuple,
        "dict": dict,
        "set": set,
        "len": len,
        "range": range,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "any": any,
        "all": all,
        "round": round,
        "pow": pow,
    }

    context.update(EXPRESSION_FUNCS)
    if extra_funcs:
        context.update(extra_funcs)

    return context


_AST_FORBIDDEN: tuple[type, ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Delete,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Assert,
    ast.Global,
    ast.Nonlocal,
    ast.Await,
    ast.NamedExpr,
)


def _validate_ast(tree: ast.AST) -> None:
    """验证 AST 节点，禁止危险操作。"""
    for node in ast.walk(tree):
        if isinstance(node, _AST_FORBIDDEN):
            raise ValueError(f"表达式包含禁止的操作: {type(node).__name__}")

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(f"表达式访问私有属性: {node.attr}")


def evaluate_expression(
    expression: str,
    df: pd.DataFrame,
    extra_funcs: dict[str, Any] | None = None,
) -> pd.Series:
    """计算 Python 表达式因子。

    Args:
        expression: Python 表达式字符串（如 "close / close.shift(20) - 1"）
        df: OHLCV 数据
        extra_funcs: 额外函数

    Returns:
        因子值序列
    """
    local_vars = build_context(df, extra_funcs)

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"表达式语法错误: {expression}, 错误: {e}")

    _validate_ast(tree)

    try:
        code = compile(tree, "<expression>", "eval")
        restricted_globals = {"__builtins__": {}}
        restricted_globals.update(local_vars)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = eval(code, restricted_globals, local_vars)

        if isinstance(result, tuple):
            result = result[0]
        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        if isinstance(result, (int, float, np.number)):
            result = pd.Series([float(result)] * len(df), index=df.index)
        elif not isinstance(result, pd.Series):
            result = pd.Series(result)

        result = result.replace([np.inf, -np.inf], np.nan)
        result = result.clip(lower=-1e15, upper=1e15)

        return result

    except NameError as e:
        logger.error(f"表达式引用了不存在的列或变量: {expression}, 错误: {e}")
        raise
    except Exception as e:
        logger.error(f"表达式计算失败: {expression}, 错误: {e}")
        raise


def evaluate_formula(
    formula: str,
    df: pd.DataFrame,
    extra_funcs: dict[str, Any] | None = None,
) -> pd.Series:
    """计算 MyLanguage 公式因子。

    MyLanguage 公式先翻译为 Python 表达式，再用 evaluate_expression 求值。

    Args:
        formula: MyLanguage 公式字符串（如 "SMA(CLOSE, 5)"）
        df: OHLCV 数据
        extra_funcs: 额外函数

    Returns:
        因子值序列
    """
    from .lexer import tokenize as _tokenize
    from .parser import parse as _parse

    tokens = _tokenize(formula)
    ast_node = _parse(tokens)
    python_expr = ast_node.to_python()
    return evaluate_expression(python_expr, df, extra_funcs)

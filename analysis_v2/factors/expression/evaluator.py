"""统一表达式求值器 — 支持 Python 语法和 MyLanguage 语法两种前端。

提供:
  - build_context / evaluate_expression / evaluate_formula (单票 DataFrame, 黑名单)
  - is_safe / evaluate_panel_expression (MultiIndex Panel, 白名单)
"""

from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np
import pandas as pd

from .functions import EXPRESSION_FUNCS

try:
    from analysis_v2.factor_batch._cross_sectional_kernels import (
        cs_rank,
        cs_winsorize,
        cs_zscore,
    )
    from analysis_v2.factor_batch._group_rolling import (
        pct_change,
        rolling_corr,
        rolling_cov,
        rolling_ewm,
        rolling_mean,
        rolling_rank,
        rolling_slope,
        rolling_std,
        rolling_sum,
        shift,
    )
    _OPS_AVAILABLE = True
except ImportError:
    _OPS_AVAILABLE = False

logger = logging.getLogger(__name__)

_RESERVED = {
    "context", "df", "np", "result", "self",
    "eval", "exec", "compile", "globals", "locals",
}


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

    # Inject extra dataframe columns (for compound expressions referencing other factors)
    for col in df.columns:
        if col not in context and col not in _RESERVED:
            context[col] = df[col]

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


# ═══════════════════════════════════════════════════════════════════
# Panel 模式 — 白名单 AST 验证 + MultiIndex (date, symbol) 求值
# ═══════════════════════════════════════════════════════════════════

_PANEL_ALLOWED_NODES: set[type] = {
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
    ast.In,
    ast.NotIn,
    ast.And,
    ast.Or,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.Tuple,
    ast.List,
}
if hasattr(ast, "Index"):
    _PANEL_ALLOWED_NODES.add(ast.Index)


def is_safe(expr: str) -> bool:
    """白名单 AST 验证 — 适用于 MultiIndex panel 表达式。"""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _PANEL_ALLOWED_NODES:
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "np"
                ):
                    return False
            elif not isinstance(node.func, ast.Name):
                return False
    return True


def evaluate_panel_expression(
    expression: str,
    panel: pd.DataFrame,
    raw_columns: dict[str, pd.DataFrame] | None = None,
) -> pd.Series:
    """在 MultiIndex (date, symbol) panel 上安全计算表达式。

    当 raw_columns 为 None 时 = 原 eval_on_panel；
    当 raw_columns 不为 None 时 = 原 eval_on_extended_panel。
    """
    if not is_safe(expression):
        return pd.Series(np.nan, index=panel.index)

    safe_dict: dict = {c: panel[c] for c in panel.columns}
    if raw_columns:
        for col_name, col_df in raw_columns.items():
            if isinstance(col_df, pd.DataFrame):
                safe_dict[col_name] = col_df.reindex(
                    index=panel.index, columns=panel.columns
                )

    safe_dict.update({
        "abs": np.abs,
        "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(np.clip(x, a_min=0)),
        "rank": lambda x: x.rank(axis=0, pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        "ema": lambda x, w: x.ewm(span=w, min_periods=max(1, w // 2)).mean(),
        "std": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).std(),
        "mean": lambda x, w: x.rolling(w, min_periods=max(1, w // 2)).mean(),
    })

    try:
        result = eval(expression, {"__builtins__": {}}, safe_dict)
        if isinstance(result, pd.DataFrame):
            result = result.stack()
            result.index.names = ["date", "symbol"]
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=panel.index)
        return result.replace([np.inf, -np.inf], np.nan)
    except Exception:
        return pd.Series(np.nan, index=panel.index)


# ═══════════════════════════════════════════════════════════════
# 统一 compile() — 合并现有 4 条求值路径
# ═══════════════════════════════════════════════════════════════


def _group_labels(s: pd.Series | pd.DataFrame) -> np.ndarray:
    """从 MultiIndex (date, symbol) 中提取 symbol 分组标签。"""
    if isinstance(s.index, pd.MultiIndex):
        cats, _ = pd.factorize(s.index.get_level_values("symbol"), sort=True)
        return cats.astype(np.int64)
    return np.zeros(len(s), dtype=np.int64)


_builtin_compile = compile


def compile_expr(expression: str, functions: dict | None = None) -> callable:
    """编译表达式为可复用的 panel 求值函数。

    Args:
        expression: Python 字符串表达式（如 "rank(close / sma(close, 20))"）
        functions: 可选的额外函数字典

    Returns:
        fn(panel: pd.DataFrame) -> pd.Series

    内置函数映射:
      sma / mean → ts.mean       rank → cs_rank
      ema        → ts.ewm_mean   zscore → cs_zscore
      std        → ts.std        winsorize → cs_winsorize
      sum        → ts.sum
      corr(a,b,w) → ts.corr
      slope(x,w)  → ts.slope
      pct_change  → ts.pct_change
      shift       → ts.shift

    使用:
        fn = compile_expr("rank(close / sma(close, 20))")
        result = fn(panel)
    """
    if not _OPS_AVAILABLE:
        raise ImportError("factor_batch ops 不可用")

    if not is_safe(expression):
        raise ValueError(f"表达式包含不安全的操作: {expression}")

    tree = ast.parse(expression, mode="eval")

    def _eval(panel: pd.DataFrame) -> pd.Series:
        gl = _group_labels(panel)
        safe_dict: dict = {c: panel[c] for c in panel.columns}
        safe_dict.update({
            "abs": np.abs,
            "log": lambda x: np.log(np.abs(np.asarray(x, dtype=float)).clip(min=1e-12)),
            "sqrt": lambda x: np.sqrt(np.clip(np.asarray(x, dtype=float), a_min=0)),
            "clip": lambda x, lo, hi: np.clip(np.asarray(x, dtype=float), lo, hi),
            "sign": np.sign,
            "where": np.where,
            "rank": lambda x: cs_rank(x) if isinstance(x, pd.Series) else pd.Series(x).rank(pct=True).values,
            "zscore": lambda x: cs_zscore(x) if isinstance(x, pd.Series) else (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12),
            "winsorize": lambda x, n=3.0: cs_winsorize(x, n) if isinstance(x, pd.Series) else x,
            "sma": lambda x, w: rolling_mean(x, gl, w),
            "mean": lambda x, w: rolling_mean(x, gl, w),
            "ema": lambda x, w: rolling_ewm(x, gl, w),
            "std": lambda x, w: rolling_std(x, gl, w),
            "sum": lambda x, w: rolling_sum(x, gl, w),
            "ts_rank": lambda x, w: rolling_rank(x, gl, w),
            "corr": lambda a, b, w: rolling_corr(a, b, gl, w),
            "cov": lambda a, b, w: rolling_cov(a, b, gl, w),
            "slope": lambda x, w: rolling_slope(x, gl, w),
            "pct_change": lambda x, p=1: pct_change(x, gl, p),
            "shift": lambda x, p=1: shift(x, gl, p),
        })
        if functions:
            safe_dict.update(functions)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = eval(_builtin_compile(tree, "<expr>", "eval"), {"__builtins__": {}}, safe_dict)
        if isinstance(result, pd.DataFrame):
            result = result.stack()
            result.index.names = ["date", "symbol"]
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=panel.index)
        return result.replace([np.inf, -np.inf], np.nan)

    return _eval

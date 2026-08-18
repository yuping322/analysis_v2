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

from .functions import (
    BARSLAST,
    BARSLASTCOUNT,
    COUNT,
    CROSS,
    DOWN,
    EVERY,
    EXIST,
    EXPRESSION_FUNCS,
    SLOPE,
    UP,
    ts_argmax,
    ts_argmin,
    ts_rank,
)
from .panel_phase2 import (
    panel_apply_per_column,
    panel_bucket,
    panel_group_neutralize,
    panel_group_rank,
    panel_group_vector_neut,
    panel_group_zscore,
    panel_normalize,
    panel_pasteurize,
    panel_trade_when,
    panel_ts_regression,
    panel_vec_avg,
    panel_vec_max,
    panel_vec_min,
    panel_vec_sum,
    panel_vector_neut,
)
from .phase2_ops import (
    days_from_last_change,
    humpdecay,
    last_diff_value,
    ts_backfill,
    ts_ir,
)

logger = logging.getLogger(__name__)

_RESERVED = {
    "context",
    "df",
    "np",
    "result",
    "self",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
}

_UNSAFE_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "file",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
    }
)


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
    # 部分数据源不提供 high/low，fallback 到 close
    _high = df["high"] if "high" in df.columns else df["close"]
    _low = df["low"] if "low" in df.columns else df["close"]

    context: dict[str, Any] = {
        "df": df,
        "open": df.get("open", df["close"]),
        "high": _high,
        "low": _low,
        "close": df["close"],
        "volume": df.get("volume", pd.Series(np.nan, index=df.index)),
        "O": df.get("open", df["close"]),
        "H": _high,
        "L": _low,
        "C": df["close"],
        "V": df.get("volume", pd.Series(np.nan, index=df.index)),
        "OPEN": df.get("open", df["close"]),
        "HIGH": _high,
        "LOW": _low,
        "CLOSE": df["close"],
        "VOLUME": df.get("volume", pd.Series(np.nan, index=df.index)),
        "np": _safe_np,
        "np_log": np.log,
        "np_sqrt": np.sqrt,
        "np_abs": np.abs,
        "np_power": np.power,
        "np_maximum": np.maximum,
        "np_minimum": np.minimum,
        "np_exp": np.exp,
        "np_sign": np.sign,
        "log": _safe_np.log,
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

    # QuantGPT 风格特殊变量
    if "amount" in df.columns and "volume" in df.columns:
        vwap = df["amount"] / df["volume"].replace(0, np.nan)
    else:
        vwap = df["close"]
    if "market_cap" in df.columns:
        cap = df["market_cap"]
    elif "total_shares" in df.columns:
        cap = df["close"] * df["total_shares"]
    else:
        cap = df["close"] * 1.0
    idx = df.index
    if hasattr(idx, "day"):
        day_vals = idx.day
        weekday_vals = idx.weekday
        month_vals = idx.month
    else:
        day_vals = weekday_vals = 0
        month_vals = 1
    context.update(
        {
            "vwap": vwap,
            "VWAP": vwap,
            "returns": df["close"].pct_change(),
            "RETURNS": df["close"].pct_change(),
            "cap": cap,
            "CAP": cap,
            "day": pd.Series(day_vals, index=df.index, dtype=float),
            "DAY": pd.Series(day_vals, index=df.index, dtype=float),
            "weekday": pd.Series(weekday_vals, index=df.index, dtype=float),
            "WEEKDAY": pd.Series(weekday_vals, index=df.index, dtype=float),
            "month": pd.Series(month_vals, index=df.index, dtype=float),
            "MONTH": pd.Series(month_vals, index=df.index, dtype=float),
        }
    )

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

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _UNSAFE_FUNC_NAMES:
                raise ValueError(f"表达式包含不安全的函数调用: {node.func.id}()")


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

        if isinstance(result, pd.Series) and len(result) == len(df):
            result.index = df.index

        result = result.replace([np.inf, -np.inf], np.nan)
        return result.clip(lower=-1e15, upper=1e15)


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
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Call,
    ast.Attribute,
    ast.BitAnd,
    ast.BitOr,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.Tuple,
    ast.List,
}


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
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "np"
                ):
                    return False
            elif isinstance(node.func, ast.Name):
                if node.func.id in _UNSAFE_FUNC_NAMES:
                    return False
            else:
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

    def _panel_roll_min(w: int) -> int:
        if w <= 2:
            return w
        return max(2, w // 2)

    def _sanitize_panel(x: pd.DataFrame) -> pd.DataFrame:
        return x.replace([np.inf, -np.inf], np.nan)

    def _panel_zscore(x: pd.DataFrame) -> pd.DataFrame:
        sx = _sanitize_panel(x)
        return (sx - sx.mean()) / (sx.std() + 1e-12)

    def _panel_decay_linear(x: pd.DataFrame, w: int) -> pd.DataFrame:
        def _decay(arr: np.ndarray) -> float:
            n = len(arr)
            if n == 0:
                return np.nan
            weights = np.arange(1, n + 1, dtype=float)
            return float(np.dot(arr, weights) / weights.sum())

        return x.rolling(w, min_periods=1).apply(_decay, raw=True)

    def _panel_ts_corr(x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
        y = y.reindex(index=x.index, columns=x.columns)
        out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
        for col in x.columns:
            if col in y.columns:
                out[col] = x[col].rolling(w, min_periods=1).corr(y[col])
        return out

    def _panel_ts_cov(x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
        y = y.reindex(index=x.index, columns=x.columns)
        out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
        for col in x.columns:
            if col in y.columns:
                out[col] = x[col].rolling(w, min_periods=1).cov(y[col])
        return out

    def _panel_where(
        cond: pd.DataFrame,
        true_val: pd.DataFrame,
        false_val: pd.DataFrame | float = 0.0,
    ) -> pd.DataFrame:
        if isinstance(cond, pd.Series):
            return true_val.where(cond.astype(bool), false_val)
        if isinstance(false_val, (int, float)):
            false_val = pd.DataFrame(false_val, index=cond.index, columns=cond.columns)
        if isinstance(true_val, pd.DataFrame):
            true_val = true_val.reindex(index=cond.index, columns=cond.columns)
            false_val = false_val.reindex(index=cond.index, columns=cond.columns)
        return true_val.where(cond.astype(bool), false_val)

    def _panel_cross(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        """Panel cross signal: true when x crosses above y."""
        y = y.reindex(index=x.index, columns=x.columns)
        out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
        for col in x.columns:
            if col in y.columns:
                out[col] = CROSS(x[col], y[col])
        return out

    safe_dict.update(
        {
            "abs": np.abs,
            "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "rank": lambda x: _sanitize_panel(x).rank(axis=0, pct=True),
            "zscore": _panel_zscore,
            "sma": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).mean(),
            "ema": lambda x, w: x.ewm(span=w, min_periods=_panel_roll_min(w)).mean(),
            "std": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).std(),
            "mean": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).mean(),
            "ts_mean": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).mean(),
            "ts_std": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).std(),
            "ts_sum": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).sum(),
            "ts_min": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).min(),
            "ts_max": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).max(),
            "ts_delta": lambda x, w: x - x.shift(w),
            "ts_shift": lambda x, w: x.shift(w),
            "decay_linear": _panel_decay_linear,
            "ts_zscore": lambda x, w: (
                (x - x.rolling(w, min_periods=1).mean())
                / (x.rolling(w, min_periods=1).std() + 1e-10)
            ),
            "exp": lambda x: np.exp(x.clip(-500, 500)),
            "sign": np.sign,
            "tanh": np.tanh,
            "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x.clip(-500, 500))),
            "scale": lambda x: (x - x.min()) / (x.max() - x.min() + 1e-10),
            "negate": lambda x: -x,
            "sign_power": lambda x, p: np.sign(x) * (np.abs(x) ** p),
            "clip": lambda x, lo, hi: x.clip(lower=lo, upper=hi),
            "boll_upper": lambda x, w, n=2: (
                x.rolling(w, min_periods=1).mean()
                + n * x.rolling(w, min_periods=1).std()
            ),
            "boll_lower": lambda x, w, n=2: (
                x.rolling(w, min_periods=1).mean()
                - n * x.rolling(w, min_periods=1).std()
            ),
            "boll_mid": lambda x, w: x.rolling(w, min_periods=1).mean(),
            "ts_product": lambda x, w: x.rolling(w, min_periods=1).apply(
                np.prod, raw=True
            ),
            "ts_av_diff": lambda x, w: x - x.rolling(w, min_periods=1).mean(),
            "adv": lambda x, w: x.rolling(w, min_periods=1).mean(),
            "where": _panel_where,
            "ts_corr": _panel_ts_corr,
            "ts_cov": _panel_ts_cov,
            "trade_when": panel_trade_when,
            "ts_skewness": lambda x, w: x.rolling(w, min_periods=max(2, w // 2)).skew(),
            "ts_kurtosis": lambda x, w: x.rolling(w, min_periods=max(4, w // 2)).kurt(),
            "ts_ir": lambda x, w: panel_apply_per_column(ts_ir, x, w),
            "ts_backfill": lambda x, w: panel_apply_per_column(ts_backfill, x, w),
            "ts_regression": panel_ts_regression,
            "vector_neut": panel_vector_neut,
            "vec_avg": panel_vec_avg,
            "vec_sum": panel_vec_sum,
            "vec_min": panel_vec_min,
            "vec_max": panel_vec_max,
            "group_vector_neut": panel_group_vector_neut,
            "normalize": lambda x: panel_normalize(panel),
            "pasteurize": lambda x: panel_pasteurize(panel),
            "bucket": lambda x, n: panel_bucket(panel, n),
            "days_from_last_change": lambda x: (
                panel_apply_per_column(days_from_last_change, x)
                if isinstance(x, pd.DataFrame)
                else days_from_last_change(x)
            ),
            "last_diff_value": lambda x, w: panel_apply_per_column(
                last_diff_value, x, w
            ),
            "humpdecay": lambda x, h=0.01: panel_apply_per_column(humpdecay, x, h),
            "quantile": lambda x, q, w: x.rolling(int(w), min_periods=1).quantile(
                float(q)
            ),
            "group_rank": panel_group_rank,
            "group_zscore": panel_group_zscore,
            "group_neutralize": panel_group_neutralize,
            "indneutralize": panel_group_neutralize,
            # QuantGPT 兼容
            "skew": lambda x, w: x.rolling(w, min_periods=max(2, w // 2)).skew(),
            "autocorr": lambda x, w: x.rolling(w, min_periods=max(3, w // 2)).apply(
                lambda col: col.autocorr() if len(col.dropna()) > 3 else np.nan,
                raw=False,
            ),
            "ts_quantile": lambda x, w, q: x.rolling(
                window=int(w), min_periods=1
            ).quantile(float(q)),
            # ═══ Categories 12-14: new DSL functions (2026-07-02) ═══
            # 12. Crossover & breakout detection
            "cross": _panel_cross,
            "ts_argmax": lambda x, w: panel_apply_per_column(ts_argmax, x, w),
            "ts_argmin": lambda x, w: panel_apply_per_column(ts_argmin, x, w),
            "ts_rank": lambda x, w: panel_apply_per_column(ts_rank, x, w),
            # 13. Signal persistence & state duration
            "barslast": lambda x: panel_apply_per_column(BARSLAST, x),
            "barslastcount": lambda x: panel_apply_per_column(BARSLASTCOUNT, x),
            "every": lambda x, n: panel_apply_per_column(EVERY, x, n),
            "exist": lambda x, n: panel_apply_per_column(EXIST, x, n),
            "count": lambda x, n: panel_apply_per_column(COUNT, x, n),
            "up": lambda x, n: panel_apply_per_column(UP, x, n),
            "down": lambda x, n: panel_apply_per_column(DOWN, x, n),
            # 14. Trend slope & dynamic weighting
            "slope": lambda x, n: panel_apply_per_column(SLOPE, x, n),
            "between": lambda x, lo, hi: (x >= lo) & (x <= hi),
            # Binary helpers
            "max": lambda x, y: np.maximum(x, y),
            "min": lambda x, y: np.minimum(x, y),
            # Uppercase aliases for compatibility with MyLanguage syntax
            "SMA": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).mean(),
            "EMA": lambda x, w: x.ewm(span=w, min_periods=_panel_roll_min(w)).mean(),
            "SUM": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).sum(),
            "STD": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).std(),
            "HHV": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).max(),
            "LLV": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).min(),
            "AVE": lambda x, w: x.rolling(w, min_periods=_panel_roll_min(w)).mean(),
            "WHERE": _panel_where,
        }
    )

    def _panel_group_mean(
        x: pd.Series | pd.DataFrame, g: pd.Series | pd.DataFrame
    ) -> pd.Series | pd.DataFrame:
        """组内均值（按日期分组内）——同时支持 MultiIndex Series 与宽表。

        2026-08-13 修：原实现只写了宽表分支（`g.reindex(index=..., columns=...)`
        + `x.stack()`），但本函数在 `evaluate_panel_expression` 里实际收到的是
        `safe_dict` 里的 **MultiIndex Series**（`{c: panel[c] for c in
        panel.columns}`）。`Series.reindex(columns=)` 在 pandas 上是 TypeError，
        于是每次调用都抛异常，又被下面 `except Exception` 吞成全 NaN——
        `group_mean` 这个**文档化算子**（docs/design/expression_grammar.md）
        长期静默返回 NaN，没有任何日志。

        注意语义是"每个日期截面内、按 group 求均值"，与
        `phase2_ops.group_mean`（跨全部日期按 group 求均值）不同，不能直接替换。
        """
        if isinstance(x, pd.DataFrame):
            # 宽表（date×symbol）分支：保持原行为
            g_wide = g.reindex(index=x.index, columns=x.columns)
            # pandas 3.0 移除 stack(dropna=)；新实现默认保留 NaN，语义等价
            xs = x.stack()
            gs = g_wide.stack()
            return (
                xs.groupby([gs.index.get_level_values(0), gs])
                .transform("mean")
                .unstack()
            )

        # MultiIndex (date, symbol) Series 分支——实际走的就是这条
        xs = x
        gs = g.reindex(xs.index) if isinstance(g, pd.Series) else g
        return xs.groupby([xs.index.get_level_values(0), gs]).transform("mean")

    safe_dict["group_mean"] = _panel_group_mean

    def _panel_cs_std(x: pd.DataFrame) -> pd.Series:
        """Cross-sectional std across stocks, broadcast same value on each date (C1)."""
        cs = panel.std(axis=1)
        return pd.DataFrame(dict.fromkeys(panel.columns, cs), index=panel.index)

    def _panel_cs_skew(x: pd.DataFrame) -> pd.Series:
        """Cross-sectional skewness across stocks, broadcast same value on each date (C2)."""
        cs = panel.skew(axis=1)
        return pd.DataFrame(dict.fromkeys(panel.columns, cs), index=panel.index)

    def _panel_cs_quantile(x: pd.DataFrame, q: float) -> pd.Series:
        """Cross-sectional q-quantile across stocks, broadcast same value on each date (C3)."""
        cs = panel.quantile(float(q), axis=1)
        return pd.DataFrame(dict.fromkeys(panel.columns, cs), index=panel.index)

    safe_dict["cs_std"] = _panel_cs_std
    safe_dict["cs_skew"] = _panel_cs_skew
    safe_dict["cs_quantile"] = _panel_cs_quantile

    try:
        result = eval(expression, {"__builtins__": {}}, safe_dict)
        if isinstance(result, pd.DataFrame):
            result = result.stack()
            result.index.names = ["date", "symbol"]
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=panel.index)
        return result.replace([np.inf, -np.inf], np.nan)
    except Exception:
        # 不要静默：这个兜底曾经把 `group_mean` 的 TypeError 变成"全 NaN 的正常
        # 结果"，让一个文档化算子长期坏着没人发现。返回值保持不变（调用方依赖
        # NaN 语义），但至少留下痕迹。
        logger.warning("面板表达式求值失败，返回全 NaN: %s", expression, exc_info=True)
        return pd.Series(np.nan, index=panel.index)

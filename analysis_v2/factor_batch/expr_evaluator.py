"""表达式计算器 — 将因子表达式编译为 numba 内核调用链.

Usage:
    from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator

    evaluator = ExprEvaluator(panel_df)
    result = evaluator.evaluate("sma(close, 20) / ema(close, 10)")
    batch = evaluator.evaluate_batch(["expr1", "expr2"])
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.factor_batch._group_rolling import (
    _get_group_ids,
    rolling_mean,
    rolling_std,
    rolling_var,
    rolling_skew,
    rolling_kurt,
    rolling_min,
    rolling_max,
    rolling_ewm,
    rolling_sum,
    pct_change,
    shift,
    rolling_rank,
    rolling_rsi,
    rolling_macd,
    rolling_median,
)
from analysis_v2.factor_batch._cross_sectional_kernels import (
    _cross_sectional_rank,
    _cross_sectional_zscore,
    panel_to_matrix,
    matrix_to_panel,
)

logger = logging.getLogger(__name__)

_EPS = 1e-12


# ── Operator type constants ──


class OpType:
    ELEMENTWISE = "elementwise"
    TIME_SERIES = "time_series"
    CROSS_SECTIONAL = "cross_sec"
    COMPOSITE = "composite"


# ── Allowed AST nodes ──

_ALLOWED_NODES = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Not,
        ast.Invert,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Gt,
        ast.GtE,
        ast.Lt,
        ast.LtE,
        ast.Eq,
        ast.NotEq,
    }
)


def _safe_inv(x: np.ndarray) -> np.ndarray:
    return 1.0 / np.where(np.abs(x) < _EPS, _EPS, x)


# ── Operator registry ──

OPERATOR_MAP: dict[str, tuple[Callable, str, list[str]]] = {
    # Element-wise unary
    "log": (np.log, OpType.ELEMENTWISE, []),
    "sqrt": (np.sqrt, OpType.ELEMENTWISE, []),
    "abs": (np.abs, OpType.ELEMENTWISE, []),
    "sign": (np.sign, OpType.ELEMENTWISE, []),
    "neg": (np.negative, OpType.ELEMENTWISE, []),
    "inv": (_safe_inv, OpType.ELEMENTWISE, []),
    # Time-series rolling
    "sma": (rolling_mean, OpType.TIME_SERIES, ["window"]),
    "mean": (rolling_mean, OpType.TIME_SERIES, ["window"]),
    "ts_mean": (rolling_mean, OpType.TIME_SERIES, ["window"]),
    "ema": (rolling_ewm, OpType.TIME_SERIES, ["span"]),
    "std": (rolling_std, OpType.TIME_SERIES, ["window"]),
    "ts_std": (rolling_std, OpType.TIME_SERIES, ["window"]),
    "var": (rolling_var, OpType.TIME_SERIES, ["window"]),
    "ts_sum": (rolling_sum, OpType.TIME_SERIES, ["window"]),
    "skew": (rolling_skew, OpType.TIME_SERIES, ["window"]),
    "kurt": (rolling_kurt, OpType.TIME_SERIES, ["window"]),
    "min": (rolling_min, OpType.TIME_SERIES, ["window"]),
    "ts_min": (rolling_min, OpType.TIME_SERIES, ["window"]),
    "max": (rolling_max, OpType.TIME_SERIES, ["window"]),
    "ts_max": (rolling_max, OpType.TIME_SERIES, ["window"]),
    "rsi": (rolling_rsi, OpType.TIME_SERIES, ["window"]),
    "macd": (rolling_macd, OpType.TIME_SERIES, ["window"]),
    # momentum = x - shift(x): handled via pandas fallback in GA
    # roc = x / shift(x) - 1: handled via pandas fallback in GA
    # delta = x - shift(x): handled via pandas fallback in GA
    "rank_ts": (rolling_rank, OpType.TIME_SERIES, ["window"]),
    "median": (rolling_median, OpType.TIME_SERIES, ["window"]),
    # Cross-sectional (per date)
    "rank": (_cross_sectional_rank, OpType.CROSS_SECTIONAL, []),
    "zscore": (_cross_sectional_zscore, OpType.CROSS_SECTIONAL, []),
}

# Element-wise binary & unary operator functions

_ELEMENTWISE_BINARY: dict[type, Callable] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_ELEMENTWISE_UNARY: dict[type, Callable] = {
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: a,
    ast.Not: lambda a: ~a,
    ast.Invert: lambda a: ~a,
}


# ── ExprEvaluator ──


class ExprEvaluator:
    """为 mining GA 提供快速因子表达式求值.

    将表达式解析为 AST → 按类型分派到 numba kernel → 返回与 panel index 对齐的 Series.
    """

    def __init__(self, panel: pd.DataFrame):
        self.panel = panel
        self.index = panel.index
        self.columns: set[str] = set(panel.columns)

        self._ts_sorted = panel.sort_index(level=["symbol", "date"])
        self._ts_index = self._ts_sorted.index
        self._ts_symbol_gids, self._ts_ng = _get_group_ids(
            self._ts_index.get_level_values("symbol"),
        )

        self._cs_date_gids, self._cs_ng = _get_group_ids(
            self.index.get_level_values("date"),
        )

        self._symbols = self.index.get_level_values("symbol").unique()
        self._dates = self.index.get_level_values("date").unique().sort_values()

        # ts → original order positional mapping
        # ts_index is sorted by (symbol, date). self.index is (date, symbol).
        # Both have the same level names, so get_indexer matches by full tuple.
        self._ts_to_orig = self.index.get_indexer(self._ts_index)
        if np.any(self._ts_to_orig == -1):
            raise ValueError(
                "Index mismatch: some entries in _ts_index not found in self.index"
            )
        self._orig_to_ts = np.argsort(self._ts_to_orig)

    # ── Public API ──

    def evaluate(self, expr: str) -> pd.Series | None:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            return None
        if not self._validate(tree):
            return None
        try:
            result = self._eval_node(tree.body)
            if isinstance(result, pd.Series):
                return result.replace([np.inf, -np.inf], np.nan)
            if isinstance(result, (int, float, np.number)):
                return pd.Series(float(result), index=self.index)
            return None
        except Exception:
            logger.debug("Expr evaluation failed: %s", expr, exc_info=True)
            return None

    def evaluate_batch(self, exprs: list[str]) -> list[pd.Series | None]:
        return [self.evaluate(e) for e in exprs]

    # ── AST validation ──

    @staticmethod
    def _validate(tree: ast.AST) -> bool:
        for node in ast.walk(tree):
            if type(node) not in _ALLOWED_NODES:
                return False
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
                return False
        return True

    # ── AST evaluation ──

    def _eval_node(self, node: ast.AST) -> pd.Series | np.ndarray | float | int:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self._eval_name(node.id)
        if isinstance(node, ast.UnaryOp):
            return self._eval_unary(node)
        if isinstance(node, ast.BinOp):
            return self._eval_binary(node)
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        _msg = f"Unsupported node: {type(node).__name__}"
        raise ValueError(_msg)

    def _eval_name(self, name: str) -> pd.Series | float:
        if name == "nan":
            return np.nan
        if name not in self.columns:
            _msg = f"Unknown column: {name}"
            raise ValueError(_msg)
        return self.panel[name].astype(np.float64)

    def _eval_unary(self, node: ast.UnaryOp) -> pd.Series | float:
        op_fn = _ELEMENTWISE_UNARY.get(type(node.op))
        if op_fn is None:
            _msg = f"Unsupported unary op: {type(node.op).__name__}"
            raise ValueError(_msg)
        operand = self._eval_node(node.operand)
        if isinstance(operand, (int, float, np.number)):
            return float(op_fn(operand))
        return op_fn(operand)

    def _eval_binary(self, node: ast.BinOp) -> pd.Series | float:
        op_fn = _ELEMENTWISE_BINARY.get(type(node.op))
        if op_fn is None:
            _msg = f"Unsupported binary op: {type(node.op).__name__}"
            raise ValueError(_msg)
        left = self._eval_node(node.left)
        right = self._eval_node(node.right)
        return self._apply_binary(op_fn, left, right)

    @staticmethod
    def _apply_binary(
        op_fn: Callable,
        left: Any,
        right: Any,
    ) -> pd.Series | float:
        if isinstance(left, pd.Series) and isinstance(right, pd.Series):
            result = op_fn(left.values, right.values)
            idx = left.index
        elif isinstance(left, pd.Series):
            result = op_fn(left.values, right)
            idx = left.index
        elif isinstance(right, pd.Series):
            result = op_fn(left, right.values)
            idx = right.index
        else:
            return float(op_fn(float(left), float(right)))
        return pd.Series(np.asarray(result, dtype=np.float64), index=idx)

    def _eval_call(self, node: ast.Call) -> pd.Series:
        func_name = node.func.id
        if func_name not in OPERATOR_MAP:
            _msg = f"Unknown operator: {func_name}"
            raise ValueError(_msg)

        kernel, op_type, param_names = OPERATOR_MAP[func_name]
        if not node.args:
            _msg = f"Operator '{func_name}' requires at least one argument"
            raise ValueError(_msg)

        arg = self._eval_node(node.args[0])
        if not isinstance(arg, pd.Series):
            _msg = f"First argument to '{func_name}' must be a column or expression"
            raise ValueError(_msg)

        params = {}
        for i, a in enumerate(node.args[1:]):
            if i < len(param_names):
                params[param_names[i]] = self._eval_node(a)
        for kw in node.keywords:
            params[kw.arg] = self._eval_node(kw.value)

        if op_type == OpType.TIME_SERIES and "window" in params:
            if "min_periods" not in params:
                params["min_periods"] = params["window"]

        if op_type == OpType.ELEMENTWISE:
            return self._apply_elementwise(kernel, arg, **params)
        if op_type == OpType.TIME_SERIES:
            return self._apply_timeseries(kernel, arg, **params)
        if op_type == OpType.CROSS_SECTIONAL:
            return self._apply_cross_sectional(kernel, arg, **params)

        _msg = f"Unknown operator type: {op_type}"
        raise ValueError(_msg)

    # ── Operator dispatch ──

    @staticmethod
    def _apply_elementwise(
        kernel: Callable,
        arg: pd.Series,
        **params: Any,
    ) -> pd.Series:
        if params:
            result = kernel(arg.values, **params)
        else:
            result = kernel(arg.values)
        return pd.Series(np.asarray(result, dtype=np.float64), index=arg.index)

    def _apply_timeseries(
        self,
        kernel: Callable,
        arg: pd.Series,
        **params: Any,
    ) -> pd.Series:
        ts_values = arg.values[self._ts_to_orig]
        symbol_labels = self._ts_index.get_level_values("symbol")
        result_arr = kernel(ts_values, symbol_labels, **params)
        if isinstance(result_arr, pd.Series):
            result_arr = result_arr.values
        orig_values = result_arr[self._orig_to_ts]
        return pd.Series(orig_values, index=self.index)

    def _apply_cross_sectional(
        self,
        kernel: Callable,
        arg: pd.Series,
        **params: Any,
    ) -> pd.Series:
        matrix, symbols, dates = panel_to_matrix(arg)
        if params:
            result_matrix = kernel(matrix, **params)
        else:
            result_matrix = kernel(matrix)
        return matrix_to_panel(result_matrix, symbols, dates)

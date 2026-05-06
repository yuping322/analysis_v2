"""Compound expression factor — expressions that reference other registered factors.

Extends ExpressionFactor by resolving variable references to other factors
and injecting their computed values into the evaluation context.

This enables the factors → mining → evaluation → factors feedback loop:
GA-discovered compound expressions like ``(market_cap / amount_ma_5)`` can be
registered as first-class factors in FactorRegistry and participate in all
downstream workflows (batch compute, signals, backtesting).
"""
from __future__ import annotations

import ast
import logging
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT
from .base import ExpressionFactor, FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── Builtin / known names ────────────────────────────────────────────────

_BUILTIN_NAMES: set[str] = {
    "df", "open", "high", "low", "close", "volume", "O", "H", "L", "C", "V",
    "np",
    "np_log", "np_sqrt", "np_abs", "np_power", "np_maximum", "np_minimum",
    "np_exp", "np_sign", "np_clip", "np_mean", "np_std", "np_sum", "np_prod",
    "np_where", "np_nan", "np_inf", "np_isnan", "np_isinf", "np_pi",
    "int", "float", "bool", "str", "list", "tuple", "dict", "set",
    "len", "range", "abs", "min", "max", "sum", "any", "all", "round", "pow",
}

_EXTRA_BUILTINS: dict[str, Any] = {
    # Safe versions matching GA's behavior: handle negative & zero inputs
    "log": lambda x: np.log(np.abs(x).replace(0, np.nan).clip(lower=1e-12)),
    "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
    "abs": np.abs,
    "exp": np.exp,
    "sign": np.sign,
}

# ── Derived-column pattern resolution ────────────────────────────────────

_ROLLING_MAP: dict[str, str] = {
    "ma": "SMA",
    "sma": "SMA",
    "ema": "EMA",
    "std": "STD",
    "max": "HHV",
    "min": "LLV",
    "sum": "SUM",
}

_DERIVED_RE = re.compile(r"^(.+)_([a-z]+)_(\d+)$")


def _try_derive_from_df(name: str, df: pd.DataFrame) -> pd.Series | None:
    """Pattern ``{base_column}_{func}_{window}`` → e.g. ``amount_ma_5`` → SMA(amount,5)."""
    m = _DERIVED_RE.match(name)
    if not m:
        return None
    base, func_key, win_str = m.groups()
    expr_func_name = _ROLLING_MAP.get(func_key)
    if expr_func_name is None:
        return None
    expr_func = ExpressionFactor._expression_funcs.get(expr_func_name)
    if expr_func is None or base not in df.columns:
        return None
    try:
        r = expr_func(df[base], int(win_str))
        return r if isinstance(r, pd.Series) else None
    except Exception:
        return None


# ── Variable extraction ──────────────────────────────────────────────────


def extract_variable_names(expression: str) -> set[str]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
    return names


def _all_builtins() -> set[str]:
    from .expression.functions import EXPRESSION_FUNCS
    return _BUILTIN_NAMES | set(_EXTRA_BUILTINS) | set(EXPRESSION_FUNCS.keys())


def resolve_dependencies(expression: str) -> list[str]:
    builtins = _all_builtins()
    deps: list[str] = []
    for name in extract_variable_names(expression):
        if name in builtins:
            continue
        try:
            FactorRegistry.get(name)
            deps.append(name)
        except ValueError:
            continue
    return sorted(deps)


# ── CompoundExpressionFactor ─────────────────────────────────────────────


class CompoundExpressionFactor(ExpressionFactor):
    """Expression factor that can reference other registered factors.

    Resolves variable references through multiple strategies:
    1. Registered :class:`FactorRegistry` factors (e.g. ``market_cap``)
    2. DataFrame columns beyond OHLCV (e.g. ``amount``)
    3. Derived columns via pattern matching (e.g. ``amount_ma_5`` → SMA(amount,5))
    4. Factor sub-columns (e.g. ``kdj_k`` → kdj factor → output column)

    Example expressions::

        market_cap / amount_ma_5           # factor + derived column
        log(bias_10) / amount_ma_5         # numpy func + factor + derived
        kdj_k - bias_10                    # sub-column + factor
        close / close.shift(20) - 1        # standard expression (no deps)
    """

    category = "compound"
    error_policy = "tolerant"

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "compound",
        dependencies: Optional[list[str]] = None,
    ):
        super().__init__(name, expression, description, category=category)
        self.dependencies = (
            dependencies if dependencies is not None else resolve_dependencies(expression)
        )
        self._init_ref_resolution(expression)

    def _init_ref_resolution(self, expression: str) -> None:
        """Pre-compute variable categories for fast runtime resolution."""
        builtins = _all_builtins()
        all_vars = extract_variable_names(expression)

        self._known_refs: list[str] = [v for v in all_vars if v in builtins]
        self._derived_refs: list[str] = []
        self._subcol_candidates: dict[str, list[str]] = {}

        for v in all_vars:
            if v in builtins or v in self.dependencies:
                continue
            # 1. Check if it looks like a derived column (e.g. amount_ma_5)
            if _DERIVED_RE.match(v):
                self._derived_refs.append(v)
                continue
            # 2. Check if it could be a sub-column of a registered factor
            candidates: list[str] = []
            for fname in FactorRegistry.list_factors():
                if v.startswith(fname + "_") and len(v) > len(fname) + 1:
                    candidates.append(fname)
            if candidates:
                self._subcol_candidates[v] = candidates
            else:
                self._derived_refs.append(v)

    # -- compute -----------------------------------------------------------

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: int = DEFAULT_COUNT,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=count + 50,
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)

        context = self._build_compound_context(symbol, end_date, df)

        try:
            tree = ast.parse(self.expression, mode="eval")
        except SyntaxError as e:
            raise ValueError(
                f"Expression syntax error: {self.expression}, error: {e}",
            )

        self._validate_ast(tree)
        code = compile(tree, "<expression>", "eval")
        restricted_globals: dict[str, Any] = {"__builtins__": {}}
        restricted_globals.update(context)

        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = eval(code, restricted_globals, context)
        except NameError as e:
            logger.error(
                "CompoundExpression '%s': unknown variable: %s",
                self.name, e,
            )
            raise
        except Exception as e:
            logger.error(
                "CompoundExpression '%s' eval failed: %s", self.name, e,
            )
            raise

        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float, np.number)):
            result = pd.Series([float(result)] * len(df), index=df.index)
        elif not isinstance(result, (pd.Series, np.ndarray)):
            result = pd.Series(result)

        result = result.replace([np.inf, -np.inf], np.nan)
        if isinstance(result, pd.Series):
            result = result.clip(lower=-1e15, upper=1e15)
        return result

    # -- context builder ---------------------------------------------------

    def _build_compound_context(
        self,
        symbol: str,
        end_date: Optional[str],
        df: pd.DataFrame,
    ) -> dict[str, Any]:
        context = super()._build_context(df)

        # 1. Extra numpy builtins
        for name, func in _EXTRA_BUILTINS.items():
            if name not in context:
                context[name] = func

        # 2. All numeric DataFrame columns
        for col in df.columns:
            if col not in context and np.issubdtype(df[col].dtype, np.number):
                context[col] = df[col]

        # 3. Registered factor dependencies
        for dep_name in self.dependencies:
            if dep_name in context:
                continue
            try:
                factor = FactorRegistry.get(dep_name)
                dep_result = factor.compute(symbol, end_date=end_date)

                if isinstance(dep_result, pd.Series) and len(dep_result) > 0:
                    context[dep_name] = dep_result.reindex(df.index)
                elif isinstance(dep_result, pd.DataFrame) and not dep_result.empty:
                    context[dep_name] = dep_result.iloc[:, 0].reindex(df.index)
                else:
                    logger.debug(
                        "Dependency '%s' for '%s' returned empty result",
                        dep_name, self.name,
                    )
            except Exception as exc:
                logger.debug(
                    "Failed to compute dependency '%s' for '%s': %s",
                    dep_name, self.name, exc,
                )

        # 4. Derived columns from pattern matching
        for ref in self._derived_refs:
            if ref in context:
                continue
            resolved = _try_derive_from_df(ref, df)
            if resolved is not None:
                context[ref] = resolved
            else:
                logger.debug(
                    "CompoundExpression '%s': cannot derive '%s', leaving NaN",
                    self.name, ref,
                )

        # 5. Factor sub-columns (e.g. kdj_k from kdj factor)
        for ref_name, fnames in self._subcol_candidates.items():
            if ref_name in context:
                continue
            for fname in fnames:
                try:
                    factor = FactorRegistry.get(fname)
                    result = factor.compute(symbol, end_date=end_date)
                    if (
                        isinstance(result, pd.DataFrame)
                        and not result.empty
                        and ref_name in result.columns
                    ):
                        context[ref_name] = result[ref_name].reindex(df.index)
                        break
                except Exception:
                    continue

        return context

    def compute_batch(
        self,
        symbols: list[str],
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        return super().compute_batch(symbols, end_date=end_date, **kwargs)

"""Compound expression factor — expressions that reference other registered factors.

Extends ExpressionFactor by resolving variable references to other factors
and injecting their computed values into the evaluation context.

This enables the factors → mining → evaluation → factors feedback loop:
GA-discovered compound expressions like ``(market_cap / amount_ma_5)`` can be
registered as first-class factors in FactorRegistry and participate in all
downstream workflows (batch compute, signals, backtesting).

已注册复合因子（见文件末尾 Registered compound factors 段）:
    - G_PER (aliases: G/PE, 成长估值比): 成长估值比 = 归母净利润增长率 / 市盈率
    - PB_ROE (aliases: PB-ROE, 估值盈利比): 估值盈利比 = ROE / 市净率
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT
from ..core.utils import safe_divide
from .base import ExpressionFactor, FactorBase, FactorRegistry
from .expression.evaluator import _validate_ast

logger = logging.getLogger(__name__)

# ── Builtin / known names ────────────────────────────────────────────────

_BUILTIN_NAMES: set[str] = {
    "df",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "O",
    "H",
    "L",
    "C",
    "V",
    "np",
    "np_log",
    "np_sqrt",
    "np_abs",
    "np_power",
    "np_maximum",
    "np_minimum",
    "np_exp",
    "np_sign",
    "np_clip",
    "np_mean",
    "np_std",
    "np_sum",
    "np_prod",
    "np_where",
    "np_nan",
    "np_inf",
    "np_isnan",
    "np_isinf",
    "np_pi",
    "int",
    "float",
    "bool",
    "str",
    "list",
    "tuple",
    "len",
    "range",
    "abs",
    "min",
    "max",
    "sum",
    "any",
    "all",
    "round",
    "pow",
}


def _get_expression_func(name: str) -> Any | None:
    """Look up an expression function by name (uppercase)."""
    return ExpressionFactor._expression_funcs.get(name.upper())


_EXTRA_BUILTINS: dict[str, Any] = {
    "log": lambda x: np.log(np.abs(x).replace(0, np.nan).clip(lower=1e-12)),
    "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
    "abs": np.abs,
    "exp": np.exp,
    "sign": np.sign,
    # GA rolling operator aliases (lowercase → uppercase expression funcs)
    "sma": lambda s, w=None: _get_expression_func("SMA")(s, w or 20),
    "ema": lambda s, w=None: _get_expression_func("EMA")(s, w or 20),
    "std": lambda s, w=None: _get_expression_func("STD")(s, w or 20),
    "rank": lambda x: x.rank(pct=True),
    "zscore": lambda x: (x - x.mean(skipna=False)) / (x.std() + 1e-12),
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
_INDICATOR_RE = re.compile(r"^([a-z]+)_(\d+)$")
_ADV_RE = re.compile(r"^adv(\d+)$", re.IGNORECASE)


def _try_derive_from_df(name: str, df: pd.DataFrame) -> pd.Series | None:
    """Pattern ``{base_column}_{func}_{window}`` → e.g. ``amount_ma_5`` → SMA(amount,5)."""
    m = _DERIVED_RE.match(name)
    if not m:
        return None
    base, func_key, win_str = m.groups()
    expr_func_name = _ROLLING_MAP.get(func_key)
    if expr_func_name is None:
        return None
    expr_func = _get_expression_func(expr_func_name)
    if expr_func is None or base not in df.columns:
        return None
    try:
        r = expr_func(df[base], int(win_str))
        return r if isinstance(r, pd.Series) else None
    except Exception:
        return None


def _try_adv_pattern(name: str, df: pd.DataFrame) -> pd.Series | None:
    """Pattern ``adv{N}`` → ADV(volume, N), e.g. adv20."""
    m = _ADV_RE.match(name)
    if not m:
        return None
    adv_func = _get_expression_func("ADV")
    if adv_func is None or "volume" not in df.columns:
        return None
    try:
        r = adv_func(df["volume"], int(m.group(1)))
        return r if isinstance(r, pd.Series) else None
    except Exception:
        return None


def _try_derive_indicator(name: str, df: pd.DataFrame) -> pd.Series | None:
    """Pattern ``{indicator}_{window}`` → e.g. ``cci_160`` → CCI(high,low,close,160).

    Tries ``INDICATOR(close, window)`` first; if that fails (wrong arity),
    tries ``INDICATOR(high, low, close, window)``.
    """
    m = _INDICATOR_RE.match(name)
    if not m:
        return None
    base, win_str = m.groups()
    window = int(win_str)
    func = _get_expression_func(base)
    if func is None:
        return None

    # Try single-arg signature first: INDICATOR(close, window)
    try:
        r = func(df["close"], window)
        if isinstance(r, pd.Series):
            return r
    except (TypeError, Exception):
        pass

    # Try multi-arg signature: INDICATOR(high, low, close, window)
    try:
        r = func(df["high"], df["low"], df["close"], window)
        if isinstance(r, pd.Series):
            return r
    except (TypeError, Exception):
        pass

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


def _check_dependency_cycles(name: str) -> None:
    """Check if a newly registered factor creates a circular dependency.

    Re-resolves variable references from every registered CompoundExpressionFactor
    (including the new one) so that textual cross-references are visible
    regardless of registration order.
    """
    builtins = _all_builtins()
    all_deps: dict[str, list[str]] = {}

    for fname in FactorRegistry.list_factors():
        try:
            factor = FactorRegistry.get(fname)
        except ValueError:
            continue
        if not isinstance(factor, CompoundExpressionFactor):
            continue
        vars_in_expr = extract_variable_names(factor.expression)
        deps = sorted(v for v in vars_in_expr if v not in builtins)
        all_deps[fname] = deps

    visited: set[str] = set()
    path: set[str] = set()

    def _visit(node: str) -> None:
        if node in path:
            raise ValueError(f"Circular dependency detected: '{node}'")
        if node in visited:
            return
        visited.add(node)
        path.add(node)
        for dep in all_deps.get(node, []):
            _visit(dep)
        path.discard(node)

    _visit(name)


def register_missing_dependency(name: str) -> bool:
    """Try to auto-register a dependency as an ExpressionFactor.

    Supports patterns like ``cci_160`` → ``CCI(high, low, close, 160)``.
    Returns True if registration succeeded.
    """
    m = _INDICATOR_RE.match(name)
    if not m:
        return False
    base, win_str = m.groups()
    window = int(win_str)
    func_name = base.upper()
    func = _get_expression_func(func_name)
    if func is None:
        return False

    # Determine expression string by arity hints
    import inspect

    try:
        sig = inspect.signature(func)
        n_params = sum(
            1 for p in sig.parameters.values() if p.default is inspect.Parameter.empty
        )
        if n_params >= 3:
            # Multi-arg: high, low, close, window
            expr = f"{func_name}(high, low, close, {window})"
        else:
            expr = f"{func_name}(close, {window})"
    except (ValueError, Exception):
        expr = f"{func_name}(close, {window})"

    try:
        FactorRegistry.register_expression(
            name=name,
            expression=expr,
            description="Auto-registered for champion dependency",
            category="technical",
        )
        logger.info("Auto-registered dependency '%s' → %s", name, expr)
        return True
    except Exception as exc:
        logger.debug("Failed to auto-register '%s': %s", name, exc)
        return False


# ── CompoundExpressionFactor ─────────────────────────────────────────────


class CompoundExpressionFactor(ExpressionFactor):
    """Expression factor that can reference other registered factors.

    Resolves variable references through multiple strategies:
    1. Registered :class:`FactorRegistry` factors (e.g. ``market_cap``)
    2. DataFrame columns beyond OHLCV (e.g. ``amount``)
    3. Derived columns via pattern matching (e.g. ``amount_ma_5`` → SMA(amount,5))
    4. Factor sub-columns (e.g. ``kdj_k`` → kdj factor → output column)
    5. GA rolling operator aliases (``sma``, ``ema``, ``std``, ``rank``, ``zscore``)
    6. Indicator+window patterns (e.g. ``cci_160`` → CCI(high,low,close,160))

    Example expressions::

        market_cap / amount_ma_5           # factor + derived column
        log(bias_10) / amount_ma_5         # numpy func + factor + derived
        kdj_k - bias_10                    # sub-column + factor
        sma(volatility_200, 20)            # GA rolling op + indicator pattern
        abs(cci_160)                       # builtin + indicator pattern
        close / close.shift(20) - 1        # standard expression (no deps)
    """

    category = "compound"
    name = "compound_expression"
    description = "复合表达式因子"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV） + 通过FactorRegistry引用其他已注册因子\n"
        "构造/计算方法：解析数学表达式字符串，提取变量引用，通过6种策略解析（注册因子/DataFrame列/衍生列模式/因子子列/GA滚动算子/指标+窗口模式），构建上下文字典后安全eval求值\n"
        "经济含义：将多个因子通过数学表达式组合为复合因子，实现因子挖掘和自动化组合\n"
        "符号处理/解读：取决于具体表达式，由用户自定义的数学运算决定\n"
        "缺失处理：依赖因子计算失败时对应变量为NaN，eval异常时返回空Series\n"
        "使用场景/局限：用于因子挖掘（GA搜索发现新因子）、因子表达式回测和自动化因子组合生成"
    )
    error_policy = "tolerant"

    def __init__(
        self,
        name: str,
        expression: str,
        description: str = "",
        category: str = "compound",
        dependencies: list[str] | None = None,
        detail: str = "",
    ):
        super().__init__(
            name, expression, description, category=category, detail=detail
        )
        self.dependencies = (
            dependencies
            if dependencies is not None
            else resolve_dependencies(expression)
        )
        self._init_ref_resolution(expression)
        self._compiled_code = compile(
            ast.parse(expression, mode="eval"), "<expression>", "eval"
        )

    def _init_ref_resolution(self, expression: str) -> None:
        """Pre-compute variable categories for fast runtime resolution."""
        builtins = _all_builtins()
        all_vars = extract_variable_names(expression)

        self._derived_refs: list[str] = []
        self._subcol_candidates: dict[str, list[str]] = {}

        for v in all_vars:
            if v in builtins or v in self.dependencies:
                continue
            # Check if it could be a sub-column of a registered factor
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
        end_date: str | None = None,
        count: int = DEFAULT_COUNT,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol,
            end_date=end_date,
            count=count + 50,
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)

        context = self._build_compound_context(symbol, end_date, df)

        try:
            tree = ast.parse(self.expression, mode="eval")
        except SyntaxError:
            return pd.Series(dtype=float)

        _validate_ast(tree)
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = eval(self._compiled_code, {"__builtins__": {}}, context)
        except (NameError, KeyError, TypeError, ZeroDivisionError) as e:
            logger.debug(
                "CompoundExpression '%s' eval failed (%s): %s",
                self.name,
                type(e).__name__,
                e,
            )
            return pd.Series(dtype=float)
        except Exception as e:
            logger.error(
                "CompoundExpression '%s' unexpected error: %s",
                self.name,
                e,
            )
            return pd.Series(dtype=float)

        if isinstance(result, pd.DataFrame):
            result = result.iloc[:, 0]
        elif isinstance(result, (int, float, np.number)):
            result = pd.Series([float(result)] * len(df), index=df.index)
        elif isinstance(result, np.ndarray):
            result = pd.Series(result, index=df.index)
        elif not isinstance(result, pd.Series):
            result = pd.Series(result)

        result = result.replace([np.inf, -np.inf], np.nan)
        if isinstance(result, pd.Series):
            result = result.clip(lower=-1e15, upper=1e15)
        return result

    # -- context builder ---------------------------------------------------

    def _build_compound_context(
        self,
        symbol: str,
        end_date: str | None,
        df: pd.DataFrame,
    ) -> dict[str, Any]:
        context = super()._build_context(df)

        # 1. Extra builtins (safe numpy funcs, GA rolling operators, etc.)
        for name, func in _EXTRA_BUILTINS.items():
            if name not in context:
                context[name] = func

        # 2. All numeric DataFrame columns
        for col in df.columns:
            if col not in context and np.issubdtype(df[col].dtype, np.number):
                context[col] = df[col]

        # 2b. Valuation columns (market_cap, pe_ratio, etc. — not in stock_daily)
        valuation_cols = [
            "market_cap",
            "circulating_market_cap",
            "pe_ratio",
            "pb_ratio",
            "ps_ratio",
            "pcf_ratio",
            "peg_ratio",
            "dv_ratio",
            "dv_ttm",
            "total_shares",
            "circulating_shares",
        ]
        try:
            val_df = self.data_source.get_valuation(symbol, end_date=end_date)
            if val_df is not None and not val_df.empty:
                for col in valuation_cols:
                    if (
                        col in val_df.columns
                        and col not in context
                        and np.issubdtype(val_df[col].dtype, np.number)
                    ):
                        context[col] = val_df[col].reindex(df.index)
        except Exception:
            logger.warning(
                "get_valuation failed for symbol=%s end_date=%s", symbol, end_date
            )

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
                        dep_name,
                        self.name,
                    )
            except Exception as exc:
                logger.debug(
                    "Failed to compute dependency '%s' for '%s': %s",
                    dep_name,
                    self.name,
                    exc,
                )

        # 4. Derived columns from pattern matching
        for ref in self._derived_refs:
            if ref in context:
                continue
            resolved = None
            # Try: {base}_{func}_{window} (e.g. amount_ma_5)
            if resolved is None:
                resolved = _try_derive_from_df(ref, df)
            # Try: {indicator}_{window} (e.g. cci_160)
            if resolved is None:
                resolved = _try_derive_indicator(ref, df)
            # Try: adv{N} (e.g. adv20)
            if resolved is None:
                resolved = _try_adv_pattern(ref, df)
            if resolved is not None:
                context[ref] = resolved
            else:
                logger.debug(
                    "CompoundExpression '%s': cannot resolve '%s', leaving NaN",
                    self.name,
                    ref,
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
        end_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        return super().compute_batch(symbols, end_date=end_date, **kwargs)


# ── Registered compound factors ──────────────────────────────────────────


@FactorRegistry.register("G_PER", aliases=["G_PER", "G/PE", "成长估值比"])
class GPERFactor(FactorBase):
    name = "G_PER"
    category = "compound"
    description = "成长估值比 G/PE = 归母净利润增长率 / 市盈率"
    detail = (
        "数据来源：通过 FactorRegistry 获取 np_parent_growth（归母净利润增长率）和 pe_ratio（市盈率）因子\n"
        "构造/计算方法：G/PE = np_parent_growth / pe_ratio，使用 safe_divide 防止除零\n"
        "经济含义：衡量每单位市盈率对应的盈利增长水平，数值越高表示成长性相对估值越有吸引力\n"
        "符号处理/解读：正值越高说明成长性相对估值越好；负值表示盈利同比下降\n"
        "缺失处理：任一依赖因子缺失或计算失败时返回空 Series\n"
        "使用场景/局限：结合成长与估值维度筛选，适用于成长-价值综合选股策略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        growth_factor = FactorRegistry.get("np_parent_growth")
        pe_factor = FactorRegistry.get("pe_ratio")
        if growth_factor is None or pe_factor is None:
            return pd.Series(dtype=float)

        g = growth_factor.compute(symbol, end_date=end_date, **kwargs)
        p = pe_factor.compute(symbol, end_date=end_date, **kwargs)

        common = g.index.intersection(p.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(g.loc[common], p.loc[common])
        result = result.replace([np.inf, -np.inf], np.nan)
        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        growth_factor = FactorRegistry.get("np_parent_growth")
        pe_factor = FactorRegistry.get("pe_ratio")
        if growth_factor is None or pe_factor is None:
            return pd.DataFrame()

        g_df = growth_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        p_df = pe_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )

        common_cols = g_df.columns.intersection(p_df.columns)
        if len(common_cols) == 0:
            return pd.DataFrame()

        result = safe_divide(g_df[common_cols], p_df[common_cols])
        result = result.replace([np.inf, -np.inf], np.nan)
        if start_date is not None:
            # start_date may arrive as array when pipeline vectorizes calls
            if isinstance(start_date, (pd.Series, np.ndarray)):
                start_date = str(start_date[0]) if len(start_date) > 0 else None
            elif isinstance(start_date, list):
                start_date = str(start_date[0]) if start_date else None
            else:
                start_date = str(start_date)
            if start_date:
                result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


@FactorRegistry.register("PB_ROE", aliases=["PB_ROE", "PB-ROE", "估值盈利比"])
class PBRoeFactor(FactorBase):
    name = "PB_ROE"
    category = "compound"
    description = "估值盈利比 PB-ROE = 市净率 / 净资产收益率TTM"
    detail = (
        "数据来源：通过 FactorRegistry 获取 pb_ratio（市净率）和 roe_ttm（净资产收益率TTM）因子\n"
        "构造/计算方法：PB-ROE = pb_ratio / roe_ttm，使用 safe_divide 防止除零\n"
        "经济含义：衡量每单位净资产收益率对应的市净率水平，数值越低表示盈利能力相对估值越便宜\n"
        "符号处理/解读：正值越低说明估值相对于盈利能力越合理；负值表示公司亏损\n"
        "缺失处理：任一依赖因子缺失或计算失败时返回空 Series\n"
        "使用场景/局限：经典的 PB-ROE 估值框架，适用于价值选股策略"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        pb_factor = FactorRegistry.get("pb_ratio")
        roe_factor = FactorRegistry.get("roe_ttm")
        if pb_factor is None or roe_factor is None:
            return pd.Series(dtype=float)

        p = pb_factor.compute(symbol, end_date=end_date, **kwargs)
        r = roe_factor.compute(symbol, end_date=end_date, **kwargs)

        common = p.index.intersection(r.index)
        if len(common) == 0:
            return pd.Series(dtype=float)

        result = safe_divide(p.loc[common], r.loc[common])
        result = result.replace([np.inf, -np.inf], np.nan)
        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        pb_factor = FactorRegistry.get("pb_ratio")
        roe_factor = FactorRegistry.get("roe_ttm")
        if pb_factor is None or roe_factor is None:
            return pd.DataFrame()

        p_df = pb_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )
        r_df = roe_factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )

        common_cols = p_df.columns.intersection(r_df.columns)
        if len(common_cols) == 0:
            return pd.DataFrame()

        result = safe_divide(p_df[common_cols], r_df[common_cols])
        result = result.replace([np.inf, -np.inf], np.nan)
        if start_date is not None:
            # start_date may arrive as array when pipeline vectorizes calls
            if isinstance(start_date, (pd.Series, np.ndarray)):
                start_date = str(start_date[0]) if len(start_date) > 0 else None
            elif isinstance(start_date, list):
                start_date = str(start_date[0]) if start_date else None
            else:
                start_date = str(start_date)
            if start_date:
                result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result

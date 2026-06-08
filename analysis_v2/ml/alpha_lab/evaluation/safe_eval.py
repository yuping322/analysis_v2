"""safe_eval — 安全求值因子表达式,产出 (date × symbol) 宽面板。

抽出 alpha_lab/pipeline 之前临时构造 GeneticMiner 求 IC 的 hack,统一对外接口:

    wide = safe_eval_factor(expression, panel_multiindex)

支持:
- 基础列引用 (e.g. ``roe_ttm`` / ``market_cap``)
- 算子: log / sqrt / abs / rank / zscore / sign / neg / inv
- 滚动算子: sma / ema / std / rsi / macd / momentum / roc / skew / kurt
              min / max / delta / boll  (窗口 3/5/10/20/30/60/120/240)
- 二元运算: + - * /

安全:
- AST 白名单 (Name / BinOp / UnaryOp / Call / Constant)
- 仅暴露 panel 列 + 安全算子,无 builtins
- eval 异常/语法错误返回 None,日志记录
"""
from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.transform import (
    safe_boll as _safe_boll,
)
from analysis_v2.core.transform import (
    safe_delta as _safe_delta,
)
from analysis_v2.core.transform import (
    safe_ema as _safe_ema,
)
from analysis_v2.core.transform import (
    safe_inverse as _safe_inverse,
)
from analysis_v2.core.transform import (
    safe_kurt as _safe_kurt,
)
from analysis_v2.core.transform import (
    safe_log as _safe_log,
)
from analysis_v2.core.transform import (
    safe_macd as _safe_macd,
)
from analysis_v2.core.transform import (
    safe_max as _safe_max,
)
from analysis_v2.core.transform import (
    safe_min as _safe_min,
)
from analysis_v2.core.transform import (
    safe_momentum as _safe_momentum,
)
from analysis_v2.core.transform import (
    safe_negate as _safe_negate,
)
from analysis_v2.core.transform import (
    safe_rank as _safe_rank,
)
from analysis_v2.core.transform import (
    safe_roc as _safe_roc,
)
from analysis_v2.core.transform import (
    safe_rsi as _safe_rsi,
)
from analysis_v2.core.transform import (
    safe_sign as _safe_sign,
)
from analysis_v2.core.transform import (
    safe_skew as _safe_skew,
)
from analysis_v2.core.transform import (
    safe_sma as _safe_sma,
)
from analysis_v2.core.transform import (
    safe_sqrt as _safe_sqrt,
)
from analysis_v2.core.transform import (
    safe_std as _safe_std,
)
from analysis_v2.core.transform import (
    safe_zscore as _safe_zscore,
)

logger = logging.getLogger(__name__)


_ALLOWED_NODES: frozenset[type] = frozenset(
    {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.USub,
        ast.UAdd,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
    }
)


def _build_safe_dict(panel: pd.DataFrame) -> dict[str, Any]:
    """构造 eval 用的安全命名空间。"""
    safe: dict[str, Any] = {col: panel[col] for col in panel.columns}
    safe.update(
        {
            "log": _safe_log,
            "sqrt": _safe_sqrt,
            "abs": np.abs,
            "rank": _safe_rank,
            "zscore": _safe_zscore,
            "sign": _safe_sign,
            "neg": _safe_negate,
            "inv": _safe_inverse,
            "sma": _safe_sma,
            "ema": _safe_ema,
            "std": _safe_std,
            "rsi": _safe_rsi,
            "macd": _safe_macd,
            "momentum": _safe_momentum,
            "roc": _safe_roc,
            "skew": _safe_skew,
            "kurt": _safe_kurt,
            "min": _safe_min,
            "max": _safe_max,
            "delta": _safe_delta,
            "boll": _safe_boll,
        }
    )
    return safe


def _ast_is_safe(tree: ast.AST) -> bool:
    """白名单 AST 节点。"""
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            return False
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            return False
    return True


def _normalize_result(result: Any, index: pd.Index) -> pd.Series | None:
    """把 eval 结果归一化到与输入等索引的 Series。"""
    if isinstance(result, pd.Series):
        return result.replace([np.inf, -np.inf], np.nan)
    if isinstance(result, pd.DataFrame):
        if result.shape[1] == 1:
            return result.iloc[:, 0].replace([np.inf, -np.inf], np.nan)
        return None
    if isinstance(result, (int, float, np.number)):
        if pd.isna(result):
            return None
        return pd.Series(float(result), index=index)
    return None


def safe_eval_series(
    expression: str,
    panel: pd.DataFrame,
    extra_panel: pd.DataFrame | None = None,
) -> pd.Series | None:
    """对 MultiIndex(panel) 输入求值,返回与 panel 同索引的 Series(失败返回 None)。

    Args:
        expression: 因子表达式字符串,如 ``rank(roc(close, 20))``。
        panel: MultiIndex (date, symbol) DataFrame,列 = 因子基础列。
        extra_panel: 可选,补充列源(如 close_panel)。索引与 panel 对齐,列会被加入
            安全命名空间。同一列名时 panel 优先。

    Returns:
        pd.Series (MultiIndex 索引) 或 None。
    """
    if not expression or not isinstance(expression, str):
        return None
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        logger.debug("safe_eval_series: panel must be MultiIndex(date, symbol)")
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        logger.debug("safe_eval_series: SyntaxError for %r: %s", expression, e)
        return None
    if not _ast_is_safe(tree):
        logger.debug("safe_eval_series: unsafe AST for %r", expression)
        return None
    safe_dict = _build_safe_dict(panel)
    if extra_panel is not None:
        for col in extra_panel.columns:
            if col in safe_dict:
                continue
            safe_dict[col] = extra_panel[col]
    try:
        result = eval(
            compile(tree, "<expr>", "eval"),
            {"__builtins__": {}},
            safe_dict,
        )
    except Exception as e:
        logger.debug("safe_eval_series: eval failed for %r: %s", expression, e)
        return None
    series = _normalize_result(result, panel.index)
    if series is None:
        return None
    try:
        series = series.reindex(panel.index)
    except Exception:
        return None
    return series


def safe_eval_wide(
    expression: str,
    panel: pd.DataFrame,
    extra_panel: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """对 MultiIndex(panel) 求值,返回 (date × symbol) 宽面板(失败返回 None)。

    Args:
        expression: 因子表达式字符串。
        panel: MultiIndex (date, symbol) DataFrame。
        extra_panel: 可选,补充列源(如 close_panel)。

    Returns:
        pd.DataFrame 索引=date,列=symbol;或 None。
    """
    series = safe_eval_series(expression, panel, extra_panel=extra_panel)
    if series is None:
        return None
    try:
        if series.index.duplicated().any():
            series = series[~series.index.duplicated(keep="last")]
        wide = series.unstack(level=1)
        wide.index.name = "date"
        wide.columns.name = "symbol"
        return wide
    except Exception as e:
        logger.debug("safe_eval_wide: unstack failed for %r: %s", expression, e)
        return None


def safe_eval_factor(
    expression: str,
    panel: pd.DataFrame,
    extra_panel: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """对外主入口 — 求值并返回 (date × symbol) 宽面板。

    等价于 ``safe_eval_wide``。
    """
    return safe_eval_wide(expression, panel, extra_panel=extra_panel)


__all__ = ["safe_eval_factor", "safe_eval_series", "safe_eval_wide"]

"""Safe AST-whitelisted expression evaluation on MultiIndex panels.

Moved from mining/backtest.py (L3) to core (L0) — this is a pure utility
that depends only on core.transform, not on mining infrastructure.
"""

from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.transform import (
    safe_boll,
    safe_delta,
    safe_ema,
    safe_inverse,
    safe_kurt,
    safe_log,
    safe_macd,
    safe_max,
    safe_min,
    safe_momentum,
    safe_negate,
    safe_rank,
    safe_roc,
    safe_rsi,
    safe_sign,
    safe_skew,
    safe_sma,
    safe_sqrt,
    safe_std,
    safe_zscore,
)
from analysis_v2.data._error import API_EXCEPTIONS

logger = logging.getLogger(__name__)

SAFE: dict[str, Any] = {
    "log": safe_log, "sqrt": safe_sqrt, "abs": np.abs, "rank": safe_rank,
    "zscore": safe_zscore, "sign": safe_sign, "neg": safe_negate, "inv": safe_inverse,
    "sma": safe_sma, "ema": safe_ema, "std": safe_std, "rsi": safe_rsi,
    "macd": safe_macd, "momentum": safe_momentum, "roc": safe_roc,
    "skew": safe_skew, "kurt": safe_kurt, "min": safe_min, "max": safe_max,
    "delta": safe_delta, "boll": safe_boll,
}

_ALLOWED_AST = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.Mod, ast.USub, ast.Name, ast.Constant,
    ast.Call, ast.Subscript,
}


def safe_eval(expr: str, panel: pd.DataFrame) -> pd.Series | None:
    """安全的表达式求值（AST 白名单）"""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_AST:
            return None

    safe: dict[str, Any] = {c: panel[c] for c in panel.columns}
    safe.update(SAFE)
    safe.update({
        "np": np,
        "pd": pd,
    })

    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        if isinstance(r, pd.Series):
            return r.replace([np.inf, -np.inf], np.nan)
        if isinstance(r, (int, float, np.number)):
            return pd.Series(r, index=panel.index)
        return None
    except API_EXCEPTIONS:
        return None

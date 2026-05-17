"""因子回测工具 — 用于 GA 挖掘结果的多空回测评估。

提供带 train/test split 的 long-short 回测功能，用于评估因子表达式
在样本外的一致性和稳健性。

用法：
    from analysis_v2.mining.backtest import backtest_factor, build_ls_portfolio

    results = backtest_factor(expr, full_panel, train_split_date="2024-01-01")
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.transform import (
    safe_log,
    safe_sqrt,
    safe_rank,
    safe_zscore,
    safe_sign,
    safe_negate,
    safe_inverse,
    safe_sma,
    safe_ema,
    safe_std,
    safe_rsi,
    safe_macd,
    safe_momentum,
    safe_roc,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 安全操作符（迁移自 analysis_v2.core.transform）
# ---------------------------------------------------------------------------

WINDOWS = [3, 5, 10, 20, 30, 60, 120, 240]


# backtest.py 独有的操作符（core/transform.py 未收编的保持原位）
def _skw(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).skew()


def _kur(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).kurt()


def _min(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).min()


def _max(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).max()


def _del(x: pd.Series, w: int) -> pd.Series:
    return x.diff(w)


def _bol(x: pd.Series, w: int) -> pd.Series:
    m = safe_sma(x, w)
    s = safe_std(x, w)
    return (x - (m - 2 * s)) / ((m + 2 * s) - (m - 2 * s) + 1e-12)


SAFE: dict[str, Any] = {
    "log": safe_log, "sqrt": safe_sqrt, "abs": np.abs, "rank": safe_rank,
    "zscore": safe_zscore, "sign": safe_sign, "neg": safe_negate, "inv": safe_inverse,
    "sma": safe_sma, "ema": safe_ema, "std": safe_std, "rsi": safe_rsi,
    "macd": safe_macd, "momentum": safe_momentum, "roc": safe_roc,
    "skew": _skw, "kurt": _kur, "min": _min, "max": _max,
    "delta": _del, "boll": _bol,
}


# ---------------------------------------------------------------------------
# 表达式工具
# ---------------------------------------------------------------------------

def count_nodes(expr: str) -> int:
    tokens = re.findall(r"[a-zA-Z_]\w*|[-+*/()]|\d+\.?\d*", expr)
    return len(tokens)


def expr_depth(expr: str) -> int:
    max_depth = 0
    current = 0
    for ch in expr:
        if ch == "(":
            current += 1
            max_depth = max(max_depth, current)
        elif ch == ")":
            current -= 1
    return max_depth


# ---------------------------------------------------------------------------
# 表达式计算
# ---------------------------------------------------------------------------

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
    except Exception:
        return None


def compute_factor_value(
    expr: str,
    panel: pd.DataFrame,
    cache: dict[str, pd.Series] | None = None,
) -> pd.Series | None:
    """计算因子值（带缓存）"""
    if cache is not None and expr in cache:
        return cache[expr]

    fv = safe_eval(expr, panel)
    if fv is None:
        return None

    fv = fv.replace([np.inf, -np.inf], np.nan)

    if cache is not None:
        cache[expr] = fv

    return fv


# ---------------------------------------------------------------------------
# Long-Short 组合
# ---------------------------------------------------------------------------

def build_ls_portfolio(
    factor_values: pd.Series,
    returns: pd.Series,
    long_quantile: float = 0.7,
    short_quantile: float = 0.3,
) -> pd.Series | None:
    """构建多空组合收益序列。

    Parameters
    ----------
    factor_values : pd.Series
        因子值（MultiIndex: date, instrument）
    returns : pd.Series
        收益率（MultiIndex: date, instrument）
    long_quantile : float
        做多分位数阈值（默认 0.7 = top 30%）
    short_quantile : float
        做空分位数阈值（默认 0.3 = bottom 30%）

    Returns
    -------
    pd.Series | None
        多空组合日收益序列
    """
    try:
        if factor_values.index.duplicated().any():
            factor_values = factor_values[~factor_values.index.duplicated(keep="last")]
        if returns.index.duplicated().any():
            returns = returns[~returns.index.duplicated(keep="last")]

        fw = factor_values.unstack()
        rw = returns.unstack()

        common_cols = fw.columns.intersection(rw.columns)
        fw = fw[common_cols]
        rw = rw[common_cols]
        fw = fw.dropna(how="all")
        rw = rw.loc[fw.index]

        ranks = fw.rank(axis=1, pct=True)
        long_mask = (ranks > long_quantile).astype(float)
        short_mask = (ranks < short_quantile).astype(float)

        # 等权
        lw = long_mask.div(long_mask.sum(axis=1).clip(lower=1), axis=0)
        sw = short_mask.div(short_mask.sum(axis=1).clip(lower=1), axis=0)

        lr = (lw * rw).sum(axis=1)
        sr = (sw * rw).sum(axis=1)
        return (lr - sr) / 2
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 回测
# ---------------------------------------------------------------------------

def backtest_factor(
    expr: str,
    full_panel: pd.DataFrame,
    train_split_date: str = "2024-01-01",
    expr_cache: dict[str, pd.Series] | None = None,
) -> dict[str, Any] | None:
    """Run long-short backtest with train/test split.

    Parameters
    ----------
    expr : str
        因子表达式
    full_panel : pd.DataFrame
        完整面板数据（MultiIndex: date, instrument）
    train_split_date : str
        训练/测试分割日期
    expr_cache : dict | None
        表达式计算缓存

    Returns
    -------
    dict | None
        回测结果，包含:
        - expression: 表达式
        - ann_return: 年化收益
        - sharpe: 夏普比率
        - max_dd: 最大回撤
        - win_rate: 胜率
        - trades: 交易次数
        - ic_in: 样本内 IC
        - ir_in: 样本内 IR
    """
    fv = compute_factor_value(expr, full_panel, expr_cache)
    if fv is None or fv.notna().sum() < 100:
        return None

    all_dates = sorted(full_panel.index.get_level_values("date").unique())
    train_mask = fv.index.get_level_values("date") < train_split_date
    test_mask = ~train_mask

    fv_train = fv[train_mask]
    fv_test = fv[test_mask]
    ret = full_panel["returns"]
    ret_train = ret[train_mask]
    ret_test = ret[test_mask]

    if len(fv_test) < 10 or len(fv_train) < 20:
        return None

    # IC in-sample
    ic_tr = 0.0
    ir_tr = 0.0
    try:
        from analysis_v2.core.ic_core import cross_sectional_ic

        if fv_train.index.duplicated().any():
            fv_train_uniq = fv_train[~fv_train.index.duplicated(keep="last")]
        else:
            fv_train_uniq = fv_train
        fw_tr = fv_train_uniq.unstack()

        if ret_train.index.duplicated().any():
            ret_train_uniq = ret_train[~ret_train.index.duplicated(keep="last")]
        else:
            ret_train_uniq = ret_train
        rw_tr = ret_train_uniq.unstack()

        cs = fw_tr.columns.intersection(rw_tr.columns)
        ic_s = cross_sectional_ic(fw_tr[cs], rw_tr[cs]).dropna()
        if len(ic_s) > 5:
            ic_tr = float(ic_s.mean())
            ir_tr = float(ic_s.mean() / (ic_s.std() + 1e-8))
    except Exception:
        pass

    # OOS long-short
    ls = build_ls_portfolio(fv_test, ret_test)
    if ls is None or len(ls.dropna()) < 5:
        return None

    ls = ls.dropna()
    total = float(ls.sum())
    n = len(ls)
    ann = float((1 + total) ** (52 / n) - 1) if n > 0 else 0
    sharpe = float(ls.mean() / ls.std() * np.sqrt(52)) if ls.std() > 0 else 0
    dd = float((ls.cumsum() - ls.cumsum().cummax()).min())
    win = float((ls > 0).mean())

    return {
        "expression": expr,
        "ann_return": ann,
        "sharpe": sharpe,
        "max_dd": dd,
        "win_rate": win,
        "trades": n,
        "ic_in": ic_tr,
        "ir_in": ir_tr,
    }


def batch_backtest(
    expressions: list[str],
    full_panel: pd.DataFrame,
    train_split_date: str = "2024-01-01",
) -> list[dict[str, Any]]:
    """批量回测多个因子表达式。

    Parameters
    ----------
    expressions : list[str]
        因子表达式列表
    full_panel : pd.DataFrame
        完整面板数据
    train_split_date : str
        训练/测试分割日期

    Returns
    -------
    list[dict]
        回测结果列表
    """
    cache: dict[str, pd.Series] = {}
    results = []

    for expr in expressions:
        res = backtest_factor(expr, full_panel, train_split_date, cache)
        if res:
            results.append(res)
            logger.info(
                "  %s | Ann=%.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%%",
                expr[:50], res["ann_return"] * 100, res["sharpe"],
                res["max_dd"] * 100, res["win_rate"] * 100,
            )

    results.sort(key=lambda x: x["sharpe"], reverse=True)
    return results

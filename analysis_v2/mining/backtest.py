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

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 安全操作符
# ---------------------------------------------------------------------------

WINDOWS = [3, 5, 10, 20, 30, 60, 120, 240]


def _lr(x: pd.Series) -> pd.Series:
    return np.log(x.abs().clip(lower=1e-12))


def _sr(x: pd.Series) -> pd.Series:
    return np.sqrt(x.clip(lower=0))


def _rk(x: pd.Series) -> pd.Series:
    return x.rank(pct=True) if x.notna().sum() >= 2 else pd.Series(np.nan, index=x.index)


def _zs(x: pd.Series) -> pd.Series:
    v = x.notna().sum()
    return (x - x.mean()) / (x.std() + 1e-12) if v >= 2 else pd.Series(np.nan, index=x.index)


def _sg(x: pd.Series) -> pd.Series:
    return np.sign(x)


def _ng(x: pd.Series) -> pd.Series:
    return -x


def _iv(x: pd.Series) -> pd.Series:
    return 1.0 / x.clip(lower=1e-12)


def _sma(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).mean()


def _ema(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w, min_periods=max(1, w // 2), ignore_na=True).mean()


def _std(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).std()


def _rsi(x: pd.Series, w: int) -> pd.Series:
    d = x.diff()
    g = d.clip(lower=0).rolling(w, min_periods=max(1, w // 2)).mean()
    l = (-d.clip(upper=0)).rolling(w, min_periods=max(1, w // 2)).mean()
    return 100 - 100 / (1 + g / (l + 1e-12))


def _macd(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w // 2, min_periods=1).mean() - x.ewm(span=w, min_periods=1).mean()


def _mom(x: pd.Series, w: int) -> pd.Series:
    return x - x.shift(w)


def _roc(x: pd.Series, w: int) -> pd.Series:
    return x.pct_change(w, fill_method=None)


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
    m = _sma(x, w)
    s = _std(x, w)
    return (x - (m - 2 * s)) / ((m + 2 * s) - (m - 2 * s) + 1e-12)


SAFE: dict[str, Any] = {
    "log": _lr, "sqrt": _sr, "abs": np.abs, "rank": _rk,
    "zscore": _zs, "sign": _sg, "neg": _ng, "inv": _iv,
    "sma": _sma, "ema": _ema, "std": _std, "rsi": _rsi,
    "macd": _macd, "momentum": _mom, "roc": _roc,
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
        "abs": np.abs,
        "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).mean(),
        "ema": lambda x, w=5: x.ewm(span=w, min_periods=1).mean(),
        "std": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).std(),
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

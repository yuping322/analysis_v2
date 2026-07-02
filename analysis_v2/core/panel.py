"""
数据面板工具 — Panel utility functions for factor evaluation.

Dependency-free panel utilities extracted from evaluation/panel_utils.py.
These functions transform factor data and price data into evaluation-ready panel formats.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .ic_core import align_datetime_index

logger = logging.getLogger(__name__)


def build_factor_panel(
    factor_data: dict[str, pd.DataFrame] | pd.DataFrame | pd.Series,
    factor_name: str | None = None,
) -> pd.DataFrame:
    """
    从因子计算结果构建评估面板。

    支持三种输入格式:
    1. Dict[str, pd.DataFrame] — {factor_name: DataFrame(date x symbol)}
    2. pd.DataFrame — MultiIndex columns (factor, symbol) 或 单因子(date x symbol)
    3. pd.Series — MultiIndex (date, symbol)，自动 unstack 为 DataFrame(date x symbol)

    Args:
        factor_data: 因子数据
        factor_name: 因子名称 (当输入为 dict 时必选)

    Returns:
        pd.DataFrame: 因子面板 (index=date, columns=symbols)
    """
    if isinstance(factor_data, dict):
        if factor_name is None:
            msg = "factor_name required when input is a dict"
            raise ValueError(msg)
        df = factor_data.get(factor_name)
        if df is None:
            msg = f"Factor '{factor_name}' not found in dict. Available: {list(factor_data.keys())}"
            raise KeyError(msg)
        return df

    if isinstance(factor_data, pd.Series):
        # MultiIndex (date, symbol) → unstack to DataFrame(date x symbol)
        return factor_data.unstack()

    if isinstance(factor_data, pd.DataFrame):
        if factor_data.columns.nlevels == 1:
            return factor_data
        if factor_data.columns.nlevels == 2:
            if factor_name:
                try:
                    return factor_data[factor_name]
                except KeyError:
                    msg = f"Factor '{factor_name}' not found in MultiIndex columns"
                    raise KeyError(msg)
            return factor_data
        msg = f"Unsupported column levels: {factor_data.columns.nlevels}"
        raise ValueError(msg)

    msg = f"Unsupported input type: {type(factor_data)}"
    raise TypeError(msg)


def build_returns_panel(
    close_data: pd.DataFrame,
    periods: list[int] = (1, 5, 10, 20),
) -> dict[int, pd.DataFrame]:
    """
    从收盘价构建前向收益率面板。

    Args:
        close_data: 收盘价 DataFrame (index=date, columns=symbols)
        periods: 持有期列表

    Returns:
        Dict[int, pd.DataFrame]: {period: DataFrame(date x symbol)}
    """
    close = close_data.copy()
    # Ensure index is a proper DatetimeIndex (not DatetimeArray from pyarrow)
    if hasattr(close.index, 'dtype') and hasattr(close.index.dtype, 'kind') and close.index.dtype.kind == 'M':
        close.index = pd.DatetimeIndex(close.index)
    returns: dict[int, pd.DataFrame] = {}
    for p in sorted(periods):
        shifted = close.shift(-p)
        r = shifted / close.values - 1
        if isinstance(r, pd.DataFrame):
            r.index = close.index
            r.columns = close.columns
        r = r.iloc[:-p] if p > 0 else r
        returns[p] = r.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    return returns


def align_panels(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame | dict[int, pd.DataFrame],
    min_stocks: int = 30,
    min_dates: int = 30,
    periods: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | dict[int, pd.DataFrame]] | tuple[None, None]:
    """
    对齐因子和收益面板，过滤无效数据。

    Args:
        factor_panel: 因子面板 (date x symbol)
        returns_panel: 收益面板 DataFrame 或 {period: DataFrame}
        min_stocks: 最少股票数
        min_dates: 最少交易日数
        periods: 持有期列表 (returns_panel 为 dict 时使用)

    Returns:
        (aligned_factor, aligned_returns)，数据不足时返回 (None, None)
    """
    if factor_panel.empty or (isinstance(returns_panel, dict) and not returns_panel):
        return None, None

    if isinstance(returns_panel, dict):
        if periods is None:
            periods = sorted(returns_panel.keys())
        aligned_returns = {}
        for p in periods:
            rp = returns_panel[p]
            fp_index, rp_index = align_datetime_index(factor_panel.index, rp.index)
            cd = fp_index.intersection(rp_index)
            cs = factor_panel.columns.intersection(rp.columns).unique()
            fp = factor_panel.loc[cd, cs].copy()
            rp_aligned = rp.loc[cd, cs].copy()
            valid_dates = (fp.notna().sum(axis=1) >= min_stocks) & (
                rp_aligned.notna().sum(axis=1) >= min_stocks
            )
            fp = fp.loc[valid_dates]
            rp_aligned = rp_aligned.loc[valid_dates]
            aligned_returns[p] = rp_aligned
        if not aligned_returns or not periods:
            return None, None
        first_rp = aligned_returns[periods[0]]
        if first_rp.empty or first_rp.columns.empty:
            return pd.DataFrame(columns=factor_panel.columns), aligned_returns
        fp_index, first_rp_index = align_datetime_index(fp.index, first_rp.index)
        cd = fp_index.intersection(first_rp_index)
        if len(cd) < min_dates:
            return pd.DataFrame(columns=factor_panel.columns, index=cd), aligned_returns
        aligned_factor = fp.loc[cd, first_rp.columns].copy()
        if aligned_factor.notna().sum(axis=1).ge(min_stocks).sum() < min_dates:
            return None, None
        return aligned_factor, aligned_returns

    fp_index, rp_index = align_datetime_index(factor_panel.index, returns_panel.index)
    cd = fp_index.intersection(rp_index)
    cs = factor_panel.columns.intersection(returns_panel.columns).unique()
    fp = factor_panel.loc[cd, cs].copy()
    rp = returns_panel.loc[cd, cs].copy()
    if fp.empty or rp.empty:
        return fp, rp
    valid_dates = (fp.notna().sum(axis=1) >= min_stocks) & (
        rp.notna().sum(axis=1) >= min_stocks
    )
    fp = fp.loc[valid_dates]
    rp = rp.loc[valid_dates]
    return fp, rp


def panel_to_multiindex(
    factor_panel: pd.DataFrame,
    factor_name: str = "factor",
) -> pd.Series:
    """
    将因子面板从 DataFrame(date x symbol) 转换为 MultiIndex Series (date, asset)。

    Args:
        factor_panel: 因子面板
        factor_name: 因子名称 (用作 Series.name)

    Returns:
        pd.Series: MultiIndex (date, asset), name=factor_name
    """
    stacked = factor_panel.stack()
    stacked.index.names = ["date", "asset"]
    stacked.name = factor_name
    return stacked.dropna()


def multiindex_to_panel(
    factor_series: pd.Series,
) -> pd.DataFrame:
    """
    将 MultiIndex Series (date, asset) 转换为 DataFrame(date x symbol)。
    """
    return factor_series.unstack(level="asset")

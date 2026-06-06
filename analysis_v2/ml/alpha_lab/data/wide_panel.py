"""宽面板构建 — MultiIndex → (date × symbol) wide 转换。"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd

logger = logging.getLogger(__name__)


def multiindex_to_wide(
    series: pd.Series,
    value_name: str = "value",
) -> pd.DataFrame:
    """MultiIndex (date, symbol) Series → (date × symbol) DataFrame。"""
    if not isinstance(series.index, pd.MultiIndex) or series.index.nlevels != 2:
        raise ValueError(
            f"Expected MultiIndex (date, symbol), got {type(series.index).__name__}"
        )
    wide = series.unstack(level=1)
    wide.index.name = "date"
    wide.columns.name = "symbol"
    if value_name != "value":
        wide.columns = [f"{value_name}__{c}" for c in wide.columns]
    return wide


def build_wide_panel(
    panel: pd.DataFrame,
    factor_cols: Iterable[str],
    returns_col: str = "future_return_1d",
) -> dict[str, pd.DataFrame]:
    """从 MultiIndex 面板构建 IC 评估用的宽面板字典。

    Returns:
        {name: DataFrame} 每个 value 是 (date × symbol) 宽面板。
        包含所有因子列 + 1 个 returns 列。
    """
    cols = list(factor_cols) + ([returns_col] if returns_col in panel.columns else [])
    cols = [c for c in cols if c in panel.columns]
    out: dict[str, pd.DataFrame] = {}
    for col in cols:
        try:
            wide = panel[col].unstack(level=1)
            wide.index.name = "date"
            wide.columns.name = "symbol"
            out[col] = wide
        except Exception as e:
            logger.debug("Failed to build wide for %s: %s", col, e)
    logger.info("Built wide panels for %d columns", len(out))
    return out

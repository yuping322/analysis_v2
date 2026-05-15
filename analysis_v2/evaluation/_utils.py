"""
Evaluation 模块内部共享工具函数
"""

from __future__ import annotations

import pandas as pd


def split_is_oos(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    oos_ratio: float = 0.3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """分割样本内/样本外数据，自动对齐日期和股票列。

    Args:
        factor_panel: 因子面板 (date x symbol)
        returns_panel: 收益面板 (date x symbol)
        oos_ratio: OOS 比例

    Returns:
        (is_fp, is_rp, oos_fp, oos_rp) 或 None（数据不足时）
    """
    n = len(factor_panel)
    split = int(n * (1 - oos_ratio))

    is_fp = factor_panel.iloc[:split]
    oos_fp = factor_panel.iloc[split:]

    common_is = is_fp.index.intersection(returns_panel.index)
    common_oos = oos_fp.index.intersection(returns_panel.index)
    common_cols = is_fp.columns.intersection(returns_panel.columns)

    if len(common_is) == 0 or len(common_oos) == 0 or len(common_cols) == 0:
        return None

    return (
        is_fp.loc[common_is, common_cols],
        returns_panel.loc[common_is, common_cols],
        oos_fp.loc[common_oos, common_cols],
        returns_panel.loc[common_oos, common_cols],
    )

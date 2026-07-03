"""条件 IC 计算 — 在指定条件下计算截面 IC，评估因子在特定市场状态下的预测能力。

与 cross_sectional_ic 接口对齐，接收因子面板和收益面板。
条件子集 IC 通过把 condition=False 的格子置 NaN，再调用 cross_sectional_ic
(IC 单一源)实现，避免在 evaluation/ 内重新实现 spearmanr/pearsonr。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic


def compute_conditional_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    condition_mask: pd.Series | pd.DataFrame,
    condition_name: str | None = None,
    method: str = "rank",
    min_stocks: int = 5,
) -> dict[str, Any]:
    """计算条件 IC 和全样本 IC，对比两者差异。

    Args:
        factor_panel: date × symbol 因子面板
        returns_panel: date × symbol 收益面板
        condition_mask: 布尔 Series（date 索引）或 DataFrame（date × symbol）
        condition_name: 条件名称
        method: 'rank' (Spearman) 或 'pearson'
        min_stocks: 每个截面日期最少股票数

    Returns:
        dict: ic_full_mean, ic_conditional_mean, ic_diff, n_conditional, conditional_pct,
              ic_full_series, ic_conditional_series, condition_name
    """
    if isinstance(condition_mask, pd.Series):
        condition_mask = condition_mask.to_frame("mask")

    # 全样本 IC
    ic_full = cross_sectional_ic(
        factor_panel, returns_panel, method=method, min_stocks=min_stocks
    )
    ic_full_mean = (
        float(ic_full.dropna().mean()) if len(ic_full.dropna()) > 0 else np.nan
    )

    # 条件子集 IC：把 condition=False 的格子置 NaN，交由 cross_sectional_ic
    # (IC 单一源)统一处理 per-date dropna + min_stocks + std 守卫。
    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        ic_conditional_series = pd.Series(dtype=float)
    else:
        # 对齐 mask 到 (date × symbol) 网格；缺位视为 False（不计入条件子集）
        if isinstance(condition_mask, pd.Series):
            # 1-D mask：每行（同日）整体开/关
            row_mask = condition_mask.reindex(common_dates).fillna(False).astype(bool)
            keep = pd.DataFrame(
                np.broadcast_to(
                    row_mask.to_numpy()[:, None],
                    (len(common_dates), len(common_symbols)),
                ),
                index=common_dates,
                columns=common_symbols,
            )
        else:
            # 2-D mask：cell 级别开/关
            keep = (
                condition_mask.reindex(index=common_dates, columns=common_symbols)
                .fillna(False)
                .astype(bool)
            )

        f_masked = factor_panel.where(keep)
        r_masked = returns_panel.where(keep)
        ic_conditional_series = cross_sectional_ic(
            f_masked, r_masked, method=method, min_stocks=min_stocks
        )

    ic_conditional_clean = ic_conditional_series.dropna()
    n_total = len(ic_full.dropna())
    n_conditional = int(len(ic_conditional_clean))
    cond_mean = (
        float(ic_conditional_clean.mean()) if n_conditional > 0 else np.nan
    )

    return {
        "ic_full_mean": ic_full_mean,
        "ic_conditional_mean": cond_mean,
        "ic_diff": cond_mean - ic_full_mean
        if not (np.isnan(cond_mean) or np.isnan(ic_full_mean))
        else np.nan,
        "n_conditional": n_conditional,
        "conditional_pct": n_conditional / n_total if n_total > 0 else 0.0,
        "ic_full_series": ic_full,
        "ic_conditional_series": ic_conditional_series,
        "condition_name": condition_name or "unnamed",
    }

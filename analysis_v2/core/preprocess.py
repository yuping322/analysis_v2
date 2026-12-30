"""因子预处理工具 — 去极值、标准化（委托给 quant_core.factors）

保留 MultiIndex(date, symbol) 长格式 Panel 接口，内部通过宽表透传调用
``quant_core.factors.winsorize`` 与 ``quant_core.factors.cross_zscore``，
彻底消除本地重复实现并获得向量化加速。
"""

from __future__ import annotations

import pandas as pd
from quant_core.factors import (
    cross_zscore as _qc_cross_zscore,
)
from quant_core.factors import (
    winsorize as _qc_winsorize,
)


def winsorize_panel(
    panel: pd.DataFrame,
    factor_cols: list[str],
    n: float = 3.0,
) -> pd.DataFrame:
    """对长格式 Panel (MultiIndex(date,symbol)) 的 factor 列做逐日期 MAD 缩尾。"""
    for col in factor_cols:
        if col not in panel.columns:
            continue
        wide = panel[col].unstack()
        cleaned = _qc_winsorize(wide, method="mad", mad_n=n)
        panel[col] = cleaned.stack(future_stack=True).reindex(panel.index)
    return panel


def standardize_panel(
    panel: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """对长格式 Panel (MultiIndex(date,symbol)) 的 factor 列做逐日期 z-score。"""
    for col in factor_cols:
        if col not in panel.columns:
            continue
        wide = panel[col].unstack()
        cleaned = _qc_cross_zscore(wide, ddof=1, zero_variance="zero")
        panel[col] = cleaned.stack(future_stack=True).reindex(panel.index)
    return panel

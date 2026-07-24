"""D8 R-Q8.5: PMI 信号因子。"""

from __future__ import annotations

import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_pmi


def _load_pmi(start: str, end: str) -> pd.Series:
    return load_pmi(start, end)


def compute_pmi_signal(
    start: str, end: str, cache_root: str | None = None
) -> pd.Series:
    """PMI > 50 → 1, < 50 → -1, 缺失 → 0; 重新索引到日频并 ffill。

    Args:
        start/end: 日期区间 (含端点)
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    pmi = _load_pmi(start, end)
    if pmi.empty:
        return pd.Series(dtype=float)
    above = (pmi > 50).astype(float) - (pmi < 50).astype(float)
    return above.ffill().fillna(0.0)

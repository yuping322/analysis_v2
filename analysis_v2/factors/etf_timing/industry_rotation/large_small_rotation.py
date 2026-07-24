"""D5 R-Q5.4: 大小盘轮动因子 (HS300 vs CSI1000)。

加载两个指数的 close, 计算大小盘相对强度 ratio = HS300 / CSI1000。
然后对 ratio 做 60d 滚动 z-score。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.etf_timing._data_loader import load_index_daily_panel


def _load_index_close(ts_code: str, start: str, end: str) -> pd.Series:
    """读 index_daily, 过滤 ts_code, 返回 date-indexed close series。"""
    df = load_index_daily_panel(
        start, end, index_codes=[ts_code], columns=["date", "index_code", "close"]
    )
    if df.empty:
        return pd.Series(dtype=float)
    if "close" not in df.columns or "date" not in df.columns:
        return pd.Series(dtype=float)
    df = df.dropna(subset=["close"]).drop_duplicates(subset=["date"])
    s = df.set_index("date")["close"].astype(float).sort_index()
    return s


def compute_large_small_rotation(
    start: str,
    end: str,
    hs300_code: str = "000300.SH",
    csi1000_code: str = "000852.SH",
    z_window: int = 60,
    cache_root: str | None = None,
) -> pd.Series:
    """HS300 / CSI1000 比率 60d z-score; 高 → 大盘强势。

    Args:
        start/end: 日期区间 (含端点)
        hs300_code/csi1000_code: 大/小盘指数代码
        z_window: z-score 滚动窗口
        cache_root: **已废弃**, 保留参数仅为向后兼容; 数据现在走 ``StoreManager``
    """
    hs = _load_index_close(hs300_code, start, end)
    cs = _load_index_close(csi1000_code, start, end)
    if hs.empty or cs.empty:
        return pd.Series(dtype=float)
    ratio = hs / cs
    roll_mean = ratio.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = ratio.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    z = (ratio - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)

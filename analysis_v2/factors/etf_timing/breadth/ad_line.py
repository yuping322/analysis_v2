"""D3 R-Q3.2: AD Line 累计涨跌家数因子。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _load_adv_dec(cache_root, start: str, end: str) -> pd.Series:
    base = cache_root / "stock_daily"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    out = {}
    for d in dates:
        try:
            t = pd.read_parquet(
                base / f"date={d}" / "data.parquet",
                columns=["symbol", "close", "pre_close"],
            )
            df = t.drop_duplicates("symbol")
            chg = (df["close"] - df["pre_close"]) / df["pre_close"].replace(0, pd.NA)
            # 上面用 pd.NA 是为了给 valid = chg.dropna() 留 dropna 余地；下面 z 计算时改 np.nan
            valid = chg.dropna()
            out[d] = float((valid > 0).sum() - (valid < 0).sum()) / max(len(valid), 1)
        except Exception:
            continue
    return pd.Series(out).sort_index()


def compute_ad_line(
    start: str, end: str, z_window: int = 252, cache_root: str | None = None
) -> pd.Series:
    """AD Line 累计 z-score。"""
    from pathlib import Path

    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    daily = _load_adv_dec(root, start, end)
    cum = daily.cumsum()
    roll_mean = cum.rolling(z_window, min_periods=int(z_window * 0.3)).mean()
    roll_std = cum.rolling(z_window, min_periods=int(z_window * 0.3)).std()
    # 用 np.nan (而非 pd.NA) 避免 NAType 污染下游 .fillna(0.0)
    z = (cum - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)

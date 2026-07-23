"""D3 R-Q3.3: 新高新低差 (NH-NL) 因子。

对 HS300 等指数 close: 创新高股票数 - 创新低股票数。
实现: 在 20 日窗口内创新高的样本占比 - 创新低的样本占比 (此处用全 A 代理)。
"""

from __future__ import annotations

import pandas as pd


def _panel_close_wide(cache_root, start: str, end: str) -> pd.DataFrame:
    """读全 A close 转宽表 (date × symbol)。"""
    base = cache_root / "stock_daily"
    dates = sorted(
        d.name.split("=")[1]
        for d in base.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    dates = [d for d in dates if start <= d <= end]
    rows = {}
    for d in dates:
        try:
            t = pd.read_parquet(
                base / f"date={d}" / "data.parquet", columns=["symbol", "close"]
            )
            df = t.drop_duplicates("symbol").set_index("symbol")
            rows[d] = df["close"]
        except Exception:
            continue
    wide = pd.DataFrame(rows).T
    wide.index = pd.to_datetime(wide.index)
    return wide


def compute_new_high_low_diff(
    start: str, end: str, window: int = 20, cache_root: str | None = None
) -> pd.Series:
    """NH - NL: 创新高(symbols) - 创新低(symbols) 占比, 在宽表上算。"""
    from pathlib import Path

    root = Path(cache_root) if cache_root else Path("data_cache/market_data/daily")
    wide = _panel_close_wide(root, start, end)
    roll_max = wide.rolling(window, min_periods=window).max()
    roll_min = wide.rolling(window, min_periods=window).min()
    nh = (wide >= roll_max).sum(axis=1) / wide.notna().sum(axis=1)
    nl = (wide <= roll_min).sum(axis=1) / wide.notna().sum(axis=1)
    return (nh - nl).fillna(0.0)

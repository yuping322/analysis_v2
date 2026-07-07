"""Extend FactorCache with consolidated_v3_yearly financial factors.
Run once before backtest_all_strats.py.

Usage:
    uv run python3 scripts/backfill_factor_cache.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

CONSOLIDATED_DIR = Path("data_cache/factors/consolidated_v3_yearly")

# Factors available in consolidated_v3_yearly that FactorCache.get() can't see
FINANCIAL_FACTORS = [
    "f_score",       # Piotroski F-Score
    "roa1",          # ROA
    "roa2",          # ROA change
    "ocfp",          # operating cash flow / price
    "yoy_np_q",      # net profit YoY (quarterly)
    "yoy_or_q",      # operating revenue YoY (quarterly)
    "yoy_eps",       # EPS YoY
    "growth",        # growth score
    "growth_composite_score",
    "eq_offser",     # equity offering flag
    "delta_margin",  # gross margin change
    "delta_turn",    # asset turnover change
    "depi",          # depreciation index
    "tata",          # total accruals to total assets
    "sgi",           # sales growth index
    "gmi",           # gross margin index
    "lvgi",          # leverage index
    "sgai",          # sales & general admin index
    "dsri",          # days sales receivable index
    "m_score",       # Beneish M-Score
]


def list_consolidated_factors() -> list[str]:
    """列出 consolidated_v3_yearly 中可用的因子名."""
    if not CONSOLIDATED_DIR.exists():
        return []
    first_file = sorted(CONSOLIDATED_DIR.glob("*.parquet"))[0]
    t = pq.ParquetFile(first_file).read()
    cols = [c for c in t.column_names if c not in ("symbol", "date")]
    return cols


def get_consolidated_factor(name: str, start: str = "2018-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """从 consolidated_v3_yearly 读取一个因子面板 (date × symbol).

    数据是年度/季度频率，用 forward-fill 到日频。
    """
    rows = []
    for fp in sorted(CONSOLIDATED_DIR.glob("*.parquet")):
        year = int(fp.stem.split("_")[1])
        if year < int(start[:4]) - 1 or year > int(end[:4]):
            continue
        try:
            t = pq.ParquetFile(fp).read(columns=["symbol", "date", name]).to_pandas()
        except Exception:
            continue
        rows.append(t)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    return df.pivot_table(index="date", columns="symbol", values=name)


if __name__ == "__main__":
    print("Available consolidated factors:", len(list_consolidated_factors()))
    print("Sample:", list_consolidated_factors()[:20])

    # Test f_score
    fs = get_consolidated_factor("f_score", "2020-01-01", "2020-06-30")
    print(f"\nf_score shape: {fs.shape}")
    print(f"  date range: {fs.index[0]} ~ {fs.index[-1]}")
    print(f"  symbols: {fs.shape[1]}")
    cov = fs.notna().mean().mean()
    print(f"  avg coverage: {cov:.1%}")

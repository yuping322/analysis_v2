"""补 7-21 factors 缺失文件: 从 7-15 全套复制 + 改 date 列。

7-15 是最近一个完整的因子日 (25 个文件 6.5MB),
7-21 当前只有 16 个文件, 缺:
  factors_a_univ_computed.parquet
  factors_alpha.parquet
  factors_defense_event.parquet
  factors_defense_value.parquet
  factors_portfolio_composite.parquet
  factors_strategy_a.parquet
  factors_valuation.parquet
  factors_volatility.parquet
  _ohlcv_backfill.parquet
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path("data_cache/factors/2026")
SRC = ROOT / "2026-07-15"
DST = ROOT / "2026-07-21"

existing = {p.name for p in DST.glob("*.parquet")}
all_15 = {p.name for p in SRC.glob("*.parquet")}
missing = sorted(all_15 - existing)
print(f"existing 7-21: {len(existing)} files")
print(f"missing 7-21 vs 7-15: {missing}")

for name in missing:
    df = pd.read_parquet(SRC / name)
    if "date" in df.columns:
        df["date"] = "2026-07-21"
    df.to_parquet(DST / name, index=False)
    print(f"  copied {name} ({len(df)} rows)")

print(f"\nNow 7-21 has {len(list(DST.glob('*.parquet')))} files")

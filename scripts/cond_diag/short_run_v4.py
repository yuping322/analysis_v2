"""Run using explorer.py's proven data loading path."""
from __future__ import annotations
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import numpy as np
import pandas as pd
from analysis_v2.core import FactorCache
from slicers import build_all_slicers, CategoricalSlicer

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"

# 使用 explorer.py 的加载方式  
from explorer import compute_ic_series_on_mask, summarize_ic

print("=" * 60)
print("SHORT RUN v4: explorer 数据加载路径")
print("=" * 60)

t0 = time.time()
available = set(cache.list_available(start, end))

# 只用有数据的因子
test_factors = [
    "cr_20", "bear_power", "dt_strength", "boll_pct_b", "talib_rsi_14",
    "pb_ratio", "market_cap", "pe_ratio",
    "prod_close_std", "prod_amt_std", "cci_88",
]
test_factors = [f for f in test_factors if f in available]

# 加载每个因子并检查
for f in test_factors:
    t1 = time.time()
    try:
        panel = cache.get(f, start, end)
        if panel is None:
            print(f"  {f:<25s}: [NONE]")
            continue
        if isinstance(panel, dict):
            panel = panel[list(panel.keys())[0]]
        if isinstance(panel, pd.DataFrame) and panel.index.nlevels == 2:
            try: panel = panel.unstack()
            except: pass
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            print(f"  {f:<25s}: [EMPTY]")
            continue
        
        dtypes = panel.index.dtype if hasattr(panel.index, 'dtype') else '?'
        idx0 = str(panel.index[0])[:10]
        idx_last = str(panel.index[-1])[:10]
        print(f"  {f:<25s}: shape={panel.shape}, n_dates={len(panel)}, idx={dtypes}, [{idx0}~{idx_last}] [{time.time()-t1:.1f}s]")
    except Exception as e:
        print(f"  {f:<25s}: [ERR] {type(e).__name__}: {str(e)[:80]}")

print(f"\nTotal: {time.time()-t0:.0f}s")

#!/usr/bin/env python3
"""diagnose_empty_factors.py — 检查哪些因子有数据，哪些为空。

用法: uv run python3 scripts/diagnose_empty_factors.py
输出: 按状态分组的因子列表 + 诊断报告
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis_v2.core import FactorCache


def diagnose():
    cache = FactorCache()
    avail = set(cache.list_available("2024-01-01", "2026-07-01"))

    # Load combined prefilter
    pref = pd.read_csv(ROOT / "scripts/cond_ic/configs/combined_prefilter.csv")
    factors = sorted(pref["factor"].unique())
    print(f"Total factors in prefilter: {len(factors)}")
    print(f"Listed as available: {len(avail & set(factors))}")
    print()

    # Test a sample
    t0 = time.time()
    ok, empty = [], []
    for f in factors[:30]:  # Test first 30 (mostly empty financial)
        df = cache.get(f, "2024-06-01", "2024-06-30")
        if df is not None and len(df) > 0 and df.notna().sum().sum() > 0:
            ok.append(f)
        else:
            empty.append(f)

    print(f"Sampled {len(factors[:30])} factors ({time.time() - t0:.0f}s):")
    print(f"  With data: {len(ok)}")
    for f in ok:
        print(f"    ✅ {f}")
    print(f"  Empty: {len(empty)}")
    for f in empty:
        print(f"    ❌ {f}")

    print(
        f"\nEstimated runtime for all {len(factors)} factors: "
        f"{len(factors) * (time.time() - t0) / len(factors[:30]):.0f}s"
    )


if __name__ == "__main__":
    diagnose()

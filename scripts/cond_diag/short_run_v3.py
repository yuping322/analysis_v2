"""更简洁的测试：用 with_returns 加载，确保数据格式正确。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"
t0 = time.time()

print("=" * 60)
print("SHORT RUN v3: with_returns 路径")
print("=" * 60)

test_factors = [
    "cr_20",
    "bear_power",
    "dt_strength",
    "pb_ratio",
    "market_cap",
    "pe_ratio",
    "prod_close_std",
    "prod_amt_std",
    "cci_88",
]

available = set(cache.list_available(start, end))
test_factors = [f for f in test_factors if f in available]

for f in test_factors:
    t1 = time.time()
    try:
        # 使用 with_returns 获取对齐的数据
        factors_dict, returns = cache.with_returns([f], start=start, end=end)
        if factors_dict is None or f not in factors_dict:
            print(f"  {f:<25s}: [NONE] with_returns 返回 None")
            continue

        panel = factors_dict[f]
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            print(f"  {f:<25s}: [EMPTY] panel empty")
            continue

        # 检查形状
        print(
            f"  {f:<25s}: panel={panel.shape} returns={returns.shape if returns is not None else 'None'}"
        )
        if returns is not None and not returns.empty:
            common_dates = panel.index.intersection(returns.index)
            print(
                f"           common_dates={len(common_dates)}, panel_idx[0]={panel.index[0]}, ret_idx[0]={returns.index[0]}"
            )

            # 尝试单截面 IC
            dt = common_dates[-1]
            f_row = panel.loc[dt]
            r_row = returns.loc[dt]
            valid = f_row.notna() & r_row.notna()
            n = int(valid.sum())
            print(f"           last_date={dt}, valid_n={n}")

            if n >= 30:
                # IC
                from scipy import stats

                f_r = f_row[valid].rank()
                r_r = r_row[valid].rank()
                ic, pval = stats.spearmanr(f_r, r_r)
                print(f"           IC={ic:.4f} p={pval:.4f} (单截面)")
    except Exception as e:
        print(f"  {f:<25s}: [ERR] {type(e).__name__}: {str(e)[:80]}")

    print(f"           [{time.time() - t1:.1f}s]")

print(f"\n总耗时: {time.time() - t0:.0f}s")

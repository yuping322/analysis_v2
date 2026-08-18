"""Final: 模仿 explorer.py 的运行方式加载数据和收益率。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"

print("=" * 65)
print("FINAL: 全局 IC + 3 条件切片测试 (模仿 explorer)")
print("=" * 65)
t0 = time.time()

# 1. 加载行情和收益率（如 explorer.py）
print("\n[1] 加载行情...")
ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]
close_returns = close.pct_change().shift(-1)
print(f"    close: {close.shape}, close.index.dtype={close.index.dtype}")
print(
    f"    returns: {close_returns.shape}, index={close_returns.index[0]}~{close_returns.index[-1]}"
)


# 2. 过滤掉日期索引不匹配的问题：统一转 datetime64[us]
def _align_idx(df):
    df = df.copy()
    df.index = df.index.astype("datetime64[us]")
    # 只保留 columns 中的符号也一致的
    return df


r_aligned = _align_idx(close_returns)

# 3. 因子
test_factors = [
    "cr_20",
    "bear_power",
    "dt_strength",
    "boll_pct_b",
    "talib_rsi_14",
    "pb_ratio",
    "market_cap",
    "pe_ratio",
    "prod_close_std",
    "prod_amt_std",
    "cci_88",
]
available = set(cache.list_available(start, end))
test_factors = [f for f in test_factors if f in available]

print(f"\n[2] 运行 {len(test_factors)} 因子...")
results = []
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
            try:
                panel = panel.unstack()
            except Exception as e:
                print(f"  {f:<25s}: [UNSTACK FAIL] {e}")
                continue
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            print(f"  {f:<25s}: [EMPTY]")
            continue

        # 对齐索引
        f_aligned = panel.copy()
        f_aligned.index = f_aligned.index.astype("datetime64[us]")

        # 找到共同列（符号交集）
        common_syms = f_aligned.columns.intersection(r_aligned.columns)
        if len(common_syms) < 100:
            print(f"  {f:<25s}: [LOW_SYMS] only {len(common_syms)} symbols")
            continue

        f_aligned = f_aligned[common_syms]
        r_sub = r_aligned[common_syms]

        # 找到共同日期
        common_dates = f_aligned.index.intersection(r_sub.index)
        if len(common_dates) < 50:
            print(f"  {f:<25s}: [LOW_DATES] only {len(common_dates)} dates")
            continue

        f_sub = f_aligned.loc[common_dates]
        r_sub = r_sub.loc[common_dates]

        # 逐日期 IC
        ics = []
        for dt in common_dates:
            f_row = f_sub.loc[dt]
            r_row = r_sub.loc[dt]
            valid = f_row.notna() & r_row.notna()
            n = int(valid.sum())
            if n < 30:
                continue
            f_r = f_row[valid].rank()
            r_r = r_row[valid].rank()
            ics.append(float(f_r.corr(r_r)))

        if len(ics) < 10:
            print(f"  {f:<25s}: [LOW_IC] only {len(ics)} valid IC days")
            continue

        ics_a = np.array(ics)
        mean_ic = float(np.mean(ics_a))
        std_ic = float(np.std(ics_a, ddof=1))
        ir = mean_ic / std_ic if std_ic > 0 else 0.0
        pos_frac = float((ics_a > 0).mean())

        elapsed = time.time() - t1
        print(
            f"  {f:<25s}: IC={mean_ic:+.4f} IR={ir:+.2f} n={len(ics):3d} syms={len(common_syms):4d} pos={pos_frac:.2f} [{elapsed:.1f}s]"
        )
        results.append((f, mean_ic, ir, len(ics), len(common_syms), pos_frac, "OK"))
    except Exception as e:
        elapsed = time.time() - t1
        print(f"  {f:<25s}: [ERR] {type(e).__name__}: {str(e)[:80]} [{elapsed:.1f}s]")
        results.append((f, 0, 0, 0, 0, 0, f"ERR:{type(e).__name__}"))

print("\n[3] 汇总")
ok = sum(1 for r in results if r[6] == "OK")
print(f"  成功: {ok}/{len(results)}  |  总耗时: {time.time() - t0:.0f}s")
print(f"  结果: {[r[0] for r in results if r[6] == 'OK']}")

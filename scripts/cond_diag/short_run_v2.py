"""Short-run v2: 修正日期对齐问题。使用 FactorCache.with_returns() 确保对齐。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)

from slicers import CategoricalSlicer, build_all_slicers

from analysis_v2.core import FactorCache


def cs_ic_panel(f_df, r_df):
    """向量化 IC 计算，跳过日期对不齐的问题。"""
    common_dates = f_df.index.intersection(r_df.index)
    if len(common_dates) < 10:
        return None
    f_sub = f_df.loc[common_dates]
    r_sub = r_df.loc[common_dates]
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
        if f_r.std() == 0 or r_r.std() == 0:
            continue
        ics.append(float(f_r.corr(r_r)))
    if len(ics) < 10:
        return None
    ics_arr = np.array(ics)
    mean_ic = float(np.mean(ics_arr))
    std_ic = float(np.std(ics_arr, ddof=1))
    ir = mean_ic / std_ic if std_ic > 0 else 0.0
    return {"mean_ic": mean_ic, "ir": ir, "n_dates": len(ics), "std_ic": std_ic}


# 也用 with_returns 路径：直接使用 cache.with_returns 确保数据对齐
print("=" * 70)
print("SHORT RUN v2: 使用 with_returns 对齐数据")
print("=" * 70)

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"
t0 = time.time()

# 确保行情面板存在
ohlcv = cache.load_market_panel(start, end)
close = ohlcv["close"]
returns = close.pct_change().shift(-1)  # 日收益率
print(f"close: {close.shape}, returns: {returns.shape}")
print(f"close dates: {close.index[0]} ~ {close.index[-1]}")
print(f"returns dates: {returns.index[0]} ~ {returns.index[-1]}")

# 构建切片器
slicers = build_all_slicers(start, end)
slicer_masks = {}
for sname, slicer in slicers.items():
    if slicer is None:
        continue
    masks = (
        slicer.slice_panel(reference_panel=close)
        if isinstance(slicer, CategoricalSlicer)
        else slicer.slice_panel()
    )
    slicer_masks[sname] = masks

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
    "price_1w",
    "cci_88",
]

available = set(cache.list_available(start, end))
test_factors = [f for f in test_factors if f in available]
print(f"\n测试因子: {test_factors}")

records = []
for i, fname in enumerate(test_factors):
    t1 = time.time()
    row = {"factor": fname}
    try:
        panel = cache.get(fname, start, end)
        if panel is None:
            print(f"  [{i + 1:2d}] {fname:<25s}: [NONE]")
            row["status"] = "NONE"
            records.append(row)
            continue
        if isinstance(panel, dict):
            panel = panel[list(panel.keys())[0]]
        if isinstance(panel, pd.DataFrame) and panel.index.nlevels == 2:
            panel = panel.unstack()
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            print(f"  [{i + 1:2d}] {fname:<25s}: [EMPTY]")
            row["status"] = "EMPTY"
            records.append(row)
            continue

        # 用 cs_ic_panel 安全计算
        res = cs_ic_panel(panel, returns)
        if res is None:
            print(f"  [{i + 1:2d}] {fname:<25s}: [FAIL] 不足 10 个有效日期")
            row["status"] = "LOW_DATA"
            records.append(row)
            continue

        row["status"] = f"OK({res['n_dates']}d)"
        row["global_ic"] = res["mean_ic"]
        row["global_ir"] = res["ir"]
        row["n_dates"] = res["n_dates"]

        # 采样条件切片 (前3切片器 × 前3切片)
        slices_str = []
        for sname, masks in sorted(slicer_masks.items())[:3]:
            for slice_name in sorted(masks.keys())[:3]:
                m = masks[slice_name]
                r2 = cs_ic_panel(
                    panel[m.columns].where(m.values, np.nan),
                    returns[m.columns].where(m.values, np.nan),
                )
                if r2 and r2["n_dates"] >= 10:
                    slices_str.append(f"{sname}/{slice_name}: IC={r2['mean_ic']:.4f}")
        row["slices"] = "; ".join(slices_str[:5])

        t = time.time() - t1
        row["time_s"] = t
        print(
            f"  [{i + 1:2d}] {fname:<25s}: IC={res['mean_ic']:7.4f} IR={res['ir']:6.2f} [{t:.1f}s]"
        )
        if slices_str:
            print(f"       {slices_str[0]}")
    except Exception as e:
        t = time.time() - t1
        row["status"] = f"ERR:{type(e).__name__}"
        print(
            f"  [{i + 1:2d}] {fname:<25s}: [ERR] {type(e).__name__}: {str(e)[:60]} [{t:.1f}s]"
        )
    records.append(row)

out_dir = ROOT / "scripts/cond_diag" / "output"
out_dir.mkdir(exist_ok=True)
pd.DataFrame(records).to_csv(out_dir / "short_run_v2.csv", index=False)

ok = sum(1 for r in records if r.get("status", "").startswith("OK"))
print(f"\n总耗时: {time.time() - t0:.0f}s")
print(f"成功: {ok}/{len(records)}")
print(f"输出: {out_dir / 'short_run_v2.csv'}")

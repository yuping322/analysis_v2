"""Short-run test: 抽样 16 因子做全局IC扫描 + 前3条件切片验证通道完整性"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/cond_ic"))

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

from explorer import compute_ic_series_on_mask, summarize_ic
from slicers import CategoricalSlicer, build_all_slicers

from analysis_v2.core import FactorCache

cache = FactorCache()
start, end = "2024-01-01", "2026-07-01"
t_start = time.time()

print("=" * 80)
print("SHORT RUN TEST: 16 抽样因子 × 全局 + 3 条件切片")
print("=" * 80)

# 加载行情 & 收益率
print("\n[1/3] 加载行情数据...")
ohlcv = cache.load_market_panel(start, end)
close = ohlcv.get("close", pd.DataFrame())
returns = close.pct_change().shift(-1)
print(f"  close: {close.shape}, returns: {returns.shape}")

# 构建切片器
print("\n[2/3] 构建切片器...")
slicers = build_all_slicers(start, end)
slicer_masks = {}
for sname, slicer in slicers.items():
    if slicer is None:
        continue
    if isinstance(slicer, CategoricalSlicer):
        masks = slicer.slice_panel(reference_panel=close)
    else:
        masks = slicer.slice_panel()
    slicer_masks[sname] = masks
    print(f"  {sname}: {len(masks)} slices")

# 测试因子
test_factors = [
    # v1已跑 (基线验证)
    "cr_20",
    "bear_power",
    "dt_strength",
    "boll_pct_b",
    "talib_rsi_14",
    # 估值类 (高覆盖)
    "pb_ratio",
    "market_cap",
    "pe_ratio",
    # prod/defense 类
    "prod_close_std",
    "prod_amt_std",
    # 新因子 (未测试)
    "price_1w",
    "cci_88",
    "kdj",
    "cross_asset_momentum",
    "cycle_phase",
    "price_3m",
]

available_all = set(cache.list_available(start, end))
test_factors = [f for f in test_factors if f in available_all]
print(f"\n[3/3] 运行因子扫描 ({len(test_factors)}): {test_factors}")

records = []
for i, fname in enumerate(test_factors):
    t0 = time.time()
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

        # 全周期 IC
        ic_arr, _ = compute_ic_series_on_mask(panel, returns, None)
        tot = summarize_ic(ic_arr)
        row["global_ic"] = tot["mean"]
        row["global_ir"] = tot["ir"]
        row["n_dates"] = tot["n"]

        # 前3个条件切片
        slice_info = []
        for sname, masks in sorted(slicer_masks.items())[:3]:
            for slice_name in sorted(masks.keys())[:3]:
                mask = masks[slice_name]
                ic_arr_s, _ = compute_ic_series_on_mask(panel, returns, mask)
                if len(ic_arr_s) >= 10:
                    s = summarize_ic(ic_arr_s)
                    slice_info.append(
                        f"{sname}/{slice_name}: ic={s['mean']:.4f} ir={s['ir']:.2f}"
                    )
        row["slices"] = "; ".join(slice_info[:5])

        elapsed = time.time() - t0
        row["time_s"] = elapsed
        row["status"] = "OK"
        print(
            f"  [{i + 1:2d}] {fname:<25s}: IC={tot['mean']:7.4f}  IR={tot['ir']:6.2f}  n={tot['n']:3d}  [{elapsed:.1f}s]"
        )
        if slice_info:
            print(f"       slices: {'; '.join(slice_info[:4])}")
    except Exception as e:
        elapsed = time.time() - t0
        row["status"] = f"ERR:{type(e).__name__}"
        row["time_s"] = elapsed
        print(
            f"  [{i + 1:2d}] {fname:<25s}: [ERR] {type(e).__name__}: {str(e)[:70]} [{elapsed:.1f}s]"
        )
    records.append(row)

# 输出报告
out_dir = ROOT / "scripts/cond_diag" / "output"
out_dir.mkdir(exist_ok=True)
df = pd.DataFrame(records)
df.to_csv(out_dir / "short_run_test.csv", index=False)

elapsed = time.time() - t_start
print(f"\n总耗时: {elapsed:.0f}s")
print(f"结果保存: {out_dir / 'short_run_test.csv'}")

# 汇总
ok = sum(1 for r in records if r.get("status") == "OK")
print(f"成功: {ok}/{len(records)}")

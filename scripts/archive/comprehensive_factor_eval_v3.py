"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC /
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""

import os
import pathlib
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

CACHE = "data_cache/market_data/daily"
OUTPUT_DIR = pathlib.Path("output/temp/evaluation/four_dimensions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("  全面因子评估 v3 — 新增北向/资金流因子")
print("=" * 75)

# ═══════ 1. 加载行情数据 ═══════
print("\n[1/4] 加载数据...")
t0 = time.time()
dates = sorted(
    [
        d.split("=")[1]
        for d in os.listdir(f"{CACHE}/stock_daily")
        if d.startswith("date=")
    ]
)
dates = [d for d in dates if "2025-09-01" <= d <= "2026-06-26"]

all_dfs = []
for dt in dates:
    try:
        df = pd.read_parquet(f"{CACHE}/stock_daily/date={dt}/data.parquet")
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(dt)
        all_dfs.append(df)
    except:
        continue

full = pd.concat(all_dfs, ignore_index=True)
full["symbol"] = full["symbol"].str.upper().str.strip()

c = (
    full.pivot_table(index="date", columns="symbol", values="close")
    .sort_index()
    .astype(np.float64)
)
c = c.dropna(axis=1, thresh=60)
v = (
    full.pivot_table(index="date", columns="symbol", values="volume")
    .sort_index()
    .astype(np.float64)
)
v = v[c.columns.intersection(v.columns)]
a = (
    full.pivot_table(index="date", columns="symbol", values="amount")
    .sort_index()
    .astype(np.float64)
)
a = a[c.columns.intersection(a.columns)]
h = (
    full.pivot_table(index="date", columns="symbol", values="high")
    .sort_index()
    .astype(np.float64)
)
h = h[c.columns.intersection(h.columns)]
l_ = (
    full.pivot_table(index="date", columns="symbol", values="low")
    .sort_index()
    .astype(np.float64)
)
l_ = l_[c.columns.intersection(l_.columns)]
rets = c.pct_change()
S = c.shape[1]
print(f"  OHLCV: {S} stocks x {len(c)} days ({time.time() - t0:.1f}s)", flush=True)

# ── 加载北向数据 ──
print("  加载北向数据...", flush=True)
nh_dir = f"{CACHE}/north_holdings"
nh_dates = sorted(
    [d.split("=")[1] for d in os.listdir(nh_dir) if d.startswith("date=")]
)
# Filter to 2025-09-01 and later
nh_dates = [d for d in nh_dates if d >= "2025-09-01"]
all_nh = []
for dt in nh_dates:
    try:
        df = pd.read_parquet(f"{nh_dir}/date={dt}")
        df["date"] = pd.to_datetime(dt)
        all_nh.append(df)
    except:
        continue

if all_nh:
    nh_full = pd.concat(all_nh, ignore_index=True)
    nh_full["symbol"] = nh_full["symbol"].str.upper()
    print(f"  北向: {len(nh_full)} rows, {nh_full['date'].nunique()} days")

    # Forward fill to align with trading calendar
    nh_panel = nh_full.pivot_table(index="date", columns="symbol", values="hold_ratio")
    nh_panel = nh_panel.reindex(c.index, method="ffill").fillna(0)
    nh_change = nh_panel.diff()
    print(f"  NH panel: {nh_panel.shape}")

# ── 加载资金流向数据 ──
print("  加载资金流向数据...", flush=True)
mf_dir = f"{CACHE}/money_flow"
mf_dates_all = sorted(
    [d.split("=")[1] for d in os.listdir(mf_dir) if d.startswith("date=")]
)
mf_dates = [d for d in mf_dates_all if "2025-09-01" <= d <= "2026-06-26"]
all_mf = []
for dt in mf_dates:
    try:
        df = pd.read_parquet(f"{mf_dir}/date={dt}")
        df["date"] = pd.to_datetime(dt)
        all_mf.append(df)
    except:
        continue

if all_mf:
    mf_full = pd.concat(all_mf, ignore_index=True)
    mf_full["symbol"] = mf_full["symbol"].str.upper()
    print(f"  资金流向: {len(mf_full)} rows, {mf_full['date'].nunique()} days")

    mf_super_large = mf_full.pivot_table(
        index="date", columns="symbol", values="super_large_net_inflow"
    )
    mf_large = mf_full.pivot_table(
        index="date", columns="symbol", values="large_net_inflow"
    )
    mf_medium = mf_full.pivot_table(
        index="date", columns="symbol", values="medium_net_inflow"
    )
    mf_small = mf_full.pivot_table(
        index="date", columns="symbol", values="small_net_inflow"
    )
    mf_net = mf_full.pivot_table(index="date", columns="symbol", values="net_inflow")
    print(f"  MF panels: {mf_net.shape}")

# ── Forward returns ──
fwd_rets = {}
for period in [1, 5, 10, 20]:
    fr = (c.shift(-period) / c.values - 1).iloc[:-period]
    fwd_rets[period] = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")

all_factors = defaultdict(list)


def eval_panel(fp):
    if fp is None or fp.empty or fp.shape[1] < 30:
        return None
    result = {"n_stocks": fp.shape[1]}
    for period in [1, 5, 10, 20]:
        fr = fwd_rets[period]
        common_d = fp.index.intersection(fr.index)
        if len(common_d) < 20:
            continue
        fp_a = fp.loc[common_d]
        fr_a = fr.loc[common_d]
        valid = fp_a.notna().any(axis=1)
        fp_a = fp_a[valid]
        fr_a = fr_a[valid]
        if len(fp_a) < 20:
            continue
        try:
            ic_s = cross_sectional_ic(fp_a, fr_a, method="rank", min_stocks=30).dropna()
        except:
            continue
        if len(ic_s) < 15:
            continue
        s = ic_summary(ic_s)
        result[f"ic_{period}d"] = round(s["ic_mean"], 4)
        result[f"ir_{period}d"] = round(s["ic_ir"], 4)
        result[f"pos_{period}d"] = round(s["ic_positive_ratio"], 3)
        result[f"n_dates_{period}d"] = len(ic_s)
    return result


def add_factors(cat, d):
    for name, fp in d.items():
        if fp is None or (hasattr(fp, "empty") and fp.empty):
            continue
        r = eval_panel(fp)
        if r:
            all_factors[cat].append((name, r))


# ═══════ 2. 计算已有因子（v2版本） ═══════
print("\n[2/4] 计算已有因子(v2)...", flush=True)
exec(open("scripts/comprehensive_factor_eval_v2_data.py").read()) if False else None
# We'll just run the new factor additions and load v2 results

# ═══════ 3. 新增: 北向资金因子 ═══════
print("\n[3/4] 新增因子计算...", flush=True)

north_factors = {}
if all_nh:
    # North bound holding ratio (level)
    north_factors["north_hold_ratio"] = nh_panel
    # Change in holding ratio
    north_factors["north_hold_change"] = nh_change
    # North momentum (5d change)
    north_factors["north_momentum_5d"] = nh_panel.diff(5) / nh_panel.replace(
        0, np.nan
    ).clip(lower=1e-6)
    # North divergence: price vs north flow
    north_factors["north_divergence"] = -nh_change.rank(
        axis=1, pct=True
    ) * c.pct_change(5).rank(axis=1, pct=True)
    # North + price confirmation
    price_up = (c.pct_change(5) > 0).astype(float)
    north_up = (nh_change > 0).astype(float)
    north_factors["north_price_confirm"] = (
        (price_up * north_up).fillna(0).replace(0, np.nan)
    )

    add_factors("2_进攻Alpha", north_factors)
    print(
        f"  北向: {len(north_factors)} panels, {len(all_factors['2_进攻Alpha']) - 0} OK",
        flush=True,
    )

# ═══════ 4. 新增: 资金流向因子 ═══════
money_flow_factors = {}
if all_mf:
    money_flow_factors["mf_super_large_net"] = mf_super_large
    money_flow_factors["mf_large_net"] = mf_large
    money_flow_factors["mf_medium_net"] = mf_medium
    money_flow_factors["mf_small_net"] = mf_small
    money_flow_factors["mf_total_net"] = mf_net
    # Main force (super large + large)
    money_flow_factors["mf_main_force"] = mf_super_large + mf_large
    # Main force ratio
    money_flow_factors["mf_main_force_ratio"] = (
        mf_super_large + mf_large
    ) / mf_net.abs().replace(0, np.nan)
    # Retail vs main force divergence
    money_flow_factors["mf_retail_vs_main"] = (mf_small + mf_medium) - (
        mf_super_large + mf_large
    )
    # Super large flow cumulative
    money_flow_factors["mf_super_large_cum_5d"] = mf_super_large.rolling(5).sum()

    add_factors("4_短线题材", money_flow_factors)
    print(f"  资金流向: {len(money_flow_factors)} panels, OK", flush=True)

# ═══════ 5. 加载v2已有结果 ═══════
v2_path = OUTPUT_DIR / "comprehensive_eval_v2.csv"
if v2_path.exists():
    v2_df = pd.read_csv(v2_path)
    for _, row in v2_df.iterrows():
        all_factors[row["category"]].append((row["factor"], row.to_dict()))
    print(f"  加载v2: {len(v2_df)} factors", flush=True)

# ═══════ 6. 输出 ═══════
print("\n[4/4] 输出结果...", flush=True)
total = sum(len(v) for v in all_factors.values())
print(f"  总计: {total} 个因子面板", flush=True)

# Deduplicate (v3 may overlap with v2)
seen = set()
unique_factors = defaultdict(list)
for cat, items in all_factors.items():
    for name, r in items:
        if name not in seen:
            seen.add(name)
            unique_factors[cat].append((name, r))

all_rows = []
for cat, items in unique_factors.items():
    for name, r in items:
        row = {"category": cat, "factor": name}
        if isinstance(r, dict):
            row.update(r)
        all_rows.append(row)

results_df = pd.DataFrame(all_rows)
results_df.to_csv(OUTPUT_DIR / "comprehensive_eval_v3.csv", index=False)
results_df.to_parquet(OUTPUT_DIR / "comprehensive_eval_v3.parquet")

print(f"\n  结果保存: {OUTPUT_DIR}/comprehensive_eval_v3.csv")
print("  因子分布:")
for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
    cnt = len([x for x in all_rows if x["category"] == cat])
    print(f"    {cat}: {cnt}")
print(f"  新增: 北向({len(north_factors)}) + 资金流向({len(money_flow_factors)})")

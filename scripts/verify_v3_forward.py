"""v3 信号前瞻验证 - 快速版 (缓存 close prices)"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util

spec = importlib.util.spec_from_file_location(
    "v3", PROJECT_ROOT / "scripts/agent10_integrate_v3.py"
)
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)

FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors_all/2026"
files = sorted(FACTORS_DIR.glob("factors_*.csv"))
print(f"总交易日数: {len(files)}")

# 预加载价格 (新约定下 close 全 NaN, 用 price_no_fq)
print("预加载价格 ...")
t0 = time.time()
close_dict = {}
for f in files:
    date = f.name.replace("factors_", "").replace(".csv", "")
    # 用 price_no_fq (新约定) 或 close (旧约定) - 谁 notna 多用谁
    df_price = pd.read_csv(f, usecols=["instrument", "price_no_fq"])
    s_pf = df_price.set_index("instrument")["price_no_fq"]
    if s_pf.notna().sum() > 1000:
        s = s_pf
    else:
        df_close = pd.read_csv(f, usecols=["instrument", "close"])
        s = df_close.set_index("instrument")["close"]
        if s.notna().sum() < 1000:
            continue
    close_dict[date] = s
print(f"  done in {time.time() - t0:.1f}s, {len(close_dict)} valid dates")

# Step 1: consensus
score_z, ic = v3.step1_load()
consensus = v3.step2_consensus(score_z, ic, min_groups=2)
consensus = v3.step3_dedup(consensus)
print(f"核心因子: {len(consensus)} 个: {consensus.index.tolist()}")

# 每天选股 + 前瞻收益
HOLD_HORIZONS = [1, 3, 5]
results = []
date_list = [f.name.replace("factors_", "").replace(".csv", "") for f in files]
date_to_idx = {d: i for i, d in enumerate(date_list)}
valid_dates = list(close_dict.keys())

for i, f in enumerate(files[:-5]):
    date = f.name.replace("factors_", "").replace(".csv", "")
    if date not in close_dict:
        continue
    # 数据约定 2026-05-22 翻转, 老日期 is_suspended/risk_flag 语义相反
    # v3 step5_pick 用的是新约定, 对老日期会过滤掉几乎所有股票
    if date < "20260522":
        continue
    try:
        picks = v3.step5_pick(consensus, date, 2)
    except Exception as e:
        continue
    if len(picks) < 10:
        continue
    top10 = picks.head(10).copy()
    top10["signal_date"] = date

    # T 日 close
    top10["close_t0"] = top10["instrument"].map(close_dict[date])

    # T+N 日 close
    for h in HOLD_HORIZONS:
        if i + h < len(date_list) and date_list[i + h] in close_dict:
            future_date = date_list[i + h]
            top10[f"close_t{h}"] = top10["instrument"].map(close_dict[future_date])
            top10[f"ret_{h}d"] = (top10[f"close_t{h}"] / top10["close_t0"]) - 1.0
        else:
            top10[f"ret_{h}d"] = np.nan

    results.append(
        top10[
            ["signal_date", "instrument", "total_score"]
            + [f"ret_{h}d" for h in HOLD_HORIZONS]
        ]
    )

if not results:
    print("❌ 无数据")
    sys.exit(1)

all_picks = pd.concat(results, ignore_index=True)
out = (
    PROJECT_ROOT
    / "data_cache/temp/evaluation/phase1_2026/integration_v3/forward_returns.csv"
)
all_picks.to_csv(out, index=False)
print(f"\n保存: {out}")

# 汇总
print("\n" + "=" * 70)
print("v3 Top 10 等权组合 - 前瞻收益")
print("=" * 70)
print(f"样本: {all_picks['signal_date'].nunique()} 天, {len(all_picks)} stock-day")
for h in HOLD_HORIZONS:
    sub = all_picks.dropna(subset=[f"ret_{h}d"])
    if len(sub) == 0:
        continue
    mean_ret = sub[f"ret_{h}d"].mean()
    median_ret = sub[f"ret_{h}d"].median()
    win_rate = (sub[f"ret_{h}d"] > 0).mean()
    std = sub[f"ret_{h}d"].std()
    print(
        f"  {h:>2d}日持有: mean={mean_ret * 100:+.3f}%  median={median_ret * 100:+.3f}%  "
        f"胜率={win_rate * 100:.1f}%  std={std * 100:.3f}%  样本={len(sub)}"
    )

# IC 估算
print("\n" + "=" * 70)
print("score vs ret 的日均秩相关 (proxy IC)")
print("=" * 70)
for h in HOLD_HORIZONS:
    sub = all_picks.dropna(subset=[f"ret_{h}d", "total_score"])
    if len(sub) < 30:
        continue
    ics = []
    for _d, g in sub.groupby("signal_date"):
        if len(g) < 5:
            continue
        s_corr = g["total_score"].rank().corr(g[f"ret_{h}d"].rank())
        if not np.isnan(s_corr):
            ics.append(s_corr)
    if ics:
        print(
            f"  {h:>2d}日: mean IC={np.mean(ics):+.4f}  std={np.std(ics):.4f}  "
            f"IC>0比例={np.mean([ic > 0 for ic in ics]) * 100:.1f}%  n_days={len(ics)}"
        )

# 对比基准: 随机 10 只 (从同一 universe)
print("\n" + "=" * 70)
print("基准: 同 universe 内随机 10 只 (近 10 天平均)")
print("=" * 70)
# 用最近 10 天 (post-05-22, 新约定)
last10_files = [f for f in files[-15:] if f.name[8:16] >= "20260522"][-10:]
random_returns = []
for f in last10_files:
    date = f.name.replace("factors_", "").replace(".csv", "")
    df = pd.read_csv(
        f,
        usecols=[
            "instrument",
            "price_no_fq",
            "market_cap",
            "is_st",
            "is_suspended",
            "risk_flag",
        ],
    )
    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
        & (df["price_no_fq"] > 0)
    )
    df = df[filt]
    if len(df) < 10:
        continue
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    if len(df) < 10:
        continue
    rnd = df.sample(10, random_state=42)
    idx = date_list.index(date)
    if idx + 1 < len(date_list):
        future = date_list[idx + 1]
        f_df = pd.read_csv(files[idx + 1], usecols=["instrument", "price_no_fq"])
        merged = rnd.merge(
            f_df.rename(columns={"price_no_fq": "f_price"}), on="instrument"
        )
        merged["ret"] = merged["f_price"] / merged["price_no_fq"] - 1
        random_returns.append(merged["ret"].mean())
print(
    f"  随机基准 1日均收益: {np.mean(random_returns) * 100:+.3f}% "
    f"(±{np.std(random_returns) * 100:.3f}%)  样本: {len(random_returns)} 天"
)

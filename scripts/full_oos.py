"""全面 OOS: 5 日持有 + monthly rebalance + 新 regime + 多策略组合 + Barra 拆解

改进点 (vs 60 天版本):
  1. 5 日持有 (减换手)
  2. 月度调仓 (再减换手)
  3. 因子过滤: 只用 |IC IR| > 0.5 的因子 (or top N by combined IC)
  4. 新 regime: HS300 vs 创业板 20 日强弱
  5. 多策略组合: v3 60% + v2 10% + cash 30% (风险调整)
  6. Barra 风格拆解: size/beta/momentum/value/growth/quality 的 alpha 来源
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

import importlib.util

spec = importlib.util.spec_from_file_location(
    "v3", PROJECT_ROOT / "scripts/agent10_integrate_v3.py"
)
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)

FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors_all/2026"
INDEX_DIR = PROJECT_ROOT / "data_cache/market_data/daily/index_daily"
OUT_DIR = (
    PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v3/full_oos"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HOLD_DAYS = 5
REBALANCE_FREQ = 5  # 每 5 个交易日再平衡 (月内多次)
IC_IR_THRESHOLD = 0.5  # 因子过滤阈值
TOP_N_FACTORS = 8  # 或者只取 top N
BARRA_STYLES = [
    "size",
    "beta",
    "momentum",
    "residual_volatility",
    "earnings_yield",
    "growth",
    "leverage",
    "liquidity",
    "non_linear_size",
]

# ========== Step 1: 加载所有数据 ==========
print("=" * 70)
print("Step 1: 加载数据")
print("=" * 70)
files = sorted(FACTORS_DIR.glob("factors_*.csv"))
date_list = [f.name.replace("factors_", "").replace(".csv", "") for f in files]
print(f"因子数据: {len(files)} 天 ({date_list[0]} ~ {date_list[-1]})")

# 加载价格
print("\n加载价格 ...")
t0 = time.time()
price_dict = {}
for f in files:
    date = f.name.replace("factors_", "").replace(".csv", "")
    df_p = pd.read_csv(f, usecols=["instrument", "price_no_fq"])
    s = df_p.set_index("instrument")["price_no_fq"]
    if s.notna().sum() < 1000:
        df_c = pd.read_csv(f, usecols=["instrument", "close"])
        s = df_c.set_index("instrument")["close"]
        if s.notna().sum() < 1000:
            continue
    price_dict[date] = s
print(f"  {len(price_dict)} dates, {time.time() - t0:.1f}s")

# 加载 HS300 / 创业板 指数
print("\n加载指数 (HS300 + 创业板) ...")
idx_data = []
for f in sorted(INDEX_DIR.glob("date=2026-*")):
    d = pq.read_table(f).to_pandas()
    idx_data.append(d)
idx_df = pd.concat(idx_data, ignore_index=True)
idx_df["date"] = pd.to_datetime(idx_df["date"]).dt.strftime("%Y%m%d")
hs300 = (
    idx_df[idx_df["index_code"] == "000300.SH"].set_index("date")["close"].sort_index()
)
cyb = (
    idx_df[idx_df["index_code"] == "399006.SZ"].set_index("date")["close"].sort_index()
)
print(f"  HS300: {len(hs300)} days, range {hs300.index[0]} ~ {hs300.index[-1]}")
print(f"  创业板: {len(cyb)} days, range {cyb.index[0]} ~ {cyb.index[-1]}")

# 大盘基准 (中盘 universe 等权)
print("\n加载因子 (用于 Barra 拆解) ...")
factor_files_dict = {}
for f in files:
    date = f.name.replace("factors_", "").replace(".csv", "")
    factor_files_dict[date] = f

# 加载 consensus
print("\n加载 consensus ...")
score_z, ic = v3.step1_load()
consensus = v3.step2_consensus(score_z, ic, min_groups=2)
consensus_full = consensus.copy()
consensus = v3.step3_dedup(consensus)
print(f"  全 consensus: {len(consensus_full)}, 去相关后: {len(consensus)}")

# ========== Step 2: 因子过滤 - 用 agent 的 IC IR 数据 ==========
print("\n" + "=" * 70)
print("Step 2: 因子过滤 (按 combined |IC|)")
print("=" * 70)
# 加载所有 agent top30 的 ic_ir, 取每个因子的最大 ic_ir
agent_ic_ir = {}
AGENT_FILES = [
    ("HS300", "data_cache/temp/evaluation/phase1_2026/agents/agent1_hs300_top30.csv"),
    ("ZZ500", "data_cache/temp/evaluation/phase1_2026/agents/agent2_zz500_top30.csv"),
    ("ZZ1000", "data_cache/temp/evaluation/phase1_2026/agents/agent3_zz1000_top30.csv"),
    ("Value", "data_cache/temp/evaluation/phase1_2026/agents/agent7_value_top30.csv"),
    ("Growth", "data_cache/temp/evaluation/phase1_2026/agents/agent8_growth_top30.csv"),
    ("Cycle", "data_cache/temp/evaluation/phase1_2026/agents/agent9_cycle_top30.csv"),
]
# 加载 K4/K8/K12 的 ic_ir 字段 (如果有)
for agent_name, fname in [
    ("K4", "agent4_K4_all_top10.csv"),
    ("K8", "agent5_K8_all_top10.csv"),
    ("K12", "agent6_K12_all_top10.csv"),
]:
    path = f"data_cache/temp/evaluation/phase1_2026/agents/{fname}"
    AGENT_FILES.append((agent_name, path))

for name, path in AGENT_FILES:
    try:
        d = pd.read_csv(path)
        if "factor" in d.columns and "ic_ir" in d.columns:
            for _, row in d.iterrows():
                f = row["factor"]
                ir = abs(row["ic_ir"]) if pd.notna(row["ic_ir"]) else 0
                if f not in agent_ic_ir or ir > agent_ic_ir[f]:
                    agent_ic_ir[f] = ir
    except Exception as e:
        print(f"  [skip] {name}: {e}")

# 按 |IC IR| 排序
factor_ir = pd.Series(agent_ic_ir).sort_values(ascending=False)
print("  因子按 |IC IR| 排序 (top 20):")
print(factor_ir.head(20).to_string())

# 过滤: 取 |IC IR| > 阈值 且 在 consensus 里
consensus["max_ic_ir"] = consensus.index.map(factor_ir).fillna(0)
filtered = consensus[consensus["max_ic_ir"] >= IC_IR_THRESHOLD].sort_values(
    "max_ic_ir", ascending=False
)
if len(filtered) < 4:
    filtered = consensus.sort_values(
        "combined_ic_abs" if "combined_ic_abs" in consensus.columns else "combined_ic",
        ascending=False,
    ).head(TOP_N_FACTORS)
filtered_factors = filtered.index.tolist()
print(f"\n  过滤后: {len(filtered_factors)} 因子")
print(f"  {filtered_factors}")

# ========== Step 3: 选股函数 (v2 / v3 / v3_filtered) ==========
print("\n" + "=" * 70)
print("Step 3: 选股函数")
print("=" * 70)


def basic_filter(df, date):
    """根据日期应用新/旧约定"""
    filt = (df["is_st"] == 0) & (df["market_cap"] > 0)
    if date < "20260522":
        filt = filt & (df["is_suspended"] == 0) & (df["risk_flag"] == 0)
    else:
        filt = filt & (df["is_suspended"] == 1) & (df["risk_flag"] == 1)
    if "price_no_fq" in df.columns and df["price_no_fq"].notna().sum() > 1000:
        filt = filt & (df["price_no_fq"] > 0)
    return filt


def pick_v2(date, top_n=10):
    """v2 风格: 高 IC 因子 (rank 高) 等权"""
    if date not in factor_files_dict:
        return []
    df = pd.read_csv(factor_files_dict[date])
    filt = basic_filter(df, date)
    df = df[filt].copy()
    if len(df) < 100:
        return []
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    facs = [f for f in filtered_factors if f in df.columns]
    if not facs:
        return []
    # v2: rank 高 → 高 IC (假设 IC 方向已固定, v2 是高 VROC 高波 风格)
    # 这里用 absolute rank (跟原来 v2 一致)
    ranks = df[facs].rank(pct=True, na_option="bottom")
    df["score"] = ranks.mean(axis=1)
    return df.sort_values("score", ascending=False).head(top_n)["instrument"].tolist()


def pick_v3(date, top_n=10):
    """v3 风格: rank * sign(combined_ic) 等权 (用 filtered 因子)"""
    if date not in factor_files_dict:
        return []
    df = pd.read_csv(factor_files_dict[date])
    filt = basic_filter(df, date)
    df = df[filt].copy()
    if len(df) < 100:
        return []
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    facs = [f for f in filtered_factors if f in df.columns]
    if not facs:
        return []
    signed = pd.DataFrame(index=df.index)
    for f in facs:
        ic_sign = np.sign(filtered.loc[f, "combined_ic"])
        if ic_sign == 0:
            ic_sign = 1.0
        r = df[f].rank(pct=True, na_option="bottom")
        signed[f] = r * ic_sign
    df["score"] = signed.mean(axis=1)
    return df.sort_values("score", ascending=False).head(top_n)["instrument"].tolist()


# 预计算每日选股
print("\n预计算 v2 选股 ...")
t0 = time.time()
v2_daily = {d: pick_v2(d) for d in date_list if d in price_dict}
print(
    f"  {sum(1 for v in v2_daily.values() if len(v) >= 10)}/{len(v2_daily)} 天, {time.time() - t0:.1f}s"
)

print("预计算 v3 (filtered) 选股 ...")
t0 = time.time()
v3_daily = {d: pick_v3(d) for d in date_list if d in price_dict}
print(
    f"  {sum(1 for v in v3_daily.values() if len(v) >= 10)}/{len(v3_daily)} 天, {time.time() - t0:.1f}s"
)

# 基准 (中盘 100 等权)
print("预计算基准 (中盘 100) ...")
bench_daily = {}
for d in date_list:
    if d not in price_dict:
        continue
    df = pd.read_csv(
        factor_files_dict[d],
        usecols=[
            "instrument",
            "market_cap",
            "is_st",
            "is_suspended",
            "risk_flag",
            "price_no_fq",
        ],
    )
    filt = basic_filter(df, d)
    df = df[filt]
    if len(df) < 100:
        continue
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    if len(df) > 100:
        df = df.sample(100, random_state=42)
    bench_daily[d] = df["instrument"].tolist()

# ========== Step 4: 新 regime (HS300 vs 创业板 20 日强弱) ==========
print("\n" + "=" * 70)
print("Step 4: 新 regime - HS300 vs 创业板 20 日动量差")
print("=" * 70)
# 计算每日 20 日 HS300/创业板 收益差
hs300_ret_20 = hs300.pct_change(20)
cyb_ret_20 = cyb.pct_change(20)
# 索引 date 是 str, 转成 pd.DatetimeIndex 比较
hs300_ret_20.index = pd.to_datetime(hs300_ret_20.index)
cyb_ret_20.index = pd.to_datetime(cyb_ret_20.index)

# 转换 date_list 为 datetime
date_dt = pd.to_datetime(date_list)


# 对每个交易日, 找最近的指数日期
def get_regime(d_str):
    d = pd.to_datetime(d_str)
    # 找最近的指数数据
    h_idx = hs300_ret_20.index[hs300_ret_20.index <= d]
    c_idx = cyb_ret_20.index[cyb_ret_20.index <= d]
    if len(h_idx) == 0 or len(c_idx) == 0:
        return None, None
    h = hs300_ret_20.loc[h_idx[-1]]
    c = cyb_ret_20.loc[c_idx[-1]]
    return h, c


# 对齐 + 强弱
regime = {}
for d in date_list:
    h, c = get_regime(d)
    if h is None or c is None:
        continue
    if pd.isna(h) or pd.isna(c):
        regime[d] = "v3"  # 数据不足默认防御
        continue
    # 创业板 > HS300 → 创业板强势 (成长/小盘占优) → v2 风格
    # HS300 > 创业板 → 大盘/价值占优 → v3 风格
    diff = c - h
    regime[d] = "v2" if diff > 0 else "v3"

print(
    f"  regime 分布: v2={sum(1 for v in regime.values() if v == 'v2')}, "
    f"v3={sum(1 for v in regime.values() if v == 'v3')}"
)

# ========== Step 5: 5 日持有 + 5 日调仓 回测 ==========
print("\n" + "=" * 70)
print("Step 5: 5 日持有回测")
print("=" * 70)


def rebalance_dates(start, end, freq=REBALANCE_FREQ):
    """生成调仓日"""
    sub = [d for d in date_list if start <= d <= end and d in price_dict]
    return sub[::freq]


def backtest_5d(picks_daily, start_idx, end_idx, label):
    """5 日持有: 调仓日 T 选股, T+1 到 T+5 等权持有"""
    pnl = []
    for i in range(start_idx, end_idx - HOLD_DAYS + 1):
        d = date_list[i]
        if d not in picks_daily or not picks_daily[d]:
            continue
        # 调仓日用 d 选股, 持有 T+1 ~ T+5
        insts = picks_daily[d]
        rets = []
        for h in range(1, HOLD_DAYS + 1):
            if i + h >= len(date_list):
                break
            t1 = date_list[i + h]
            if t1 not in price_dict:
                continue
            t0_p = price_dict[d]
            t1_p = price_dict[t1]
            r = [
                (t1_p[s] / t0_p[s] - 1)
                for s in insts
                if s in t0_p.index and s in t1_p.index
            ]
            rets.extend(r)
        if not rets:
            continue
        # 5 日累计
        pnl.append({"date": d, "ret_5d": np.mean(rets), "n_stocks": len(insts)})
    return pd.DataFrame(pnl)


# 找 5 日调仓日
oos_start = max(20, 0)  # 留 20 天做 regime 计算
oos_end = len(date_list) - HOLD_DAYS
print(
    f"  OOS 窗口: {date_list[oos_start]} ~ {date_list[oos_end - 1]} ({oos_end - oos_start} 天)"
)

# 跑回测
print("  计算各策略 5 日 forward return ...")
v2_pnl = backtest_5d(v2_daily, oos_start, oos_end, "v2")
v3_pnl = backtest_5d(v3_daily, oos_start, oos_end, "v3")
bench_pnl = backtest_5d(bench_daily, oos_start, oos_end, "bench")


# Switch: 调仓日根据 regime 选 v2 或 v3
def get_switch_pick(d, regime_map):
    r = regime_map.get(d, "v3")
    return v2_daily.get(d, []) if r == "v2" else v3_daily.get(d, [])


switch_daily = {d: get_switch_pick(d, regime) for d in date_list}
sw_pnl = backtest_5d(switch_daily, oos_start, oos_end, "switch")

# 多策略组合: v3 60% + v2 10% + cash 30% (用 v3_pnl + v2_pnl 组合)
merged = v3_pnl.rename(columns={"ret_5d": "v3"}).merge(
    v2_pnl.rename(columns={"ret_5d": "v2"}), on="date", how="outer"
)
merged["blend"] = (
    0.6 * merged["v3"].fillna(0) + 0.1 * merged["v2"].fillna(0) + 0.3 * 0
)  # 30% cash

# 大盘 (5 日 return)
mkt_pnl = []
for i in range(oos_start, oos_end - HOLD_DAYS + 1):
    d = date_list[i]
    if d not in price_dict:
        continue
    rets = []
    for h in range(1, HOLD_DAYS + 1):
        if i + h >= len(date_list):
            break
        t1 = date_list[i + h]
        if t1 not in price_dict:
            continue
        t0_p = price_dict[d]
        t1_p = price_dict[t1]
        # 大盘 = 所有 valid close 的 mean
        common = t0_p.dropna().index.intersection(t1_p.dropna().index)
        r = (t1_p[common] / t0_p[common] - 1).mean()
        rets.append(r)
    if rets:
        mkt_pnl.append({"date": d, "ret_5d": np.mean(rets)})
mkt_pnl = pd.DataFrame(mkt_pnl)

# ========== Step 6: Barra 风格拆解 ==========
print("\n" + "=" * 70)
print("Step 6: Barra 风格拆解")
print("=" * 70)


# 对每日 v3 picks, 计算其在 9 个 Barra 风格上的暴露
# 然后看 alpha 来自哪个风格
def calc_barra_exposure(
    picks_daily, factor_files_dict, date_list, oos_start, oos_end, hold_days
):
    """计算 picks 相对全 universe 的 Barra 暴露"""
    exposures = []
    for d in date_list[oos_start : oos_end - hold_days + 1]:
        if d not in picks_daily or not picks_daily[d]:
            continue
        df = pd.read_csv(factor_files_dict[d], usecols=["instrument", *BARRA_STYLES])
        # 基础过滤 (中盘)
        df = df.set_index("instrument")
        df = df.dropna(subset=BARRA_STYLES)
        picks = [s for s in picks_daily[d] if s in df.index]
        if len(picks) < 3:
            continue
        # 相对全 universe 标准化
        z = (df[BARRA_STYLES] - df[BARRA_STYLES].mean()) / df[BARRA_STYLES].std(ddof=0)
        # picks 暴露 = z 在 picks 上的 mean
        pick_exp = z.loc[picks].mean()
        exposures.append({"date": d, **pick_exp.to_dict()})
    return pd.DataFrame(exposures).set_index("date")


barra_df = calc_barra_exposure(
    v3_daily, factor_files_dict, date_list, oos_start, oos_end, HOLD_DAYS
)
print(f"  v3 picks 截面 Barra 暴露 (vs 全 universe z-score, {len(barra_df)} 天均值):")
for s in BARRA_STYLES:
    if s in barra_df.columns:
        m = barra_df[s].mean()
        print(f"    {s:25s}: {m:+.3f}  (picks 在该风格上的相对位置)")

barra_v2_df = calc_barra_exposure(
    v2_daily, factor_files_dict, date_list, oos_start, oos_end, HOLD_DAYS
)
print(
    f"\n  v2 picks 截面 Barra 暴露 (vs 全 universe z-score, {len(barra_v2_df)} 天均值):"
)
for s in BARRA_STYLES:
    if s in barra_v2_df.columns:
        m = barra_v2_df[s].mean()
        print(f"    {s:25s}: {m:+.3f}")

# 对比: 同期 universe 暴露 (随机样本)
print("\n  对照: 中盘 universe 自身暴露 (z=0 基准)")

# ========== Step 7: 汇总输出 ==========
print("\n" + "=" * 70)
print("Step 7: 汇总")
print("=" * 70)


def summarize_5d(pnl, name, mkt_df):
    if len(pnl) == 0:
        return None
    df = pnl.rename(columns={"ret_5d": "ret"}).merge(
        mkt_df.rename(columns={"ret_5d": "mkt"}), on="date", how="inner"
    )
    df["excess"] = df["ret"] - df["mkt"]
    cum = (1 + df["ret"]).cumprod()
    cum_mkt = (1 + df["mkt"]).cumprod()
    total = cum.iloc[-1] - 1
    total_mkt = cum_mkt.iloc[-1] - 1
    n = len(df)
    win = (df["ret"] > 0).mean()
    excess_mean = df["excess"].mean()
    excess_std = df["excess"].std()
    ir = excess_mean / excess_std if excess_std > 0 else 0
    print(f"\n[{name}] {n} 5日区间 ({n * 5 / 5:.0f} 调仓)")
    print(
        f"  累计: {total * 100:+.2f}%  (大盘 {total_mkt * 100:+.2f}%)  excess {(total - total_mkt) * 100:+.2f}%"
    )
    print(f"  5日均: {df['ret'].mean() * 100:+.3f}%  胜率 {win * 100:.1f}%")
    print(f"  excess 均: {excess_mean * 100:+.3f}%  IR: {ir:+.3f}")
    return {
        "name": name,
        "total": total,
        "excess": total - total_mkt,
        "win": win,
        "ir": ir,
        "n": n,
        "daily_ret": df["ret"].mean(),
    }


# blend
if "blend" in merged.columns and len(merged) > 0:
    blend_pnl = merged.dropna(subset=["blend"])[["date", "blend"]].rename(
        columns={"blend": "ret_5d"}
    )
    blend_pnl = blend_pnl.merge(mkt_pnl, on="date", how="inner", suffixes=("", "_mkt"))
    if len(blend_pnl) > 0:
        blend_pnl["excess"] = blend_pnl["ret_5d"] - blend_pnl["ret_5d_mkt"]
        cum = (1 + blend_pnl["ret_5d"]).cumprod()
        print(f"\n[blend 60%v3+10%v2+30%cash] {len(blend_pnl)} 区间")
        print(
            f"  累计: {(cum.iloc[-1] - 1) * 100:+.2f}%  5日均: {blend_pnl['ret_5d'].mean() * 100:+.3f}%  胜率: {(blend_pnl['ret_5d'] > 0).mean() * 100:.1f}%"
        )

# 跑所有
results = []
for pnl, name in [
    (v2_pnl, "v2 (filtered)"),
    (v3_pnl, "v3 (filtered)"),
    (sw_pnl, "Switch (regime)"),
    (bench_pnl, "Benchmark (中盘100)"),
]:
    r = summarize_5d(pnl, name, mkt_pnl)
    if r:
        results.append(r)

# 保存
v2_pnl.to_csv(OUT_DIR / "v2_5d.csv", index=False)
v3_pnl.to_csv(OUT_DIR / "v3_5d.csv", index=False)
sw_pnl.to_csv(OUT_DIR / "switch_5d.csv", index=False)
bench_pnl.to_csv(OUT_DIR / "bench_5d.csv", index=False)
mkt_pnl.to_csv(OUT_DIR / "mkt_5d.csv", index=False)
merged.to_csv(OUT_DIR / "blend.csv", index=False)
barra_df.to_csv(OUT_DIR / "barra_v3.csv")
barra_v2_df.to_csv(OUT_DIR / "barra_v2.csv")

# 累计净值对比
print("\n" + "=" * 70)
print("累计净值对比表")
print("=" * 70)
print(
    f"{'date':12s}  {'v2':>9s}  {'v3':>9s}  {'switch':>9s}  {'bench':>9s}  {'mkt':>9s}  {'blend':>9s}"
)


def get_cum(pnl, col):
    if pnl is None or len(pnl) == 0 or col not in pnl.columns:
        return None
    return (1 + pnl.set_index("date")[col]).cumprod()


cum_v2 = get_cum(v2_pnl, "ret_5d")
cum_v3 = get_cum(v3_pnl, "ret_5d")
cum_sw = get_cum(sw_pnl, "ret_5d")
cum_b = get_cum(bench_pnl, "ret_5d")
cum_m = get_cum(mkt_pnl, "ret_5d")
cum_blend = None
if "blend" in merged.columns:
    cum_blend = (1 + merged.set_index("date")["blend"]).cumprod()

# 关键节点
key_dates = []
n_show = 8
if cum_v2 is not None:
    step = max(1, len(cum_v2) // n_show)
    key_dates = list(cum_v2.index[::step])[:n_show]
    if cum_v2.index[-1] not in key_dates:
        key_dates.append(cum_v2.index[-1])

for d in key_dates:
    row = f"{d:12s}  "
    for cum in [cum_v2, cum_v3, cum_sw, cum_b, cum_m, cum_blend]:
        if cum is not None and d in cum.index:
            row += f"{cum[d]:>9.4f}  "
        else:
            row += f"{'--':>9s}  "
    print(row)

# Regime 命中分析
print("\n" + "=" * 70)
print("Regime 命中分析 (新规则: HS300 vs 创业板 20 日强弱)")
print("=" * 70)
if sw_pnl is not None and len(sw_pnl) > 0:
    sw_pnl["regime"] = sw_pnl["date"].map(regime)
    for r in ["v2", "v3"]:
        sub = sw_pnl[sw_pnl["regime"] == r]
        if len(sub) == 0:
            continue
        cum = (1 + sub["ret_5d"]).prod() - 1
        print(
            f"  在 {r} regime ({len(sub)} 区间): 5日均 {sub['ret_5d'].mean() * 100:+.3f}%  累计 {cum * 100:+.2f}%  胜率 {(sub['ret_5d'] > 0).mean() * 100:.0f}%"
        )
    # Oracle
    if cum_v2 is not None and cum_v3 is not None:
        v2_d = v2_pnl.set_index("date")["ret_5d"]
        v3_d = v3_pnl.set_index("date")["ret_5d"]
        best = pd.DataFrame({"v2": v2_d, "v3": v3_d}).max(axis=1)
        cum_best = (1 + best).prod() - 1
        cum_sw_v = (1 + sw_pnl.set_index("date")["ret_5d"]).prod() - 1
        print(f"\n  Switch 实际: {cum_sw_v * 100:+.2f}%")
        print(f"  Oracle (上界): {cum_best * 100:+.2f}%")
        if cum_best != 0:
            print(f"  Switch / Oracle: {cum_sw_v / cum_best * 100:+.1f}%")

print(f"\n 全部结果保存到: {OUT_DIR}/")
print(" 完成")

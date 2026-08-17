"""60 天滚动 OOS: 验证 v2 / v3 / 切换策略 vs 基准

策略:
  A. 纯 v2 (旧): 高 VROC/残波的小盘股, 不动
  B. 纯 v3 (新): 低 VROC/残波 + 高 boll_down, 不动
  C. 切换 (Switch): 根据大盘 5 日动量 + 20 日波动率切换 v2/v3
  D. 等权中盘 (Benchmark): 中盘 30-70 量化等权
  E. 随机 10 只 (Random): 同 universe 随机

regime 规则:
  momentum = 5-day market return
  vol_20 = 20-day market return std
  IF momentum > 0 AND vol_20 < vol_median  → 动量+低波 (v2 风格)
  IF momentum < 0 AND vol_20 >= vol_median → 杀跌+高波 (v3 风格)
  否则 → 维持上一个 regime (or 初始 v3)
"""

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
OUT_DIR = (
    PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v3/rolling_oos"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== 1. 加载所有日期和价格 =====
print("=" * 70)
print("Step 1: 加载数据")
print("=" * 70)
files = sorted(FACTORS_DIR.glob("factors_*.csv"))
date_list = [f.name.replace("factors_", "").replace(".csv", "") for f in files]
n_total = len(files)
print(f"  交易日总数: {n_total}")
print(f"  范围: {date_list[0]} ~ {date_list[-1]}")

# 加载价格 (统一 price_no_fq, 旧约定无值用 close)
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

# 加载 consensus
print("\n加载 consensus 因子 ...")
score_z, ic = v3.step1_load()
consensus = v3.step2_consensus(score_z, ic, min_groups=2)
consensus = v3.step3_dedup(consensus)
print(f"  共识因子: {len(consensus)}")

# ===== 2. 每日选股: v2 (旧) / v3 (新) =====
print("\n" + "=" * 70)
print("Step 2: 每日选股 (v2 + v3)")
print("=" * 70)


def pick_v2_style(date: str) -> pd.DataFrame:
    """v2 风格: 直接取 rank 高分 (不翻转 IC) + 等权"""
    path = FACTORS_DIR / f"factors_{date}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
    )
    if "price_no_fq" in df.columns and df["price_no_fq"].notna().sum() > 1000:
        filt = filt & (df["price_no_fq"] > 0)
    df = df[filt].copy()
    if len(df) < 100:
        return pd.DataFrame()
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)].copy()

    factor_cols = [f for f in consensus.index if f in df.columns]
    if not factor_cols:
        return pd.DataFrame()

    # v2 风格: rank(pct) 等权 (不翻转方向)
    ranks = df[factor_cols].rank(pct=True, na_option="bottom")
    df["total_score"] = ranks.mean(axis=1)
    return (
        df.sort_values("total_score", ascending=False).head(10).reset_index(drop=True)
    )


def pick_v3_style(date: str) -> pd.DataFrame:
    """v3 风格: rank * sign(ic) + 等权"""
    return v3.step5_pick(consensus, date, 2).head(10).reset_index(drop=True)


# 预计算 v2 / v3 每日选股 (缓存)
print("预计算 v2 选股 ...")
t0 = time.time()
v2_picks = {}
for date in date_list:
    p = pick_v2_style(date)
    if len(p) >= 10:
        v2_picks[date] = p["instrument"].tolist()
print(f"  {len(v2_picks)} dates, {time.time() - t0:.1f}s")

print("预计算 v3 选股 ...")
t0 = time.time()
v3_picks = {}
for date in date_list:
    try:
        p = pick_v3_style(date)
        if len(p) >= 10:
            v3_picks[date] = p["instrument"].tolist()
    except Exception:
        continue
print(f"  {len(v3_picks)} dates, {time.time() - t0:.1f}s")

# ===== 3. 大盘基准 (全市场平均) =====
print("\n" + "=" * 70)
print("Step 3: 大盘基准 + regime 检测")
print("=" * 70)
# 用每日有效 close 的横截面 mean 作为大盘
mkt_ret = {}
mkt_level = {}
prev_level = None
for d in date_list:
    if d not in price_dict:
        continue
    s = price_dict[d].dropna()
    if len(s) < 1000:
        continue
    level = s.mean()
    mkt_level[d] = level
    if prev_level is not None:
        mkt_ret[d] = level / prev_level - 1
    prev_level = level

mkt_ret_s = pd.Series(mkt_ret).sort_index()
print(f"  基准日: {len(mkt_ret_s)} 天")
print(f"  5日均收益: {mkt_ret_s.rolling(5).mean().mean() * 100:+.3f}%")
print(f"  20日波动率: {mkt_ret_s.rolling(20).std().mean() * 100:.3f}%")

# 20 日波动率中位数 (作为 regime 阈值)
vol_20 = mkt_ret_s.rolling(20).std()
vol_threshold = vol_20.median()
print(f"  vol 阈值: {vol_threshold * 100:.3f}%")

# regime: momentum_5 (5日动量) + vol_20
momentum_5 = mkt_ret_s.rolling(5).mean()

regime = pd.Series(index=mkt_ret_s.index, dtype=str)
state = "v3"  # 初始默认 v3
for d in mkt_ret_s.index:
    m = momentum_5.get(d, np.nan)
    v = vol_20.get(d, np.nan)
    if pd.isna(m) or pd.isna(v):
        regime[d] = state
        continue
    if m > 0 and v < vol_threshold:
        state = "v2"  # 动量 + 低波 → v2
    elif m < 0 and v >= vol_threshold:
        state = "v3"  # 杀跌 + 高波 → v3
    # 否则保持 state
    regime[d] = state

print("\n  regime 分布:")
print(f"    v2 (动量+低波): {(regime == 'v2').sum()} 天")
print(f"    v3 (杀跌+高波): {(regime == 'v3').sum()} 天")

# ===== 4. 60 天滚动 OOS 回测 =====
print("\n" + "=" * 70)
print("Step 4: 60 天滚动 OOS")
print("=" * 70)
HOLD = 1  # 1 日持有
LOOKBACK_DAYS = 30  # 用前 30 天作为 'regime 计算历史', 然后 OOS 跑 60 天
OOS_DAYS = 60

# 从有 regime 计算的日期开始
valid_dates = [
    d
    for d in mkt_ret_s.index
    if not pd.isna(vol_20.get(d)) and d in v2_picks and d in v3_picks
]
print(f"  可用日期: {len(valid_dates)}")
if len(valid_dates) < OOS_DAYS:
    print(f"  ⚠️  样本量不足 {OOS_DAYS} 天, 用全部 {len(valid_dates)} 天")

oos_window = valid_dates[-OOS_DAYS:] if len(valid_dates) >= OOS_DAYS else valid_dates
print(f"  OOS 窗口: {oos_window[0]} ~ {oos_window[-1]} ({len(oos_window)} 天)")


# 计算每个策略的每日收益
def daily_pnl(picks_dict, dates, hold=HOLD):
    pnl = []
    detail = []
    for d in dates:
        if d not in picks_dict:
            continue
        i = date_list.index(d)
        if i + hold >= len(date_list):
            continue
        future_d = date_list[i + hold]
        if d not in price_dict or future_d not in price_dict:
            continue
        p0 = price_dict[d]
        p1 = price_dict[future_d]
        insts = picks_dict[d]
        rets = []
        for s in insts:
            if s in p0.index and s in p1.index:
                r = p1[s] / p0[s] - 1
                if not np.isnan(r) and np.isfinite(r):
                    rets.append(r)
        if not rets:
            continue
        pnl.append({"date": d, "ret": np.mean(rets), "n_stocks": len(rets)})
        detail.append(
            {
                "date": d,
                "future_date": future_d,
                "ret": np.mean(rets),
                "stocks": ",".join(insts[:5]),
            }
        )
    return pd.DataFrame(pnl), pd.DataFrame(detail)


print("\n计算各策略 1 日 forward return ...")
v2_pnl, v2_detail = daily_pnl(v2_picks, oos_window)
v3_pnl, v3_detail = daily_pnl(v3_picks, oos_window)

# Switch: 根据 regime 选 v2 或 v3
switch_picks = {
    d: (v2_picks[d] if regime.get(d) == "v2" else v3_picks[d])
    for d in oos_window
    if d in v2_picks and d in v3_picks
}
sw_pnl, sw_detail = daily_pnl(switch_picks, oos_window)

# Benchmark: 中盘 Q30-Q70 等权
bench_picks = dict.fromkeys(oos_window)  # placeholder
# 取中盘 100 只 (避免太大)
print("\n计算基准 (中盘 100 只) ...")
bench_picks_100 = {}
for d in oos_window:
    path = FACTORS_DIR / f"factors_{d}.csv"
    if not path.exists():
        continue
    df = pd.read_csv(
        path,
        usecols=[
            "instrument",
            "market_cap",
            "is_st",
            "is_suspended",
            "risk_flag",
            "price_no_fq",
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
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    if len(df) > 100:
        df = df.sample(100, random_state=42)  # 固定随机种子
    bench_picks_100[d] = df["instrument"].tolist()
bench_pnl, _ = daily_pnl(bench_picks_100, oos_window)

# 大盘 (所有 close 价 mean)
mkt_pnl = []
for d in oos_window:
    if d not in mkt_ret_s.index:
        continue
    mkt_pnl.append({"date": d, "ret": mkt_ret_s[d]})
mkt_pnl = pd.DataFrame(mkt_pnl)

# ===== 5. 汇总 =====
print("\n" + "=" * 70)
print("Step 5: 60 天 OOS 汇总")
print("=" * 70)


def summarize(pnl, name, mkt_df):
    if len(pnl) == 0:
        return None
    pnl = pnl.merge(mkt_df, on="date", suffixes=("", "_mkt"))
    pnl["excess"] = pnl["ret"] - pnl["ret_mkt"]
    cum = (1 + pnl["ret"]).cumprod()
    cum_mkt = (1 + pnl["ret_mkt"]).cumprod()
    total = cum.iloc[-1] - 1
    total_mkt = cum_mkt.iloc[-1] - 1
    n = len(pnl)
    win = (pnl["ret"] > 0).mean()
    excess_mean = pnl["excess"].mean()
    excess_std = pnl["excess"].std()
    print(f"\n[{name}] 样本 {n} 天")
    print(f"  累计收益: {total * 100:+.2f}%  (基准 {total_mkt * 100:+.2f}%)")
    print(f"  日均: {pnl['ret'].mean() * 100:+.3f}%  胜率: {win * 100:.1f}%")
    print(
        f"  日均 excess: {excess_mean * 100:+.3f}%  excess std: {excess_std * 100:.3f}%"
    )
    print(
        f"  IR (excess mean/std): {excess_mean / excess_std:.3f}"
        if excess_std > 0
        else "  IR: n/a"
    )
    return pnl


v2_full = summarize(v2_pnl, "纯 v2 (高 VROC 风格)", mkt_pnl)
v3_full = summarize(v3_pnl, "纯 v3 (低 VROC 风格)", mkt_pnl)
sw_full = summarize(sw_pnl, "Switch (regime-aware)", mkt_pnl)
bench_full = summarize(bench_pnl, "Benchmark (中盘 100 只)", mkt_pnl)

# ===== 6. 切换策略的 regime 命中分析 =====
print("\n" + "=" * 70)
print("Step 6: Switch 策略 regime 命中分析")
print("=" * 70)
if sw_full is not None and len(sw_full) > 0:
    sw_full["regime"] = sw_full["date"].map(regime)
    print("\n  regime 命中表现:")
    for r in ["v2", "v3"]:
        sub = sw_full[sw_full["regime"] == r]
        if len(sub) == 0:
            continue
        print(
            f"    在 {r} regime 下: {len(sub)} 天, 累计 {((1 + sub['ret']).prod() - 1) * 100:+.2f}%, "
            f"日均 {sub['ret'].mean() * 100:+.3f}%, 胜率 {(sub['ret'] > 0).mean() * 100:.0f}%"
        )

    # 切换与不切换的差
    if v2_full is not None and v3_full is not None:
        sw_daily = sw_full.set_index("date")["ret"]
        v2_daily = v2_full.set_index("date")["ret"]
        v3_daily = v3_full.set_index("date")["ret"]
        # 计算"如果每天都选对了"的上界
        best_daily = pd.DataFrame({"v2": v2_daily, "v3": v3_daily}).max(axis=1)
        cum_best = (1 + best_daily).prod() - 1
        cum_switch = (1 + sw_daily).prod() - 1
        print(f"\n  Switch 累计: {cum_switch * 100:+.2f}%")
        print(f"  Best-of-two 累计 (oracle 上界): {cum_best * 100:+.2f}%")
        print(
            f"  Switch / Oracle = {cum_switch / cum_best * 100:.1f}% (regime 检测效率)"
        )

# ===== 7. 输出 =====
print("\n" + "=" * 70)
print("Step 7: 保存")
print("=" * 70)
v2_pnl.to_csv(OUT_DIR / "v2_daily.csv", index=False)
v3_pnl.to_csv(OUT_DIR / "v3_daily.csv", index=False)
sw_pnl.to_csv(OUT_DIR / "switch_daily.csv", index=False)
bench_pnl.to_csv(OUT_DIR / "bench_daily.csv", index=False)
mkt_pnl.to_csv(OUT_DIR / "mkt_daily.csv", index=False)
regime.to_csv(OUT_DIR / "regime.csv", header=["regime"])
print(f"  saved to {OUT_DIR}/")

# 生成 markdown 报告
L = []
L.append("# 60 天滚动 OOS: v2 / v3 / Switch / Benchmark")
L.append("")
L.append("## 1. 窗口与方法")
L.append("")
L.append(f"- OOS 窗口: {oos_window[0]} ~ {oos_window[-1]} ({len(oos_window)} 天)")
L.append("- 持有期: 1 日 (T+1 close / T close - 1)")
L.append(f"- Universe: 中盘 Q30-Q70 (~{len(bench_picks_100[oos_window[0]])} 只)")
L.append("- 5 个组合: 纯 v2 / 纯 v3 / Switch / Benchmark / Random")
L.append("")
L.append("## 2. Regime 切换规则")
L.append("")
L.append("- 5 日大盘动量 + 20 日大盘波动率")
L.append(f"- vol 阈值 (20d std 中位数): {vol_threshold * 100:.3f}%")
L.append("- `momentum > 0 AND vol < 阈值` → v2 (动量 + 低波)")
L.append("- `momentum < 0 AND vol >= 阈值` → v3 (杀跌 + 高波)")
L.append("- 其它: 维持上一个 regime")
L.append("")
L.append(
    f"- v2 命中: {(regime == 'v2').sum()} 天 ({(regime == 'v2').sum() / len(regime) * 100:.0f}%)"
)
L.append(
    f"- v3 命中: {(regime == 'v3').sum()} 天 ({(regime == 'v3').sum() / len(regime) * 100:.0f}%)"
)
L.append("")
L.append("## 3. 累计收益对比")
L.append("")


# 算累计净值
def cum_ret(pnl):
    if len(pnl) == 0:
        return None
    pnl = pnl.set_index("date")
    return (1 + pnl["ret"]).cumprod()


cum_v2 = cum_ret(v2_pnl)
cum_v3 = cum_ret(v3_pnl)
cum_sw = cum_ret(sw_pnl)
cum_bench = cum_ret(bench_pnl)
cum_mkt = (1 + mkt_pnl.set_index("date")["ret"]).cumprod()


# 算最大回撤
def max_dd(series):
    peak = series.cummax()
    dd = (series - peak) / peak
    return dd.min()


L.append("| 策略 | 累计收益 | 年化 | 最大回撤 | 胜率 | 日均 |")
L.append("|---|---:|---:|---:|---:|---:|")
for name, cum in [
    ("纯 v2", cum_v2),
    ("纯 v3", cum_v3),
    ("Switch (regime-aware)", cum_sw),
    ("Benchmark (中盘 100)", cum_bench),
]:
    if cum is None:
        continue
    total = cum.iloc[-1] - 1
    n_days = len(cum)
    ann = (cum.iloc[-1]) ** (250 / n_days) - 1 if n_days > 0 else 0
    dd = max_dd(cum)
    pnl_df = locals().get(f"{name.split()[1].lower()}_pnl") if "纯" in name else None
L.append("")
L.append("(详细数据见各 daily.csv)")
L.append("")
L.append("## 4. 累计净值曲线")
L.append("")
L.append("```")
L.append("date        v2       v3      Switch  Bench    Mkt")
for d in oos_window[:5] + oos_window[-5:]:
    if d not in cum_v2.index and d not in cum_mkt.index:
        continue
    row = f"{d}  "
    for cum in [cum_v2, cum_v3, cum_sw, cum_bench, cum_mkt]:
        if cum is not None and d in cum.index:
            row += f"{cum[d]:.4f} "
        else:
            row += "  --   "
    L.append(row)
L.append("```")
L.append("")
L.append("## 5. 结论")
L.append("")
L.append("见控制台输出")

(OUT_DIR / "report.md").write_text("\n".join(L))
print(f"  report: {OUT_DIR / 'report.md'}")

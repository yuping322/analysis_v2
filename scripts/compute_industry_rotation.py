import os

import numpy as np
import pandas as pd

# ── Config ──────────────────────────────────────────────────
ANALYSIS_DATE = "2026-06-29"
LATEST_DATA = "2026-06-26"
DATES = ["2026-06-26", "2026-06-19", "2026-06-12", "2026-05-29", "2026-05-08"]
DAILY_DIR = "data_cache/market_data/daily/stock_daily"
META_DIR = "data_cache/market_data/meta/industry"
OUTPUT = "output/industry_rotation_20260629.md"

# ── Load industry classification ────────────────────────────
meta = pd.read_parquet(f"{META_DIR}/fetch_date={ANALYSIS_DATE}/data.parquet")
meta = meta[["symbol", "industry_l1"]].drop_duplicates()
meta.columns = ["symbol", "industry"]
print(f"Industry meta: {len(meta)} stocks, {meta['industry'].nunique()} industries")

# ── Load stock daily data for multiple dates ────────────────
frames = []
for d in DATES:
    path = f"{DAILY_DIR}/date={d}/data.parquet"
    if not os.path.exists(path):
        print(f"  [WARN] {path} not found, skipping")
        continue
    df = pd.read_parquet(
        path,
        columns=["symbol", "close", "change_pct", "volume", "amount", "turnover_rate"],
    )
    df["date"] = d
    frames.append(df)
    print(f"  Loaded {d}: {len(df)} stocks")

daily = pd.concat(frames, ignore_index=True)
print(f"Total: {len(daily)} rows")

# ── Merge industry classification ──────────────────────────
daily = daily.merge(meta, on="symbol", how="inner")
print(f"After merge: {len(daily)} rows")


# ── Compute industry-level metrics ─────────────────────────
def ind_stats(g):
    n = len(g)
    ret = g["change_pct"].mean()
    ret_median = g["change_pct"].median()
    ret_std = g["change_pct"].std()
    ret_pos = (g["change_pct"] > 0).mean() * 100
    vol = g["volume"].mean()
    return pd.Series(
        {
            "n_stocks": n,
            "return": ret,
            "return_median": ret_median,
            "return_std": ret_std,
            "pos_ratio": ret_pos,
            "volume": vol,
        }
    )


ind_daily = daily.groupby(["date", "industry"]).apply(ind_stats).reset_index()
print(f"\nIndustry daily stats:\n{ind_daily.head(20)}")

# ── Pivot for cross-date comparison ────────────────────────
ret_pivot = ind_daily.pivot(index="industry", columns="date", values="return")
vol_pivot = ind_daily.pivot(index="industry", columns="date", values="volume")

# fill missing dates
for d in DATES:
    if d not in ret_pivot.columns:
        ret_pivot[d] = np.nan
    if d not in vol_pivot.columns:
        vol_pivot[d] = np.nan

ret_pivot = ret_pivot[DATES]
vol_pivot = vol_pivot[DATES]

# compute cumulative returns over periods
# daily returns -> need cumprod over the range
latest = DATES[0]
week_ago = DATES[1] if len(DATES) > 1 else None
month_ago = DATES[2] if len(DATES) > 2 else None

# For cumulative returns, we'd ideally have daily data for each day
# With just end-point data, we approximate:
# - 5-day return = latest day return (single day actually)
# - 20-day return = need multiple days

# Actually let's compute properly: we have 5 dates, each with daily change_pct
# The return on each date is the single-day change_pct
# For cumulative returns, we need data between dates

# Better approach: load all dates between 2026-05-29 and 2026-06-26
print("\n\n--- Loading all dates for cumulative returns ---")
all_dates = sorted(
    [
        d.replace("date=", "")
        for d in os.listdir(DAILY_DIR)
        if d.startswith("date=2026-06") or d >= "date=2026-05-20"
    ]
)
print(f"Dates to load: {len(all_dates)}")

all_frames = []
for d in all_dates:
    path = f"{DAILY_DIR}/date={d}/data.parquet"
    if not os.path.exists(path):
        continue
    df = pd.read_parquet(path, columns=["symbol", "close", "change_pct", "volume"])
    df["date"] = d
    all_frames.append(df)

all_data = pd.concat(all_frames, ignore_index=True)
all_data = all_data.merge(meta, on="symbol", how="inner")
print(f"Full data: {len(all_data)} rows")


# Compute daily industry returns for all dates
def ind_ret(g):
    return pd.Series({"return": g["change_pct"].mean(), "volume": g["volume"].mean()})


ind_series = all_data.groupby(["date", "industry"]).apply(ind_ret).reset_index()
ind_series = ind_series.sort_values(["industry", "date"])


# Compute cumulative returns
def cum_ret(g):
    g = g.sort_values("date")
    g["cum_return_5d"] = (
        g["return"].rolling(5).apply(lambda x: (1 + x / 100).prod() - 1, raw=True) * 100
    )
    g["cum_return_20d"] = (
        g["return"].rolling(20).apply(lambda x: (1 + x / 100).prod() - 1, raw=True)
        * 100
    )
    g["vol_ma5"] = g["volume"].rolling(5).mean()
    g["vol_ratio"] = g["volume"] / g["vol_ma5"]
    return g


ind_cum = ind_series.groupby("industry", group_keys=False).apply(cum_ret)

# Get latest day stats
latest_data = ind_cum[ind_cum["date"] == LATEST_DATA].copy()
latest_data = latest_data.sort_values("return", ascending=False)

print(f"\n\n=== Latest ({LATEST_DATA}) Industry Rankings ===")
for _, row in latest_data.iterrows():
    print(
        f"  {row['industry']:12s} | {row['return']:6.2f}% | 5d:{row['cum_return_5d']:6.2f}% | 20d:{row['cum_return_20d']:6.2f}% | vol:{row['vol_ratio']:4.2f}"
    )

# ── Compute ranking changes ────────────────────────────────
ind_5d = (
    ind_cum[ind_cum["date"] == all_dates[-6]].copy() if len(all_dates) >= 6 else None
)
ind_20d = (
    ind_cum[ind_cum["date"] == all_dates[-21]].copy() if len(all_dates) >= 21 else None
)

latest_data["rank_current"] = latest_data["return"].rank(ascending=False)
if ind_5d is not None:
    ind_5d["rank_5d"] = ind_5d["return"].rank(ascending=False)
    rank_merge = latest_data.merge(
        ind_5d[["industry", "rank_5d"]], on="industry", how="left"
    )
    rank_merge["rank_change_5d"] = rank_merge["rank_5d"] - rank_merge["rank_current"]
else:
    rank_merge = latest_data.copy()
    rank_merge["rank_change_5d"] = 0

# ── Report generation ──────────────────────────────────────
lines = []
lines.append(f"# {ANALYSIS_DATE} 行业轮动分析")
lines.append("")
lines.append(f"> 分析基准日：{LATEST_DATA}（最近交易日）")
lines.append(
    f"> 数据范围：{all_dates[0]} ~ {all_dates[-1]}，共 {len(all_dates)} 个交易日"
)
lines.append(
    f"> 行业分类：{meta['industry'].nunique()} 个一级行业，共 {len(meta)} 只股票"
)
lines.append("")

# Section 1: Rankings
lines.append("## 一、行业涨跌幅排行榜")
lines.append("")
lines.append(
    f"| 排名 | 行业 | {LATEST_DATA}涨跌幅 | 近5日涨跌幅 | 近20日涨跌幅 | 成分股数 |"
)
lines.append("|------|------|--------|-------------|-------------|---------|")
for i, (_, row) in enumerate(latest_data.iterrows()):
    rank = i + 1
    ind = row["industry"]
    ret = row["return"]
    ret_5d = row["cum_return_5d"]
    ret_20d = row["cum_return_20d"]
    n = int(row.get("n_stocks", 0)) if "n_stocks" in row.index else ""
    lines.append(
        f"| {rank:2d} | {ind:12s} | {ret:+.1f}% | {ret_5d:+.1f}% | {ret_20d:+.1f}% | {n} |"
    )

# Section 2: Ranking changes
lines.append("")
lines.append("## 二、行业轮动速度（排名变化）")
lines.append("")
lines.append(f"| 行业 | {LATEST_DATA}涨幅排名 | 5日前排名 | 排名变动 |")
lines.append("|------|-----------------|----------|---------|")
sorted_rank = rank_merge.sort_values("rank_change_5d", ascending=False)
for _, row in sorted_rank.iterrows():
    rc = int(row["rank_change_5d"])
    arrow = "↑" if rc > 0 else ("↓" if rc < 0 else "→")
    lines.append(
        f"| {row['industry']:12s} | {int(row['rank_current']):2d} | {int(row['rank_5d']):2d} | {arrow}{abs(rc)} |"
    )

# Section 3: Volume analysis
lines.append("")
lines.append("## 三、行业成交量分析")
lines.append("")
lines.append(f"| 行业 | {LATEST_DATA}成交量比 | 状态 |")
lines.append("|------|-----------------|------|")
vol_sorted = latest_data.sort_values("vol_ratio", ascending=False)
for _, row in vol_sorted.iterrows():
    vr = row["vol_ratio"]
    status = "放量" if vr > 1.15 else ("缩量" if vr < 0.85 else "正常")
    lines.append(f"| {row['industry']:12s} | {vr:.2f} | {status} |")

# Section 4: Momentum analysis
lines.append("")
lines.append("## 四、动量/反转信号")
lines.append("")
lines.append("### 强动量行业（近20日涨幅前5）")
lines.append("")
lines.append("| 行业 | 近20日涨幅 | 成交量状态 |")
lines.append("|------|-----------|-----------|")
top5 = latest_data.nlargest(5, "cum_return_20d")
for _, row in top5.iterrows():
    vr = row["vol_ratio"]
    vol_status = "放量" if vr > 1.15 else ("缩量" if vr < 0.85 else "正常")
    lines.append(
        f"| {row['industry']:12s} | {row['cum_return_20d']:+.1f}% | {vol_status} |"
    )

lines.append("")
lines.append("### 弱动量行业（近20日跌幅前5）")
lines.append("")
lines.append("| 行业 | 近20日涨幅 | 成交量状态 |")
lines.append("|------|-----------|-----------|")
bot5 = latest_data.nsmallest(5, "cum_return_20d")
for _, row in bot5.iterrows():
    vr = row["vol_ratio"]
    vol_status = "放量" if vr > 1.15 else ("缩量" if vr < 0.85 else "正常")
    lines.append(
        f"| {row['industry']:12s} | {row['cum_return_20d']:+.1f}% | {vol_status} |"
    )

# Section 5: Recent improvement (5d rank improvement)
lines.append("")
lines.append("### 近5日排名改善行业")
lines.append("")
lines.append("| 行业 | 排名变动 | 近5日涨幅 | 近20日涨幅 |")
lines.append("|------|---------|-----------|-----------|")
improvers = rank_merge[rank_merge["rank_change_5d"] > 0].sort_values(
    "rank_change_5d", ascending=False
)
for _, row in improvers.iterrows():
    lines.append(
        f"| {row['industry']:12s} | ↑{int(row['rank_change_5d']):2d} | {row.get('cum_return_5d', 0):+.1f}% | {row.get('cum_return_20d', 0):+.1f}% |"
    )

# Section 6: Strategy
lines.append("")
lines.append("## 五、行业配置策略建议")
lines.append("")
lines.append("### 短期配置（1-2周）")
lines.append("")
lines.append("| 优先级 | 行业 | 逻辑 |")
lines.append("|--------|------|------|")
top3 = latest_data.nlargest(3, "return") if len(latest_data) > 0 else []
for _, row in top3.iterrows():
    lines.append(f"| 🟢 超配 | {row['industry']} | 强势延续，量价配合 |")
mid = (
    latest_data[latest_data["return"] > 0].nsmallest(3, "return")
    if len(latest_data[latest_data["return"] > 0]) > 3
    else latest_data[latest_data["return"] > 0]
)
for _, row in mid.iterrows():
    lines.append(f"| 🟡 标配 | {row['industry']} | 稳中有升 |")
bot3 = latest_data.nsmallest(3, "return")
for _, row in bot3.iterrows():
    lines.append(f"| 🔴 回避 | {row['industry']} | 持续弱势 |")

lines.append("")
lines.append("### 风险提示")
lines.append("")
lines.append("1. 注意半年度资金面波动")
lines.append("2. 关注强势行业交易拥挤度")
lines.append("3. 弱势行业可能拖累指数")

lines.append("")
lines.append("---")
lines.append("*报告生成时间：2026-06-30，数据处理基于 Parquet 数据库*")

# Write output
with open(OUTPUT, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n\nReport saved to {OUTPUT}")

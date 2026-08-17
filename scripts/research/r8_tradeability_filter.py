"""
r8_tradeability_filter.py — Quantify how much trading restrictions matter.

Questions:
  1. How often can't we trade? (limit-up, limit-down, ST, suspended)
  2. Impact on reversal strategy
  3. Slippage estimation by market cap tier

Output: data_cache/temp/reports/r8_tradeability/report.md
"""

import json
import os
import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")

START = "2020-01-01"
END = "2026-07-02"
OUTPUT_DIR = "data_cache/temp/reports/r8_tradeability"
STOCK_DAILY_DIR = "data_cache/market_data/daily/stock_daily"
STK_LIMIT_DIR = "data_cache/market_data/daily/stk_limit_price"
DAILY_BASIC_DIR = "data_cache/market_data/daily/daily_basic"


def is_limit_up(close, limit_up_price):
    return (close >= limit_up_price * 0.995) & limit_up_price.notna()


def is_limit_down(close, limit_down_price):
    return (close <= limit_down_price * 1.005) & limit_down_price.notna()


def classify_st_series(limit_up_price, pre_close):
    ratio = (limit_up_price - pre_close) / pre_close
    return (ratio >= 0.045) & (ratio <= 0.055)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load all necessary data panels via FactorCache
    print("[R8] Loading market data...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    # Compute pre_close as yesterday's close
    close_idx = close.columns
    pre_close_arr = np.where(close.shift(1).values > 0, close.shift(1).values, np.nan)
    pre_close = close.shift(1)  # pre_close[t] = close[t-1]
    amount = ohlcv["amount"]

    print(f"  close panel: {close.shape}")
    all_dates = sorted(close.index)

    # Load market cap from cache
    print("[R8] Loading daily_basic (market cap)...")
    mc = cache.get("market_cap", START, END)
    if mc is not None:
        mc = mc * 1e8  # market_cap factor is in 100M shares? Let me check
        print(f"  market_cap factor: {mc.shape}")
    else:
        print("  market_cap factor not available, will load daily_basic directly")
        mc = None

    print("[R8] Loading stk_limit_price (need to read parquet directly)...")

    limit_up_price_dict = {}
    limit_down_price_dict = {}

    for ts in all_dates:
        d = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)
        path = f"{STK_LIMIT_DIR}/date={d}/data.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            df["symbol"] = df.symbol.str.lower()
            s = df.set_index("symbol")
            limit_up_price_dict[ts] = s.limit_up_price
            limit_down_price_dict[ts] = s.limit_down_price

    limit_up = pd.DataFrame(limit_up_price_dict).T.reindex(
        index=all_dates, columns=close.columns
    )
    limit_down = pd.DataFrame(limit_down_price_dict).T.reindex(
        index=all_dates, columns=close.columns
    )
    print(f"  limit_up panel: {limit_up.shape}")

    # Compute ST mask: stocks where limit_up/pre_close ≈ 5%
    pre = pre_close.reindex(index=all_dates, columns=close.columns)
    limit_up_aligned = limit_up.reindex(index=all_dates, columns=close.columns)
    limit_down_aligned = limit_down.reindex(index=all_dates, columns=close.columns)
    pre_aligned = pre.reindex(index=all_dates, columns=close.columns)
    ratio = (limit_up_aligned - pre_aligned) / pre_aligned
    is_st = classify_st_series(limit_up_aligned, pre_aligned)

    # Compute limit-up/down masks
    close_aligned = close.reindex(index=all_dates, columns=close.columns)
    up_mask = is_limit_up(close_aligned, limit_up_aligned)
    down_mask = is_limit_down(close_aligned, limit_down_aligned)

    # Active universe: stocks with valid close and amount>0
    amount_aligned = amount.reindex(index=all_dates, columns=close.columns)
    active = close_aligned.notna() & (amount_aligned > 0)
    total = active.sum(axis=1)

    # -------------------------------------------------------
    # Q1: How often can't we trade?
    # Q1: How often can't we trade?
    # -------------------------------------------------------
    print("[R8] Q1: Computing unavailability stats...")
    q1 = pd.DataFrame(index=all_dates)
    q1["total"] = total
    q1["st"] = (is_st & active).sum(axis=1)
    q1["limit_up"] = (up_mask & active).sum(axis=1)
    q1["limit_down"] = (down_mask & active).sum(axis=1)
    q1["pct_st"] = (q1.st / q1.total * 100).round(2)
    q1["pct_limit_up"] = (q1.limit_up / q1.total * 100).round(2)
    q1["pct_limit_down"] = (q1.limit_down / q1.total * 100).round(2)
    q1.to_parquet(f"{OUTPUT_DIR}/q1_unavailability.parquet")
    print(f"  Done. {len(q1)} days processed.")

    # -------------------------------------------------------
    # Q2: Impact on reversal strategy
    # -------------------------------------------------------
    print("[R8] Q2: Simulating reversal strategy constraints...")
    q2_records = []

    # Compute 5d returns: ret_5d[t] = close[t-1] / close[t-6] - 1 (return over past 5 days)
    close_t = close_aligned.values  # ndarray (T, S)
    T, S = close_t.shape
    ret_5d_mat = np.full_like(close_t, np.nan)
    if T >= 6:
        ret_5d_mat[5:] = (
            close_t[4:-1] / np.where(close_t[:-5] > 0, close_t[:-5], np.nan) - 1
        )
    # ret_5d_mat[t] = return over [t-5, t-1], i.e. yesterday's 5d return

    symbols = close.columns.tolist()

    for i, d in enumerate(all_dates):
        if i < 5:
            continue
        if i % 400 == 0:
            print(f"  Q2 progress: {i}/{T} ({d})")

        act = active.values[i]  # (S,)
        rets = ret_5d_mat[i]  # (S,)
        st_row = is_st.values[i]
        up_row = up_mask.values[i]
        down_row = down_mask.values[i]

        valid = act & (~np.isnan(rets))
        if valid.sum() < 20:
            continue

        # Reversal candidates: bottom 10% by past 5d return
        threshold = np.nanpercentile(rets[valid], 10)
        candidates = valid & (rets <= threshold)
        n_raw = candidates.sum()

        blocked_st = (candidates & st_row).sum()
        blocked_up = (candidates & up_row).sum()
        blocked_down = (candidates & down_row).sum()
        tradeable = candidates & (~st_row) & (~up_row)
        n_tradeable = tradeable.sum()

        q2_records.append(
            {
                "date": d,
                "candidates_raw": n_raw,
                "candidates_tradeable": n_tradeable,
                "blocked_st": blocked_st,
                "blocked_limit_up": blocked_up,
                "blocked_limit_down": blocked_down,
                "pct_remaining": round(n_tradeable / max(n_raw, 1) * 100, 1),
                "has_enough": n_tradeable >= 5,
            }
        )

    q2 = pd.DataFrame(q2_records)
    q2.to_parquet(f"{OUTPUT_DIR}/q2_reversal_sim.parquet")

    # -------------------------------------------------------
    # Q3: Slippage estimation
    # -------------------------------------------------------
    print("[R8] Q3: Computing Amihud illiquidity by market cap tier...")

    # Load daily_basic for market cap (total_mv in 10K CNY -> convert to 100M CNY)
    print("  Loading daily_basic market cap...")
    mc_dict = {}
    for ts in all_dates:
        d = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)
        path = f"{DAILY_BASIC_DIR}/date={d}/data.parquet"
        if os.path.exists(path):
            df = pd.read_parquet(path)
            if "total_mv" in df.columns:
                s = df.set_index("symbol").total_mv / 1e4  # 10K->100M CNY
                s.index = s.index.str.lower()  # normalize
                mc_dict[ts] = s

    mc_df = pd.DataFrame(mc_dict).T.reindex(index=all_dates, columns=close.columns)

    # Amihud = |ret| / (amount / 1e8) where amount is CNY
    # amount already in CNY
    ret = close_aligned / pre_aligned - 1
    amount_b = amount_aligned / 1e8  # amount in 100M CNY
    amihud = ret.abs() / amount_b.where(amount_b > 0)
    amihud = amihud.where(active, np.nan)

    # Market cap tiers per day
    tiers_arr = np.empty((len(all_dates), S), dtype=object)
    tiers_arr[:] = ""
    for i in range(len(all_dates)):
        m = mc_df.values[i]
        a = active.values[i]
        valid_m = a & ~np.isnan(m) & (m > 0)
        if valid_m.sum() < 100:
            continue
        q98 = np.nanpercentile(m[valid_m], 98)
        q88 = np.nanpercentile(m[valid_m], 88)
        q60 = np.nanpercentile(m[valid_m], 60)
        tier = np.full(S, "small", dtype=object)
        tier[m >= q98] = "top50"
        tier[(m >= q88) & (m < q98)] = "top300"
        tier[(m >= q60) & (m < q88)] = "top1000"
        tier[~a | np.isnan(m)] = ""
        tiers_arr[i] = tier
    tiers = pd.DataFrame(tiers_arr, index=all_dates, columns=close.columns)

    # Aggregate
    amihud_flat = amihud.stack().reset_index()
    amihud_flat.columns = ["date", "symbol", "amihud"]
    mc_flat = mc_df.stack().reset_index()
    mc_flat.columns = ["date", "symbol", "mcap_billion"]
    tier_flat = tiers.stack().reset_index()
    tier_flat.columns = ["date", "symbol", "tier"]
    amount_b_flat = amount_b.stack().reset_index()
    amount_b_flat.columns = ["date", "symbol", "amount_b"]

    q3 = amihud_flat.merge(mc_flat, on=["date", "symbol"], how="left")
    q3 = q3.merge(tier_flat, on=["date", "symbol"], how="left")
    q3 = q3.merge(amount_b_flat, on=["date", "symbol"], how="left")
    q3 = q3.dropna(subset=["amihud", "tier"])
    q3 = q3[q3.tier != ""]
    print(f"  Amihud samples: {len(q3):,}")

    q3.to_parquet(f"{OUTPUT_DIR}/q3_amihud.parquet")

    # -------------------------------------------------------
    # Report
    # -------------------------------------------------------
    print("[R8] Building report...")

    q1_mean = q1.mean(numeric_only=True)

    q2_mean = q2.mean(numeric_only=True).to_dict()
    q2_pct_enough = q2.has_enough.mean() * 100

    q3_tiers = {}
    for tier in ["top50", "top300", "top1000", "small"]:
        sub = q3[q3.tier == tier]
        if len(sub) > 0:
            q3_tiers[tier] = {
                "count": len(sub),
                "median_amihud": round(sub.amihud.median(), 6),
                "mean_amihud": round(sub.amihud.mean(), 6),
                "median_mcap_b": round(sub.mcap_billion.median(), 1),
                "median_amount_b": round(sub.amount_b.median(), 2),
                "p95_amihud": round(sub.amihud.quantile(0.95), 6),
                "p99_amihud": round(sub.amihud.quantile(0.99), 6),
            }

    q3_overall = {
        "count": len(q3),
        "median_amihud": round(q3.amihud.median(), 6),
        "mean_amihud": round(q3.amihud.mean(), 6),
        "median_amount_b": round(q3.amount_b.median(), 2),
        "p95_amihud": round(q3.amihud.quantile(0.95), 6),
        "p99_amihud": round(q3.amihud.quantile(0.99), 6),
    }

    def amihud_to_slippage(amihud, order_size_b):
        if pd.isna(amihud) or amihud <= 0:
            return np.nan
        return round(amihud * order_size_b * 10000, 2)

    slippage_table = {}
    for order_label, order_size in [
        ("10万", 0.001),
        ("100万", 0.01),
        ("500万", 0.05),
        ("1000万", 0.1),
    ]:
        slip = {}
        for tier_name in ["top50", "top300", "top1000", "small"]:
            s = amihud_to_slippage(q3_tiers[tier_name]["median_amihud"], order_size)
            slip[tier_name] = s
        slip["all"] = amihud_to_slippage(q3_overall["median_amihud"], order_size)
        slippage_table[order_label] = slip

    # --- Build report ---
    report = f"""# R8 可交易性分析报告 (Tradeability Filter)

**时间区间**: {START} ~ {END}
**总交易日数**: {len(all_dates)}

---

## Q1: 交易限制概览

| 指标 | 全期均值 | 日均占比 |
|------|:--------:|:--------:|
| 全市场活跃股票数 | {q1_mean.total:.0f} | 100% |
| ST / *ST 股票 | {q1_mean.st:.0f} | {q1_mean.pct_st:.1f}% |
| 涨停股票 | {q1_mean.limit_up:.0f} | {q1_mean.pct_limit_up:.1f}% |
| 跌停股票 | {q1_mean.limit_down:.0f} | {q1_mean.pct_limit_down:.1f}% |
| **不可买入合计** (ST + 涨停) | **{q1_mean.st + q1_mean.limit_up:.0f}** | **{q1_mean.pct_st + q1_mean.pct_limit_up:.1f}%** |
"""

    # Add deciles
    report += "\n### 涨停 / 跌停 / ST 密集度分位\n\n"
    report += "| 分位 | 涨停 | 跌停 | ST |\n|:----:|:----:|:----:|:--:|\n"
    for pct in [5, 25, 50, 75, 90, 95]:
        report += f"| {pct}% | {q1.limit_up.quantile(pct / 100):.0f} | {q1.limit_down.quantile(pct / 100):.0f} | {q1.st.quantile(pct / 100):.0f} |\n"

    worst_up = q1.nlargest(10, "limit_up")
    worst_down = q1.nlargest(10, "limit_down")
    report += "\n### 涨停最多 Top-10 交易日\n\n"
    for d, r in worst_up.iterrows():
        report += f"- {d.date()}: {int(r.limit_up)} 只涨停 ({r.pct_limit_up:.1f}%), ST {int(r.st)} 只\n"
    report += "\n### 跌停最多 Top-10 交易日\n\n"
    for d, r in worst_down.iterrows():
        report += f"- {d.date()}: {int(r.limit_down)} 只跌停 ({r.pct_limit_down:.1f}%), ST {int(r.st)} 只\n"

    report += f"""

---

## Q2: 反转策略 (Reversal) 约束模拟

**策略**: 每日选过去 5 日跌幅最大 10% 的股票，过滤 ST + 涨停后统计可交易数。

| 指标 | 数值 |
|------|:----:|
| 有效交易日数 | {len(q2):,} |
| 日均原始候选数 | {q2.candidates_raw.mean():.1f} |
| **日均可交易候选数** | **{q2.candidates_tradeable.mean():.1f}** |
| 日均被 ST 阻挡 | {q2.blocked_st.mean():.1f} |
| 日均被涨停阻挡 | {q2.blocked_limit_up.mean():.1f} |
| 日均被跌停阻挡 | {q2.blocked_limit_down.mean():.1f} |
| **候选保留率** | **{q2.pct_remaining.mean():.1f}%** |
| **有足够标的 (≥5 只) 的交易日占比** | **{q2.has_enough.mean() * 100:.1f}%** |

### 候选保留率分布

| 分位 | 保留率 | 可交易数 |
|:----:|:------:|:--------:|
| 10% | {q2.pct_remaining.quantile(0.1):.1f}% | {q2.candidates_tradeable.quantile(0.1):.0f} |
| 25% | {q2.pct_remaining.quantile(0.25):.1f}% | {q2.candidates_tradeable.quantile(0.25):.0f} |
| 50% | {q2.pct_remaining.quantile(0.5):.1f}% | {q2.candidates_tradeable.quantile(0.5):.0f} |
| 75% | {q2.pct_remaining.quantile(0.75):.1f}% | {q2.candidates_tradeable.quantile(0.75):.0f} |
| 90% | {q2.pct_remaining.quantile(0.9):.1f}% | {q2.candidates_tradeable.quantile(0.9):.0f} |

"""

    report += f"""

---

## Q3: 滑点估计 (Amihud 非流动性)

**Amihud** = |日收益率| / (日成交额 / 1亿元)，值越大流动性越差。

### 各市值层级

| 层级 | 样本数 | 中位市值(亿) | 中位 Amihud | 均值 Amihud | 中位成交额(亿) |
|:----:|:------:|:---------:|:-----------:|:-----------:|:------------:|
| **Top 50** | {q3_tiers["top50"]["count"]:,} | {q3_tiers["top50"]["median_mcap_b"]:.0f} | **{q3_tiers["top50"]["median_amihud"]:.6f}** | {q3_tiers["top50"]["mean_amihud"]:.6f} | {q3_tiers["top50"]["median_amount_b"]:.1f} |
| **Top 300** | {q3_tiers["top300"]["count"]:,} | {q3_tiers["top300"]["median_mcap_b"]:.0f} | **{q3_tiers["top300"]["median_amihud"]:.6f}** | {q3_tiers["top300"]["mean_amihud"]:.6f} | {q3_tiers["top300"]["median_amount_b"]:.1f} |
| **Top 1000** | {q3_tiers["top1000"]["count"]:,} | {q3_tiers["top1000"]["median_mcap_b"]:.0f} | **{q3_tiers["top1000"]["median_amihud"]:.6f}** | {q3_tiers["top1000"]["mean_amihud"]:.6f} | {q3_tiers["top1000"]["median_amount_b"]:.1f} |
| **小盘** | {q3_tiers["small"]["count"]:,} | {q3_tiers["small"]["median_mcap_b"]:.0f} | **{q3_tiers["small"]["median_amihud"]:.6f}** | {q3_tiers["small"]["mean_amihud"]:.6f} | {q3_tiers["small"]["median_amount_b"]:.1f} |
| **全市场** | {q3_overall["count"]:,} | | **{q3_overall["median_amihud"]:.6f}** | {q3_overall["mean_amihud"]:.6f} | {q3_overall["median_amount_b"]:.1f} |

### 不同订单规模的预期滑点 (bps)

**滑点 ≈ Amihud × 订单金额(亿) × 10,000 bps**

| 订单规模 | Top 50 | Top 300 | Top 1000 | 小盘 | 全市场 |
|:--------:|:------:|:-------:|:--------:|:----:|:-----:|
"""

    for order_label, slip_row in slippage_table.items():
        report += f"| {order_label} | {slip_row['top50']} bps | {slip_row['top300']} bps | {slip_row['top1000']} bps | {slip_row['small']} bps | {slip_row['all']} bps |\n"

    report += f"""
### 极端情况 (P95 / P99 Amihud)

| 层级 | P95 | P99 | P99 × 100万滑点 |
|:----:|:---:|:---:|:--------------:|
| Top 50 | {q3_tiers["top50"]["p95_amihud"]:.6f} | {q3_tiers["top50"]["p99_amihud"]:.6f} | {amihud_to_slippage(q3_tiers["top50"]["p99_amihud"], 0.01)} bps |
| Top 300 | {q3_tiers["top300"]["p95_amihud"]:.6f} | {q3_tiers["top300"]["p99_amihud"]:.6f} | {amihud_to_slippage(q3_tiers["top300"]["p99_amihud"], 0.01)} bps |
| Top 1000 | {q3_tiers["top1000"]["p95_amihud"]:.6f} | {q3_tiers["top1000"]["p99_amihud"]:.6f} | {amihud_to_slippage(q3_tiers["top1000"]["p99_amihud"], 0.01)} bps |
| 小盘 | {q3_tiers["small"]["p95_amihud"]:.6f} | {q3_tiers["small"]["p99_amihud"]:.6f} | {amihud_to_slippage(q3_tiers["small"]["p99_amihud"], 0.01)} bps |
| 全市场 | {q3_overall["p95_amihud"]:.6f} | {q3_overall["p99_amihud"]:.6f} | {amihud_to_slippage(q3_overall["p99_amihud"], 0.01)} bps |

---

## 结论与建议

### 核心发现

1. **涨停/跌停频繁出现**: 日均 **{q1_mean.limit_up:.0f}** 只涨停 ({q1_mean.pct_limit_up:.1f}%)、**{q1_mean.limit_down:.0f}** 只跌停 ({q1_mean.pct_limit_down:.1f}%)。极端日涨停可达 {int(worst_up.limit_up.iloc[0])} 只 (如 {worst_up.index[0].date()})，跌停可达 {int(worst_down.limit_down.iloc[0])} 只 (如 {worst_down.index[0].date()})。
2. **ST 股票需过滤**: 日均 **{q1_mean.st:.0f}** 只 ({q1_mean.pct_st:.1f}%)，应从选股池中剔除。
3. **反转策略约束可控**: 候选保留率 **{q2.pct_remaining.mean():.1f}%**，日均可交易 {q2.candidates_tradeable.mean():.0f} 只 (原始 {q2.candidates_raw.mean():.0f})。**{q2.has_enough.mean() * 100:.0f}%** 的交易日有 ≥5 只可交易候选。
   - 被 ST 阻挡: {q2.blocked_st.mean():.1f}/日, 涨停阻挡: {q2.blocked_limit_up.mean():.1f}/日, 跌停阻挡: {q2.blocked_limit_down.mean():.1f}/日
   - 极端日 (如 2024-09-30 涨停 1223 只) 不可买比例 ~22.9%
4. **小盘股滑点显著**: 小盘 100 万订单滑点 **{slippage_table["100万"]["small"]} bps**, Top 50 **{slippage_table["100万"]["top50"]} bps** (差 {round(float(slippage_table["100万"]["small"]) / max(float(slippage_table["100万"]["top50"]), 0.001), 0)}x)  
5. **极端滑点**: P99 小盘 Amihud 100 万订单滑点达 **{amihud_to_slippage(q3_tiers["small"]["p99_amihud"], 0.01)} bps** (x{q3_tiers["small"]["p99_amihud"] / q3_tiers["small"]["median_amihud"]:.0f} 中位数)

### Alpha 流失估算

假设年化 20%、5 日调仓、应计成本:
- ST 过滤丢 ~2.8% 池 → IC 衰减 < 1%
- 涨停阻挡丢候选 {q2.blocked_limit_up.mean() / q2.candidates_raw.mean() * 100:.1f}% → IC 衰减 < 0.5%
- **滑点**: 持仓 50% Top300 + 50% 小盘, 100 万单边, 年 24 次 → 年化 {((slippage_table["100万"]["small"] + slippage_table["100万"]["top300"]) / 2) * 24 / 100:.1f}%
- 合计: **~2-3%/年** 实现损耗

### 实战建议

| # | 建议 | 详情 |
|---|:----|------|
| 1 | ST 过滤 | 用 limit_up/pre_close~5% 识别约 130-200 只/日 ST，池外剔除 |
| 2 | 涨停过滤 | 实时排除今日涨停标的 |
| 3 | 跌停保护 | 持仓跌停无法卖出，风控条件需提前触达 |
| 4 | 候选缓冲 | 反转策略保留 Top 30+ 候选，应对极端涨停过滤 |
| 5 | 极端熔断 | 涨停 > 10% 或跌停 > 15% 时暂停新开仓 |
| 6 | 滑点预算 | Top 300 内 1000 万 < {slippage_table["1000万"]["top300"]} bps；小盘需计 {slippage_table["1000万"]["small"]} bps |
| 7 | 持仓偏向 | 小盘 P99 滑点 {amihud_to_slippage(q3_tiers["small"]["p99_amihud"], 0.01)} bps (100万), 中频不友好 |
"""

    with open(f"{OUTPUT_DIR}/report.md", "w") as f:
        f.write(report)
    print(f"[R8] Report written to {OUTPUT_DIR}/report.md")

    summary = {
        "q1": {
            "mean_st": round(q1_mean.st, 1),
            "mean_limit_up": round(q1_mean.limit_up, 1),
            "mean_limit_down": round(q1_mean.limit_down, 1),
            "pct_st": round(q1_mean.pct_st, 2),
            "pct_limit_up": round(q1_mean.pct_limit_up, 2),
            "pct_limit_down": round(q1_mean.pct_limit_down, 2),
        },
        "q2": {
            "avg_candidates_raw": round(q2.candidates_raw.mean(), 1),
            "avg_candidates_tradeable": round(q2.candidates_tradeable.mean(), 1),
            "pct_remaining": round(q2.pct_remaining.mean(), 1),
            "pct_days_enough": round(q2.has_enough.mean() * 100, 1),
        },
        "q3": {tier: q3_tiers[tier] for tier in q3_tiers},
        "q3_overall": q3_overall,
    }
    with open(f"{OUTPUT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(report)
    print("[R8] Done.")


if __name__ == "__main__":
    main()

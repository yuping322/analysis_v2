"""
数据质量检查脚本
检查最近一周的数据质量 + 因子值
"""

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from datetime import datetime
from pathlib import Path

CACHE_ROOT = Path("data_cache/market_data/daily")
LAST_WEEK = [f"2026-06-{d:02d}" for d in range(22, 27)]

print("=" * 70)
print("  数据质量检查 — 最近一周 (2026-06-22 ~ 2026-06-26)")
print("=" * 70)

# ═══════ 1. STOCK DAILY 数据完整度 ═══════
print("\n[1] 日线数据完整性")
for dt in LAST_WEEK:
    dpath = CACHE_ROOT / "stock_daily" / f"date={dt}"
    if not dpath.exists():
        print(f"  ❌ {dt}: 目录不存在")
        continue
    files = list(dpath.glob("*.parquet"))
    if not files:
        print(f"  ❌ {dt}: 无 parquet 文件")
        continue
    df = pd.read_parquet(files[0])
    cols = sorted(df.columns.tolist())
    n_stocks = len(df)
    nan_close = df["close"].isna().sum() if "close" in df.columns else n_stocks

    # Check schema
    has_pre_close = "pre_close" in df.columns
    has_adjust = "adjust" in df.columns
    has_change_pct = "change_pct" in df.columns
    has_pct_change = "pct_change" in df.columns

    symbol_case = "upper" if df["symbol"].str.contains("[A-Z]").any() else "lower"

    print(
        f"  {'✅' if nan_close == 0 else '⚠️'} {dt}: {n_stocks:>5} stocks, "
        f"close NaN={nan_close}/{n_stocks}"
    )
    print(
        f"     schema: pre_close={'✓' if has_pre_close else '✗'}, "
        f"adjust={'✓' if has_adjust else '✗'}, "
        f"change_pct={'✓' if has_change_pct else '✗'}, "
        f"pct_change={'✓' if has_pct_change else '✗'}"
    )
    print(f"     symbols: {symbol_case}")

# ═══════ 2. VALUATION 数据状态 ═══════
print("\n[2] 估值数据状态")
val_dirs = sorted(os.listdir(CACHE_ROOT / "stock_valuation"))
last_full = None
for dname in val_dirs:
    dt = dname.split("=")[1]
    if dt > "2026-04-01":
        df = pd.read_parquet(CACHE_ROOT / "stock_valuation" / dname)
        n = len(df)
        if n > 1000:
            last_full = (dt, n)
print(f"  最近一次完整估值数据: {last_full[0]} ({last_full[1]} stocks)")
print(
    f"  距离2026-06-26已过去 {(datetime(2026, 6, 26) - datetime.strptime(last_full[0], '%Y-%m-%d')).days} 天"
)

# Check recent dates
recent_val_dates = [d.split("=")[1] for d in val_dirs[-10:]]
print(f"  最近10个估值数据日期: {recent_val_dates}")
print("  ⚠️ 估值数据从 2026-05-11 开始只有1只股票，严重影响价值/分红因子")

# ═══════ 3. 截面数据加载与因子计算 ═══════
print("\n[3] 加载每日数据并计算因子...")


def load_week_data(dates):
    """Load and merge stock_daily data for given dates"""
    all_data = {}
    for dt in dates:
        dpath = CACHE_ROOT / "stock_daily" / f"date={dt}"
        files = list(dpath.glob("*.parquet"))
        if not files:
            continue
        df = pd.read_parquet(files[0])

        # Normalize symbol to uppercase
        df["symbol"] = df["symbol"].str.upper()

        # Get close and other columns
        needed = {"symbol", "close", "high", "low", "volume", "amount"}
        for c in ["pre_close", "change_pct"]:
            if c in df.columns:
                needed.add(c)

        existing = needed & set(df.columns)
        df = df[list(existing)].copy()
        df["date"] = dt
        all_data[dt] = df

    return all_data


raw = load_week_data(LAST_WEEK)

# Merge into one panel
merged = pd.concat(raw.values(), ignore_index=True)
merged = merged.sort_values(["date", "symbol"])

# Build panel
panel = merged.pivot_table(
    index="date", columns="symbol", values="close", aggfunc="first"
)
assert not panel.empty, "Panel is empty!"

# Forward-fill for consistent returns
panel = panel.astype(float)
ret_1d = panel.pct_change(fill_method=None)
ret_5d = (
    (panel.iloc[-1] / panel.iloc[0] - 1) if len(panel) >= 2 else pd.Series(dtype=float)
)

print(f"  Panel: {len(panel)} days × {panel.shape[1]} stocks")
print(f"  Date range: {panel.index[0]} → {panel.index[-1]}")

# ═══════ 4. 维度因子值 ═══════
print("\n[4] 四类因子值（最近一周）")
print()

# 4a: Alpha/动量
print("─" * 65)
print("  维度1: 进攻 Alpha — 趋势+信息")
print("─" * 65)

# Price momentum (1-week, 1-month)
mom_1w = ret_5d.copy()
mom_1m = panel.pct_change(20, fill_method=None).iloc[-1] if len(panel) >= 20 else ret_5d

# Volatility (low vol = defensive)
vol_20d = (
    panel.pct_change(fill_method=None).rolling(20, min_periods=5).std().iloc[-1]
    if len(panel) >= 20
    else pd.Series(dtype=float)
)

# Volume change
vol_5d_avg = merged.groupby("symbol")["volume"].mean()
if len(panel) >= 5:
    vol_1d = merged[merged["date"] == LAST_WEEK[-1]].set_index("symbol")["volume"]
    vol_ratio = (vol_1d / vol_5d_avg).replace([np.inf, -np.inf], np.nan)
else:
    vol_ratio = pd.Series(dtype=float)

# Amount
amt_5d_avg = merged.groupby("symbol")["amount"].mean()
amt_1d = (
    merged[merged["date"] == LAST_WEEK[-1]].set_index("symbol")["amount"]
    if len(merged[merged["date"] == LAST_WEEK[-1]]) > 0
    else pd.Series(dtype=float)
)
amt_ratio = (
    (amt_1d / amt_5d_avg).replace([np.inf, -np.inf], np.nan)
    if len(amt_1d) > 0
    else pd.Series(dtype=float)
)


def summarize_series(s, name, n_bins=5, ascending=True):
    """Print stats for a cross-sectional factor"""
    s = s.dropna()
    if len(s) < 100:
        print(f"  ⚠️ {name}: only {len(s)} valid values (too few)")
        return

    # Quintile boundaries
    qs = s.quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Corresponding returns
    cats = pd.qcut(
        s, n_bins, labels=[f"Q{i}" for i in range(1, n_bins + 1)], duplicates="drop"
    )
    ret_by_q = ret_5d.groupby(cats).mean()

    print(f"  {name}:")
    print(
        f"    range [{qs.iloc[0]:.4f}, {qs.iloc[-1]:.4f}] | mean={s.mean():.4f} | median={s.median():.4f}"
    )
    print(
        f"    valid: {len(s)}/{panel.shape[1]} stocks | NaN: {(panel.shape[1] - len(s))}/{panel.shape[1]}"
    )

    # Show quintile returns
    if len(ret_by_q) >= 3:
        ret_str = " | ".join([f"{k}={v * 100:+.2f}%" for k, v in ret_by_q.items()])
        spread = ret_by_q.iloc[-1] - ret_by_q.iloc[0]
        print(f"    5d quintile ret: {ret_str} | spread={spread * 100:+.2f}%")


# Check if mom_1w has sufficient data
summarize_series(mom_1w, "price_1w_ret", ascending=False)
if len(panel) >= 20:
    summarize_series(mom_1m, "price_1m_ret", ascending=False)
summarize_series(vol_20d, "volatility_20d", ascending=True)
summarize_series(vol_ratio, "volume_ratio_d1/d5", ascending=False)
summarize_series(amt_ratio, "amount_ratio_d1/d5", ascending=False)

# 4b: Defense (Quality + Value + Dividend)
print()
print("─" * 65)
print("  维度2: 防御底仓 — 好公司+便宜+稳定+分红")
print("─" * 65)

# Price stability/low vol
vol_60d = (
    panel.pct_change(fill_method=None).rolling(60, min_periods=20).std().iloc[-1]
    if len(panel) >= 60
    else vol_20d
)
summarize_series(vol_60d, "volatility_60d", ascending=True)

# Sharpe-like (raw return / vol)
if len(panel) >= 60:
    ret_60d = panel.pct_change(60, fill_method=None).iloc[-1]
    sharpe_raw = (ret_60d / vol_60d).replace([np.inf, -np.inf], np.nan)
    summarize_series(sharpe_raw, "sharpe_raw_60d", ascending=False)

# Downside risk
if len(panel) >= 60:
    rets_all = panel.pct_change(fill_method=None)
    downside = rets_all.rolling(60, min_periods=20).apply(
        lambda x: x[x < 0].std() if (x < 0).sum() > 5 else np.nan, raw=True
    )
    if downside is not None and len(downside) > 0:
        downside_latest = downside.iloc[-1]
        summarize_series(downside_latest, "downside_risk_60d", ascending=True)

# Negative returns (profitability proxy)
neg_ratio_20d = (
    panel.pct_change(fill_method=None)
    .rolling(20, min_periods=10)
    .apply(lambda x: (x < 0).mean(), raw=True)
    .iloc[-1]
    if len(panel) >= 20
    else pd.Series(dtype=float)
)
if len(neg_ratio_20d) > 0:
    summarize_series(neg_ratio_20d, "neg_ratio_20d", ascending=True)

# 4c: Smart money / institutional
print()
print("─" * 65)
print("  维度3: 聪明钱/机构行为 (proxy: volume + amount signals)")
print("─" * 65)

# Turnover ratio proxy (volume/market_cap — but no market cap)
# We can use volume/price as a rough liquidity proxy
if len(panel) >= 5:
    close_avg = panel.mean()
    turnover_proxy = (vol_5d_avg / close_avg).replace([np.inf, -np.inf], np.nan)
    summarize_series(turnover_proxy, "turnover_proxy_5d", ascending=False)

# Large trade proxy (amount/volume = avg trade price)
avg_trade_price = amt_5d_avg / vol_5d_avg.replace(0, np.nan)
if len(avg_trade_price) > 0:
    summarize_series(avg_trade_price, "avg_trade_price_5d", ascending=False)

# 4d: 小盘/Size
print()
print("─" * 65)
print("  维度4: 小盘暴露 (SMB)")
print("─" * 65)

# Size proxy: inverse of price (rough approximation since market cap not available)
# More accurate: use close as proxy (higher close != larger cap, but let's see)
# Actually without market cap, we can't compute size directly
# Use close * volume as rough proxy
size_proxy = (
    panel.mean()
    * pd.Series(
        {s: merged[merged["symbol"] == s]["volume"].mean() for s in panel.columns}
    )
).sort_values()
size_proxy = size_proxy.replace(0, np.nan).dropna()
# Actually let's use log(close) as rough proxy
if len(size_proxy) > 10:
    log_close = np.log(panel.mean().replace(0, np.nan)).dropna()
    summarize_series(log_close, "log_close_avg (size proxy)", ascending=True)

print()
print("═" * 65)
print("  总结")
print("═" * 65)

# Overall market stats
print(
    f"\n  全市场5日收益: mean={ret_5d.mean() * 100:+.2f}%, median={ret_5d.median() * 100:+.2f}%"
)
print(f"  上涨/下跌: {(ret_5d > 0).sum()}/{(ret_5d < 0).sum()} stocks")
print(f"  最大涨幅: {ret_5d.max() * 100:+.2f}%  最大跌幅: {ret_5d.min() * 100:+.2f}%")

# Check top/bottom performers
top5 = ret_5d.nlargest(5)
bot5 = ret_5d.nsmallest(5)
print(f"\n  涨幅前5: {[(s, f'{v * 100:+.2f}%') for s, v in top5.items()]}")
print(f"  跌幅前5: {[(s, f'{v * 100:+.2f}%') for s, v in bot5.items()]}")

# Key checks
print("\n  数据质量问题:")
issues = []
if last_full[0] < "2026-06-01":
    issues.append(f"⚠️ 估值数据停留在 {last_full[0]}，价值/分红因子不可用")
if True:
    # Check if pre_close exists
    has_pre_close_any = any(
        "pre_close" in raw[dt].columns for dt in LAST_WEEK if dt in raw
    )
    has_pre_close_any = any(
        "pre_close" in raw[dt].columns for dt in LAST_WEEK if dt in raw
    )
    if not has_pre_close_any:
        issues.append("⚠️ 最近一周缺少 pre_close 列（准确 pct_change 可能有问题）")

# Check 2026-06-22 schema
if "2026-06-22" in raw:
    cols22 = set(raw["2026-06-22"].columns)
    cols26 = set(raw["2026-06-26"].columns) if "2026-06-26" in raw else set()
    diff = cols26 - cols22
    if diff:
        issues.append(f"⚠️ 2026-06-22 schema 不同于 2026-06-26: 缺少 {diff}")

for _i, issue in enumerate(issues, 1):
    print(f"  {issue}")

if not issues:
    print("  ✅ 未发现明显数据质量问题")

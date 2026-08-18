"""
四类维度所有因子的最近一周截面值
修復：120天歷史窗口、不誤濾 hfq 導致數據丟失
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CACHE = "data_cache/market_data/daily"
LAST_WEEK = ["2026-06-22", "2026-06-23", "2026-06-24", "2026-06-25", "2026-06-26"]

print("=" * 70)
print("  四类维度因子值 — 最近一周 (2026-06-22 ~ 2026-06-26)")
print("=" * 70)

# ═══════ 數據加載（200天歷史）═══════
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
    dpath = os.path.join(CACHE, "stock_daily", f"date={dt}")
    files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
    if not files:
        print(f"  ⚠️ {dt}: 文件缺失", file=sys.stderr)
        continue
    try:
        df = pd.read_parquet(os.path.join(dpath, files[0]))
    except:
        print(f"  ⚠️ {dt}: 讀取失敗", file=sys.stderr)
        continue
    if "close" not in df.columns:
        continue
    if "volume" not in df.columns:
        continue

    # 關鍵修復：不要按 hfq 過濾！
    # 5月後的數據只有 qfq，6/22的數據根本沒有 adjust 列
    # 直接 drop_duplicates 取每個 symbol 第一個 row（已是最常價格）
    df = df.drop_duplicates(subset=["symbol"])
    df["date"] = pd.to_datetime(dt)
    all_dfs.append(df)

full = pd.concat(all_dfs, ignore_index=True)
full["symbol"] = full["symbol"].str.upper().str.strip()
print(f"\n  Total rows: {len(full):,}")
print(f"  Date range: {full['date'].min().date()} → {full['date'].max().date()}")

c = (
    full.pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    .sort_index()
    .astype(float)
)
c = c.dropna(axis=1, thresh=60)  # at least 60 non-null days
print(f"  Price panel: {len(c)} days × {c.shape[1]} stocks")

# Volume panel
v = (
    full.pivot_table(index="date", columns="symbol", values="volume", aggfunc="first")
    .sort_index()
    .astype(float)
)
v = v[c.columns.intersection(v.columns)]

# Amount panel
if "amount" in full.columns:
    a = (
        full.pivot_table(
            index="date", columns="symbol", values="amount", aggfunc="first"
        )
        .sort_index()
        .astype(float)
    )
    a = a[c.columns.intersection(a.columns)]
else:
    a = v * c  # fallback

rets = c.pct_change()
log_ret = np.log(c / c.shift(1))

# Latest week dates
last_5 = c.index[-5:]
ret_5d = c.loc[last_5[-1]] / c.loc[last_5[0]] - 1

print(f"\n  最近交易周: {last_5[0].date()} → {last_5[-1].date()}")
print(
    f"  全市场5日收益: mean={ret_5d.mean() * 100:+.2f}% median={ret_5d.median() * 100:+.2f}%"
)


def describe(s, ret_5d=None):
    """Describe cross-sectional factor"""
    if len(s) < 50:
        return ""
    stats = f"n={len(s)} | mean={s.mean():.4f} | std={s.std():.4f} | min={s.min():.4f} | p25={s.quantile(0.25):.4f} | p50={s.median():.4f} | p75={s.quantile(0.75):.4f} | max={s.max():.4f}"
    if ret_5d is not None:
        common = s.dropna().index.intersection(ret_5d.dropna().index)
        if len(common) > 100:
            ss = s[common]
            rr = ret_5d[common]
            rho = ss.corr(rr, method="spearman")
            try:
                cats = pd.qcut(
                    ss.rank(method="first"),
                    5,
                    labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
                    duplicates="drop",
                )
                g = rr.groupby(cats).mean() * 100
                spread = g.iloc[-1] - g.iloc[0]
                stats += f" | IC(5d)={rho:+.4f} | spread={spread:+.2f}%"
            except:
                pass
    return stats


# ═══════ 1. 防禦底倉 ═══════
print("\n" + "=" * 70)
print("  1. 防御底仓 — 好公司 + 便宜 + 稳定 + 分红")
print("=" * 70)

factors_1 = {}

# Quality
quality_raw = log_ret.rolling(60, min_periods=20).mean().iloc[-1] / rets.rolling(
    60, min_periods=20
).std().iloc[-1].replace(0, np.nan)
factors_1["quality_raw"] = quality_raw

quality_profit = (
    rets.rolling(20, min_periods=15)
    .apply(lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True)
    .iloc[-1]
    - 0.5
)
factors_1["quality_profitability"] = quality_profit

vol_60 = rets.rolling(60, min_periods=20).std().iloc[-1]
factors_1["quality_price_stability"] = (
    -vol_60 / c.rolling(60).mean().replace(0, np.nan)
).iloc[-1]

# Sharpe
sharpe_60 = rets.rolling(60, min_periods=20).mean().iloc[-1] / vol_60.replace(0, np.nan)
factors_1["sharpe_60"] = sharpe_60

# Volatility / Risk
factors_1["volatility_20"] = rets.rolling(20, min_periods=10).std().iloc[-1]
factors_1["volatility_60"] = vol_60
if len(rets) >= 120:
    factors_1["volatility_120"] = rets.rolling(120, min_periods=40).std().iloc[-1]
    factors_1["sharpe_120"] = rets.rolling(120, min_periods=40).mean().iloc[
        -1
    ] / rets.rolling(120, min_periods=40).std().iloc[-1].replace(0, np.nan)
factors_1["downside_risk_60"] = (
    rets.rolling(60, min_periods=20)
    .apply(lambda x: x[x < 0].std() if (x < 0).sum() > 5 else np.nan, raw=True)
    .iloc[-1]
)
mkt_ret = rets.mean(axis=1)
factors_1["var_95_20"] = (
    rets.rolling(20, min_periods=10)
    .apply(lambda x: np.percentile(x, 5) if len(x) >= 10 else np.nan, raw=True)
    .iloc[-1]
)
# Beta
beta_60_alt = (
    rets.rolling(60, min_periods=20).cov(mkt_ret).iloc[:, -1]
    / mkt_ret.rolling(60, min_periods=20).var()
)
factors_1["beta_60"] = beta_60_alt.iloc[-1]

# Beta (vs market)
beta_60_alt = (
    rets.rolling(60, min_periods=20).cov(mkt_ret)
    / mkt_ret.rolling(60, min_periods=20).var().iloc[-1]
)
factors_1["beta_60"] = beta_60_alt.iloc[-1] if hasattr(beta_60_alt, "iloc") else beta_60

# Valuation
val_dir = os.path.join(CACHE, "stock_valuation")
val_dates = sorted(
    [d.split("=")[1] for d in os.listdir(val_dir) if d.startswith("date=")]
)
latest_val_date = None
for d in reversed(val_dates):
    vdf = pd.read_parquet(os.path.join(val_dir, f"date={d}"))
    if len(vdf) > 1000:
        latest_val_date = d
        break
print(f"\n  ▸ 估值数据截止: {latest_val_date}")
val_df = pd.read_parquet(os.path.join(val_dir, f"date={latest_val_date}"))
val_df["symbol"] = val_df["symbol"].str.upper()


def get_val(col, factor_name, invert=False):
    if col in val_df.columns:
        s = val_df.set_index("symbol")[col].dropna()
        common = s.index.intersection(c.columns)
        s = s[common]
        if len(s) > 50:
            if invert:
                s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
            factors_1[factor_name] = s


get_val("pe_ratio", "value_earnings_yield", invert=True)
get_val("pb_ratio", "value_book_to_price", invert=True)
get_val("ps_ratio", "value_sales_to_price", invert=True)
get_val("pcf_ratio", "value_cashflow_to_price", invert=True)
get_val("dv_ttm", "dividend_yield_ttm")
get_val("market_cap", "size_market_cap")
get_val("peg_ratio", "peg_ratio")

# Print Defense
for name in sorted(factors_1.keys()):
    s = factors_1[name].dropna()
    if len(s) < 50:
        continue
    print(f"    {name:<35} {describe(s, ret_5d)}")

# ═══════ 2. 進攻 Alpha ═══════
print("\n" + "=" * 70)
print("  2. 进攻 Alpha — 趋势 + 信息")
print("=" * 70)

factors_2 = {}

# Price momentum
factors_2["price_1m"] = c.pct_change(20, fill_method=None).iloc[-1]
factors_2["price_3m"] = (
    c.pct_change(60, fill_method=None).iloc[-1]
    if len(c) >= 60
    else c.pct_change(40).iloc[-1]
)
factors_2["price_1w"] = c.pct_change(5, fill_method=None).iloc[-1]
factors_2["rank_1m"] = factors_2["price_1m"].rank(pct=True)

# MACD
ema12 = c.ewm(span=12).mean()
ema26 = c.ewm(span=26).mean()
macd_line = ema12 - ema26
signal = macd_line.ewm(span=9).mean()
factors_2["macd_histogram"] = (macd_line - signal).iloc[-1]

# VPIN
log_r = np.log(c / c.shift(1))
signed_vol = v * np.sign(log_r.fillna(0))
for w in [5, 10, 20]:
    factors_2[f"vpin_{w}"] = (
        signed_vol.rolling(w, min_periods=3).sum().abs()
        / v.rolling(w, min_periods=3).sum().replace(0, np.nan)
    ).iloc[-1]
    factors_2[f"order_imbalance_{w}"] = (
        signed_vol.rolling(w, min_periods=3).sum()
        / v.rolling(w, min_periods=3).sum().replace(0, np.nan)
    ).iloc[-1]

# OBV
close_change = c.diff()
obv_series = (v * close_change.apply(np.sign)).cumsum()
factors_2["obv_slope_20"] = obv_series.diff(20).iloc[-1]

# CMF
mfv = (
    (
        (c.iloc[-1] - c.rolling(2).min().iloc[-1])
        - (c.rolling(2).max().iloc[-1] - c.iloc[-1])
    )
    / (c.rolling(2).max().iloc[-1] - c.rolling(2).min().iloc[-1]).replace(0, np.nan)
    * v.iloc[-1]
)
cmf_20 = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
factors_2["cmf_20"] = cmf_20.iloc[-1]

# Amihud
ret_pct = c.pct_change()
for w in [20, 60]:
    illiq = (ret_pct.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
    factors_2[f"amihud_illiq_{w}"] = -illiq.iloc[-1]
    factors_2[f"dollar_volume_{w}"] = np.log(
        a.rolling(w, min_periods=10).mean().iloc[-1]
    )

impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
factors_2["price_impact_20"] = -impact.rolling(20, min_periods=10).mean().iloc[-1]

# Smart money proxies
factors_2["avg_trade_price"] = a.iloc[-1] / v.iloc[-1].replace(0, np.nan)

for name in sorted(factors_2.keys()):
    s = factors_2[name].dropna()
    if len(s) < 50:
        continue
    print(f"    {name:<35} {describe(s, ret_5d)}")

# ═══════ 3. 小盤暴露 ═══════
print("\n" + "=" * 70)
print("  3. 小盘暴露 (SMB)")
print("=" * 70)

factors_3 = {}
factors_3["size"] = np.log(c.mean())
size_mean = factors_3["size"].mean()
factors_3["size_non_linear"] = -((factors_3["size"] - size_mean) ** 2)

for name in sorted(factors_3.keys()):
    s = factors_3[name].dropna()
    if len(s) < 50:
        continue
    print(f"    {name:<35} {describe(s, ret_5d)}")

# ═══════ 4. 短線題材 ═══════
print("\n" + "=" * 70)
print("  4. 短线题材 — 散户情绪")
print("=" * 70)

factors_4 = {}

# Sentiment indicators
vr_up = v[rets > 0].sum()
vr_down = v[rets < 0].sum()
vr = vr_up / vr_down.replace(0, np.nan) * 100
factors_4["vr"] = (
    vr.iloc[-1]
    if hasattr(vr, "iloc")
    else pd.Series(vr, index=vr.columns if hasattr(vr, "columns") else c.columns)
)

psy = (rets > 0).rolling(12, min_periods=6).sum() / 12 * 100
factors_4["psy_12"] = psy.iloc[-1]

# Volume/amount signals
factors_4["volume_ratio_5d_20d"] = v.tail(5).mean() / v.tail(20).mean().replace(
    0, np.nan
)
factors_4["amount_ratio_5d_20d"] = a.tail(5).mean() / a.tail(20).mean().replace(
    0, np.nan
)
factors_4["sentiment_vol_abnormality"] = np.log(
    v.iloc[-1] / v.tail(20).mean().replace(0, np.nan)
)
factors_4["sentiment_amount_abnormality"] = np.log(
    a.iloc[-1] / a.tail(20).mean().replace(0, np.nan)
)

# OBV slope
factors_4["obv_slope_5"] = obv_series.diff(5).iloc[-1]

# K-line
body = (c.iloc[-1] - c.shift(1).iloc[-1]).abs()
high_low = (c.rolling(2).max().iloc[-1] - c.rolling(2).min().iloc[-1]).replace(
    0, np.nan
)
factors_4["body_ratio"] = body / high_low
factors_4["upper_shadow_ratio"] = (c.rolling(2).max().iloc[-1] - c.iloc[-1]) / high_low

# Streak (without look-ahead)
for w in [3, 5]:
    streak_up = rets.tail(w).apply(
        lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, axis=0
    )
    streak_down = rets.tail(w).apply(
        lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, axis=0
    )
    factors_4[f"streak_up_{w}"] = streak_up
    factors_4[f"streak_down_{w}"] = -streak_down

for name in sorted(factors_4.keys()):
    s = factors_4[name]
    if isinstance(s, (int, float, np.integer, np.floating)):
        print(f"    {name:<35} scalar={s:.4f}")
        continue
    s = pd.Series(s).dropna()
    if len(s) < 50:
        continue
    print(f"    {name:<35} {describe(s, ret_5d)}")

# ═══════ 5. 維度間相關 ═══════
print("\n" + "=" * 70)
print("  5. 维度间截面相关性")
print("=" * 70)

from scipy.stats import spearmanr

rep_factors = {
    "Alpha(price_1m)": factors_2.get("price_1m"),
    "Defense(quality)": factors_1.get("quality_profitability"),
    "Defense(vol_60)": factors_1.get("volatility_60"),
    "SMB(size)": factors_3.get("size"),
    "VPIN(oi5)": factors_2.get("order_imbalance_5"),
    "Sentiment(psy)": factors_4.get("psy_12"),
    "Sentiment(amt_ratio)": factors_4.get("amount_ratio_5d_20d"),
}

names = list(rep_factors.keys())
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        s1 = rep_factors.get(names[i])
        s2 = rep_factors.get(names[j])
        if s1 is None or s2 is None:
            continue
        s1 = pd.Series(s1).dropna()
        s2 = pd.Series(s2).dropna()
        common = s1.index.intersection(s2.index)
        if len(common) > 100:
            r, p = spearmanr(s1[common], s2[common])
            if abs(r) > 0.3:  # show only notable correlations
                print(f"    {names[i]:<25} vs {names[j]:<25}: ρ={r:+.4f}")

# ═══════ 6. 總結 ═══════
print("\n" + "=" * 70)
print("  6. 数据规律总结")
print("=" * 70)

print("\n  本周市场概况:")
print(
    f"    全市场5日收益: mean={ret_5d.mean() * 100:+.2f}% median={ret_5d.median() * 100:+.2f}%"
)
print(f"    上涨/下跌: {(ret_5d > 0).sum()}/{(ret_5d < 0).sum()} stocks")

print("\n  缺失值 (>10%):")
for cat_name, factors in [
    ("防御", factors_1),
    ("Alpha", factors_2),
    ("SMB", factors_3),
    ("情绪", factors_4),
]:
    for name, s in factors.items():
        if isinstance(s, (int, float, np.integer, np.floating)):
            continue
        ss = pd.Series(s).dropna()
        missing = (1 - len(ss) / c.shape[1]) * 100
        if missing > 10:
            print(
                f"    ⚠️ {cat_name}/{name:<30} missing={missing:.0f}% (n={len(ss)}/{c.shape[1]})"
            )

print("\n  本周最大分位差因子 (top 15):")
all_factors = {**factors_1, **factors_2, **factors_3, **factors_4}
res = []
for name, s in all_factors.items():
    if isinstance(s, (int, float, np.integer, np.floating)):
        continue
    ss = pd.Series(s).dropna()
    if len(ss) < 100:
        continue
    common = ss.index.intersection(ret_5d.index)
    if len(common) < 100:
        continue
    ss = ss[common]
    rr = ret_5d[common]
    try:
        cats = pd.qcut(
            ss.rank(method="first"),
            5,
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
            duplicates="drop",
        )
        g = rr.groupby(cats).mean() * 100
        spread = g.iloc[-1] - g.iloc[0]
        rho = ss.corr(rr, method="spearman")
        res.append((name, spread, rho, g.iloc[0], g.iloc[-1]))
    except:
        pass

res.sort(key=lambda x: abs(x[1]), reverse=True)
for name, spread, rho, q1, q5 in res[:15]:
    print(
        f"    {name:<35} spread={spread:+.2f}%  IC={rho:+.4f}  Q1={q1:+.2f}%  Q5={q5:+.2f}%"
    )

"""
用 evaluation 框架评估四类因子（轻量版 — 只跑 core.ic_core 的 cross_sectional_ic + ic_summary）
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

CACHE = "data_cache/market_data/daily"
OUTPUT_DIR = Path("output/temp/evaluation/four_dimensions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("  四类因子完整评估（ic_core 框架）")
print("=" * 70)

# ═══════ 1. 数据加载 ═══════
print("\n[1/3] 加载市场数据...")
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
        continue
    try:
        df = pd.read_parquet(os.path.join(dpath, files[0]))
    except:
        continue
    if "close" not in df.columns:
        continue
    df = df.drop_duplicates(subset=["symbol"])
    df["date"] = pd.to_datetime(dt)
    all_dfs.append(df)

full = pd.concat(all_dfs, ignore_index=True)
full["symbol"] = full["symbol"].str.upper().str.strip()

close_panel = (
    full.pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    .sort_index()
    .astype(float)
)
close_panel = close_panel.dropna(axis=1, thresh=60)
n_stocks = close_panel.shape[1]
print(f"  Close panel: {len(close_panel)} days × {n_stocks} stocks")

# Volume/amount
v = (
    full.pivot_table(index="date", columns="symbol", values="volume", aggfunc="first")
    .sort_index()
    .astype(float)
)
v = v[close_panel.columns.intersection(v.columns)]
a = (
    full.pivot_table(index="date", columns="symbol", values="amount", aggfunc="first")
    .sort_index()
    .astype(float)
)
a = a[close_panel.columns.intersection(a.columns)]

rets = close_panel.pct_change()
log_ret = np.log(close_panel / close_panel.shift(1))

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
val_df = pd.read_parquet(os.path.join(val_dir, f"date={latest_val_date}"))
val_df["symbol"] = val_df["symbol"].str.upper()


def make_val_panel(col, invert=False):
    """Create a constant panel from valuation data (stale but cross-sectionally valid)"""
    if col not in val_df.columns:
        return None
    s = val_df.set_index("symbol")[col].dropna()
    common = s.index.intersection(close_panel.columns)
    if len(common) < 50:
        return None
    s = s[common]
    if invert:
        s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
    return pd.DataFrame(
        s.values[np.newaxis, :].repeat(len(close_panel), axis=0),
        index=close_panel.index,
        columns=s.index,
    ).astype(float)


# ═══════ 2. 因子面板 ═══════
print("\n[2/3] 计算因子面板...")
all_panels = {}  # {category: {name: panel}}
t0 = time.time()

# === 防御 ===
defense = {}
# Quality
defense["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / rets.rolling(
    60, min_periods=20
).std().replace(0, np.nan)
defense["quality_profitability"] = (
    rets.rolling(20, min_periods=15).apply(
        lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
    )
    - 0.5
)
vol_60 = rets.rolling(60, min_periods=20).std()
defense["volatility_60"] = vol_60
defense["downside_risk_60"] = rets.rolling(60, min_periods=20).apply(
    lambda x: x[x < 0].std() if (x < 0).sum() > 5 else np.nan, raw=True
)
defense["sharpe_60"] = rets.rolling(60, min_periods=20).mean() / vol_60.replace(
    0, np.nan
)
# Value
vp = make_val_panel("pe_ratio", invert=True)
if vp is not None:
    defense["value_earnings_yield"] = vp
vp = make_val_panel("pb_ratio", invert=True)
if vp is not None:
    defense["value_book_to_price"] = vp
vp = make_val_panel("dv_ttm")
if vp is not None:
    defense["dividend_yield_ttm"] = vp
vp = make_val_panel("market_cap")
if vp is not None:
    defense["size_market_cap"] = vp

all_panels["1_防御底仓"] = defense
n_def = sum(
    1 for v in defense.values() if v is not None and not v.empty and v.shape[1] > 0
)
print(f"  → 防御底仓: {n_def} panels")

# === Alpha ===
alpha = {}
alpha["price_1m"] = close_panel.pct_change(20, fill_method=None)
alpha["price_3m"] = (
    close_panel.pct_change(60, fill_method=None)
    if len(close_panel) >= 60
    else close_panel.pct_change(40)
)
alpha["price_1w"] = close_panel.pct_change(5, fill_method=None)
# MACD
ema12 = close_panel.ewm(span=12).mean()
ema26 = close_panel.ewm(span=26).mean()
alpha["macd_histogram"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9).mean()
# VPIN
lr = np.log(close_panel / close_panel.shift(1))
signed_vol = v * np.sign(lr.fillna(0))
for w in [5, 10, 20]:
    alpha[f"vpin_{w}"] = signed_vol.rolling(w, min_periods=3).sum().abs() / v.rolling(
        w, min_periods=3
    ).sum().replace(0, np.nan)
    alpha[f"order_imbalance_{w}"] = signed_vol.rolling(
        w, min_periods=3
    ).sum() / v.rolling(w, min_periods=3).sum().replace(0, np.nan)
# OBV
close_diff = close_panel.diff()
alpha["obv_slope_20"] = (v * close_diff.apply(np.sign)).cumsum().diff(20)
# CMF
hl = close_panel.rolling(2).max() - close_panel.rolling(2).min()
alpha["cmf_20"] = (
    (
        (close_panel - close_panel.rolling(2).min())
        - (close_panel.rolling(2).max() - close_panel)
    )
    / hl.replace(0, np.nan)
    * v
).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
# Amihud
for w in [20, 60]:
    illiq = (rets.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
    alpha[f"amihud_illiq_{w}"] = -illiq
    alpha[f"dollar_volume_{w}"] = np.log(a.rolling(w, min_periods=10).mean())

all_panels["2_进攻Alpha"] = alpha
print(f"  → 进攻Alpha: {len(alpha)} panels")

# === SMB ===
smb = {}
smb["size"] = np.log(close_panel.rolling(20).mean())
size_mean_s = smb["size"].mean(axis=1)
smb["size_non_linear"] = -((smb["size"].sub(size_mean_s, axis=0)) ** 2)
all_panels["3_小盘暴露"] = smb
print(f"  → 小盘暴露: {len(smb)} panels")

# === 情绪 ===
sent = {}
# VR/PSY
vr_up = (v * (rets > 0)).rolling(20).sum()
vr_down = (v * (rets < 0)).rolling(20).sum()
sent["vr_20"] = vr_up / vr_down.replace(0, np.nan) * 100
sent["psy_12"] = (rets > 0).rolling(12, min_periods=6).sum() / 12 * 100
# Volume/amount signals
sent["sentiment_vol_abnormality"] = np.log(v / v.rolling(20).mean().replace(0, np.nan))
sent["sentiment_amount_abnormality"] = np.log(
    a / a.rolling(20).mean().replace(0, np.nan)
)
# OBV short
sent["obv_slope_5"] = (v * close_diff.apply(np.sign)).cumsum().diff(5)
# K-line
body = (close_panel - close_panel.shift(1)).abs()
high_low = (close_panel.rolling(2).max() - close_panel.rolling(2).min()).replace(
    0, np.nan
)
sent["body_ratio"] = body / high_low
sent["upper_shadow_ratio"] = (close_panel.rolling(2).max() - close_panel) / high_low
# Streak
for w in [3, 5]:
    sent[f"streak_up_{w}"] = rets.rolling(w).apply(
        lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )
    sent[f"streak_down_{w}"] = -rets.rolling(w).apply(
        lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )

all_panels["4_短线题材"] = sent
print(f"  → 短线题材: {len(sent)} panels")

elapsed = time.time() - t0
print(f"  因子计算耗时: {elapsed:.1f}s")

# ═══════ 3. 评估 ═══════
print("\n[3/3] 评估（多周期 IC）...")

# Build forward returns
T = len(close_panel)
fwd_rets = {}
for period in [1, 5, 10, 20]:
    shifted = close_panel.shift(-period)
    fr = shifted / close_panel.values - 1
    fr = fr.iloc[:-period] if period > 0 else fr
    fr = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    fwd_rets[period] = fr

all_results = []
for cat_name, panels in all_panels.items():
    for name, fp in panels.items():
        if fp is None or fp.empty or fp.shape[1] < 50:
            continue
        row = {"category": cat_name, "factor": name, "n_stocks": fp.shape[1]}

        for period in [1, 5, 10, 20]:
            fr = fwd_rets[period]
            # Align: factor panel and forward returns sharing same dates
            common_d = fp.index.intersection(fr.index)
            if len(common_d) < 20:
                continue
            fp_a = fp.loc[common_d]
            fr_a = fr.loc[common_d]

            valid_rows = fp_a.notna().any(axis=1)
            fp_a = fp_a[valid_rows]
            fr_a = fr_a[valid_rows]

            if len(fp_a) < 20 or fp_a.shape[1] < 30:
                continue

            try:
                ic_series = cross_sectional_ic(fp_a, fr_a, method="rank", min_stocks=30)
            except Exception as e:
                continue

            valid_ic = ic_series.dropna()
            if len(valid_ic) < 15:
                continue

            summary = ic_summary(valid_ic)
            row[f"ic_{period}d"] = round(summary["ic_mean"], 4)
            row[f"ir_{period}d"] = round(summary["ic_ir"], 4)
            row[f"pos_{period}d"] = round(summary["ic_positive_ratio"], 3)
            row[f"n_dates_{period}d"] = summary["n_dates"]

        all_results.append(row)

results_df = pd.DataFrame(all_results)
out_path = OUTPUT_DIR / "four_dimensions_eval.csv"
results_df.to_csv(out_path, index=False)
print(f"\n  结果保存: {out_path}")
print(f"  评估因子数: {len(results_df)}")

# ═══════ 4. 分维度输出 ═══════
for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
    sub = results_df[results_df["category"] == cat]
    if len(sub) == 0:
        continue

    print(f"\n{'=' * 65}")
    print(f"  {cat} ({len(sub)} factors)")
    print(f"{'=' * 65}")
    print(
        f"  {'Factor':<28} {'IC1d':>6} {'IR1d':>6} {'IC5d':>6} {'IR5d':>6} {'IC10d':>6} {'IC20d':>6}"
    )
    print(f"  {'-' * 28} {'-' * 6} {'-' * 6} {'-' * 6} {'-' * 6} {'-' * 6} {'-' * 6}")

    sort_col = (
        "ic_5d"
        if "ic_5d" in sub.columns
        else "ic_1d"
        if "ic_1d" in sub.columns
        else None
    )
    sub_sorted = (
        sub.sort_values(sort_col, ascending=False, na_position="last")
        if sort_col
        else sub
    )

    for _, r in sub_sorted.iterrows():

        def fmt(k):
            v = r.get(k)
            if (
                pd.isna(v)
                if hasattr(v, "shape")
                else v is None or (isinstance(v, float) and np.isnan(v))
            ):
                return "  N/A"
            return f"{v:+.4f}" if isinstance(v, float) else f"{v}"

        print(
            f"  {r['factor']:<28} {fmt('ic_1d'):>6} {fmt('ir_1d'):>6} {fmt('ic_5d'):>6} {fmt('ir_5d'):>6} {fmt('ic_10d'):>6} {fmt('ic_20d'):>6}"
        )

print(f"\n  总评估完成: {len(results_df)} 个因子·{n_stocks} 只股票")

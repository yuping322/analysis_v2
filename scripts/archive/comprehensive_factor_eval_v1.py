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
import sys
import time
import warnings
from collections import defaultdict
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
print("  全面因子评估 — 覆盖注册表全部可计算因子")
print("=" * 70)

# ═══════ 1. 数据加载 ═══════
print("\n[1/4] 加载市场数据...")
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

# Build panels
c = (
    full.pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    .sort_index()
    .astype(float)
)
c = c.dropna(axis=1, thresh=60)
print(f"  Price panel: {len(c)} days × {c.shape[1]} stocks ({time.time() - t0:.1f}s)")

t0 = time.time()
v = (
    full.pivot_table(index="date", columns="symbol", values="volume", aggfunc="first")
    .sort_index()
    .astype(float)
)
v = v[c.columns.intersection(v.columns)]
a = (
    full.pivot_table(index="date", columns="symbol", values="amount", aggfunc="first")
    .sort_index()
    .astype(float)
)
a = a[c.columns.intersection(a.columns)]

# Also load high/low/open for K-line / candlestick factors
h = (
    full.pivot_table(index="date", columns="symbol", values="high", aggfunc="first")
    .sort_index()
    .astype(float)
)
h = h[c.columns.intersection(h.columns)]
l = (
    full.pivot_table(index="date", columns="symbol", values="low", aggfunc="first")
    .sort_index()
    .astype(float)
)
l = l[c.columns.intersection(l.columns)]
o = (
    full.pivot_table(index="date", columns="symbol", values="open", aggfunc="first")
    .sort_index()
    .astype(float)
)
o = o[c.columns.intersection(o.columns)]

rets = c.pct_change()
log_ret = np.log(c / c.shift(1))
S = c.shape[1]
print(f"  OHLCV panels: {S} stocks ({time.time() - t0:.1f}s)")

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


def val_panel(col, invert=False):
    if col not in val_df.columns:
        return None
    s = val_df.set_index("symbol")[col].dropna()
    common = s.index.intersection(c.columns)
    if len(common) < 50:
        return None
    s = s[common]
    if invert:
        s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
        s = s.clip(-100, 100)  # clip extremes
    return pd.DataFrame(
        np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
    ).astype(float)


# ═══════ 2. 因子计算 — 四大类全覆盖 ═══════
print("\n[2/4] 计算因子（四大类全覆盖）...")
t0 = time.time()

# Forward returns (for evaluation)
T = len(c)
fwd_rets = {}
for period in [1, 5, 10, 20]:
    shifted = c.shift(-period)
    fr = shifted / c.values - 1
    fr = fr.iloc[:-period] if period > 0 else fr
    fwd_rets[period] = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def eval_panel(fp):
    """Evaluate a factor panel, return dict with IC/IR for each period"""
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
        valid_rows = fp_a.notna().any(axis=1)
        fp_a = fp_a[valid_rows]
        fr_a = fr_a[valid_rows]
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
    return result


all_factors = defaultdict(list)  # category -> [(name, eval_result)]

# ═══════ 2a. 防御底仓 — 质量 + 价值 + 低波 + 分红 ═══════
print("  防御底仓...", end=" ")

defense = {}

# —— 质量 (Quality) —
defense["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / rets.rolling(
    60, min_periods=20
).std().replace(0, np.nan)
defense["quality_profitability"] = (
    rets.rolling(20, min_periods=15).apply(
        lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
    )
    - 0.5
)
defense["profitability"] = rets.rolling(60, min_periods=20).mean() / rets.rolling(
    60, min_periods=20
).std().replace(0, np.nan)
# ROA/ROE proxies from return-based
defense["roa_pct_proxy"] = rets.rolling(20).mean() * 252  # annualized
defense["roe_pct_proxy"] = rets.rolling(60).mean() * 252
# ACCA from register: quality
# For true ACCA we need financial data, use return stability as proxy
vol_60 = rets.rolling(60, min_periods=20).std()
defense["accrual_proxy"] = -vol_60  # lower accrual = higher quality (lower vol)

# —— 价值 (Value) — from valuation DB
vp = val_panel("pe_ratio", invert=True)
if vp is not None:
    defense["value_earnings_yield"] = vp
vp = val_panel("pb_ratio", invert=True)
if vp is not None:
    defense["value_book_to_price"] = vp
vp = val_panel("ps_ratio", invert=True)
if vp is not None:
    defense["value_sales_to_price"] = vp
vp = val_panel("pcf_ratio", invert=True)
if vp is not None:
    defense["value_cashflow_to_price"] = vp
# Cash flow to price (from valuation or derived)
vp = val_panel("pcf_ratio", invert=True)
if vp is not None:
    defense["cash_flow_to_price_ratio"] = vp
# Earnings yield
vp = val_panel("pe_ratio", invert=True)
if vp is not None:
    defense["earnings_yield"] = vp

# —— 低波 (Low Vol) —
defense["volatility_20"] = rets.rolling(20, min_periods=10).std()
defense["volatility_60"] = vol_60
if len(c) >= 120:
    vol_120 = rets.rolling(120, min_periods=40).std()
    defense["volatility_120"] = vol_120
if len(c) >= 250:
    defense["volatility_250"] = rets.rolling(250, min_periods=80).std()
defense["downside_risk_60"] = rets.rolling(60, min_periods=20).apply(
    lambda x: x[x < 0].std() if (x < 0).sum() > 5 else np.nan, raw=True
)
defense["var_95_20"] = rets.rolling(20, min_periods=10).apply(
    lambda x: np.percentile(x, 5) if len(x) >= 10 else np.nan, raw=True
)
defense["sharpe_ratio_20"] = rets.rolling(20, min_periods=10).mean() / rets.rolling(
    20, min_periods=10
).std().replace(0, np.nan)
defense["sharpe_ratio_60"] = rets.rolling(60, min_periods=20).mean() / vol_60.replace(
    0, np.nan
)
if len(c) >= 120:
    defense["sharpe_ratio_120"] = rets.rolling(
        120, min_periods=40
    ).mean() / rets.rolling(120, min_periods=40).std().replace(0, np.nan)
# Beta (vs market)
mkt_ret = rets.mean(axis=1)
# Rolling covariance-based beta
# Rolling beta: compute covariance of each stock vs market
mkt_var = mkt_ret.rolling(60, min_periods=20).var().replace(0, np.nan)
# Use pairwise approach: for each stock compute rolling cov with market
beta_parts = []
for col in c.columns:
    cov = rets[col].rolling(60, min_periods=20).cov(mkt_ret)
    beta_part = (cov / mkt_var).to_frame(col)
    beta_parts.append(beta_part)
defense["beta_60"] = pd.concat(beta_parts, axis=1)
# Bipower variation
defense["bipower_variation"] = (
    (rets.abs() * rets.shift(1).abs()).rolling(60, min_periods=20).mean()
)

# —— 分红 (Dividend) —
vp = val_panel("dv_ttm")
if vp is not None:
    defense["dividend_yield_ttm"] = vp
vp = val_panel("dv_ttm")
if vp is not None:
    dv = vp.copy()
    defense["dividend_consistency"] = dv.rolling(60).mean() / dv.rolling(
        60
    ).std().replace(0, np.nan)

# Evaluate
for name, fp in defense.items():
    if fp is None or fp.empty:
        continue
    r = eval_panel(fp)
    if r:
        all_factors["1_防御底仓"].append((name, r))
print(f"{len(defense)} panels, {len(all_factors['1_防御底仓'])} OK")

# ═══════ 2b. 进攻Alpha — 动量 + 信息 ═══════
print("  进攻Alpha...", end=" ")

alpha = {}

# —— 价格动量 —
alpha["price_1m"] = c.pct_change(20, fill_method=None)
alpha["price_3m"] = (
    c.pct_change(60, fill_method=None) if len(c) >= 60 else c.pct_change(40)
)
alpha["price_1y"] = c.pct_change(250, fill_method=None) if len(c) >= 250 else None
# Momentum acceleration
mom_1m = c.pct_change(20, fill_method=None)
mom_3m = c.pct_change(60, fill_method=None)
alpha["momentum_acceleration"] = mom_1m - mom_3m if mom_3m is not None else mom_1m
# Rank 1m
alpha["rank_1m"] = mom_1m.rank(axis=1, pct=True)
# Barra-style momentum
alpha["momentum"] = c.pct_change(21, fill_method=None)
# Factor momentum (cross-sectional rank of momentum)
alpha["factor_momentum"] = mom_1m.rank(axis=1, pct=True)

# —— MACD —
ema12 = c.ewm(span=12).mean()
ema26 = c.ewm(span=26).mean()
macd_line = ema12 - ema26
alpha["macd"] = macd_line
alpha["macdc"] = macd_line - macd_line.ewm(span=9).mean()
alpha["macd_histogram"] = alpha["macdc"]


# —— TRIX —
def trix(s, period=5):
    e1 = s.ewm(span=period).mean()
    e2 = e1.ewm(span=period).mean()
    e3 = e2.ewm(span=period).mean()
    return e3.pct_change()


alpha["trix_5"] = trix(c, 5)
alpha["trix_10"] = trix(c, 10)


# —— CCI —
def cci_func(h, l, c, period=20):
    tp = (h + l + c) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


alpha["cci_10"] = cci_func(h, l, c, 10)
alpha["cci_20"] = cci_func(h, l, c, 20)


# —— BIAS —
def bias(p, period=5):
    return (
        (p - p.rolling(period).mean())
        / p.rolling(period).mean().replace(0, np.nan)
        * 100
    )


alpha["bias_5"] = bias(c, 5)
alpha["bias_10"] = bias(c, 10)
alpha["bias_20"] = bias(c, 20)

# —— VPIN (知情交易概率) —
lr = np.log(c / c.shift(1))
signed_vol = v * np.sign(lr.fillna(0))
for w in [5, 10, 20]:
    alpha[f"vpin_{w}"] = signed_vol.rolling(w).sum().abs() / v.rolling(w).sum().replace(
        0, np.nan
    )
    alpha[f"order_imbalance_{w}"] = signed_vol.rolling(w).sum() / v.rolling(
        w
    ).sum().replace(0, np.nan)

# —— 机构行为 —
# North money flow proxy: use large trade detection
close_diff = c.diff()
obv_cum = (v * close_diff.apply(np.sign)).cumsum()
alpha["obv_slope"] = obv_cum.diff(20)
# CMF
hl = h - l
mfv = ((c - l) - (h - c)) / hl.replace(0, np.nan) * v
alpha["cmf_20"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

# —— Amihud (非流动性) —
ret_abs = rets.abs()
for w in [20, 60]:
    iliq = (ret_abs / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
    alpha[f"amihud_illiq_{w}"] = -iliq
    alpha[f"dollar_volume_{w}"] = np.log(a.rolling(w, min_periods=10).mean())

alpha["price_impact_20"] = (
    -(ret_abs / v).replace([np.inf, -np.inf], np.nan).rolling(20, min_periods=10).mean()
)

# —— 聪明钱 —
# Volume-price trend
alpha["vpt"] = (v * c.pct_change()).rolling(10).sum() / v.rolling(10).sum().replace(
    0, np.nan
)

# —— CCI88 (长周期动量) —
alpha["cci_88"] = cci_func(h, l, c, 88)


# Aroon
def aroon_up(p, period=25):
    r = p.rolling(period)
    return (
        (
            period
            - r.apply(lambda x: x.argmax() if len(x) == period else np.nan, raw=True)
        )
        / period
        * 100
    )


def aroon_down(p, period=25):
    r = p.rolling(period)
    return (
        (
            period
            - r.apply(lambda x: x.argmin() if len(x) == period else np.nan, raw=True)
        )
        / period
        * 100
    )


alpha["aroon_up_25"] = aroon_up(c, 25)
alpha["aroon_down_25"] = aroon_down(c, 25)

# Evaluate
for name, fp in alpha.items():
    if fp is None or (hasattr(fp, "empty") and fp.empty):
        continue
    r = eval_panel(fp)
    if r:
        all_factors["2_进攻Alpha"].append((name, r))
print(f"{len(alpha)} panels, {len(all_factors['2_进攻Alpha'])} OK")

# ═══════ 2c. 小盘暴露 ═══════
print("  小盘暴露...", end=" ")

smb = {}
smb["size"] = np.log(c.rolling(20).mean())
size_mean_s = smb["size"].mean(axis=1)
smb["size_non_linear"] = -((smb["size"].sub(size_mean_s, axis=0)) ** 2)
smb["cube_of_size"] = smb["size"] ** 3
# From valuation
vp = val_panel("market_cap")
if vp is not None:
    smb["market_cap"] = np.log(vp)
    mc_mean = smb["market_cap"].mean(axis=1)
    smb["non_linear_size"] = -((smb["market_cap"].sub(mc_mean, axis=0)) ** 2)
vp = val_panel("circulating_market_cap")
if vp is not None:
    smb["circulating_cap"] = np.log(vp)

for name, fp in smb.items():
    if fp is None or fp.empty:
        continue
    r = eval_panel(fp)
    if r:
        all_factors["3_小盘暴露"].append((name, r))
print(f"{len(smb)} panels, {len(all_factors['3_小盘暴露'])} OK")

# ═══════ 2d. 短线题材 — 情绪 ═══════
print("  短线题材...", end=" ")

sent = {}

# —— 情绪指标 —
vr_up = (v * (rets > 0)).rolling(20).sum()
vr_down = (v * (rets < 0)).rolling(20).sum()
sent["vr_20"] = vr_up / vr_down.replace(0, np.nan) * 100
sent["psy_12"] = (rets > 0).rolling(12, min_periods=6).sum() / 12 * 100
sent["ar"] = (
    ((h - o) / (o.shift(1)).replace(0, np.nan)).rolling(26).sum()
    / ((o - l) / (o.shift(1)).replace(0, np.nan)).rolling(26).sum().replace(0, np.nan)
    * 100
)
sent["br"] = (
    ((h - c.shift(1)) / (c.shift(1)).replace(0, np.nan)).rolling(26).sum()
    / ((c.shift(1) - l) / (c.shift(1)).replace(0, np.nan))
    .rolling(26)
    .sum()
    .replace(0, np.nan)
    * 100
)

# —— 资金博弈 —
sent["obv_slope_5"] = obv_cum.diff(5)
sent["force_index"] = c.diff() * v
wvad_h = h - c.shift(1)
wvad_l = c.shift(1) - l
sent["wvad"] = ((c - l) - (h - c)) / hl.replace(0, np.nan) * (v / 100)
sent["mawvad"] = sent["wvad"].rolling(6).mean()
sent["cmf_20_short"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

# —— 成交量/额偏离 —
sent["volume_ratio_5d_20d"] = v.rolling(5).mean() / v.rolling(20).mean().replace(
    0, np.nan
)
sent["amount_ratio_5d_20d"] = a.rolling(5).mean() / a.rolling(20).mean().replace(
    0, np.nan
)
sent["sentiment_vol_abnormality"] = np.log(v / v.rolling(20).mean().replace(0, np.nan))
sent["sentiment_amount_abnormality"] = np.log(
    a / a.rolling(20).mean().replace(0, np.nan)
)
sent["davol_10"] = v.rolling(10).mean() / v.rolling(60).mean().replace(0, np.nan)
sent["davol_20"] = v.rolling(20).mean() / v.rolling(60).mean().replace(0, np.nan)

# —— K线形态 —
body = (c - c.shift(1)).abs()
sent["body_ratio"] = body / hl.replace(0, np.nan)
sent["upper_shadow_ratio"] = (h - c) / hl.replace(0, np.nan)
sent["lower_shadow_ratio"] = (c.shift(1) - l) / hl.replace(0, np.nan)
sent["close_open_ratio"] = c / o - 1
sent["open_to_high_low"] = (o - l) / (h - l).replace(0, np.nan)

# —— 连板/题材动量 —
for w in [3, 5]:
    su = rets.rolling(w).apply(
        lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )
    sd = rets.rolling(w).apply(
        lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )
    sent[f"streak_up_{w}"] = su
    sent[f"streak_down_{w}"] = -sd

# —— 突破强度 —
sent["breakout_strength_20"] = (c - c.rolling(20).max()) / c.rolling(20).max().replace(
    0, np.nan
)

# —— 成交量趋势 —
vol_5d = v.rolling(5).mean()
vol_20d = v.rolling(20).mean()
sent["vol_trend_5_20"] = vol_5d / vol_20d.replace(0, np.nan)

# —— 微观结构 —
sent["turnover_volatility"] = v.rolling(20).std() / v.rolling(20).mean().replace(
    0, np.nan
)
sent["tvstd_6"] = v.rolling(6).std() / v.rolling(6).mean().replace(0, np.nan)
sent["tvstd_20"] = v.rolling(20).std() / v.rolling(20).mean().replace(0, np.nan)

# —— VMACD —
vema12 = v.ewm(span=12).mean()
vema26 = v.ewm(span=26).mean()
sent["vmacd"] = vema12 - vema26

# Evaluate
for name, fp in sent.items():
    if fp is None or (hasattr(fp, "empty") and fp.empty):
        continue
    r = eval_panel(fp)
    if r:
        all_factors["4_短线题材"].append((name, r))
print(f"{len(sent)} panels, {len(all_factors['4_短线题材'])} OK")

elapsed = time.time() - t0
total_panels = sum(len(v) for v in all_factors.values())
print(f"\n  因子计算+评估: {elapsed:.1f}s, 共 {total_panels} 个评估通过的因子面板")

# ═══════ 3. 输出结果 ═══════
print("\n[3/4] 输出结果...")

all_rows = []
for cat, items in all_factors.items():
    for name, r in items:
        row = {"category": cat, "factor": name, **r}
        all_rows.append(row)

results_df = pd.DataFrame(all_rows)
out_path = OUTPUT_DIR / "comprehensive_eval.csv"
results_df.to_csv(out_path, index=False)

# ═══════ 4. 分维度报告 ═══════
print("\n[4/4] 分维度报告")
print()

for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
    sub = results_df[results_df["category"] == cat].sort_values(
        "ic_5d", ascending=False, na_position="last"
    )
    if len(sub) == 0:
        continue

    print(f"{'=' * 75}")
    print(f"  {cat} ({len(sub)} factors)")
    print(f"{'=' * 75}")
    print(
        f"  {'Factor':<30} {'IC1d':>7} {'IR1d':>7} {'IC5d':>7} {'IR5d':>7} {'IC10d':>7} {'IC20d':>7} {'Nstk':>5}"
    )
    print(
        f"  {'-' * 30} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 5}"
    )

    for _, r in sub.iterrows():

        def fmt(k):
            v = r.get(k)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "  N/A "
            return f"{v:+.4f}" if isinstance(v, float) else f"{v}"

        nstk = r.get("n_stocks", 0)
        print(
            f"  {r['factor']:<30} {fmt('ic_1d'):>7} {fmt('ir_1d'):>7} {fmt('ic_5d'):>7} {fmt('ir_5d'):>7} {fmt('ic_10d'):>7} {fmt('ic_20d'):>7} {nstk:>5}"
        )

    # Best and worst
    best5 = sub.dropna(subset=["ic_5d"]).nlargest(5, "ic_5d")
    worst5 = sub.dropna(subset=["ic_5d"]).nsmallest(5, "ic_5d")
    if len(best5) > 0:
        best5_str = ", ".join(
            [f"{r['factor']}(IC5d={r['ic_5d']:+.4f})" for _, r in best5.iterrows()]
        )

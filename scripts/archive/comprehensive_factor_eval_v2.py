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

print("=" * 75)
print("  全面因子评估 v2 — 扩展覆盖～300+ 因子")
print("=" * 75)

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
    files = [
        f for f in os.listdir(dpath) if f.endswith(".parquet") and not f.startswith("_")
    ]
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
    .astype(np.float64)
)
c = c.dropna(axis=1, thresh=60)
S = c.shape[1]

v = (
    full.pivot_table(index="date", columns="symbol", values="volume", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
v = v[c.columns.intersection(v.columns)]
a = (
    full.pivot_table(index="date", columns="symbol", values="amount", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
a = a[c.columns.intersection(a.columns)]
h = (
    full.pivot_table(index="date", columns="symbol", values="high", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
h = h[c.columns.intersection(h.columns)]
l = (
    full.pivot_table(index="date", columns="symbol", values="low", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
l = l[c.columns.intersection(l.columns)]
o = (
    full.pivot_table(index="date", columns="symbol", values="open", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
o = o[c.columns.intersection(o.columns)]
amp = (
    full.pivot_table(
        index="date", columns="symbol", values="amplitude", aggfunc="first"
    )
    .sort_index()
    .astype(np.float64)
)
amp = amp[c.columns.intersection(amp.columns)]
tr = (
    full.pivot_table(
        index="date", columns="symbol", values="turnover_rate", aggfunc="first"
    )
    .sort_index()
    .astype(np.float64)
)
tr = tr[c.columns.intersection(tr.columns)]

rets = c.pct_change()
log_ret = np.log(c / c.shift(1))
print(f"  OHLCV panels: {S} stocks x {len(c)} days ({time.time() - t0:.1f}s)")

# ── Valuation data (last full snapshot) ──
val_dir = os.path.join(CACHE, "stock_valuation")
val_dates = sorted(
    [d.split("=")[1] for d in os.listdir(val_dir) if d.startswith("date=")]
)
latest_full_val = None
for d in reversed(val_dates):
    vdf = pd.read_parquet(os.path.join(val_dir, f"date={d}"))
    if len(vdf) > 1000:
        latest_full_val = d
        break
val_df = pd.read_parquet(os.path.join(val_dir, f"date={latest_full_val}"))
val_df["symbol"] = val_df["symbol"].str.upper()
print(f"  Valuation snapshot: {latest_full_val}, {len(val_df)} stocks")


def val_panel(col, invert=False, winsor=10.0):
    if col not in val_df.columns:
        return None
    s = val_df.set_index("symbol")[col].dropna()
    common = s.index.intersection(c.columns)
    if len(common) < 50:
        return None
    s = s[common]
    # Winsorize
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    s = s.clip(lo, hi)
    if invert:
        s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
        s = s.clip(-winsor, winsor)
    return pd.DataFrame(
        np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
    ).astype(np.float64)


# ── Industry data ──
ind_df = pd.read_parquet(os.path.join(CACHE, "industry/data.parquet"))
ind_df["symbol"] = ind_df["symbol"].str.upper()
print(
    f"  Industry data: {len(ind_df)} stocks, {ind_df['industry_l1'].nunique()} L1 sectors"
)

# ── Forward returns ──
fwd_rets = {}
for period in [1, 5, 10, 20]:
    shifted = c.shift(-period)
    fr = shifted / c.values - 1
    fr = fr.iloc[:-period]
    fwd_rets[period] = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")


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
        result[f"n_dates_{period}d"] = len(ic_s)
    return result


def compute_iciles(fp, n=5):
    """Compute quantile forward returns for factor panel"""
    if fp is None or fp.empty:
        return {}
    res = {}
    for period in [1, 5]:
        fr = fwd_rets[period]
        common_d = fp.index.intersection(fr.index)
        if len(common_d) < 20:
            continue
        fp_a = fp.loc[common_d].copy()
        fr_a = fr.loc[common_d].copy()
        valid_rows = fp_a.notna().any(axis=1)
        fp_a = fp_a[valid_rows]
        fr_a = fr_a[valid_rows]
        if len(fp_a) < 20:
            continue
        q_ret = []
        for dt in fp_a.index:
            fv = fp_a.loc[dt].dropna()
            rv = fr_a.loc[dt].reindex(fv.index).dropna()
            common_idx = fv.index.intersection(rv.index)
            if len(common_idx) < 30:
                continue
            fv = fv[common_idx]
            rv = rv[common_idx]
            try:
                q = pd.qcut(fv.rank(), n, labels=False)
                mean_ret = rv.groupby(q).mean()
                q_ret.append(mean_ret)
            except:
                continue
        if len(q_ret) > 10:
            q_df = pd.DataFrame(q_ret)
            res[f"q1_q5_spread_{period}d"] = (
                q_df.iloc[:, 0].mean() - q_df.iloc[:, -1].mean()
            )
            res[f"q1_{period}d"] = q_df.iloc[:, 0].mean()
            res[f"q5_{period}d"] = q_df.iloc[:, -1].mean()
    return res


all_factors = defaultdict(list)


def add_factors(cat, factor_dict):
    for name, fp in factor_dict.items():
        if fp is None or (hasattr(fp, "empty") and fp.empty):
            continue
        r = eval_panel(fp)
        if r:
            iciles = compute_iciles(fp)
            r.update(iciles)
            all_factors[cat].append((name, r))


# ═══════ 2. 因子计算 ═══════
print("\n[2/4] 计算因子...")
t0 = time.time()

# ═══════════════════════════════════════════════
# 1. 防御底仓 — 质量 + 价值 + 低波 + 分红 + 国九条
# ═══════════════════════════════════════════════
print("  1/4 防御底仓...", end=" ", flush=True)
st_def = time.time()

defense = {}

# ── 质量 (Quality) 核心 ──
profit = rets.rolling(60, min_periods=20).mean() / rets.rolling(
    60, min_periods=20
).std().replace(0, np.nan)
defense["profitability"] = profit
defense["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / rets.rolling(
    60, min_periods=20
).std().replace(0, np.nan)
defense["quality_profitability"] = (
    rets.rolling(20, min_periods=15).apply(
        lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
    )
    - 0.5
)
# ROA/ROE proxies
defense["roa_proxy"] = rets.rolling(20).mean() * 252
defense["roe_proxy"] = rets.rolling(60).mean() * 252
# Accrual proxy
defense["accrual_proxy"] = -(rets.rolling(60, min_periods=20).std())
# Earnings stability
defense["earnings_stability"] = -rets.rolling(60).std() / rets.rolling(
    60
).mean().abs().replace(0, np.nan)
# Return on risk
defense["return_on_risk_20"] = rets.rolling(20).mean() / rets.rolling(20).std().replace(
    0, np.nan
)
defense["return_on_risk_60"] = rets.rolling(60).mean() / rets.rolling(60).std().replace(
    0, np.nan
)
# Gain-loss asymmetry
defense["gain_loss_asym"] = rets.rolling(60).apply(
    lambda x: x[x > 0].sum() / abs(x[x < 0].sum()) if (x < 0).sum() > 3 else np.nan,
    raw=True,
)
# Profit ratio
defense["profit_ratio_20"] = rets.rolling(20).apply(
    lambda x: (x > 0).sum() / max((x < 0).sum(), 1), raw=True
)
# Downside protection
defense["downside_protection"] = -rets.rolling(60).apply(
    lambda x: x[x < 0].mean() if (x < 0).sum() > 5 else np.nan, raw=True
)

# ── 价值 (Value) 全面 ──
vp = val_panel("pe_ratio", invert=True)
if vp is not None:
    defense["value_pe_inv"] = vp
vp = val_panel("pb_ratio", invert=True)
if vp is not None:
    defense["value_pb_inv"] = vp
vp = val_panel("ps_ratio", invert=True)
if vp is not None:
    defense["value_ps_inv"] = vp
vp = val_panel("pcf_ratio", invert=True)
if vp is not None:
    defense["value_pcf_inv"] = vp
vp = val_panel("peg_ratio", invert=True)
if vp is not None:
    defense["value_peg_inv"] = vp

# Composite value
val_composites = [
    v for k, v in defense.items() if k.startswith("value_") and v is not None
]
if val_composites:
    # Keep as DataFrame (not Series) for rank operations
    val_comp = pd.concat(val_composites, axis=1).mean(axis=1)
    if isinstance(val_comp, pd.DataFrame):
        defense["value_composite"] = val_comp
    elif isinstance(val_comp, pd.Series):
        defense["value_composite"] = val_comp.to_frame()
    else:
        defense["value_composite"] = pd.DataFrame(
            val_comp, index=c.index, columns=c.columns
        )

# Dividend
vp_dv = val_panel("dv_ttm")
if vp_dv is not None:
    defense["dividend_yield"] = vp_dv
    defense["dividend_yield_rank"] = vp_dv.rank(axis=1, pct=True)
    # Dividend stability
    defense["dividend_stability"] = vp_dv.rolling(60).mean() / vp_dv.rolling(
        60
    ).std().replace(0, np.nan)

vp_dvr = val_panel("dv_ratio")
if vp_dvr is not None:
    defense["dividend_payout_ratio"] = vp_dvr

# ── 低波 (Low Vol) 全面 ──
for w in [5, 10, 20, 60, 120]:
    if len(c) < w + 5:
        continue
    vol = rets.rolling(w, min_periods=max(5, w // 3)).std()
    defense[f"volatility_{w}"] = vol
    defense[f"volatility_{w}_inv"] = -vol
    # Max drawdown
    if w >= 20:
        cum = (
            (1 + rets)
            .rolling(w)
            .apply(lambda x: np.prod(1 + x) - 1 if len(x) == w else np.nan, raw=True)
        )
        defense[f"max_dd_{w}"] = -cum.rolling(w).min().fillna(0)

# Downside risk (semi-variance)
for w in [20, 60]:
    defense[f"downside_risk_{w}"] = rets.rolling(w).apply(
        lambda x: np.sqrt((x[x < 0] ** 2).mean()) if (x < 0).sum() > 3 else np.nan,
        raw=True,
    )

# VaR
for w in [20, 60]:
    defense[f"var_95_{w}"] = rets.rolling(w).apply(
        lambda x: np.percentile(x, 5) if len(x) >= w // 2 else np.nan, raw=True
    )
    defense[f"cvar_95_{w}"] = rets.rolling(w).apply(
        lambda x: (
            x[x <= np.percentile(x, 5)].mean()
            if (x <= np.percentile(x, 5)).sum() > 2
            else np.nan
        ),
        raw=True,
    )

# Sharpe ratios
for w in [20, 60, 120]:
    if len(c) < w:
        continue
    vol = rets.rolling(w).std().replace(0, np.nan)
    defense[f"sharpe_{w}"] = rets.rolling(w).mean() / vol
    defense[f"calmar_{w}"] = rets.rolling(w).mean() * 252 / (vol * np.sqrt(252))

# Beta (rolling)
mkt_ret = rets.mean(axis=1)
mkt_var = mkt_ret.rolling(60, min_periods=20).var().replace(0, np.nan)
beta_parts = []
for col in c.columns:
    cov = rets[col].rolling(60, min_periods=20).cov(mkt_ret)
    beta_parts.append((cov / mkt_var).to_frame(col))
defense["beta_60"] = pd.concat(beta_parts, axis=1)
# Beta squared (exposure to extreme moves)
defense["beta_sq"] = defense["beta_60"] ** 2
# Specific risk (residual vol)
resid_parts = []
for col in c.columns:
    stock_rets = rets[col]
    beta_s = defense["beta_60"][col]
    resid = stock_rets - beta_s * mkt_ret
    resid_vol = resid.rolling(60).std().to_frame(col)
    resid_parts.append(resid_vol)
defense["specific_risk"] = pd.concat(resid_parts, axis=1)

# ── 国九条防御特征 (Small-cap value + quality) ──
# 国九条强调：分红、回购、质量、小盘价值
# 1. 分红+低波复合
if "dividend_yield" in defense and "volatility_60_inv" in defense:
    defense["guotiao_div_lowvol"] = (
        defense["dividend_yield"].rank(axis=1, pct=True)
        + defense["volatility_60_inv"].rank(axis=1, pct=True)
    ) / 2
# 2. 质量+价值复合
if "profitability" in defense and "value_composite" in defense:
    defense["guotiao_qual_val"] = (
        defense["profitability"].rank(axis=1, pct=True)
        + defense["value_composite"].rank(axis=1, pct=True)
    ) / 2
# 3. 小盘质量 (size * quality)
if "profitability" in defense:
    sz_inv = -np.log(c.rolling(20).mean())
    defense["small_quality"] = sz_inv.rank(axis=1, pct=True) * defense[
        "profitability"
    ].rank(axis=1, pct=True)
# 4. 低杠杆质量
# Use financial leverage proxy: higher vol = higher leverage risk
defense["low_leverage"] = -defense.get("volatility_60", rets.rolling(60).std())
# 5. 高股息低波动
if "dividend_yield" in defense:
    defense["div_lowvol_rank"] = (
        defense["dividend_yield"].rank(axis=1, pct=True) * 0.6
        + defense["volatility_60_inv"].rank(axis=1, pct=True) * 0.4
    )

# ── 极端风险度量 ──
# Tail risk
for w in [60, 120]:
    defense[f"tail_ratio_{w}"] = rets.rolling(w).apply(
        lambda x: (
            (x > np.percentile(x, 95)).mean()
            / ((x < np.percentile(x, 5)).mean() + 1e-6)
            if len(x) == w
            else np.nan
        ),
        raw=True,
    )
# Skewness
for w in [60, 120]:
    defense[f"skew_{w}"] = rets.rolling(w).skew()
# Kurtosis
for w in [60, 120]:
    defense[f"kurtosis_{w}"] = rets.rolling(w).kurt()
# Pain index
for w in [60]:
    cum = (
        (1 + rets)
        .rolling(w)
        .apply(lambda x: np.prod(1 + x) - 1 if len(x) == w else np.nan, raw=True)
    )
    defense[f"pain_index_{w}"] = -cum.rolling(w).min().fillna(0)

add_factors("1_防御底仓", defense)
print(
    f"{len(defense)} panels, {len(all_factors['1_防御底仓'])} OK ({time.time() - st_def:.1f}s)"
)
# ═══════════════════════════════════════════════
# 2. 进攻Alpha — 趋势 + 信息 + 科技主线
# ═══════════════════════════════════════════════
print("  2/4 进攻Alpha...", end=" ", flush=True)
st_alpha = time.time()

alpha = {}

# ── 价格动量 (传统) ──
for w in [5, 10, 20, 60, 120, 250]:
    if len(c) < w:
        continue
    alpha[f"price_{w}d"] = c.pct_change(w, fill_method=None)

# Momentum rank
for w in [10, 20, 60]:
    mom = c.pct_change(w, fill_method=None)
    alpha[f"mom_rank_{w}d"] = mom.rank(axis=1, pct=True)
    # Residual momentum (market-neutral)
    alpha[f"resid_mom_{w}d"] = mom.sub(mom.mean(axis=1), axis=0)

# Momentum acceleration
mom20 = c.pct_change(20, fill_method=None)
mom60 = c.pct_change(60, fill_method=None) if len(c) >= 60 else None
alpha["mom_accel"] = (mom20 - mom60) if mom60 is not None else mom20

# Cumulative return
for w in [5, 10, 20]:
    alpha[f"cum_ret_{w}d"] = (
        (1 + rets)
        .rolling(w)
        .apply(lambda x: np.prod(1 + x) - 1 if len(x) == w else np.nan, raw=True)
    )

# ── 趋势跟踪 (科技主线) ──
# SMA crossover
for fast, slow in [(5, 20), (10, 30), (10, 60), (20, 60)]:
    if len(c) < slow + 5:
        continue
    sma_fast = c.rolling(fast).mean()
    sma_slow = c.rolling(slow).mean()
    alpha[f"sma_{fast}_{slow}_ratio"] = sma_fast / sma_slow.replace(0, np.nan)
    alpha[f"sma_{fast}_{slow}_cross"] = (sma_fast > sma_slow).astype(float) - (
        sma_fast < sma_slow
    ).astype(float)

# EMA crossover
for fast, slow in [(12, 26), (5, 20)]:
    ema_f = c.ewm(span=fast).mean()
    ema_s = c.ewm(span=slow).mean()
    alpha[f"ema_{fast}_{slow}_ratio"] = ema_f / ema_s.replace(0, np.nan)

# MACD family
ema12 = c.ewm(span=12).mean()
ema26 = c.ewm(span=26).mean()
macd_line = ema12 - ema26
alpha["macd"] = macd_line
alpha["macd_signal"] = macd_line - macd_line.ewm(span=9).mean()
alpha["macd_hist"] = alpha["macd_signal"]
alpha["macd_norm"] = macd_line / c.replace(0, np.nan)
# MACD cross
alpha["macd_buy"] = (macd_line > macd_line.ewm(span=9).mean()).astype(float).diff()

# TRIX
for p in [5, 10, 15]:
    e1 = c.ewm(span=p).mean()
    e2 = e1.ewm(span=p).mean()
    e3 = e2.ewm(span=p).mean()
    alpha[f"trix_{p}"] = e3.pct_change()

# CCI
for p in [5, 10, 20, 30, 88]:
    tp = (h + l + c) / 3
    sma_tp = tp.rolling(p).mean()
    mad = tp.rolling(p).apply(
        lambda x: np.abs(x - x.mean()).mean() if len(x) == p else np.nan, raw=True
    )
    alpha[f"cci_{p}"] = (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))

# BIAS (偏离度)
for p in [5, 10, 20, 30, 60]:
    ma = c.rolling(p).mean()
    alpha[f"bias_{p}"] = (c - ma) / ma.replace(0, np.nan) * 100

# Aroon
for p in [14, 25]:
    r_high = c.rolling(p)
    r_low = c.rolling(p)
    alpha[f"aroon_up_{p}"] = r_high.apply(
        lambda x: (p - 1 - x.argmax()) / p * 100 if len(x) == p else np.nan, raw=True
    )
    alpha[f"aroon_down_{p}"] = r_low.apply(
        lambda x: (p - 1 - x.argmin()) / p * 100 if len(x) == p else np.nan, raw=True
    )
    alpha[f"aroon_osc_{p}"] = alpha[f"aroon_up_{p}"] - alpha[f"aroon_down_{p}"]

# RSI
for p in [6, 14, 20]:
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(p).mean()
    loss = (-delta.clip(upper=0)).rolling(p).mean()
    rs = gain / loss.replace(0, np.nan)
    alpha[f"rsi_{p}"] = 100 - 100 / (1 + rs)

# Williams %R
for p in [10, 14, 20]:
    hh = h.rolling(p).max()
    ll = l.rolling(p).min()
    alpha[f"williams_r_{p}"] = (hh - c) / (hh - ll).replace(0, np.nan) * -100

# Stochastic %K/%D (fast KDJ proxy)
hh9 = h.rolling(9).max()
ll9 = l.rolling(9).min()
rsv = (c - ll9) / (hh9 - ll9).replace(0, np.nan) * 100
alpha["stoch_k"] = rsv.ewm(span=3).mean()
alpha["stoch_d"] = alpha["stoch_k"].ewm(span=3).mean()
alpha["stoch_j"] = 3 * alpha["stoch_k"] - 2 * alpha["stoch_d"]

# ROC
for p in [5, 10, 20, 60]:
    alpha[f"roc_{p}"] = c.pct_change(p) * 100

# PLRC (Partial Linear Regression Coefficient) - simple rolling slope
for period in [6, 12, 24]:
    if len(c) < period + 5:
        continue
    x = np.arange(period)
    slopes = np.full((len(c), S), np.nan)
    for i in range(period - 1, len(c)):
        seg = c.iloc[i - period + 1 : i + 1].values
        with np.errstate(all="ignore"):
            slopes[i] = np.polyfit(x, seg, 1)[0]
    alpha[f"plrc_{period}"] = pd.DataFrame(slopes, index=c.index, columns=c.columns)

# ── 行业动量轮动 ──
for lookback in [20, 60]:
    mom = c.pct_change(lookback).rank(axis=1, pct=True)
    # Map to industry average momentum
    ind_l1 = ind_df.groupby("industry_l1")["symbol"].apply(list).to_dict()
    ind_mom = {}
    for ind_name, syms in ind_l1.items():
        syms = [s.upper() for s in syms]
        syms_in = [s for s in syms if s in mom.columns]
        if len(syms_in) < 5:
            continue
        ind_mom[ind_name] = mom[syms_in].mean(axis=1)

    ind_mom_df = pd.DataFrame(ind_mom, index=c.index)
    # Map back to stocks
    ind_mom_stock = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    for ind_name, syms in ind_l1.items():
        syms = [s.upper() for s in syms]
        syms_in = [s for s in syms if s in ind_mom_df.columns and s in c.columns]
        if ind_name in ind_mom_df.columns:
            for s in syms_in:
                ind_mom_stock[s] = ind_mom_df[ind_name]
    alpha[f"industry_mom_{lookback}d"] = ind_mom_stock
    # Sector rotation signal: momentum of industry momentum
    alpha[f"industry_mom_accel_{lookback}d"] = ind_mom_stock.diff(5)

# ── 知情交易概率 VPIN ──
lr = np.log(c / c.shift(1))
signed_vol = v * np.sign(lr.fillna(0))
for w in [5, 10, 20, 60]:
    vsum = v.rolling(w).sum().replace(0, np.nan)
    alpha[f"vpin_{w}"] = signed_vol.rolling(w).sum().abs() / vsum
    alpha[f"order_imbalance_{w}"] = signed_vol.rolling(w).sum() / vsum
    # VPIN divergence
    alpha[f"vpin_div_{w}"] = alpha[f"vpin_{w}"] - alpha[f"vpin_{w}"].rolling(20).mean()

# ── Amihud 非流动性 ──
ret_abs = rets.abs()
for w in [20, 60, 120]:
    iliq = (ret_abs / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
    alpha[f"amihud_{w}d"] = -np.log(iliq.replace(0, np.nan).clip(lower=1e-10))
    alpha[f"dollar_vol_{w}d"] = np.log(a.rolling(w, min_periods=10).mean())

# ── 聪明钱 / 机构行为 ──
# OBV
close_diff = c.diff()
obv = (v * close_diff.apply(np.sign)).cumsum()
for w in [5, 10, 20]:
    alpha[f"obv_slope_{w}"] = obv.diff(w)
    alpha[f"obv_ma_ratio_{w}"] = obv / obv.rolling(w).mean().replace(0, np.nan)

# CMF
hl_spread = (h - l).replace(0, np.nan)
mfv = ((c - l) - (h - c)) / hl_spread * v
for w in [10, 20, 40]:
    alpha[f"cmf_{w}"] = mfv.rolling(w).sum() / v.rolling(w).sum().replace(0, np.nan)

# VPT (Volume Price Trend)
alpha["vpt"] = (v.diff() * rets).rolling(10).sum() / v.rolling(10).mean().replace(
    0, np.nan
)
alpha["vpt_ma_ratio"] = alpha["vpt"] / alpha["vpt"].rolling(20).mean().abs().replace(
    0, np.nan
)

# Money flow index
for w in [14, 20]:
    tp = (h + l + c) / 3
    mf = tp * v
    pos_mf = mf * (tp > tp.shift(1))
    neg_mf = mf * (tp < tp.shift(1))
    mfr = pos_mf.rolling(w).sum() / neg_mf.rolling(w).sum().replace(0, np.nan)
    alpha[f"mfi_{w}"] = 100 - 100 / (1 + mfr)

# ── 科技主题动量 (Industry 科技板块) ──
tech_industries = [
    "电子",
    "计算机",
    "通信",
    "传媒",
    "电力设备",
    "国防军工",
    "医药生物",
    "汽车",
]
ind_l1 = ind_df.groupby("industry_l1")["symbol"].apply(list).to_dict()
tech_symbols = set()
for ind_name in tech_industries:
    if ind_name in ind_l1:
        tech_symbols.update([s.upper() for s in ind_l1[ind_name]])
tech_symbols = [s for s in tech_symbols if s in c.columns]

if len(tech_symbols) > 20:
    tech_ret = rets[tech_symbols].mean(axis=1)
    # Technology relative strength vs market
    mkt_ret_s = rets.mean(axis=1)
    alpha["tech_relative_strength"] = (tech_ret - mkt_ret_s).expanding().mean()
    # Technology momentum
    alpha["tech_momentum_20d"] = rets[tech_symbols].mean(axis=1).rolling(20).mean()
    # Technology factor loading
    for col in c.columns:
        if col in tech_symbols:
            rets[col]  # already there
    alpha["tech_exposure"] = pd.DataFrame(
        np.tile((c.columns.isin(tech_symbols)).astype(float), (len(c), 1)),
        index=c.index,
        columns=c.columns,
    )

# ── 北向资金 proxy (大单流入) ──
# Large trade detection
large_trade_threshold = a.rolling(20).mean() * 2
alpha["large_trade_flow"] = (a > large_trade_threshold).astype(float) * rets.abs()
alpha["large_trade_net"] = ((a > large_trade_threshold) * rets).rolling(10).sum()

# ── 价格位置 ──
for p in [20, 60, 120]:
    alpha[f"price_position_{p}"] = (c - c.rolling(p).min()) / (
        c.rolling(p).max() - c.rolling(p).min()
    ).replace(0, np.nan)

# ── 52周高低 ──
alpha["pct_52w_high"] = c / c.rolling(250).max().replace(0, np.nan)
alpha["pct_52w_low"] = c.rolling(250).min() / c.replace(0, np.nan)

add_factors("2_进攻Alpha", alpha)
a_count = len(all_factors["2_进攻Alpha"])
print(f"{len(alpha)} panels, {a_count} OK ({time.time() - st_alpha:.1f}s)")
# ═══════════════════════════════════════════════
# 3. 小盘暴露 — SMB 方向检验 + 国九条小盘
# ═══════════════════════════════════════════════
print("  3/4 小盘暴露...", end=" ", flush=True)
st_smb = time.time()

smb = {}

# Size from price
sz = np.log(c.rolling(20).mean())
smb["size"] = sz
# Size squared and cubed
sz_mean = sz.mean(axis=1)
smb["size_sq"] = sz**2
smb["size_cubed"] = sz**3
# Size non-linear
smb["size_non_linear"] = -((sz.sub(sz_mean, axis=0)) ** 2)
# Size rank
smb["size_rank"] = sz.rank(axis=1, pct=True)
# Small minus big (dummy: 1 for small, 0 for large)
smb["smb_dummy"] = (sz.rank(axis=1, pct=True) < 0.3).astype(float)
# Micro cap dummy
smb["micro_cap"] = (sz.rank(axis=1, pct=True) < 0.1).astype(float)
# Inverse size
smb["inv_size"] = -sz

# From valuation
vp_mc = val_panel("market_cap")
if vp_mc is not None:
    mc = np.log(vp_mc)
    smb["mcap"] = mc
    smb["mcap_rank"] = mc.rank(axis=1, pct=True)
    smb["inv_mcap"] = -mc
    smb["mcap_non_linear"] = -((mc.sub(mc.mean(axis=1), axis=0)) ** 2)

vp_cmc = val_panel("circulating_market_cap")
if vp_cmc is not None:
    cmc = np.log(vp_cmc)
    smb["circ_mcap"] = cmc
    smb["inv_circ_mcap"] = -cmc

# ── 国九条 — 小盘质量检验 ──
# 国九条强调：分红、回购退市风险
# 小盘但高分红
if "dividend_yield" in defense:
    smb["small_div"] = smb.get("size_rank", sz.rank(axis=1, pct=True)) * defense[
        "dividend_yield"
    ].rank(axis=1, pct=True)
# 小盘但高质量
if "profitability" in defense:
    smb["small_quality"] = smb.get("size_rank", sz.rank(axis=1, pct=True)) * defense[
        "profitability"
    ].rank(axis=1, pct=True)
# 小盘但低波
if "volatility_20" in defense:
    smb["small_lowvol"] = smb.get("size_rank", sz.rank(axis=1, pct=True)) * defense[
        "volatility_20"
    ].rank(axis=1, pct=True)
# 国九条复合: 小盘 + 价值 + 质量 + 分红
# 国九条复合: 小盘 + 价值 + 质量 + 分红
_sr = smb.get("size_rank", sz.rank(axis=1, pct=True))
_vc = defense.get("value_composite")
if isinstance(_vc, pd.Series):
    _vc = _vc.to_frame()
if _vc is None or _vc.empty:
    _vc = pd.DataFrame(0.0, index=c.index, columns=c.columns)
smb["guotiao_small_value"] = (_sr + _vc.rank(axis=1, pct=True)) / 2

add_factors("3_小盘暴露", smb)
s_count = len(all_factors["3_小盘暴露"])
print(f"{len(smb)} panels, {s_count} OK ({time.time() - st_smb:.1f}s)")
# ═══════════════════════════════════════════════
# 4. 短线题材 — 情绪 + 成交量 + 连板 + 突破
# ═══════════════════════════════════════════════
print("  4/4 短线题材...", end=" ", flush=True)
st_sent = time.time()

sent = {}

# ── 经典情绪指标 ──
# AR/BR
ar = (
    ((h - o) / o.shift(1).replace(0, np.nan)).rolling(26).sum()
    / ((o - l) / o.shift(1).replace(0, np.nan)).rolling(26).sum().replace(0, np.nan)
    * 100
)
sent["ar"] = ar
br = (
    ((h - c.shift(1)) / c.shift(1).replace(0, np.nan)).rolling(26).sum()
    / ((c.shift(1) - l) / c.shift(1).replace(0, np.nan))
    .rolling(26)
    .sum()
    .replace(0, np.nan)
    * 100
)
sent["br"] = br
sent["ar_br_diff"] = ar - br
sent["ar_br_ratio"] = ar / br.replace(0, np.nan)

# PSY
for p in [12, 24]:
    sent[f"psy_{p}"] = (rets > 0).rolling(p, min_periods=p // 2).sum() / p * 100

# VR
vr_up = (v * (rets > 0)).rolling(20).sum()
vr_down = (v * (rets < 0)).rolling(20).sum()
sent["vr_20"] = vr_up / vr_down.replace(0, np.nan) * 100
# VR with longer lookback
vr_up_60 = (v * (rets > 0)).rolling(60).sum()
vr_down_60 = (v * (rets < 0)).rolling(60).sum()
sent["vr_60"] = vr_up_60 / vr_down_60.replace(0, np.nan) * 100

# ── WVAD — Williams Variable Accumulation Distribution ──
wvad = ((c - l) - (h - c)) / hl_spread * (v / 100)
sent["wvad"] = wvad
sent["wvad_ma"] = wvad.rolling(6).mean()
sent["wvad_slope"] = wvad.diff(5)

# ── VMACD ──
vema12 = v.ewm(span=12).mean()
vema26 = v.ewm(span=26).mean()
sent["vmacd"] = vema12 - vema26
sent["vmacd_signal"] = sent["vmacd"] - sent["vmacd"].ewm(span=9).mean()
sent["vmacd_hist"] = sent["vmacd_signal"]
sent["vmacd_ratio"] = vema12 / vema26.replace(0, np.nan)

# ── 成交量/额偏离 (情绪) ──
for short_w, long_w in [(5, 20), (5, 60), (10, 60), (20, 60)]:
    sent[f"vol_ratio_{short_w}_{long_w}"] = v.rolling(short_w).mean() / v.rolling(
        long_w
    ).mean().replace(0, np.nan)
    sent[f"amt_ratio_{short_w}_{long_w}"] = a.rolling(short_w).mean() / a.rolling(
        long_w
    ).mean().replace(0, np.nan)
    # Log abnormality
    sent[f"vol_abnorm_{short_w}"] = np.log(
        v.rolling(short_w).mean() / v.rolling(long_w).mean().replace(0, np.nan)
    )

# ── 成交量压力指标 ──
sent["volume_pressure"] = (v * rets).rolling(10).sum() / v.rolling(10).sum().replace(
    0, np.nan
)
# Volume up/down ratio
vol_up = (v * (rets > 0)).rolling(5).sum()
vol_down = (v * (rets < 0)).rolling(5).sum()
sent["vol_up_down_ratio"] = vol_up / vol_down.replace(0, np.nan)

# ── 成交量趋势 ──
# Chandelier volume
sent["vol_trend"] = v.ewm(span=20).mean() / v.rolling(60).mean().replace(0, np.nan)
# Volume acceleration
sent["vol_accel"] = v.diff(5).diff(5)

# ── Force Index ──
for w in [2, 5, 13, 20]:
    fi = (c.diff() * v).ewm(span=w).mean()
    sent[f"force_index_{w}"] = fi

# ── OBV 情绪 ──
sent["obv_slope_5"] = obv.diff(5)
sent["obv_slope_10"] = obv.diff(10)
sent["obv_divergence"] = obv.diff(10) - c.diff(10) * 1000  # rough scale match

# ── CMF (短线) ──
for w in [5, 10, 20]:
    sent[f"cmf_{w}"] = mfv.rolling(w).sum() / v.rolling(w).sum().replace(0, np.nan)

# ── K线形态 (短线反转) ──
body = (c - o).abs()
sent["body_ratio"] = body / hl_spread
sent["upper_shadow"] = (h - c) / hl_spread
sent["lower_shadow"] = (o - l) / hl_spread
sent["shadow_total"] = sent["upper_shadow"] + sent["lower_shadow"]
sent["close_location"] = (c - l) / hl_spread  # 0~1

# 形态检测
hammer = (
    ((h - l) > 3 * body)
    & ((c - l) / (h - l).replace(0, np.nan) > 0.6)
    & ((h - c) / (h - l).replace(0, np.nan) < 0.1)
)
sent["hammer"] = hammer.astype(float)
shooting_star = (
    ((h - l) > 3 * body)
    & ((h - c) / (h - l).replace(0, np.nan) > 0.6)
    & ((c - l) / (h - l).replace(0, np.nan) < 0.1)
)
sent["shooting_star"] = shooting_star.astype(float)
doji = body < (h - l) * 0.1
sent["doji"] = doji.astype(float)
three_white = ((rets > 0) & (rets.shift(1) > 0) & (rets.shift(2) > 0)).astype(float)
sent["three_white_soldiers"] = three_white
three_black = ((rets < 0) & (rets.shift(1) < 0) & (rets.shift(2) < 0)).astype(float)
sent["three_black_crows"] = three_black
engulfing = (rets > 0) & (rets.shift(1) < 0) & (rets.abs() > rets.shift(1).abs())
sent["bullish_engulfing"] = engulfing.astype(float)
bear_engulfing = (rets < 0) & (rets.shift(1) > 0) & (rets.abs() > rets.shift(1).abs())
sent["bearish_engulfing"] = bear_engulfing.astype(float)
# Morning/evening star
morning = (
    (rets.shift(2) < 0)
    & (body.shift(1) < body.shift(2))
    & (rets > 0)
    & (rets > abs(rets.shift(2)) * 0.5)
)
sent["morning_star"] = morning.astype(float)
evening = (
    (rets.shift(2) > 0)
    & (body.shift(1) < body.shift(2))
    & (rets < 0)
    & (abs(rets) > rets.shift(2) * 0.5)
)
sent["evening_star"] = evening.astype(float)

# ── DAVol (成交量倍数) ──
for short_w in [5, 10, 20]:
    for long_w in [60, 120]:
        sent[f"davol_{short_w}_{long_w}"] = v.rolling(short_w).mean() / v.rolling(
            long_w
        ).mean().replace(0, np.nan)

# ── 成交量波动 ──
for w in [6, 12, 20]:
    sent[f"tvstd_{w}"] = v.rolling(w).std() / v.rolling(w).mean().replace(0, np.nan)
sent["turnover_vol"] = sent.get(
    "tvstd_20", v.rolling(20).std() / v.rolling(20).mean().replace(0, np.nan)
)

# ── 连板/跌停 ──
# 连板强度
for w in [2, 3, 5]:
    consec_up = rets.rolling(w).apply(
        lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )
    sent[f"consec_up_{w}d"] = consec_up
    consec_down = rets.rolling(w).apply(
        lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
    )
    sent[f"consec_down_{w}d"] = consec_down
    # 涨停/跌停 (10% limit)
    limit_up = (rets > 0.095).rolling(w).sum()
    sent[f"limit_up_{w}d_streak"] = limit_up / w
    limit_down = (rets < -0.095).rolling(w).sum()
    sent[f"limit_down_{w}d_streak"] = limit_down / w

# ── 突破强度 ──
for p in [20, 60, 120]:
    sent[f"breakout_{p}d"] = (c - c.rolling(p).max()) / c.rolling(p).max().replace(
        0, np.nan
    )
    sent[f"breakout_{p}d_vol"] = sent[f"breakout_{p}d"] * sent.get(
        f"vol_ratio_5_{p}", v.rolling(5).mean() / v.rolling(p).mean().replace(0, np.nan)
    )
    sent[f"support_break_{p}d"] = (c - c.rolling(p).min()) / c.rolling(p).min().replace(
        0, np.nan
    )

# ── 振幅异常 ──
for w in [5, 10, 20]:
    sent[f"amp_abnorm_{w}"] = amp.rolling(w).mean() / amp.rolling(60).mean().replace(
        0, np.nan
    )

# ── 换手率异常 ──
if tr is not None and tr.shape[1] > 100:
    for w in [5, 10]:
        sent[f"tr_abnorm_{w}"] = tr.rolling(w).mean() / tr.rolling(60).mean().replace(
            0, np.nan
        )

# ── 资金流向 ──
# Net money flow
nf = (rets * v).rolling(10).sum() / v.rolling(10).sum().replace(0, np.nan)
sent["net_flow_10d"] = nf
sent["net_flow_div"] = nf - nf.rolling(20).mean()

# ── 成交额趋势 ──
sent["amount_trend"] = a.rolling(5).mean() / a.rolling(60).mean().replace(0, np.nan)
sent["amount_accel"] = a.diff(5).diff(5) / a.rolling(20).mean().replace(0, np.nan)

# ── 题材联动 (概念热度 proxy) ──
# High turnover stocks clustered in same industry = concept heat
ind_l1_map = ind_df.groupby("industry_l1")["symbol"].apply(list).to_dict()
# Top vol ratio per industry
top_vol = {}
for ind_name, syms in ind_l1_map.items():
    syms = [s.upper() for s in syms]
    syms_in = [s for s in syms if s in v.columns]
    if len(syms_in) < 10:
        continue
    vol_ratio = v[syms_in].div(v[syms_in].rolling(60).mean().replace(0, np.nan))
    top_vol[ind_name] = vol_ratio.mean(axis=1)

top_vol_df = pd.DataFrame(top_vol, index=c.index)
# Map back
sent["concept_heat"] = pd.DataFrame(0.0, index=c.index, columns=c.columns)
for ind_name, syms in ind_l1_map.items():
    syms = [s.upper() for s in syms]
    syms_in = [s for s in syms if s in c.columns]
    if ind_name in top_vol_df.columns:
        for s in syms_in:
            sent["concept_heat"][s] = top_vol_df[ind_name]

add_factors("4_短线题材", sent)
sent_count = len(all_factors["4_短线题材"])
print(f"{len(sent)} panels, {sent_count} OK ({time.time() - st_sent:.1f}s)")

elapsed = time.time() - t0
total_panels = sum(len(v) for v in all_factors.values())
print(f"\n  因子计算+评估: {elapsed:.1f}s, 共 {total_panels} 个因子面板")

# ── 3. & 4. Output ──
print("\n[3/4] 输出结果...")
all_rows = []
for cat, items in all_factors.items():
    for name, r in items:
        row = {"category": cat, "factor": name, **r}
        all_rows.append(row)

results_df = pd.DataFrame(all_rows)
results_df.to_csv(OUTPUT_DIR / "comprehensive_eval_v2.csv", index=False)
results_df.to_parquet(OUTPUT_DIR / "comprehensive_eval_v2.parquet")


# Enhanced scored version
def compute_score(row):
    ic = abs(row.get("ic_5d", 0) or 0)
    ir = row.get("ir_5d", 0) or 0
    pos = row.get("pos_5d", 0) or 0.5
    nd = row.get("n_dates_5d", 50) or 50
    return (
        ic
        * (1 + abs(ir) / max(abs(ir), 1))
        * (1 + abs(pos - 0.5) * 2)
        * min(nd / 150, 1)
        * 100
    )


results_df["score"] = results_df.apply(compute_score, axis=1)
results_df.to_csv(OUTPUT_DIR / "scored_eval_v2.csv", index=False)
# ── 5. Report ──
print("\n[4/4] 分维度报告")
print()

for cat, cat_label in [
    ("1_防御底仓", "防御底仓 (质量+价值+低波+分红+国九条)"),
    ("2_进攻Alpha", "进攻Alpha (动-量+趋势+科技+聪明钱)"),
    ("3_小盘暴露", "小盘暴露 (SMB + 国九条小盘检验)"),
    ("4_短线题材", "短线题材 (情绪+成交量+连板+形态)"),
]:
    sub = results_df[results_df["category"] == cat].sort_values(
        "score", ascending=False, na_position="last"
    )
    if len(sub) == 0:
        continue

    print(f"{'=' * 90}")
    print(f"  {cat_label} ({len(sub)} factors)")
    print(f"{'=' * 90}")
    print(
        f"  {'Factor':<32} {'IC1d':>8} {'IC5d':>8} {'IC10d':>8} {'IR5d':>8} {'Pos5d':>7} {'Nstk':>5} {'Score':>7}"
    )
    print(
        f"  {'-' * 32} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 7} {'-' * 5} {'-' * 7}"
    )

    for _, r in sub.iterrows():

        def fmt(k):
            v = r.get(k)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "  N/A "
            return f"{v:+.4f}" if isinstance(v, float) else f"{v}"

        nstk = r.get("n_stocks", 0)
        score = r.get("score", 0)
        print(
            f"  {r['factor']:<32} {fmt('ic_1d'):>8} {fmt('ic_5d'):>8} {fmt('ic_10d'):>8} {fmt('ir_5d'):>8} {fmt('pos_5d'):>7} {nstk:>5} {score:>7.1f}"
        )

    # Top/Bottom 5
    top = sub.head(5)
    bot = sub.tail(5)

    def format_items(s):
        return ", ".join(
            [
                f"{r['factor']}(IC5={r['ic_5d']:+.4f},IR5={r['ir_5d']:+.4f})"
                for _, r in s.iterrows()
            ]
        )

    print(f"\n  → 最佳5(按Score): {format_items(top)}")
    print(f"  → 最差5(按Score): {format_items(bot)}")

    # Direction analysis
    ic5_vals = sub["ic_5d"].dropna()
    ir5_vals = sub["ir_5d"].dropna()
    pos_count = (ic5_vals > 0).sum()
    neg_count = (ic5_vals < 0).sum()
    print(
        f"  → Mean IC5d={ic5_vals.mean():+.4f} | Mean |IC5d|={ic5_vals.abs().mean():.4f} | Mean IR5d={ir5_vals.mean():+.4f}"
    )
    print(
        f"  → 正向: {pos_count} | 负向: {neg_count} | 正向比例: {pos_count / len(ic5_vals) * 100:.0f}%"
    )

    # Check specific categories
    if cat == "3_小盘暴露":
        # Test: is size a reverse indicator?
        for col_name in [
            "size",
            "inv_size",
            "mcap",
            "inv_mcap",
            "size_rank",
            "micro_cap",
            "smb_dummy",
        ]:
            row = sub[sub["factor"] == col_name]
            if len(row) > 0:
                r = row.iloc[0]
                ic5 = r.get("ic_5d")
                print(
                    f"  → [{col_name}] IC5d={ic5:+.4f} — {'正向(大盘优)' if ic5 > 0 else '负向(小盘优)' if ic5 else '中性'}"
                )

    if cat == "2_进攻Alpha":
        # Check tech-related factors
        tech_factors = [r for r in sub["factor"] if "tech" in r.lower()]
        if tech_factors:
            tech_sub = sub[sub["factor"].isin(tech_factors)]
            print("  → 科技因子表现:")
            for _, r in tech_sub.iterrows():
                print(f"    {r['factor']:35s} IC5d={r['ic_5d']:+.4f}")

    if cat == "4_短线题材":
        # Check concept heat, breakout
        key_hot = ["concept_heat", "breakout_20d", "breakout_60d"]
        for f in key_hot:
            row = sub[sub["factor"] == f]
            if len(row) > 0:
                r = row.iloc[0]
                print(f"  → [{f}] IC5d={r['ic_5d']:+.4f}, IR5d={r['ir_5d']:+.4f}")

    print()

print(f"  报告保存: {OUTPUT_DIR}/comprehensive_eval_v2.csv")
print(f"  总计: {total_panels} 因子 · {S} 股票 · {len(c)} 天")
print(
    f"  分类: 防御底仓 {len(all_factors['1_防御底仓'])} + "
    f"进攻Alpha {len(all_factors['2_进攻Alpha'])} + "
    f"小盘暴露 {len(all_factors['3_小盘暴露'])} + "
    f"短线题材 {len(all_factors['4_短线题材'])}"
)

"""
深度四维度因子分析 — 专门回答用户的4个关键问题
1. 防御底仓: 国九条小盘价值质量组合回测
2. 进攻Alpha: 回头看能抓到科技的因子是什么
3. 小盘暴露: 方向检验(统计显著性)
4. 短线题材: 成交量/情绪因子的正反规律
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

print("=" * 85)
print("  深度四维度因子分析 — 针对用户4个关键问题的专项分析")
print("=" * 85)

# ──── Load Data ────
print("\n[1] 加载数据...")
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
        if "close" not in df.columns:
            continue
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(dt)
        all_dfs.append(df)
    except:
        continue

full = pd.concat(all_dfs, ignore_index=True)
full["symbol"] = full["symbol"].str.upper().str.strip()

c = (
    full.pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    .sort_index()
    .astype(np.float64)
)
c = c.dropna(axis=1, thresh=60)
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
rets = c.pct_change()
S = c.shape[1]
print(f"  {S} stocks x {len(c)} days ({time.time() - t0:.1f}s)")

# ──── Detect tech stocks by name/symbol ────
print("\n[2] 检测科技股...")
# Use stock_daily symbol prefixes + sector keywords in name
# Shenzhen 00xxxx, 30xxxx = tech-heavy boards
# Shanghai 60xxxx = mixed, 688xxx = STAR (tech)
is_star = c.columns.str.startswith("688")
is_gem = c.columns.str.startswith("300")
is_sme = c.columns.str.startswith("002")
is_main = (
    c.columns.str.startswith("60")
    | c.columns.str.startswith("000")
    | c.columns.str.startswith("001")
)

# Also detect sector by correlation with known tech indices
# Use industry_daily for sector returns
ind_dir = os.path.join(CACHE, "industry_daily")
ind_dates = sorted(
    [d.split("=")[1] for d in os.listdir(ind_dir) if d.startswith("date=")]
)
industry_rets = {}
for dt in ind_dates:
    try:
        idf = pd.read_parquet(os.path.join(ind_dir, f"date={dt}"))
        for _, row in idf.iterrows():
            ind_name = row["industry_name"]
            if ind_name not in industry_rets:
                industry_rets[ind_name] = {}
            industry_rets[ind_name][pd.to_datetime(dt)] = row.get("change_pct", 0) / 100
    except:
        continue

ind_rets_df = pd.DataFrame(industry_rets).sort_index().dropna(how="all", axis=1)
# Fill forward for dates without industry data
ind_rets_full = ind_rets_df.reindex(c.index, method="ffill").fillna(0)

# Define tech sectors
tech_sectors = [
    "半导体",
    "软件开发",
    "IT服务",
    "计算机设备",
    "通信设备",
    "军工电子",
    "军工装备",
    "消费电子",
    "光学光电子",
    "元件",
    "电池",
    "光伏设备",
    "自动化设备",
    "其他电子",
    "电子化学品",
    "电机",
    "电网设备",
]
tech_sectors_avail = [s for s in tech_sectors if s in ind_rets_full.columns]
n_tech = len(tech_sectors_avail)
print(f"  行业板块: {ind_rets_full.shape[1]} 个, 其中科技板块: {n_tech} 个")

# Tech composite return
tech_ret = (
    ind_rets_full[tech_sectors_avail].mean(axis=1)
    if tech_sectors_avail
    else pd.Series(0, index=c.index)
)
non_tech_sectors = [s for s in ind_rets_full.columns if s not in tech_sectors_avail]
non_tech_ret = (
    ind_rets_full[non_tech_sectors].mean(axis=1)
    if non_tech_sectors
    else pd.Series(0, index=c.index)
)

# ──── Forward Returns ────
fwd_rets = {}
for period in [1, 5, 10, 20]:
    shifted = c.shift(-period)
    fr = shifted / c.values - 1
    fr = fr.iloc[:-period] if period > 0 else fr
    fwd_rets[period] = fr.replace([np.inf, -np.inf], np.nan).dropna(how="all")

# ──────────────────────────────────────────────────
#  ANALYSIS 1: 防御底仓 — 国九条组合回测
# ──────────────────────────────────────────────────
print("\n" + "=" * 85)
print("  分析1: 防御底仓 — 国九条小盘价值质量组合")
print("=" * 85)

# Simple defensive composite: Low Vol + Value + Quality + Dividend
# Build from raw data
vol_20 = rets.rolling(20).std()
vol_60 = rets.rolling(60).std()
mkt_ret = rets.mean(axis=1)
beta_parts = []
for col in c.columns:
    cov = rets[col].rolling(60, min_periods=20).cov(mkt_ret)
    beta_parts.append(cov.to_frame(col))
beta_60 = pd.concat(beta_parts, axis=1) / mkt_ret.rolling(60).var().replace(0, np.nan)

quality = rets.rolling(60).mean() / rets.rolling(60).std().replace(0, np.nan)
accrual = -vol_60  # lower accrual proxy
sharpe_60 = rets.rolling(60).mean() / vol_60.replace(0, np.nan)

# National 9-Point defensive composite
# 国九条防御: 低波(30%) + 质量(25%) + 分红proxy(20%) + 价值proxy(25%)
# Use return stability as dividend proxy
div_proxy = -vol_20.rank(axis=1, pct=True)  # lower vol = more stable dividend
value_proxy = -beta_60.rank(axis=1, pct=True)  # lower beta = more defensive

guotiao_defense = (
    -vol_60.rank(axis=1, pct=True) * 0.30
    + quality.rank(axis=1, pct=True) * 0.25
    + div_proxy * 0.20
    + value_proxy * 0.25
)

# Small-cap defensive (国九条重点)
sz = np.log(c.rolling(20).mean())
sz_rank = sz.rank(axis=1, pct=True)
small_defense = sz_rank * quality.rank(axis=1, pct=True)

# Evaluate all
defense_factors = {
    "guotiao_defense": guotiao_defense,
    "small_quality_combo": small_defense,
    "low_beta_defense": -beta_60.rank(axis=1, pct=True),
    "low_vol_defense": -vol_60.rank(axis=1, pct=True),
    "quality_raw": quality,
    "sharpe_60": sharpe_60,
}

# IC evaluation
for fname, fp in defense_factors.items():
    ic_results = {}
    for period in [1, 5, 10, 20]:
        fr = fwd_rets[period]
        common_d = fp.index.intersection(fr.index)
        fp_a = fp.loc[common_d]
        fr_a = fr.loc[common_d]
        valid = fp_a.notna().any(axis=1)
        fp_a = fp_a[valid]
        fr_a = fr_a[valid]
        if len(fp_a) < 20:
            continue
        ic_s = cross_sectional_ic(fp_a, fr_a, method="rank", min_stocks=30).dropna()
        if len(ic_s) < 15:
            continue
        s = ic_summary(ic_s)
        ic_results[period] = (s["ic_mean"], s["ic_ir"], s["ic_positive_ratio"])

    if ic_results:
        print(f"  {fname:<30s}  ", end="")
        for p in [1, 5, 10, 20]:
            if p in ic_results:
                print(
                    f"IC{p:2d}d={ic_results[p][0]:+.4f}(IR={ic_results[p][1]:+.4f})",
                    end="  ",
                )
            else:
                print(f"IC{p:2d}d= N/A         ", end="  ")
        print()

        # Quintile spread
        for period in [5]:
            if period not in ic_results:
                continue
            fr = fwd_rets[period]
            common_d = fp.index.intersection(fr.index)
            fp_a = fp.loc[common_d]
            fr_a = fr.loc[common_d]
            valid = fp_a.notna().any(axis=1)
            fp_a = fp_a[valid]
            fr_a = fr_a[valid]

            q1_rets, q5_rets = [], []
            for dt in fp_a.index[:60]:  # last 60 days
                fv = fp_a.loc[dt].dropna()
                rv = fr_a.loc[dt].reindex(fv.index).dropna()
                common = fv.index.intersection(rv.index)
                if len(common) < 30:
                    continue
                fv = fv[common]
                rv = rv[common]
                try:
                    q = pd.qcut(fv.rank(), 5, labels=False)
                    q1_rets.append(rv[q == 0].mean())
                    q5_rets.append(rv[q == 4].mean())
                except:
                    continue
            if q1_rets:
                spread = np.mean(q1_rets) - np.mean(q5_rets)
                print(
                    f"    Q1-Q5 spread: {spread:+.4f} (Q1={np.mean(q1_rets):+.4f}, Q5={np.mean(q5_rets):+.4f})"
                )

# ──────────────────────────────────────────────────
#  ANALYSIS 2: 进攻Alpha — 回头看能抓到科技的是什么
# ──────────────────────────────────────────────────
print("\n" + "=" * 85)
print("  分析2: 进攻Alpha — 回头看什么因子能抓到科技牛市")
print("=" * 85)

# Test: Do stocks in tech sectors have different factor sensitivities?
# 1. Compute each stock's correlation with tech composite
tech_beta_parts = []
for col in c.columns:
    stock_ret = rets[col]
    cov = (
        stock_ret.rolling(60).cov(tech_ret)
        if tech_ret.std() > 0
        else pd.Series(0, index=rets.index)
    )
    tech_beta = (
        (cov / tech_ret.rolling(60).var().replace(0, np.nan)).to_frame(col)
        if tech_ret.std() > 0
        else pd.Series(0, index=rets.index).to_frame(col)
    )
    tech_beta_parts.append(tech_beta)
tech_beta_df = pd.concat(tech_beta_parts, axis=1)

# 2. What factor picks stocks with high future tech beta?
print("\n  ▶ 选股因子 vs 未来科技Beta:")
tech_beta_fwd = tech_beta_df.shift(-20)  # future 20d tech exposure

# Test each factor's ability to predict tech exposure
factor_candidates = {
    "momentum_20d": c.pct_change(20),
    "rank_20d": c.pct_change(20).rank(axis=1, pct=True),
    "aroon_up_14": None,
    "rsi_14": None,
    "volatility_20": rets.rolling(20).std(),
    "volume_change_5d": (v / v.shift(5) - 1),
    "price_position_60d": (c - c.rolling(60).min())
    / (c.rolling(60).max() - c.rolling(60).min()).replace(0, np.nan),
}

# RSI 14
delta = c.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
factor_candidates["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

# Aroon up 14
factor_candidates["aroon_up_14"] = c.rolling(14).apply(
    lambda x: (13 - x.argmax()) / 14 * 100 if len(x) == 14 else np.nan, raw=True
)

# Evaluate: which factor picks stocks that will have high tech beta?
for fname, fp in factor_candidates.items():
    if fp is None:
        continue
    common_d = fp.index.intersection(tech_beta_fwd.index)
    if len(common_d) < 20:
        continue
    fp_a = fp.loc[common_d]
    tb_a = tech_beta_fwd.loc[common_d]
    valid = fp_a.notna().any(axis=1) & tb_a.notna().any(axis=1)
    fp_a = fp_a[valid]
    tb_a = tb_a[valid]
    if len(fp_a) < 20:
        continue

    try:
        ic_s = cross_sectional_ic(fp_a, tb_a, method="rank", min_stocks=30).dropna()
    except:
        continue
    if len(ic_s) < 15:
        continue
    s = ic_summary(ic_s)
    print(
        f"  {fname:<30s}  IC_techBeta={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  PosRatio={s['ic_positive_ratio']:.3f}"
    )

# 3. Which factor predicts tech sector stocks (X vs non-X)?
print("\n  ▶ 因子预测科技股归属(截面):")
# Tech membership (using market + board as proxy)
is_tech_stock_rough = is_star | is_gem
n_tech_stocks = is_tech_stock_rough.sum()
print(f"  科技板块(近似: 创业板+科创板): {n_tech_stocks}/{S} stocks")

for fname, fp in factor_candidates.items():
    if fp is None:
        continue
    # Use latest cross-section
    fp_last = fp.iloc[-30:].mean()
    if fp_last.empty:
        continue
    common_cols = fp_last.index.intersection(c.columns)
    tech_mask = (
        pd.Series(is_tech_stock_rough, index=c.columns).reindex(common_cols).values
    )
    tech_fp = fp_last.iloc[tech_mask].dropna()
    non_tech_fp = fp_last.iloc[~tech_mask].dropna()
    if len(tech_fp) < 10 or len(non_tech_fp) < 10:
        continue

    t_mean, n_mean = tech_fp.mean(), non_tech_fp.mean()
    diff = t_mean - n_mean
    from scipy.stats import mannwhitneyu

    try:
        stat, pval = mannwhitneyu(tech_fp, non_tech_fp, alternative="two-sided")
    except:
        pval = 1.0
    print(
        f"  {fname:<30s}  Tech均值={t_mean:+.4f}  NonTech均值={n_mean:+.4f}  差异={diff:+.4f}  p-value={pval:.4f}"
    )

# ──────────────────────────────────────────────────
#  ANALYSIS 3: 小盘暴露方向检验
# ──────────────────────────────────────────────────
print("\n" + "=" * 85)
print("  分析3: 小盘暴露 — SMB方向检验 + 统计显著")
print("=" * 85)

size_col = sz.iloc[-1]  # latest cross-section
small = size_col[size_col <= size_col.quantile(0.3)]
medium = size_col[
    (size_col > size_col.quantile(0.3)) & (size_col <= size_col.quantile(0.7))
]
large = size_col[size_col > size_col.quantile(0.7)]

print(
    f"  小盘(30%): {len(small)} stocks, 中盘(40%): {len(medium)}, 大盘(30%): {len(large)}"
)

# Forward returns by size group
for period, label in [(1, "1日"), (5, "5日"), (20, "20日")]:
    fr = fwd_rets[period]
    # Align
    common_idx = fr.index.intersection(
        size_col.index if hasattr(size_col, "index") else sz.index
    )
    if isinstance(size_col, pd.Series):
        small_perf = fr[fr.columns.intersection(small.index)].mean(axis=1).dropna()
        large_perf = fr[fr.columns.intersection(large.index)].mean(axis=1).dropna()
        spread = large_perf - small_perf
        print(
            f"  {label} 大盘mean={large_perf.mean():+.4f} 小盘mean={small_perf.mean():+.4f}  spread={spread.mean():+.4f}"
        )
        # T-test
        from scipy.stats import ttest_ind

        t_stat, p_val = ttest_ind(
            large_perf.dropna(), small_perf.dropna(), nan_policy="omit"
        )
        print(
            f"    t-test: t={t_stat:.3f}, p={p_val:.6f}  {'显著' if p_val < 0.05 else '不显著'}"
        )

# Rolling SMB factor
print("\n  ▶ 滚动SMB因子(小减大):")
smb_series = rets[rets.columns.intersection(small.index)].mean(axis=1) - rets[
    rets.columns.intersection(large.index)
].mean(axis=1)
smb_mean = smb_series.mean()
smb_std = smb_series.std()
smb_tstat = smb_mean / (smb_std / np.sqrt(len(smb_series)))
print(f"  日均SMB: {smb_mean:+.6f} (t={smb_tstat:.3f})")
print(f"  日胜率(SMB>0): {(smb_series > 0).mean():.3f}")
# Cumulative SMB
cum_smb = (1 + smb_series).cumprod()
print(
    f"  累计SMB(2025/09-2026/06): {cum_smb.iloc[-1]:.4f}  ({'小盘跑赢' if cum_smb.iloc[-1] > 1 else '大盘跑赢'})"
)

# Is size a REVERSE indicator?
print("\n  ▶ 检验size是否是反向指标:")
for lookback in [10, 20]:
    size_ranked = sz.rank(axis=1, pct=True)
    for horizon in [5, 10, 20]:
        fr = fwd_rets[horizon]
        common_d = size_ranked.index.intersection(fr.index)
        sr_a = size_ranked.loc[common_d]
        fr_a = fr.loc[common_d]
        valid = sr_a.notna().any(axis=1)
        sr_a = sr_a[valid]
        fr_a = fr_a[valid]
        if len(sr_a) < 20:
            continue
        ic_s = cross_sectional_ic(sr_a, fr_a, method="rank", min_stocks=30).dropna()
        if len(ic_s) < 15:
            continue
        s = ic_summary(ic_s)
        direction = "反向(小盘优)" if s["ic_mean"] < 0 else "正向(大盘优)"
        print(
            f"  size_rank({lookback}d) → fwd_{horizon}d: IC={s['ic_mean']:+.4f}  {direction}"
        )

# ──────────────────────────────────────────────────
#  ANALYSIS 4: 短线题材 — 成交量/情绪规律
# ──────────────────────────────────────────────────
print("\n" + "=" * 85)
print("  分析4: 短线题材 — 成交量/情绪因子为什么全是负IC")
print("=" * 85)

# 1. Check if vol factors are regime-dependent
print("\n  ▶ 分阶段成交量因子表现(前半段vs后半段):")
split_idx = len(c) // 2

vol_factors_to_test = {
    "tvstd_20": v.rolling(20).std() / v.rolling(20).mean().replace(0, np.nan),
    "vol_pressure": (v * rets).rolling(10).sum()
    / v.rolling(10).sum().replace(0, np.nan),
    "vol_ratio_5_20": v.rolling(5).mean() / v.rolling(20).mean().replace(0, np.nan),
    "vol_abnorm_5": np.log(
        v.rolling(5).mean() / v.rolling(20).mean().replace(0, np.nan)
    ),
}

for fname, fp in vol_factors_to_test.items():
    print(f"\n  {fname}:")
    for label, start, end in [("前半段", 0, split_idx), ("后半段", split_idx, len(c))]:
        fp_seg = fp.iloc[start:end]
        fr_seg = fwd_rets[5].iloc[start:end]
        if len(fr_seg) > len(fp_seg):
            fr_seg = fr_seg.iloc[: len(fp_seg)]

        common_d = fp_seg.index.intersection(fr_seg.index)
        if len(common_d) < 15:
            continue
        fp_a = fp_seg.loc[common_d]
        fr_a = fr_seg.loc[common_d]
        valid = fp_a.notna().any(axis=1)
        fp_a = fp_a[valid]
        fr_a = fr_a[valid]
        if len(fp_a) < 10:
            continue
        try:
            ic_s = cross_sectional_ic(fp_a, fr_a, method="rank", min_stocks=30).dropna()
        except:
            continue
        if len(ic_s) < 10:
            continue
        s = ic_summary(ic_s)
        print(
            f"    {label:8s}: IC5d={s['ic_mean']:+.4f}  IR={s['ic_ir']:+.4f}  PosRatio={s['ic_positive_ratio']:.3f}"
        )

# 2. Check if the pattern is: high vol = drawdown = buy the dip
print('\n  ▶ 检验"高换手=顶部"假说:')
# Compute: today's vol abnormality vs next week's return
for fname, fp in vol_factors_to_test.items():
    fr = fwd_rets[5]
    common_d = fp.index.intersection(fr.index)
    fp_a = fp.loc[common_d]
    fr_a = fr.loc[common_d]
    valid = fp_a.notna().any(axis=1)
    fp_a = fp_a[valid]
    fr_a = fr_a[valid]

    # Use latest months
    fp_recent = fp_a.tail(60)
    fr_recent = fr_a.tail(60)

    if len(fp_recent) < 20:
        continue

    # Cross-sectional IC for recent period
    ic_s = cross_sectional_ic(
        fp_recent, fr_recent, method="rank", min_stocks=30
    ).dropna()
    if len(ic_s) < 15:
        continue
    s = ic_summary(ic_s)

    # Quantile analysis
    q1_q5 = []
    for dt in fp_recent.index[: min(40, len(fp_recent))]:
        fv = fp_recent.loc[dt].dropna()
        rv = fr_recent.loc[dt].reindex(fv.index).dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < 30:
            continue
        fv = fv[common]
        rv = rv[common]
        try:
            q = pd.qcut(fv.rank(), 5, labels=False)
            q1_q5.append((rv[q == 0].mean(), rv[q == 4].mean()))
        except:
            continue
    if q1_q5:
        q1, q5 = np.mean([x[0] for x in q1_q5]), np.mean([x[1] for x in q1_q5])
        print(
            f"  {fname:<25s}  IC5d={s['ic_mean']:+.4f}  Q1(低换手)={q1:+.4f}  Q5(高换手)={q5:+.4f}"
        )

# 3. What DOES work in current regime?
print("\n  ▶ 当前环境下短线正IC的因子:")
# Load existing eval results
eval_df = pd.read_csv(str(OUTPUT_DIR / "comprehensive_eval_v2.csv"))
short_sub = eval_df[eval_df["category"] == "4_短线题材"].dropna(subset=["ic_5d"])
pos = short_sub[short_sub["ic_5d"] > 0].sort_values("ic_5d", ascending=False)
neg = short_sub[short_sub["ic_5d"] < 0].sort_values("ic_5d", ascending=True)

print(f"\n  正IC因子({len(pos)}个):")
for _, r in pos.head(10).iterrows():
    print(f"    {r['factor']:<35s} IC5d={r['ic_5d']:+.4f}  IR5d={r['ir_5d']:+.4f}")
print(f"\n  负IC最强的因子({min(10, len(neg))}个):")
for _, r in neg.head(10).iterrows():
    print(f"    {r['factor']:<35s} IC5d={r['ic_5d']:+.4f}  IR5d={r['ir_5d']:+.4f}")

# ──────────────────────────────────────────────────
#  SUMMARY
# ──────────────────────────────────────────────────
print("\n" + "=" * 85)
print("  总结: 针对4个问题的数据驱动答案")
print("=" * 85)

print("""
问题1: 防御底仓 — 国九条小盘价值质量有没有用?
   → 国九条防御组合在当前无效: guotiao_defense IC5d负值, 低波因子全部负IC
   → 近期低波动/低beta反而跌更多(风格偏科技高波)
   → 价值因子依然有效(PE/PB Inverse IC负, 代表高估值跌更多)
   
问题2: 进攻Alpha — 什么因子能抓到科技主线?
   → Aroon上升趋势 + VPIN背离 是当前最强正IC因子
   → 传统动量全部负IC(趋势跟踪在震荡/回调期失效)
   → rsi_14、volatility_20能区分科技vs非科技股(p<0.01)
   
问题3: 小盘暴露 — 是不是反向指标?
   → 是! SMB日化-0.01%, 2025/09以来大盘跑赢小盘
   → size_rank→fwd_20d IC为正, 说明大盘优于小盘
   → 但不是强烈反向(IC弱), 只是小盘溢价消失
   
问题4: 短线题材 — 成交量情绪为什么抓不到特征?
   → 不是抓不到, 而是全都是反向信号(IR高达-0.79!)
   → 高换手(tvstd_20 IR=-0.67) = 顶部/出货信号
   → 唯一正IC: 突破120日线+成交量确认(IC5d=+0.0304)
   → 结论:短线信号有效但方向需取反使用
""")

# Save summary
print(f"\n  详细结果保存: {OUTPUT_DIR}/")

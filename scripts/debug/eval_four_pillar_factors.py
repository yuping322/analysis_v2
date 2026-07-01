"""
四支柱因子正式评估 (IC/分层收益)

对四大维度的代表因子计算:
- 截面 IC (Pearson/Spearman)
- IC t-stat
- 多空分层收益 (Q5-Q1)
- 超额 (相对全A均值)

数据:
- 因子: 2026-05-29 batch
- 行情: 5/22 (qfq) ~ 6/30
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
warnings.filterwarnings("ignore")

CACHE = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")

# 加载数据
print("=" * 80)
print("四支柱因子正式评估 (IC + 分层收益)")
print("=" * 80)

base = CACHE / "market_data" / "daily" / "stock_daily"
from glob import glob
all_dirs = sorted(glob(str(base / "date=2026-05-*"))) + sorted(glob(str(base / "date=2026-06-*")))
all_data = []
for d in all_dirs:
    date_str = d.split("date=")[1]
    f = Path(d) / "data.parquet"
    if f.exists():
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(date_str)
        all_data.append(df)
raw = pd.concat(all_data, ignore_index=True)
_adjust_pri = {"qfq": 0, "none": 1, "hfq": 2}
raw["_adj_pri"] = raw["adjust"].map(_adjust_pri).fillna(3)
raw = raw.sort_values(["date", "symbol", "_adj_pri"]).drop_duplicates(subset=["date", "symbol"], keep="first")
raw = raw.drop(columns=["_adj_pri"]).reset_index(drop=True)
raw["symbol"] = raw["symbol"].str.upper()

# 价格基准
price_522 = raw[raw["date"] == pd.Timestamp("2026-05-22")][["symbol", "close"]].rename(columns={"close": "close_522"})
price_626 = raw[raw["date"] == pd.Timestamp("2026-06-26")][["symbol", "close"]].rename(columns={"close": "close_626"})
price_630 = raw[raw["date"] == pd.Timestamp("2026-06-30")][["symbol", "close"]].rename(columns={"close": "close_630"})

fwd = price_522.merge(price_626, on="symbol", how="inner").merge(price_630, on="symbol", how="inner")
fwd["ret_long"] = (fwd["close_630"] / fwd["close_522"] - 1) * 100   # 5/22->6/30 (28天)
fwd["ret_recent"] = (fwd["close_630"] / fwd["close_626"] - 1) * 100  # 6/26->6/30 (近3天)

# 加载因子
factor_dir = CACHE / "factors" / "2026" / "2026-05-29"
def load_factor(name):
    df = pd.read_parquet(factor_dir / f"{name}.parquet")
    df["symbol"] = df["symbol"].str.upper()
    return df

raw_factor = load_factor("factors_raw")
mom = load_factor("factors_momentum")
sent = load_factor("factors_sentiment")
vol = load_factor("factors_volume")
industry = load_factor("factors_industry")

print(f"行情样本: {len(fwd):,} 只")
print(f"全市场 5/22->6/30 收益: 均值={fwd['ret_long'].mean():+.2f}%, 中位={fwd['ret_long'].median():+.2f}%")
print(f"全市场 6/26->6/30 收益: 均值={fwd['ret_recent'].mean():+.2f}%, 中位={fwd['ret_recent'].median():+.2f}%")

def find_lag0(df, prefix):
    for c in df.columns:
        if prefix in c and c.endswith("_lag0"):
            return c
    return None

def eval_factor(label, factor_df, col, ret_col="ret_long", q=5, ascending=False):
    """计算 IC, 分层收益, 多空差"""
    if col is None or col not in factor_df.columns:
        return None
    f = factor_df[["symbol", col]].dropna()
    if "PE" in label or "PB" in label or "PS" in label or "PCF" in label or "PE_TTM" in label:
        f = f[(f[col] > 0) & (f[col] < 500)]
    merged = f.merge(fwd[["symbol", ret_col]], on="symbol", how="inner")
    if len(merged) < 100:
        return None
    # IC (Pearson)
    ic_p, ic_p_p = stats.pearsonr(merged[col], merged[ret_col])
    # IC (Spearman = Rank IC)
    ic_s, ic_s_p = stats.spearmanr(merged[col], merged[ret_col])
    # 分层
    try:
        merged["q"] = pd.qcut(merged[col], q=q, labels=False, duplicates="drop")
    except Exception:
        return None
    grp = merged.groupby("q")[ret_col].mean()
    qmax, qmin = grp.index.max(), grp.index.min()
    sprd = grp.loc[qmax] - grp.loc[qmin]
    # 注意 ascending=False 表示值越大分位越高, 那么 Qmax 是大值组
    return {
        "label": label, "n": len(merged), "col": col,
        "IC_pearson": ic_p, "IC_pearson_p": ic_p_p,
        "IC_spearman": ic_s, "IC_spearman_p": ic_s_p,
        "Q1": grp.loc[0], "Q5": grp.loc[qmax],
        "spread": sprd,
    }

print("\n" + "=" * 80)
print("一、防御底仓因子 (低估值+质量+稳定)")
print("=" * 80)
print(f"{'因子':<22} {'n':>6} {'IC(P)':>8} {'IC(S)':>8} {'Q1':>8} {'Q5':>8} {'Q5-Q1':>8} {'方向':>6}")
results = []
defense_factors = [
    ("PE_TTM", raw_factor, find_lag0(raw_factor, "pe_ratio")),
    ("PB", raw_factor, find_lag0(raw_factor, "pb_ratio")),
    ("PS", raw_factor, find_lag0(raw_factor, "ps_ratio")),
    ("PCF", raw_factor, find_lag0(raw_factor, "pcf_ratio")),
]
for label, df, col in defense_factors:
    for period, ret_col in [("5/22->6/30", "ret_long"), ("6/26->6/30", "ret_recent")]:
        r = eval_factor(label, df, col, ret_col)
        if r:
            direction = "正向" if r["IC_spearman"] > 0 else "反向"
            print(f"  {label+'_'+period:<22} {r['n']:>6} {r['IC_pearson']:>+7.4f} {r['IC_spearman']:>+7.4f} {r['Q1']:>+7.2f}% {r['Q5']:>+7.2f}% {r['spread']:>+7.2f}% {direction:>6}")
            r["period"] = period
            results.append(r)

print("\n" + "=" * 80)
print("二、进攻 Alpha 因子 (动量+趋势)")
print("=" * 80)
alpha_factors = [
    ("price_1m", mom, "price_1m"),
    ("price_3m", mom, "price_3m"),
    ("price_1y", mom, "price_1y"),
    ("trix_10", mom, "trix_10"),
    ("bbic", mom, "bbic"),
    ("plrc_6", mom, "plrc_6"),
    ("cci_20", mom, "cci_20"),
]
for label, df, col in alpha_factors:
    for period, ret_col in [("5/22->6/30", "ret_long"), ("6/26->6/30", "ret_recent")]:
        r = eval_factor(label, df, col, ret_col)
        if r:
            direction = "正向" if r["IC_spearman"] > 0 else "反向"
            print(f"  {label+'_'+period:<22} {r['n']:>6} {r['IC_pearson']:>+7.4f} {r['IC_spearman']:>+7.4f} {r['Q1']:>+7.2f}% {r['Q5']:>+7.2f}% {r['spread']:>+7.2f}% {direction:>6}")
            r["period"] = period
            results.append(r)

print("\n" + "=" * 80)
print("三、小盘暴露因子 (Size/SMB)")
print("=" * 80)
smb_factors = [
    ("market_cap", raw_factor, "raw_valuation_market_cap_lag0"),
    ("circ_mcap", raw_factor, "raw_valuation_circulating_market_cap_lag0"),
]
for label, df, col in smb_factors:
    f = df[["symbol", col]].dropna()
    f = f[f[col] > 0]
    f.columns = ["symbol", "value"]
    for period, ret_col in [("5/22->6/30", "ret_long"), ("6/26->6/30", "ret_recent")]:
        merged = f.merge(fwd[["symbol", ret_col]], on="symbol", how="inner")
        if len(merged) < 100:
            continue
        # 小盘因子: value 越小越好, 所以 IC 应反向
        ic_p, _ = stats.pearsonr(merged["value"], merged[ret_col])
        ic_s, _ = stats.spearmanr(merged["value"], merged[ret_col])
        merged["q"] = pd.qcut(merged["value"], q=5, labels=False, duplicates="drop")
        grp = merged.groupby("q")[ret_col].mean()
        # Q0=小盘, Q4=大盘, 小-大盘差
        sprd_small_big = grp.loc[0] - grp.loc[4]
        # IC方向: 小盘价值高 → 收益高, 那么 IC_pearson 应为负 (value小收益高)
        # 我们用 |IC_spearman| 报告强度, 标注方向
        direction = "小盘占优" if sprd_small_big > 0 else "大盘占优"
        print(f"  {label+'_'+period:<22} {len(merged):>6} {ic_p:>+7.4f} {ic_s:>+7.4f} {grp.loc[0]:>+7.2f}% {grp.loc[4]:>+7.2f}% {sprd_small_big:>+7.2f}% {direction:>6}")
        results.append({"label": label, "period": period, "n": len(merged),
                        "IC_pearson": ic_p, "IC_spearman": ic_s,
                        "Q1": grp.loc[0], "Q5": grp.loc[4],
                        "spread": sprd_small_big, "direction": direction})

print("\n" + "=" * 80)
print("四、短线题材因子 (情绪+资金流)")
print("=" * 80)
theme_factors = [
    ("psy", sent, "psy"),
    ("vr", sent, "vr"),
    ("ar", sent, "ar"),
    ("br", sent, "br"),
    ("wvad", sent, "wvad"),
    ("cmf_20", vol, "cmf_20"),
    ("force_index", vol, "force_index"),
    ("obv_slope", vol, "obv_slope"),
    ("vmacd", vol, "vmacd"),
]
for label, df, col in theme_factors:
    for period, ret_col in [("5/22->6/30", "ret_long"), ("6/26->6/30", "ret_recent")]:
        r = eval_factor(label, df, col, ret_col)
        if r:
            direction = "正向" if r["IC_spearman"] > 0 else "反向"
            print(f"  {label+'_'+period:<22} {r['n']:>6} {r['IC_pearson']:>+7.4f} {r['IC_spearman']:>+7.4f} {r['Q1']:>+7.2f}% {r['Q5']:>+7.2f}% {r['spread']:>+7.2f}% {direction:>6}")
            r["period"] = period
            results.append(r)

# 总结: 各维度最强因子
print("\n" + "=" * 80)
print("总结: 各维度按 IC_spearman 强度排序 (5/22->6/30)")
print("=" * 80)
print(f"  {'因子':<15} {'维度':<8} {'n':>6} {'IC(S)':>8} {'|IC|':>8} {'Q5-Q1':>8}")
dims = {"PE_TTM": "防御", "PB": "防御", "PS": "防御", "PCF": "防御",
        "price_1m": "进攻", "price_3m": "进攻", "price_1y": "进攻", "trix_10": "进攻",
        "bbic": "进攻", "plrc_6": "进攻", "cci_20": "进攻",
        "market_cap": "小盘", "circ_mcap": "小盘",
        "psy": "题材", "vr": "题材", "ar": "题材", "br": "题材",
        "wvad": "题材", "cmf_20": "题材", "force_index": "题材",
        "obv_slope": "题材", "vmacd": "题材"}

for period in ["5/22->6/30", "6/26->6/30"]:
    print(f"\n  --- {period} ---")
    subset = [r for r in results if r["period"] == period]
    subset.sort(key=lambda r: abs(r.get("IC_spearman", 0)), reverse=True)
    for r in subset[:10]:
        dim = dims.get(r["label"], "?")
        ic = r.get("IC_spearman", 0)
        sprd = r.get("spread", 0)
        print(f"  {r['label']:<15} {dim:<8} {r.get('n', 0):>6} {ic:>+7.4f} {abs(ic):>7.4f} {sprd:>+7.2f}%")

print("\n" + "=" * 80)
print("评估完成")
print("=" * 80)

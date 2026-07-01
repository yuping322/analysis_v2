"""
四大因子维度市场分析 (基于截至 2026-06-30 的数据)

四类因子:
1. 防御底仓 — 好公司 + 便宜 + 稳定 + 分红
2. 进攻Alpha — 趋势 + 信息
3. 小盘暴露 — SMB
4. 短线题材 — 散户情绪

数据快照: 因子 = 2026-05-29 (最新批处理产物), 行情 = 5/6 - 6/30
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
import warnings
warnings.filterwarnings("ignore")

CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")

print("=" * 80)
print("四大因子维度市场分析 (截至 2026-06-30)")
print("=" * 80)
print("\n## 1. 数据加载")

base = CACHE_DIR / "market_data" / "daily" / "stock_daily"
all_dirs = sorted(glob(str(base / "date=2026-05-*"))) + sorted(glob(str(base / "date=2026-06-*")))
print(f"  行情: {len(all_dirs)} 个交易日 ({all_dirs[0].split('=')[1]} -> {all_dirs[-1].split('=')[1]})")

all_data = []
for d in all_dirs:
    date_str = d.split("date=")[1]
    f = Path(d) / "data.parquet"
    if f.exists():
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(date_str)
        all_data.append(df)

raw = pd.concat(all_data, ignore_index=True)
# 同 (date, symbol) 多 adjust 类型: 优先 qfq > none > hfq, 保留 close 数值即可
_adjust_pri = {"qfq": 0, "none": 1, "hfq": 2}
raw["_adj_pri"] = raw["adjust"].map(_adjust_pri).fillna(3)
raw = raw.sort_values(["date", "symbol", "_adj_pri"]).drop_duplicates(subset=["date", "symbol"], keep="first")
raw = raw.drop(columns=["_adj_pri"]).reset_index(drop=True)
raw = raw.sort_values(["symbol", "date"]).reset_index(drop=True)
# 关键修复 1: 统一 symbol 大写
raw["symbol"] = raw["symbol"].str.upper()
print(f"  行情行数: {len(raw):,}, 股票数: {raw['symbol'].nunique():,}, 天数: {raw['date'].nunique()}")
print(f"  日期范围: {raw['date'].min()} -> {raw['date'].max()}")

# 加载因子 (5/29)
factor_dir = CACHE_DIR / "factors" / "2026" / "2026-05-29"
factor_files = list(factor_dir.glob("*.parquet"))
print(f"  因子文件: {len(factor_files)} 个")
factors: dict = {}
for ff in factor_files:
    df = pd.read_parquet(ff)
    df["symbol"] = df["symbol"].str.upper()
    factors[ff.stem] = df

raw_factor = factors.get("factors_raw")

# 加载指数
idx_dirs = sorted(glob(str(CACHE_DIR / "market_data" / "daily" / "index_daily" / "date=2026-06-*")))
all_idx = []
for d in idx_dirs:
    date_str = d.split("date=")[1]
    f = Path(d) / "data.parquet"
    if f.exists():
        df = pd.read_parquet(f)
        df["date"] = pd.to_datetime(date_str)
        all_idx.append(df)
index_df = pd.concat(all_idx, ignore_index=True).sort_values(["index_code", "date"])
print(f"  指数: {len(index_df):,} 行, {index_df['date'].nunique()} 天")

# 概念情绪
concept_dir = CACHE_DIR / "market_data" / "daily" / "concept_sentiment" / "date=2026-06-29"
concept_files = list(concept_dir.iterdir()) if concept_dir.exists() else []
cdf = pd.read_parquet(concept_files[0]) if concept_files else pd.DataFrame()
print(f"  概念情绪: {len(cdf)} 行, {cdf['concept'].nunique() if len(cdf) else 0} 概念")

# =================================================================
# 2. 各维度因子指标
# =================================================================
print("\n## 2. 各维度因子指标")

# 关键修复 2: 正确的列名匹配
def find_lag0(prefix):
    if raw_factor is None:
        return None
    for c in raw_factor.columns:
        if prefix in c and c.endswith("_lag0"):
            return c
    return None

pe_col = find_lag0("pe_ratio")
pb_col = find_lag0("pb_ratio")
ps_col = find_lag0("ps_ratio")
pcf_col = find_lag0("pcf_ratio")
cap_col = "raw_valuation_market_cap_lag0"
cap_circ_col = "raw_valuation_circulating_market_cap_lag0"
print(f"  列名定位: PE={pe_col}, PB={pb_col}, PS={ps_col}, PCF={pcf_col}")

# 计算日收益 / 波动率 / 动量
raw["return_1d"] = raw.groupby("symbol")["close"].pct_change()
raw["vol_20"] = raw.groupby("symbol")["return_1d"].transform(lambda x: x.rolling(20, min_periods=5).std())
raw["vol_60"] = raw.groupby("symbol")["return_1d"].transform(lambda x: x.rolling(60, min_periods=10).std())
raw["momentum_20"] = raw.groupby("symbol")["close"].transform(lambda x: x.pct_change(20))
raw["momentum_60"] = raw.groupby("symbol")["close"].transform(lambda x: x.pct_change(60))

latest_date = raw["date"].max()
latest_raw = raw[raw["date"] == latest_date].copy()
print(f"  最新行情日: {latest_date.date()}, 股票数: {len(latest_raw):,}")

# 防御底仓
def_df = latest_raw.copy()
for c in [pe_col, pb_col, ps_col, pcf_col, cap_col, cap_circ_col]:
    if c and c in raw_factor.columns and c not in def_df.columns:
        def_df = def_df.merge(raw_factor[["symbol", c]].drop_duplicates("symbol"), on="symbol", how="left")
def_df["pe"] = def_df[pe_col] if pe_col else np.nan
def_df["pb"] = def_df[pb_col] if pb_col else np.nan
def_df["ps"] = def_df[ps_col] if ps_col else np.nan
def_df["pcf"] = def_df[pcf_col] if pcf_col else np.nan
def_df["mcap"] = def_df[cap_col] if cap_col else np.nan

print(f"\n--- 防御底仓因子覆盖 ---")
print(f"  PE:  {def_df['pe'].notna().sum():,}")
print(f"  PB:  {def_df['pb'].notna().sum():,}")
print(f"  PS:  {def_df['ps'].notna().sum():,}")
print(f"  PCF: {def_df['pcf'].notna().sum():,}")
print(f"  总市值: {def_df['mcap'].notna().sum():,}")
print(f"  20日波动率(行情): {def_df['vol_20'].notna().sum():,}")

# 进攻Alpha
alpha_df = latest_raw.copy()
mom = factors.get("factors_momentum")
for c in ["price_1m", "price_3m", "price_1y", "trix_10", "bbic", "plrc_6"]:
    if mom is not None and c in mom.columns and c not in alpha_df.columns:
        alpha_df = alpha_df.merge(mom[["symbol", c]].drop_duplicates("symbol"), on="symbol", how="left")
af = factors.get("factors_alpha")
for c in ["combined_factor", "Volume1M", "Price1M", "Price3M", "Price1Y"]:
    if af is not None and c in af.columns and c not in alpha_df.columns:
        alpha_df = alpha_df.merge(af[["symbol", c]].drop_duplicates("symbol"), on="symbol", how="left")
print(f"\n--- 进攻 Alpha 因子覆盖 ---")
print(f"  price_1m: {alpha_df['price_1m'].notna().sum():,}")
print(f"  price_3m: {alpha_df['price_3m'].notna().sum():,}")
print(f"  combined_factor: {alpha_df['combined_factor'].notna().sum():,}")
print(f"  Volume1M: {alpha_df['Volume1M'].notna().sum():,}")

# 小盘
smb_df = latest_raw.copy()
if cap_col in raw_factor.columns and cap_col not in smb_df.columns:
    smb_df = smb_df.merge(raw_factor[["symbol", cap_col]].drop_duplicates("symbol"), on="symbol", how="left")
smb_df["mcap"] = smb_df[cap_col]
print(f"\n--- 小盘 (SMB) ---")
print(f"  mcap 覆盖: {smb_df['mcap'].notna().sum():,}")
mc_valid = smb_df["mcap"].dropna()
mc_valid = mc_valid[mc_valid > 0]
if len(mc_valid) > 0:
    print(f"  mcap P10/50/90: {np.percentile(mc_valid, 10)/1e8:.1f} / {np.percentile(mc_valid, 50)/1e8:.1f} / {np.percentile(mc_valid, 90)/1e8:.1f} 亿元")

# 短线题材
theme_df = latest_raw.copy()
sent = factors.get("factors_sentiment")
for c in ["psy", "vr", "ar", "br", "wvad", "a_arbr"]:
    if sent is not None and c in sent.columns and c not in theme_df.columns:
        theme_df = theme_df.merge(sent[["symbol", c]].drop_duplicates("symbol"), on="symbol", how="left")
vol = factors.get("factors_volume")
for c in ["cmf_20", "force_index", "obv_slope", "vmacd"]:
    if vol is not None and c in vol.columns and c not in theme_df.columns:
        theme_df = theme_df.merge(vol[["symbol", c]].drop_duplicates("symbol"), on="symbol", how="left")
print(f"\n--- 短线题材因子覆盖 ---")
print(f"  PSY: {theme_df['psy'].notna().sum():,}")
print(f"  VR:  {theme_df['vr'].notna().sum():,}")
print(f"  AR:  {theme_df['ar'].notna().sum():,}")
print(f"  BR:  {theme_df['br'].notna().sum():,}")
print(f"  CMF20: {theme_df['cmf_20'].notna().sum():,}")
print(f"  force_index: {theme_df['force_index'].notna().sum():,}")
print(f"  obv_slope: {theme_df['obv_slope'].notna().sum():,}")

# =================================================================
# 3. 市场整体分析
# =================================================================
print("\n## 3. 市场整体分析")

# 3a. 指数阶段表现
print("\n--- 6月主要指数阶段表现 ---")
print(f"  {'指数':<10} {'6/1起':<10} {'6/22起':<10} {'6/26起':<10} {'6/29起':<10}")
for idx_code, idx_name in [
    ("000001.SH", "上证指数"),
    ("399006.SZ", "创业板指"),
    ("000300.SH", "沪深300"),
    ("000905.SH", "中证500"),
    ("000016.SH", "上证50"),
    ("399102.SZ", "深证综指"),
]:
    sub = index_df[index_df["index_code"] == idx_code].sort_values("date").set_index("date")
    if len(sub) == 0:
        continue
    def period_ret(start):
        s = sub[sub.index >= pd.Timestamp(start)]
        if len(s) < 2:
            return 0.0
        return (s["close"].iloc[-1] / s["close"].iloc[0] - 1) * 100
    r1 = period_ret("2026-06-01")
    r2 = period_ret("2026-06-22")
    r3 = period_ret("2026-06-26")
    r4 = period_ret("2026-06-29")
    print(f"  {idx_name:<10} {r1:+8.2f}%  {r2:+8.2f}%  {r3:+8.2f}%  {r4:+8.2f}%")

# 3b. 周度分析
print("\n--- 周度收益 (近 39 个交易日, 仅 n_days>=2) ---")
raw_cal = raw.copy()
raw_cal["year_week"] = raw_cal["date"].dt.strftime("%Y-W%V")
weekly_ret = []
for yw, grp in raw_cal.groupby("year_week"):
    grp = grp.sort_values(["symbol", "date"])
    first = grp.groupby("symbol").first()["close"]
    last = grp.groupby("symbol").last()["close"]
    n = grp.groupby("symbol").size().reindex(first.index)
    ret = (last / first - 1) * 100
    ret_df = pd.DataFrame({
        "year_week": yw, "symbol": ret.index,
        "weekly_return": ret.values, "n_days": n.values,
        "first_date": grp.groupby("symbol").first()["date"].reindex(first.index).dt.date.values,
        "last_date": grp.groupby("symbol").last()["date"].reindex(first.index).dt.date.values,
    })
    weekly_ret.append(ret_df)
weekly_ret = pd.concat(weekly_ret, ignore_index=True)
# 关键修复 3: 过滤 n_days < 2 的周
weekly_ret = weekly_ret[weekly_ret["n_days"] >= 2].reset_index(drop=True)

for yw in sorted(weekly_ret["year_week"].unique()):
    wk = weekly_ret[weekly_ret["year_week"] == yw]
    fd = wk["first_date"].iloc[0]
    ld = wk["last_date"].iloc[0]
    print(f"  {yw} ({fd} ~ {ld}): 中位={wk['weekly_return'].median():+.2f}% 均值={wk['weekly_return'].mean():+.2f}% >0={((wk['weekly_return']>0).mean()*100):.1f}% n={len(wk):,}")

# 3c. 市值分组
print("\n--- 市值分组周收益 ---")
mcap_df = raw_factor[["symbol", cap_col]].rename(columns={cap_col: "mcap"})
mcap_df = mcap_df[mcap_df["mcap"] > 0]
for yw in sorted(weekly_ret["year_week"].unique()):
    wk = weekly_ret[weekly_ret["year_week"] == yw]
    merged = wk.merge(mcap_df, on="symbol", how="inner").dropna(subset=["mcap"])
    if len(merged) > 100:
        try:
            merged["size_q"] = pd.qcut(merged["mcap"], q=5, labels=["极小", "小", "中", "大", "极大"], duplicates="drop")
            sz = merged.groupby("size_q")["weekly_return"].mean()
            print(f"  {yw}: 极小={sz.loc['极小']:+6.2f}% 小={sz.loc['小']:+6.2f}% 中={sz.loc['中']:+6.2f}% 大={sz.loc['大']:+6.2f}% 极大={sz.loc['极大']:+6.2f}%  小-大差={sz.loc['小']-sz.loc['大']:+6.2f}%")
        except Exception as e:
            print(f"  {yw}: qcut失败 {e}")

# 3d. PE 分组
print("\n--- PE 分组周收益 (价值因子) ---")
if pe_col:
    pe_factor_df = raw_factor[["symbol", pe_col]].rename(columns={pe_col: "pe"})
    pe_factor_df["pe"] = pe_factor_df["pe"].replace(0, np.nan)
    for yw in sorted(weekly_ret["year_week"].unique()):
        wk = weekly_ret[weekly_ret["year_week"] == yw]
        merged = wk.merge(pe_factor_df, on="symbol", how="inner").dropna(subset=["pe"])
        merged = merged[(merged["pe"] > 0) & (merged["pe"] < 200)]
        if len(merged) > 100:
            try:
                merged["pe_q"] = pd.qcut(merged["pe"], q=5, labels=["极低", "低", "中", "高", "极高"], duplicates="drop")
                pe = merged.groupby("pe_q")["weekly_return"].mean()
                print(f"  {yw}: 极低={pe.loc['极低']:+6.2f}% 低={pe.loc['低']:+6.2f}% 高={pe.loc['高']:+6.2f}% 极高={pe.loc['极高']:+6.2f}%  低-高差={pe.loc['极低']-pe.loc['极高']:+6.2f}%")
            except Exception:
                pass

# =================================================================
# 4. 因子截面分布 (5/29 因子 -> 5/29->6/30 收益)
# =================================================================
print("\n## 4. 因子截面分布 (5/29 因子 vs 5/29->6/30 收益)")

# 数据基准说明:
# - 因子数据: 2026-05-29 (最新批处理)
# - 价格基准: 5/29 qfq 数据缺失, 用 5/22 (5月最后一个完整 qfq 日, ~4450 只)
#   同时用 6/22 (6月第一个无 adjust 标记但 close 可靠的日, ~5510 只)
price_522 = raw[raw["date"] == pd.Timestamp("2026-05-22")][["symbol", "close"]].rename(columns={"close": "close_522"})
price_529 = raw[raw["date"] == pd.Timestamp("2026-05-29")][["symbol", "close"]].rename(columns={"close": "close_529"})
price_622 = raw[raw["date"] == pd.Timestamp("2026-06-22")][["symbol", "close"]].rename(columns={"close": "close_622"})
price_626 = raw[raw["date"] == pd.Timestamp("2026-06-26")][["symbol", "close"]].rename(columns={"close": "close_626"})
price_630 = raw[raw["date"] == pd.Timestamp("2026-06-30")][["symbol", "close"]].rename(columns={"close": "close_630"})

# 用 5/22 作为长期基准, 用 6/22 作为近期基准
fwd = price_522.merge(price_622, on="symbol", how="inner").merge(price_626, on="symbol", how="inner").merge(price_630, on="symbol", how="inner")
fwd["ret_522_to_630"] = (fwd["close_630"] / fwd["close_522"] - 1) * 100  # ~28个交易日
fwd["ret_522_to_626"] = (fwd["close_626"] / fwd["close_522"] - 1) * 100
fwd["ret_622_to_630"] = (fwd["close_630"] / fwd["close_622"] - 1) * 100  # 上周 (~6天)
fwd["ret_626_to_630"] = (fwd["close_630"] / fwd["close_626"] - 1) * 100  # 近3日
fwd["ret_622_to_626"] = (fwd["close_626"] / fwd["close_622"] - 1) * 100  # 上周一-周四
# 5/29 -> 6/30 用交集更少的数据, 仅作参考
fwd_529 = price_529.merge(price_630, on="symbol", how="inner")
fwd_529["ret_529_to_630"] = (fwd_529["close_630"] / fwd_529["close_529"] - 1) * 100
print(f"  5/22 -> 6/30 收益覆盖: {len(fwd):,} 只 (5/22有完整qfq)")
print(f"  6/22 -> 6/30 收益覆盖: {len(fwd):,} 只 (上周)")
print(f"  5/29 -> 6/30 收益覆盖 (仅作参考): {len(fwd_529):,} 只 (5/29只有1046只)")

# 备份给后面代码用
FWD_FULL = fwd
FWD_529 = fwd_529

print(f"  5/29->6/30 收益覆盖: {len(fwd):,} 只")
print(f"  全市场 5/22->6/30 (28个交易日): 中位={fwd['ret_522_to_630'].median():+.2f}% 均值={fwd['ret_522_to_630'].mean():+.2f}%")
print(f"  5/22->6/26: 中位={fwd['ret_522_to_626'].median():+.2f}% 均值={fwd['ret_522_to_626'].mean():+.2f}%")
print(f"  6/26->6/30 (近3日): 中位={fwd['ret_626_to_630'].median():+.2f}% 均值={fwd['ret_626_to_630'].mean():+.2f}%")
print(f"  全市场 >0 占比: 5/22->6/30={((fwd['ret_522_to_630']>0).mean()*100):.1f}% 6/26->6/30={((fwd['ret_626_to_630']>0).mean()*100):.1f}%")

# 防御底仓因子单调性
print(f"\n--- 防御底仓因子单调性 (分位数 vs 收益) ---")
for label, col in [("PE", pe_col), ("PB", pb_col), ("PS", ps_col), ("PCF", pcf_col), ("市值(小-大)", cap_col)]:
    if col is None or col not in raw_factor.columns:
        continue
    f = raw_factor[["symbol", col]].dropna()
    if "市值" in label:
        f = f[f[col] > 0]
    f.columns = ["symbol", "value"]
    merged = f.merge(fwd[["symbol", "ret_522_to_630", "ret_626_to_630"]], on="symbol", how="inner")
    if "市值" not in label:
        merged = merged[(merged["value"] > 0) & (merged["value"] < 500)]
    if len(merged) < 100:
        continue
    try:
        merged["q"] = pd.qcut(merged["value"], q=5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
    except Exception:
        continue
    grp = merged.groupby("q")[["ret_522_to_630", "ret_626_to_630"]].mean()
    if "市值(小-大)" in label:
        # Q1=小盘, Q5=大盘
        sprd_full = grp.loc["Q1", "ret_522_to_630"] - grp.loc["Q5", "ret_522_to_630"]
        sprd_recent = grp.loc["Q1", "ret_626_to_630"] - grp.loc["Q5", "ret_626_to_630"]
        print(f"  {label}: 5/22->6/30 小盘Q1={grp.loc['Q1','ret_522_to_630']:+6.2f}% 大盘Q5={grp.loc['Q5','ret_522_to_630']:+6.2f}% 小-大={sprd_full:+6.2f}%")
        print(f"           6/26->6/30 小盘Q1={grp.loc['Q1','ret_626_to_630']:+6.2f}% 大盘Q5={grp.loc['Q5','ret_626_to_630']:+6.2f}% 小-大={sprd_recent:+6.2f}%")
    else:
        sprd_full = grp.loc["Q1", "ret_522_to_630"] - grp.loc["Q5", "ret_522_to_630"]
        sprd_recent = grp.loc["Q1", "ret_626_to_630"] - grp.loc["Q5", "ret_626_to_630"]
        direction = "正向" if sprd_full > 0 else "反向"
        print(f"  {label}: 5/22->6/30 Q1低={grp.loc['Q1','ret_522_to_630']:+6.2f}% Q5高={grp.loc['Q5','ret_522_to_630']:+6.2f}% 低-高={sprd_full:+6.2f}% ({direction})")
        print(f"           6/26->6/30 Q1低={grp.loc['Q1','ret_626_to_630']:+6.2f}% Q5高={grp.loc['Q5','ret_626_to_630']:+6.2f}% 低-高={sprd_recent:+6.2f}%")

# 进攻 Alpha 因子
print(f"\n--- 进攻 Alpha 因子单调性 ---")
if mom is not None:
    for label, col in [("price_1m", "price_1m"), ("price_3m", "price_3m"), ("price_1y", "price_1y"),
                        ("trix_10", "trix_10"), ("bbic", "bbic")]:
        if col not in mom.columns:
            continue
        f = mom[["symbol", col]].dropna()
        merged = f.merge(fwd[["symbol", "ret_522_to_630", "ret_626_to_630"]], on="symbol", how="inner")
        if len(merged) < 100:
            continue
        try:
            merged["q"] = pd.qcut(merged[col], q=5, labels=["Q1弱", "Q2", "Q3", "Q4", "Q5强"], duplicates="drop")
        except Exception:
            continue
        grp = merged.groupby("q")[["ret_522_to_630", "ret_626_to_630"]].mean()
        sprd_full = grp.loc["Q5强", "ret_522_to_630"] - grp.loc["Q1弱", "ret_522_to_630"]
        sprd_recent = grp.loc["Q5强", "ret_626_to_630"] - grp.loc["Q1弱", "ret_626_to_630"]
        direction = "正向" if sprd_full > 0 else "反向"
        print(f"  {label}: 5/22->6/30 Q5强={grp.loc['Q5强','ret_522_to_630']:+6.2f}% Q1弱={grp.loc['Q1弱','ret_522_to_630']:+6.2f}% 强-弱={sprd_full:+6.2f}% ({direction})")
        print(f"           6/26->6/30 Q5强={grp.loc['Q5强','ret_626_to_630']:+6.2f}% Q1弱={grp.loc['Q1弱','ret_626_to_630']:+6.2f}% 强-弱={sprd_recent:+6.2f}%")

# 短线题材因子
print(f"\n--- 短线题材因子单调性 ---")
for f_df, label, col in [(sent, "PSY", "psy"), (sent, "VR", "vr"), (sent, "AR", "ar"),
                          (sent, "BR", "br"), (vol, "CMF20", "cmf_20"),
                          (vol, "force_index", "force_index"), (vol, "obv_slope", "obv_slope")]:
    if f_df is None or col not in f_df.columns:
        continue
    f = f_df[["symbol", col]].dropna()
    merged = f.merge(fwd[["symbol", "ret_522_to_630", "ret_626_to_630"]], on="symbol", how="inner")
    if len(merged) < 100:
        continue
    try:
        merged["q"] = pd.qcut(merged[col], q=5, labels=["Q1低", "Q2", "Q3", "Q4", "Q5高"], duplicates="drop")
    except Exception:
        continue
    grp = merged.groupby("q")[["ret_522_to_630", "ret_626_to_630"]].mean()
    sprd_full = grp.loc["Q5高", "ret_522_to_630"] - grp.loc["Q1低", "ret_522_to_630"]
    sprd_recent = grp.loc["Q5高", "ret_626_to_630"] - grp.loc["Q1低", "ret_626_to_630"]
    direction = "正向" if sprd_full > 0 else "反向"
    print(f"  {label}: 5/22->6/30 Q5高={grp.loc['Q5高','ret_522_to_630']:+6.2f}% Q1低={grp.loc['Q1低','ret_522_to_630']:+6.2f}% 高-低={sprd_full:+6.2f}% ({direction})")
    print(f"           6/26->6/30 Q5高={grp.loc['Q5高','ret_626_to_630']:+6.2f}% Q1低={grp.loc['Q1低','ret_626_to_630']:+6.2f}% 高-低={sprd_recent:+6.2f}%")

# =================================================================
# 5. 组合构建与收益对比
# =================================================================
print("\n## 5. 各组合收益对比")

# 防御: 低 PE + 低 PB 综合分 top 30%
defensive_stocks = set()
if raw_factor is not None and pe_col and pb_col:
    f = raw_factor[["symbol", pe_col, pb_col]].copy()
    f["pe_rank"] = f[pe_col].rank(pct=True, na_option="bottom")
    f["pb_rank"] = f[pb_col].rank(pct=True, na_option="bottom")
    f["value_score"] = (f["pe_rank"] + f["pb_rank"]) / 2
    defensive_stocks = set(f.nsmallest(int(len(f) * 0.3), "value_score")["symbol"])

# 进攻: price_1m top 30%
offensive_stocks = set()
if mom is not None and "price_1m" in mom.columns:
    offensive_stocks = set(mom.nlargest(int(len(mom) * 0.3), "price_1m")["symbol"])

# 小盘: 总市值 bottom 20%
small_cap_stocks = set()
if raw_factor is not None and cap_col in raw_factor.columns:
    cap_sub = raw_factor[["symbol", cap_col]].dropna()
    cap_sub = cap_sub[cap_sub[cap_col] > 0]
    small_cap_stocks = set(cap_sub.nsmallest(int(len(cap_sub) * 0.2), cap_col)["symbol"])

# 题材: PSY 高 & CMF 高 (交集)
theme_stocks = set()
if sent is not None and "psy" in sent.columns:
    psy_top = set(sent.nlargest(int(len(sent) * 0.3), "psy")["symbol"])
    theme_stocks = psy_top
if vol is not None and "cmf_20" in vol.columns:
    cmf_top = set(vol.nlargest(int(len(vol) * 0.3), "cmf_20")["symbol"])
    theme_stocks = theme_stocks & cmf_top if theme_stocks else cmf_top

print(f"  防御组合: {len(defensive_stocks):,} 只")
print(f"  进攻组合: {len(offensive_stocks):,} 只")
print(f"  小盘组合: {len(small_cap_stocks):,} 只")
print(f"  题材组合: {len(theme_stocks):,} 只")

# 各组合 5/29 -> 6/30 收益
print(f"\n--- 各组合 5/22 -> 6/30 收益 (28 个交易日, 因 5/29 qfq 缺失) ---")
mkt_mean = fwd["ret_522_to_630"].mean()
print(f"  {'组合':<10} {'n':<6} {'均值':<8} {'中位':<8} {'>0占比':<8} {'超额(全A均值)':<10}")
for name, syms in [("防御", defensive_stocks), ("进攻", offensive_stocks),
                    ("小盘", small_cap_stocks), ("题材", theme_stocks)]:
    sub = fwd[fwd["symbol"].isin(syms)]
    if len(sub) > 0:
        ex = sub["ret_522_to_630"].mean() - mkt_mean
        print(f"  {name:<10} {len(sub):<6} {sub['ret_522_to_630'].mean():>+6.2f}%  {sub['ret_522_to_630'].median():>+6.2f}%  {(sub['ret_522_to_630']>0).mean()*100:>5.1f}%   {ex:+6.2f}%")

print(f"\n--- 各组合 6/26 -> 6/30 收益 (近 3 个交易日, 最近一周重点关注) ---")
mkt_mean_recent = fwd["ret_626_to_630"].mean()
for name, syms in [("防御", defensive_stocks), ("进攻", offensive_stocks),
                    ("小盘", small_cap_stocks), ("题材", theme_stocks)]:
    sub = fwd[fwd["symbol"].isin(syms)]
    if len(sub) > 0:
        ex = sub["ret_626_to_630"].mean() - mkt_mean_recent
        print(f"  {name:<10} {len(sub):<6} 均值={sub['ret_626_to_630'].mean():>+6.2f}% 中位={sub['ret_626_to_630'].median():>+6.2f}% 超额={ex:+6.2f}%")

# =================================================================
# 6. 概念情绪
# =================================================================
print("\n## 6. 概念情绪 (2026-06-29)")
if len(cdf) > 0:
    hot = cdf[cdf["mention_count"] > 0].sort_values("mention_count", ascending=False).head(15)
    for _, row in hot.iterrows():
        print(f"  {row['concept']:<15} 提及={int(row['mention_count']):>4} 热度={row['heat_ratio']:.1%} 情绪={row['sentiment_mean']:+.2f}")
    print(f"\n  全市场平均情绪: {cdf['sentiment_mean'].mean():+.3f}")
    print(f"  情绪 > 0.5: {(cdf['sentiment_mean']>0.5).sum()} / {cdf['concept'].nunique()} 个概念")
else:
    print("  (无概念数据)")

# =================================================================
# 7. 市场特征综合判断
# =================================================================
print("\n## 7. 市场特征综合判断")

def idx_period_return(idx_code, start_date, end_date):
    sub = index_df[index_df["index_code"] == idx_code].sort_values("date")
    sub = sub[sub["date"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))]
    if len(sub) < 2:
        return 0.0
    return (sub["close"].iloc[-1] / sub["close"].iloc[0] - 1) * 100

print(f"\n  {'指数':<10} {'6月以来':<10} {'6/22以来':<10} {'6/26以来':<10} {'6/29以来':<10}")
for k, (code, name) in [("上证", ("000001.SH", "上证指数")),
                          ("沪深300", ("000300.SH", "HS300")),
                          ("创业板", ("399006.SZ", "CYB")),
                          ("中证500", ("000905.SH", "ZZ500")),
                          ("上证50", ("000016.SH", "SZ50"))]:
    r1 = idx_period_return(code, "2026-06-01", "2026-06-30")
    r2 = idx_period_return(code, "2026-06-22", "2026-06-30")
    r3 = idx_period_return(code, "2026-06-26", "2026-06-30")
    r4 = idx_period_return(code, "2026-06-29", "2026-06-30")
    print(f"  {k:<10} {r1:+8.2f}%  {r2:+8.2f}%  {r3:+8.2f}%  {r4:+8.2f}%")

# 市值集中度
if raw_factor is not None and cap_col in raw_factor.columns:
    cap_v = raw_factor[[cap_col]].dropna()
    cap_v = cap_v[cap_v[cap_col] > 0]
    total = cap_v[cap_col].sum()
    top100 = cap_v.nlargest(100, cap_col)[cap_col].sum()
    print(f"\n  市值集中度: 前 100 大 / 总市值 = {top100/total:.1%}")

print("\n" + "=" * 80)
print("分析完成")
print("=" * 80)

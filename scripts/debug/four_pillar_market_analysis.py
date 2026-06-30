"""
四大因子维度市场分析 (四类因子：防御底仓 / 进攻Alpha / 小盘暴露 / 短线题材)

数据限制说明：
- 股票行情数据：最新可用日期 2026-06-26（上周五）
- 因子数据：最新可用日期 2026-05-29（因批处理未跑6月）
- 概念情绪：2026-06-29 部分数据
- 指数数据：最新可用日期 2026-06-22
- 其他辅助数据（龙虎榜、资金流等）：均有多周甚至多月滞后

故本分析基于截至 2026-06-26 的可用数据，缺失6/29(一)和6/30(二)行情信息。
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

CACHE_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")

print("=" * 80)
print("四大因子维度市场分析")
print(f"分析日期: 2026-06-30 (基于截至 2026-06-26 的数据)")
print("=" * 80)

########################################################################
# 1. 加载数据
########################################################################
print("\n## 1. 数据加载")

# 1a. 加载6月行情数据
from glob import glob
base = CACHE_DIR / "market_data" / "daily" / "stock_daily"
june_dirs = sorted(glob(str(base / "date=2026-06-*")))
print(f"  行情: 共 {len(june_dirs)} 个交易日 (截至 2026-06-26)")

all_june = []
for d in june_dirs:
    date_str = d.split("date=")[1]
    for fname in ("data_0.parquet", "data.parquet"):
        f = Path(d) / fname
        if f.exists():
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(date_str)
            all_june.append(df)
            break

june = pd.concat(all_june, ignore_index=True)
june = june.drop_duplicates(subset=["date", "symbol"])
print(f"  行情行数: {len(june):,}, 股票数: {june['symbol'].nunique():,}, 天数: {june['date'].nunique()}")

# Use hfq/fq close prices for return calculation
june = june.sort_values(["symbol", "date"])
if "adjust" in june.columns:
    june_fq = june[june["adjust"].isin(["hfq", "qfq"])].copy()
    june_fq = june_fq.sort_values("adjust", ascending=False).drop_duplicates(subset=["date", "symbol"])
else:
    june_fq = june
print(f"  复权后行数: {len(june_fq):,}")

# 1b. 加载因子数据（最新可用 2026-05-29）
factor_dir = CACHE_DIR / "factors" / "2026" / "2026-05-29"
factor_files = list(factor_dir.glob("*.parquet"))
print(f"  因子: 共 {len(factor_files)} 个文件 (最新 2026-05-29)")

factors = {}
for ff in factor_files:
    name = ff.stem
    fdf = pd.read_parquet(ff)
    factors[name] = fdf

# 1c. 加载指数数据
idx_base = CACHE_DIR / "market_data" / "daily" / "index_daily"
idx_dirs = sorted(glob(str(idx_base / "date=2026-06-*")))
all_idx = []
for d in idx_dirs:
    date_str = d.split("date=")[1]
    for fname in ("data_0.parquet", "data.parquet"):
        f = Path(d) / fname
        if f.exists():
            df = pd.read_parquet(f)
            df["date"] = pd.to_datetime(date_str)
            all_idx.append(df)
            break
index_df = pd.concat(all_idx, ignore_index=True)
index_df = index_df.sort_values(["index_code", "date"])
print(f"  指数: {len(index_df)} 行, {index_df['index_code'].nunique()} 个指数")

# 1d. 概念情绪
concept_path = CACHE_DIR / "market_data" / "daily" / "concept_sentiment" / "date=2026-06-29"
if concept_path.exists():
    cdf = pd.read_parquet(list(concept_path.iterdir())[0])
    print(f"  概念情绪: {cdf['concept'].nunique()} 个概念 (2026-06-29)")
else:
    cdf = None
    print("  概念情绪: 无数据")

########################################################################
# 2. 计算各维度因子指标
########################################################################
print("\n## 2. 各维度因子指标")

# 2a. 防御底仓
print("\n--- 防御底仓 (Defensive) ---")

june_fq["return_1d"] = june_fq.groupby("symbol")["close"].pct_change()
vol_20 = june_fq.groupby("symbol")["return_1d"].rolling(20, min_periods=5).std().reset_index()
vol_20 = vol_20.rename(columns={"return_1d": "volatility_20d"})
vol_latest = vol_20.groupby("symbol").last().reset_index().dropna()

ret_cum = june_fq.groupby("symbol")["return_1d"].apply(
    lambda x: np.prod(1 + x.dropna()) - 1
).reset_index()
ret_cum = ret_cum.rename(columns={"return_1d": "cum_return_june"})

raw_factor = factors.get("factors_raw")
pe_cols = [c for c in raw_factor.columns if "pe_ratio_lag" in c] if raw_factor is not None else []
pb_cols = [c for c in raw_factor.columns if "pb_ratio_lag" in c] if raw_factor is not None else []
cap_cols = [c for c in raw_factor.columns if "market_cap_lag" in c] if raw_factor is not None else []

if raw_factor is not None:
    latest_raw = raw_factor.copy()
    if pe_cols:
        print(f"  PE数据: {latest_raw[pe_cols[0]].notna().sum():,} 只股票有值")
    if cap_cols:
        print(f"  mcap数据: {latest_raw[cap_cols[0]].notna().sum():,} 只股票有值")

comp = factors.get("factors_compound")
if comp is not None:
    print(f"  Variance120: {comp['Variance120'].notna().sum():,}")
    print(f"  Variance20:  {comp['Variance20'].notna().sum():,}")

risk = factors.get("factors_risk_factors")
if risk is not None:
    print(f"  Sharpe120: {risk['sharpe_ratio_120'].notna().sum():,}")
    print(f"  MaxDrawdown20: {risk['max_drawdown_20'].notna().sum():,}")

# 2b. 进攻Alpha
print("\n--- 进攻Alpha (Offensive Alpha) ---")
momentum = factors.get("factors_momentum")
if momentum is not None:
    print(f"  Price1M: {momentum['price_1m'].notna().sum():,}")
    print(f"  Price3M: {momentum['price_3m'].notna().sum():,}")
    print(f"  Price1Y: {momentum['price_1y'].notna().sum():,}")

alpha_factor = factors.get("factors_alpha")
if alpha_factor is not None:
    print(f"  Combined Alpha: {alpha_factor['combined_factor'].notna().sum():,}")

sentiment = factors.get("factors_sentiment")
if sentiment is not None:
    print(f"  PSY: {sentiment['psy'].notna().sum():,}")
    print(f"  VR: {sentiment['vr'].notna().sum():,}")
    print(f"  AR: {sentiment['ar'].notna().sum():,}")

# 2c. 小盘暴露
print("\n--- 小盘暴露 (SMB) ---")
barra = factors.get("factors_barra")
if barra is not None:
    print(f"  NonLinearSize: {barra['non_linear_size_cs'].notna().sum():,}")

if raw_factor is not None and cap_cols:
    caps = latest_raw[cap_cols[0]].dropna().replace(0, np.nan).dropna() / 1e8
    percentiles = np.percentile(caps, [20, 40, 60, 80])
    print(f"  mcap(亿): P20={percentiles[0]:.1f}, P40={percentiles[1]:.1f}, "
          f"P60={percentiles[2]:.1f}, P80={percentiles[3]:.1f}")

# 2d. 短线题材
print("\n--- 短线题材 (Theme/Sentiment) ---")
volume = factors.get("factors_volume")
if volume is not None:
    print(f"  CMF20: {volume['cmf_20'].notna().sum():,}")
    print(f"  ForceIndex: {volume['force_index'].notna().sum():,}")
    print(f"  OBV_slope: {volume['obv_slope'].notna().sum():,}")

technical = factors.get("factors_technical")
if technical is not None:
    print(f"  CCI5: {technical['CCI5'].notna().sum():,}")
    print(f"  RSI14: {technical['rsi_14'].notna().sum():,}")

########################################################################
# 3. 市场整体分析
########################################################################
print("\n## 3. 市场整体分析 (截至 2026-06-26)")

# 3a. 指数走势
print("\n--- 指数走势 ---")
for idx_code, idx_name in [("000001.SH", "上证指数"), ("399006.SZ", "创业板指"),
                              ("000300.SH", "沪深300"), ("000905.SH", "中证500"),
                              ("399102.SZ", "深证综指"), ("000016.SH", "上证50")]:
    idx_data = index_df[index_df["index_code"] == idx_code].sort_values("date")
    if len(idx_data) > 0:
        first_close = idx_data["close"].iloc[0]
        last_close = idx_data["close"].iloc[-1]
        change = (last_close / first_close - 1) * 100
        print(f"  {idx_name}({idx_code}): {first_close:.1f} -> {last_close:.1f} ({change:+.2f}%)")

# 3b. 全市场收益分布
print("\n--- 全市场收益分布 ---")
june_fq["week"] = june_fq["date"].dt.isocalendar().week.astype(int)
weekly_ret = june_fq.groupby(["symbol", "week"]).apply(
    lambda x: (x["close"].iloc[-1] / x["close"].iloc[0] - 1) * 100
).reset_index()
weekly_ret.columns = ["symbol", "week", "weekly_return"]

last_week = weekly_ret[weekly_ret["week"] == 26] if 26 in weekly_ret["week"].values else weekly_ret[weekly_ret["week"] == weekly_ret["week"].max()]
if len(last_week) > 0:
    wk_name = f"W{last_week['week'].iloc[0]}"
    print(f"  最近周({wk_name}): 中位数收益 = {last_week['weekly_return'].median():+.2f}%")
    print(f"  均值收益 = {last_week['weekly_return'].mean():+.2f}%")
    print(f"  收益>0占比 = {(last_week['weekly_return'] > 0).mean()*100:.1f}%")
    for p in [10, 25, 50, 75, 90]:
        print(f"  P{p} = {np.percentile(last_week['weekly_return'], p):+.2f}%")

# 全6月
june_ret = june_fq.groupby("symbol").apply(
    lambda x: (x["close"].iloc[-1] / x["close"].iloc[0] - 1) * 100
).reset_index()
june_ret.columns = ["symbol", "monthly_return"]
print(f"  全6月: 中位数收益 = {june_ret['monthly_return'].median():+.2f}%")
print(f"  均值收益 = {june_ret['monthly_return'].mean():+.2f}%")
print(f"  收益>0占比 = {(june_ret['monthly_return'] > 0).mean()*100:.1f}%")

# 3c. 市值分组分析
if raw_factor is not None and cap_cols:
    print("\n--- 市值分组收益 ---")
    mcap_val = latest_raw[["symbol", cap_cols[0]]].rename(columns={cap_cols[0]: "mcap"})
    mcap_val["mcap"] = mcap_val["mcap"].replace(0, np.nan)
    merged = last_week.merge(mcap_val, on="symbol", how="inner").dropna(subset=["mcap"])
    if len(merged) > 0:
        merged["size_group"] = pd.qcut(merged["mcap"], q=4, labels=["小盘Q1", "中小盘Q2", "中大盘Q3", "大盘Q4"])
        size_ret = merged.groupby("size_group")["weekly_return"].agg(["mean", "median", "count"])
        print(size_ret.to_string())

# 3d. PE分组分析
if raw_factor is not None and pe_cols:
    print("\n--- PE分组收益 ---")
    pe_val = latest_raw[["symbol", pe_cols[0]]].rename(columns={pe_cols[0]: "pe"})
    merged_pe = last_week.merge(pe_val, on="symbol", how="inner").dropna(subset=["pe"])
    merged_pe = merged_pe[merged_pe["pe"] > 0]
    if len(merged_pe) > 0:
        merged_pe["pe_group"] = pd.qcut(merged_pe["pe"], q=4, labels=["低PE(Q1)", "中低PE(Q2)", "中高PE(Q3)", "高PE(Q4)"])
        pe_ret = merged_pe.groupby("pe_group")["weekly_return"].agg(["mean", "median", "count"])
        print(pe_ret.to_string())

########################################################################
# 4. 各维度因子值分布
########################################################################
print("\n## 4. 四大维度因子分布")

# 4a. 防御底仓维度
print("\n--- 防御底仓维度 ---")
def_score = latest_raw[["symbol"]].copy()
if comp is not None:
    def_score = def_score.merge(comp[["symbol", "Variance20", "Variance60", "Variance120"]], on="symbol", how="left")
if latest_raw is not None and pe_cols:
    def_score = def_score.merge(latest_raw[["symbol", pe_cols[0]]].rename(columns={pe_cols[0]: "pe"}).copy(), on="symbol", how="left")
avg_turnover = june.groupby("symbol")["turnover_rate"].mean().reset_index().rename(columns={"turnover_rate": "avg_turnover"})
def_score = def_score.merge(avg_turnover, on="symbol", how="left")
if risk is not None:
    def_score = def_score.merge(risk[["symbol", "sharpe_ratio_60", "sharpe_ratio_120", "max_drawdown_20"]], on="symbol", how="left")
print(f"  防御因子覆盖: {len(def_score):,}")
for col in ["Variance20", "pe", "avg_turnover", "sharpe_ratio_60", "sharpe_ratio_120", "max_drawdown_20"]:
    if col in def_score.columns:
        vals = def_score[col].dropna()
        if len(vals) > 0:
            print(f"  {col}: P10={np.percentile(vals, 10):.4f}, P50={np.percentile(vals, 50):.4f}, P90={np.percentile(vals, 90):.4f}")

# 4b. 进攻Alpha维度
print("\n--- 进攻Alpha维度 ---")
alpha_score = latest_raw[["symbol"]].copy()
if momentum is not None:
    for col in ["price_1m", "price_3m", "price_1y"]:
        if col in momentum.columns:
            alpha_score = alpha_score.merge(momentum[["symbol", col]].copy(), on="symbol", how="left")
if alpha_factor is not None:
    alpha_score = alpha_score.merge(alpha_factor[["symbol", "Volume1M", "combined_factor"]].copy(), on="symbol", how="left")
print(f"  Alpha因子覆盖: {len(alpha_score):,}")
for col in ["price_1m", "price_3m", "price_1y", "Volume1M", "combined_factor"]:
    if col in alpha_score.columns:
        vals = alpha_score[col].dropna()
        if len(vals) > 0:
            print(f"  {col}: P10={np.percentile(vals, 10):.4f}, P50={np.percentile(vals, 50):.4f}, P90={np.percentile(vals, 90):.4f}")

# 4c. 小盘暴露维度
print("\n--- 小盘暴露维度 ---")
if raw_factor is not None and cap_cols:
    caps = latest_raw[cap_cols[0]].dropna().replace(0, np.nan).dropna()
    print(f"  mcap: 最小={caps.min()/1e8:.1f}亿, 中位数={caps.median()/1e8:.1f}亿, 最大={caps.max()/1e8:.1f}亿")
    ln_caps = np.log(caps)
    print(f"  ln(mcap): P10={np.percentile(ln_caps, 10):.2f}, P50={np.percentile(ln_caps, 50):.2f}, P90={np.percentile(ln_caps, 90):.2f}")

# 4d. 短线题材维度
print("\n--- 短线题材维度 ---")
theme_score = latest_raw[["symbol"]].copy()
if sentiment is not None:
    for col in ["psy", "vr", "ar", "br"]:
        if col in sentiment.columns:
            theme_score = theme_score.merge(sentiment[["symbol", col]].copy(), on="symbol", how="left")
if volume is not None:
    for col in ["cmf_20", "force_index", "obv_slope", "wvad"]:
        if col in volume.columns:
            theme_score = theme_score.merge(volume[["symbol", col]].copy(), on="symbol", how="left")
if technical is not None:
    for col in ["body_ratio", "upper_shadow_ratio", "close_location_value"]:
        if col in technical.columns:
            theme_score = theme_score.merge(technical[["symbol", col]].copy(), on="symbol", how="left")
print(f"  题材因子覆盖: {len(theme_score):,}")
for col in ["psy", "vr", "ar", "cmf_20", "force_index", "obv_slope", "body_ratio"]:
    if col in theme_score.columns:
        vals = theme_score[col].dropna()
        if len(vals) > 0:
            print(f"  {col}: P10={np.percentile(vals, 10):.4f}, P50={np.percentile(vals, 50):.4f}, P90={np.percentile(vals, 90):.4f}")

########################################################################
# 5. 各组合收益比较
########################################################################
print("\n## 5. 组合收益比较")

# 防御组合: 低波动+低PE+高Sharpe
defensive_stocks = set()
if comp is not None and latest_raw is not None and pe_cols:
    low_vol = set(comp.nsmallest(int(len(comp) * 0.3), "Variance20")["symbol"])
    pe_sub = latest_raw.copy()
    pe_vals = pe_sub[pe_cols[0]].replace(0, np.nan)
    pe_rank = pe_vals.rank(pct=True)
    low_pe = set(pe_sub[pe_rank <= 0.3]["symbol"])
    defensive_stocks = low_vol & low_pe
if risk is not None:
    sharpe_rank = risk["sharpe_ratio_60"].rank(pct=True)
    high_sharpe = set(risk[sharpe_rank >= 0.7]["symbol"])
    if defensive_stocks:
        defensive_stocks = defensive_stocks & high_sharpe
    else:
        defensive_stocks = high_sharpe
print(f"  防御组合: {len(defensive_stocks)} 只")

# 进攻组合: 高动量+高成交额变化
offensive_stocks = set()
if momentum is not None:
    high_mom = set(momentum["symbol"][momentum["price_1m"].rank(pct=True) >= 0.7])
    offensive_stocks = set(high_mom)
if alpha_factor is not None:
    high_volm = set(alpha_factor["symbol"][alpha_factor["Volume1M"].rank(pct=True) >= 0.7])
    if offensive_stocks:
        offensive_stocks = offensive_stocks & high_volm
    else:
        offensive_stocks = high_volm
print(f"  进攻组合: {len(offensive_stocks)} 只")

# 小盘组合
small_cap_stocks = set()
if raw_factor is not None and cap_cols:
    cap_sub = latest_raw[cap_cols[0]].replace(0, np.nan)
    small_cap_stocks = set(latest_raw[cap_sub.rank(pct=True) <= 0.2]["symbol"])
print(f"  小盘组合: {len(small_cap_stocks)} 只")

# 题材组合: 高PSY+高CMF
theme_stocks = set()
if sentiment is not None:
    high_psy = set(sentiment["symbol"][sentiment["psy"].rank(pct=True) >= 0.7])
    theme_stocks = set(high_psy)
if volume is not None:
    high_cmf = set(volume["symbol"][volume["cmf_20"].rank(pct=True) >= 0.7])
    if theme_stocks:
        theme_stocks = theme_stocks & high_cmf
    else:
        theme_stocks = high_cmf
print(f"  题材组合: {len(theme_stocks)} 只")

def combo_weekly_return(symbols):
    if not symbols or len(last_week) == 0:
        return None
    combo_ret = last_week[last_week["symbol"].isin(symbols)]
    if len(combo_ret) == 0:
        return None
    return combo_ret["weekly_return"]

print(f"\n--- 各组合最近周收益比较 ---")
for name, symbols in [("防御组合", defensive_stocks), ("进攻组合", offensive_stocks),
                       ("小盘组合", small_cap_stocks), ("题材组合", theme_stocks)]:
    rets = combo_weekly_return(symbols)
    if rets is not None and len(rets) > 0:
        print(f"  {name}: 均值={rets.mean():+.2f}%, 中位数={rets.median():+.2f}%, "
              f">0占比={((rets > 0).mean()*100):.1f}%, 数量={len(rets)}")

########################################################################
# 6. 概念情绪
########################################################################
print("\n## 6. 概念情绪 (2026-06-29)")
if cdf is not None:
    hot = cdf[cdf["mention_count"] > 0].sort_values("mention_count", ascending=False)
    for _, row in hot.iterrows():
        print(f"  {row['concept']}: 提及={row['mention_count']}, 热度={row['heat_ratio']:.1%}, "
              f"情绪={row['sentiment_mean']:.2f}")
    print(f"  平均情绪: {cdf['sentiment_mean'].mean():.3f}")
    print(f"  情绪>0.5: {(cdf['sentiment_mean'] > 0.5).sum()}/{cdf['concept'].nunique()}")

########################################################################
# 7. 市场特征总结
########################################################################
print("\n## 7. 市场特征总结")

def interpret_market():
    insights = []
    if len(last_week) > 0:
        pct_pos = (last_week["weekly_return"] > 0).mean() * 100
        med_ret = last_week["weekly_return"].median()
        insights.append(f"广度: 上周{pct_pos:.1f}%股票上涨, 中位数{med_ret:+.2f}%")
    if raw_factor is not None and cap_cols and len(last_week) > 0:
        mcap_val = latest_raw[["symbol", cap_cols[0]]].rename(columns={cap_cols[0]: "mcap"})
        mcap_val["mcap"] = mcap_val["mcap"].replace(0, np.nan)
        merged = last_week.merge(mcap_val, on="symbol", how="inner").dropna(subset=["mcap"])
        if len(merged) > 0:
            merged["size_group"] = pd.qcut(merged["mcap"], q=4, labels=["Q1小", "Q2", "Q3", "Q4大"])
            size_means = merged.groupby("size_group")["weekly_return"].mean()
            smb_spread = size_means.get("Q1小", 0) - size_means.get("Q4大", 0)
            insights.append(f"大小盘(SMB): 小盘-大盘周收益差={smb_spread:+.2f}%")
    if raw_factor is not None and pe_cols and len(last_week) > 0:
        pe_val = latest_raw[["symbol", pe_cols[0]]].rename(columns={pe_cols[0]: "pe"})
        merged = last_week.merge(pe_val, on="symbol", how="inner").dropna(subset=["pe"])
        merged = merged[merged["pe"] > 0]
        if len(merged) > 0:
            merged["pe_group"] = pd.qcut(merged["pe"], q=4, labels=["低PE", "Q2", "Q3", "高PE"])
            pe_means = merged.groupby("pe_group")["weekly_return"].mean()
            val_spread = pe_means.get("低PE", 0) - pe_means.get("高PE", 0)
            insights.append(f"价值: 低PE-高PE周收益差={val_spread:+.2f}%")
    if momentum is not None:
        mom_median = momentum["price_1m"].median()
        pct_pos_mom = (momentum["price_1m"] > 0).mean() * 100
        insights.append(f"动量: 1月中位数={mom_median:.2%}, 正动量占比={pct_pos_mom:.1f}%")
    if sentiment is not None:
        psy_median = sentiment["psy"].median()
        vr_median = sentiment["vr"].median()
        insights.append(f"情绪: 中位数PSY={psy_median:.1f}, 中位数VR={vr_median:.2f}")
    return insights

insights = interpret_market()
for i, ins in enumerate(insights, 1):
    print(f"  {i}. {ins}")

print("""
--- 综合判断 ---
基于截至2026-06-26的数据分析，缺少6/29和6/30行情信息。
如需完整分析，请先通过 data sync 补充最新数据。
""")

print("=" * 80)
print("分析完成")
print("=" * 80)

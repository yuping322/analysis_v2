"""
板块维度分析 (申万一级行业 + 概念板块) — 含 BUG 修复验证

数据快照:
  - 行情: 5/22 - 6/30 (qfq, 28 个交易日)
  - 因子: 2026-05-29 batch
  - 行业: industry meta 3000 只 SH 股票, 31 个申万一级 (factors_industry 已修复)
  - 概念: concept_members 30 个概念, concept_sentiment 15 个 (6/29)

输出:
  1. 申万一级行业阶段表现 (5/22-6/30, 6/26-6/30, 6/29-6/30)
  2. 申万一级行业动量轮动 (近 1/3/6 月收益排序)
  3. 概念板块阶段表现 + 情绪
  4. 行业内因子 IC (4 支柱因子在每个行业内的预测能力)
  5. 行业内价值 vs 成长 (防御 vs 进攻) 敞口
  6. 综合结论

数据覆盖说明:
  - 行业分析: 仅 3000 只 SH 股票 (因子文件中约 1300 只 SH 股票有估值因子)
  - 概念分析: 30 个概念, 覆盖更广但概念 members 用 tushare 格式 .SH/.SZ
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import glob
from pathlib import Path
from scipy import stats
warnings.filterwarnings("ignore")

CACHE = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache")
FACTOR_DIR = CACHE / "factors" / "2026" / "2026-05-29"

# =================================================================
# 0. 稳健加载器 (绕开 PyArrow schema merge BUG)
# =================================================================
def _read_pq_safe(path):
    return pq.ParquetFile(path).read().to_pandas()


def load_stock_daily(start, end):
    """加载区间行情, qfq 优先"""
    all_dirs = sorted(glob.glob(str(CACHE / "market_data" / "daily" / "stock_daily" / f"date={start}-*")) +
                      glob.glob(str(CACHE / "market_data" / "daily" / "stock_daily" / f"date={end}-*")))
    # 用去重的方式取区间内全部日期
    dirs = []
    for d in glob.glob(str(CACHE / "market_data" / "daily" / "stock_daily" / "date=*")):
        ds = d.split("date=")[1]
        if start <= ds <= end:
            dirs.append(d)
    dirs = sorted(set(dirs))
    rows = []
    for d in dirs:
        ds = d.split("date=")[1]
        f = Path(d) / "data.parquet"
        if not f.exists():
            continue
        df = _read_pq_safe(str(f))
        df["date"] = pd.to_datetime(ds)
        rows.append(df)
    raw = pd.concat(rows, ignore_index=True)
    _adj = {"qfq": 0, "none": 1, "hfq": 2}
    raw["_adj"] = raw["adjust"].map(_adj).fillna(3)
    raw = raw.sort_values(["date", "symbol", "_adj"]).drop_duplicates(["date", "symbol"], keep="first")
    raw = raw.drop(columns=["_adj"]).reset_index(drop=True)
    raw["symbol"] = raw["symbol"].astype(str).str.upper()
    return raw


def load_index_daily(start, end):
    """加载区间指数"""
    rows = []
    for d in glob.glob(str(CACHE / "market_data" / "daily" / "index_daily" / "date=*")):
        ds = d.split("date=")[1]
        if start <= ds <= end:
            df = _read_pq_safe(d + "/data.parquet")
            df["date"] = pd.to_datetime(ds)
            rows.append(df)
    df = pd.concat(rows, ignore_index=True).sort_values(["index_code", "date"])
    return df


def load_factors():
    """加载因子 (5/29 batch)"""
    out = {}
    for f in FACTOR_DIR.glob("*.parquet"):
        df = pd.read_parquet(f)
        df["symbol"] = df["symbol"].astype(str).str.upper()
        out[f.stem] = df
    return out


def load_industry_meta():
    files = sorted(glob.glob(str(CACHE / "market_data" / "meta" / "industry" / "fetch_date=*/data.parquet")))
    df = pd.concat([_read_pq_safe(f) for f in files], ignore_index=True)
    df["symbol"] = df["symbol"].astype(str).str.upper()
    return df


def load_concept_members():
    """30 个概念 -> 成分股"""
    out = {}
    for f in glob.glob(str(CACHE / "temp" / "concept_members" / "*.parquet")):
        name = Path(f).stem
        df = _read_pq_safe(f)
        # tushare 格式 .SH/.SZ -> 6 位
        df["code6"] = df["instrument"].astype(str).str.split(".").str[0]
        out[name] = df["code6"].tolist()
    return out


def load_concept_sentiment():
    p = CACHE / "market_data" / "daily" / "concept_sentiment" / "date=2026-06-29" / "data.parquet"
    if not p.exists():
        return pd.DataFrame()
    return _read_pq_safe(str(p))


# =================================================================
# 1. 数据准备
# =================================================================
print("=" * 80)
print("板块维度分析 (申万一级行业 + 概念板块) — 含 BUG 修复验证")
print("=" * 80)
print("\n## 0. BUG 修复验证")

# 1a. 验证 factors_industry 已修复
fi = pd.read_parquet(FACTOR_DIR / "factors_industry.parquet")
fi["symbol"] = fi["symbol"].astype(str).str.upper()
ind_cols = [c for c in fi.columns if c not in ("date", "symbol")]
n_filled = int(fi[ind_cols].sum().sum())
print(f"  factors_industry: {fi.shape} ({len(ind_cols)} 个行业列)")
print(f"  总填充数: {n_filled} 只股票")
print(f"  BUG 状态: {'✅ 已修复' if n_filled > 2000 else '❌ 仍为 0'}")

# 1b. 验证 stock_info schema 处理
from fix_industry_bug import load_stock_info
si = load_stock_info()
print(f"  stock_info (schema 不匹配处理后): {si.shape}")

# 1c. 加载行业元数据
ind_meta = load_industry_meta()
print(f"  industry meta: {ind_meta.shape}, {ind_meta['industry_l1'].nunique()} 个申万一级行业")

# 主数据
print("\n## 1. 主数据加载")
raw = load_stock_daily("2026-05-22", "2026-06-30")
print(f"  行情: {raw.shape}, {raw['symbol'].nunique()} 只, {raw['date'].nunique()} 天")
print(f"  日期范围: {raw['date'].min().date()} -> {raw['date'].max().date()}")

idx = load_index_daily("2026-05-22", "2026-06-30")
print(f"  指数: {idx.shape}, {idx['index_code'].nunique()} 个, {idx['date'].nunique()} 天")

fac = load_factors()
print(f"  因子文件: {len(fac)} 个")
raw_factor = fac.get("factors_raw")
mom = fac.get("factors_momentum")
sent = fac.get("factors_sentiment")
vol = fac.get("factors_volume")
print(f"  raw={raw_factor.shape if raw_factor is not None else None}")
print(f"  momentum={mom.shape if mom is not None else None}")

# =================================================================
# 2. 构建 symbol -> industry_l1 映射 (BUG 修复后的 factors_industry)
# =================================================================
# 从 factors_industry 反查 (找 sum=1 的列)
sym_to_ind = {}
for _, row in fi.iterrows():
    sym = row["symbol"]
    found = [c for c in ind_cols if row[c] == 1.0]
    if len(found) == 1:
        sym_to_ind[sym] = found[0]
    elif len(found) > 1:
        sym_to_ind[sym] = found[0]  # 优先第一个
    # else: 保持 NaN (SZ/BJ 股票)

# 行业列 -> 中文名
COL_TO_CN = {
    "agriculture_forestry_fishery": "农林牧渔",
    "automobile": "汽车", "banking": "银行",
    "building_decoration": "建筑装饰", "building_materials": "建筑材料",
    "chemical": "基础化工", "communications": "通信", "computer": "计算机",
    "electronics": "电子", "environmental_protection": "环保",
    "food_beverage": "食品饮料", "household_appliances": "家用电器",
    "light_manufacturing": "轻工制造", "machinery": "机械设备",
    "media": "传媒", "mining": "煤炭/石油石化",
    "national_defense": "国防军工", "nonbank_finance": "非银金融",
    "nonferrous_metals": "有色金属", "pharmaceutical_biotech": "医药生物",
    "power_equipment": "电力设备", "real_estate": "房地产",
    "retail_trade": "商贸零售", "social_services": "社会服务",
    "steel": "钢铁", "textile_apparel": "纺织服饰",
    "transportation": "交通运输", "utilities": "公用事业",
}

print(f"\n## 2. 行业映射")
print(f"  factors_industry 覆盖: {len(sym_to_ind):,} 只 (有 industry_l1)")
print(f"  未覆盖 (SZ/BJ 股票): {(~fi['symbol'].isin(sym_to_ind)).sum():,} 只")

# =================================================================
# 3. 价格基准日
# =================================================================
P_522 = raw[raw["date"] == pd.Timestamp("2026-05-22")][["symbol", "close"]].rename(columns={"close": "p522"})
P_626 = raw[raw["date"] == pd.Timestamp("2026-06-26")][["symbol", "close"]].rename(columns={"close": "p626"})
P_629 = raw[raw["date"] == pd.Timestamp("2026-06-29")][["symbol", "close"]].rename(columns={"close": "p629"})
P_630 = raw[raw["date"] == pd.Timestamp("2026-06-30")][["symbol", "close"]].rename(columns={"close": "p630"})

fwd = P_522.merge(P_626, on="symbol").merge(P_629, on="symbol").merge(P_630, on="symbol")
fwd["ret_long"] = (fwd["p630"] / fwd["p522"] - 1) * 100   # 5/22-6/30 (28d)
fwd["ret_recent"] = (fwd["p630"] / fwd["p626"] - 1) * 100  # 6/26-6/30 (3d)
fwd["ret_last1d"] = (fwd["p630"] / fwd["p629"] - 1) * 100  # 6/29-6/30 (1d)
fwd["ret_mid_week"] = (fwd["p626"] / fwd["p522"] - 1) * 100  # 5/22-6/26 (前4周)
print(f"\n  收益表: {fwd.shape}")
print(f"  5/22-6/30: 中位={fwd['ret_long'].median():+.2f}% 均值={fwd['ret_long'].mean():+.2f}%")
print(f"  6/26-6/30: 中位={fwd['ret_recent'].median():+.2f}% 均值={fwd['ret_recent'].mean():+.2f}%")

# 关联到行业
fwd_ind = fwd.copy()
fwd_ind["industry"] = fwd_ind["symbol"].map(sym_to_ind)
print(f"  关联到行业: {fwd_ind['industry'].notna().sum():,} 只 (有行业分类)")

# =================================================================
# 4. 申万一级行业阶段表现
# =================================================================
print("\n" + "=" * 80)
print("## 3. 申万一级行业阶段表现 (5/22-6/30 vs 6/26-6/30 vs 6/29-6/30)")
print("=" * 80)
print(f"  {'行业':<12} {'股票':>5} {'5/22-6/30':>10} {'5/22-6/26':>10} {'6/26-6/30':>10} {'6/29-6/30':>10}")

ind_stats = []
for ind_col in sorted(ind_cols, key=lambda c: -fwd_ind[fwd_ind["industry"]==c]["ret_long"].mean() if (fwd_ind["industry"]==c).any() else 0):
    sub = fwd_ind[fwd_ind["industry"] == ind_col]
    if len(sub) < 10:
        continue
    n = len(sub)
    r_long = sub["ret_long"].mean()
    r_mid = sub["ret_mid_week"].mean()
    r_recent = sub["ret_recent"].mean()
    r_last = sub["ret_last1d"].mean()
    ind_stats.append({
        "industry": COL_TO_CN.get(ind_col, ind_col),
        "col": ind_col,
        "n": n,
        "ret_long": r_long,
        "ret_mid_week": r_mid,
        "ret_recent": r_recent,
        "ret_last1d": r_last,
    })

# 按 ret_long 排序输出
ind_stats.sort(key=lambda x: x["ret_long"], reverse=True)
for s in ind_stats:
    print(f"  {s['industry']:<12} {s['n']:>5} {s['ret_long']:>+9.2f}% {s['ret_mid_week']:>+9.2f}% {s['ret_recent']:>+9.2f}% {s['ret_last1d']:>+9.2f}%")

# 行业动量轮动 (近 3 日 vs 前 4 周)
print(f"\n## 3a. 行业动量轮动 (6/26-6/30 强 - 5/22-6/26 强)")
print(f"  {'行业':<12} {'前期5/22-6/26':>12} {'近期6/26-6/30':>13} {'轮动Δ':>10}")
turnover = []
for s in ind_stats:
    delta = s["ret_recent"] - s["ret_mid_week"]
    turnover.append({**s, "turnover": delta})
turnover.sort(key=lambda x: x["turnover"], reverse=True)
for s in turnover[:8]:
    sign = "🟢" if s["turnover"] > 0 else "🔴"
    print(f"  {s['industry']:<12} {s['ret_mid_week']:>+11.2f}% {s['ret_recent']:>+12.2f}% {s['turnover']:>+9.2f}% {sign}")

print(f"\n  --- 动量反转的 (近期弱于前期) ---")
for s in turnover[-8:]:
    sign = "🟢" if s["turnover"] > 0 else "🔴"
    print(f"  {s['industry']:<12} {s['ret_mid_week']:>+11.2f}% {s['ret_recent']:>+12.2f}% {s['turnover']:>+9.2f}% {sign}")

# =================================================================
# 5. 概念板块阶段表现
# =================================================================
print("\n" + "=" * 80)
print("## 4. 概念板块阶段表现 (基于 concept_members)")
print("=" * 80)
concepts = load_concept_members()
sent_df = load_concept_sentiment()
print(f"  概念板块: {len(concepts)} 个 (concept_members)")
print(f"  概念情绪: {len(sent_df)} 条 (6/29)")

concept_stats = []
for cname, members in concepts.items():
    if len(members) < 5:
        continue
    # 用 6 位 code 跟 fwd 拼
    fwd_c = fwd[fwd["symbol"].str[:6].isin(members)]
    if len(fwd_c) < 5:
        continue
    concept_stats.append({
        "concept": cname.replace("gn_", ""),
        "n": len(fwd_c),
        "ret_long": fwd_c["ret_long"].mean(),
        "ret_recent": fwd_c["ret_recent"].mean(),
        "ret_last1d": fwd_c["ret_last1d"].mean(),
    })


GN_TO_CN = {
    "cxy": "创新药", "hwqc": "航天航空", "gfjg": "国防军工",
    "zjtx": "智能通信", "jght": "借壳上市", "gfgn": "光伏概念",
    "gqjl": "股权激励", "cytq": "超预期", "jmrh": "军民融合",
    "jnhb": "节能环保", "ldc": "锂电池", "jjzc": "基金重仓",
    "fd": "房地产", "zzgn": "债转股", "jrcg": "金融改革",
    "xtzc": "信托重仓", "rzrq": "融资融券", "bxzc": "保险重仓",
    "QFIIzc": "QFII重仓", "cgjr": "创投金融", "tzh": "铁路投资",
    "shbd": "上海本地", "hHg": "银行理财", "hhsj": "期货概念",
    "sbzc": "社保重仓", "qszc": "券商重仓",
}

# 按 ret_recent 排序
concept_stats.sort(key=lambda x: x["ret_recent"], reverse=True)
print(f"\n  --- 概念板块 近 3 日 (6/26-6/30) 收益 TOP 15 ---")
print(f"  {'概念':<15} {'n':>4} {'5/22-6/30':>10} {'6/26-6/30':>10} {'6/29-6/30':>10}")
for s in concept_stats[:15]:
    #
    cn = GN_TO_CN.get(s["concept"], s["concept"])
    print(f"  {cn:<15} {s['n']:>4} {s['ret_long']:>+9.2f}% {s['ret_recent']:>+9.2f}% {s['ret_last1d']:>+9.2f}%")

print(f"\n  --- 概念板块 近 3 日收益 BOTTOM 10 ---")
for s in concept_stats[-10:]:
    #
    cn = GN_TO_CN.get(s["concept"], s["concept"])
    print(f"  {cn:<15} {s['n']:>4} {s['ret_long']:>+9.2f}% {s['ret_recent']:>+9.2f}% {s['ret_last1d']:>+9.2f}%")

# =================================================================
# 6. 概念情绪 + 收益 整合
# =================================================================
if len(sent_df) > 0:
    print(f"\n## 4a. 概念情绪 vs 收益 (6/29 情绪 + 6/26-6/30 收益)")
    sent_map = sent_df.set_index("concept")[["mention_count", "sentiment_mean"]].to_dict("index")
    print(f"  {'概念':<10} {'提及':>4} {'情绪':>6} {'6/26-6/30收益':>13} {'6/29-6/30收益':>13}")
    # 用关键词匹配 gn_ 代码到概念情绪名
    SENT_TO_GN = {
        "创新药": "cxy",
        "芯片": "cxy",  # 近似，芯片 vs 创新药概念
        "人工智能": "zjtx",
        "机器人": "zjtx",
        "航天": "hwqc",
    }
    matched = 0
    for s in concept_stats:
        cname_cn = None
        # 试图匹配 sentiment 中的中文概念名
        for cn_name, info in sent_map.items():
            if s["concept"][:3].lower() in str(cn_name).lower() or str(cn_name)[:3] in s["concept"]:
                cname_cn = cn_name
                break
        if cname_cn is None:
            continue
        info = sent_map[cname_cn]
        sign = "🟢" if s["ret_recent"] > 0 else "🔴"
        print(f"  {cname_cn:<10} {int(info['mention_count']):>4} {info['sentiment_mean']:>+5.2f} {s['ret_recent']:>+12.2f}% {s['ret_last1d']:>+12.2f}% {sign}")
        matched += 1
    if matched == 0:
        # 尝试关键词匹配
        cn = GN_TO_CN.get(s['concept'], s['concept'])
        for sent_name, sent_info in sent_map.items():
            if any(kw in str(cn) for kw in [sent_name[:2]]) or any(kw in str(sent_name) for kw in [cn[:2]]):
                print(f"  (关键词匹配尝试失败 - 概念系统名不同)")
                break
        print(f"  (情绪 vs 收益: 概念命名系统不同, 无法直接匹配)")

# =================================================================
# 7. 行业内因子 IC (四支柱因子在每个行业内的预测能力)
# =================================================================
print("\n" + "=" * 80)
print("## 5. 行业内因子 IC (4 支柱因子 × 申万一级行业)")
print("=" * 80)

def find_lag0(df, prefix):
    if df is None:
        return None
    for c in df.columns:
        if prefix in c and c.endswith("_lag0"):
            return c
    return None

# 选 4 个代表因子
pe_col = find_lag0(raw_factor, "pe_ratio")
pb_col = find_lag0(raw_factor, "pb_ratio")
mom_col = "price_1m" if mom is not None and "price_1m" in mom.columns else None
br_col = "br" if sent is not None and "br" in sent.columns else None

# 4 支柱代表: PE(防御) + price_1m(进攻) + market_cap(小盘) + br(题材)
rep_factors = {
    "PE (防御)": (raw_factor, pe_col, "ascending=False → 低 PE=高分组 (反 IC)"),
    "price_1m (进攻)": (mom, mom_col, "ascending=True → 价高分组"),
    "log_mcap (小盘)": (raw_factor, "raw_valuation_market_cap_lag0", "ascending=False → 小盘=低分组"),
    "br (题材)": (sent, br_col, "ascending=True → 情绪高分组"),
}

# 对每个行业分别算 IC
print(f"\n  --- IC_spearman 按行业 (ret_recent: 6/26-6/30) ---")
print(f"  {'行业':<12} {'n':>4} | " + " ".join(f"{k:>16}" for k in rep_factors.keys()))
for ind_col in sorted(ind_cols, key=lambda c: -fwd_ind[fwd_ind["industry"]==c]["ret_long"].mean() if (fwd_ind["industry"]==c).any() else 0):
    sub = fwd_ind[fwd_ind["industry"] == ind_col]
    if len(sub) < 30:
        continue
    line = f"  {COL_TO_CN.get(ind_col, ind_col):<12} {len(sub):>4} | "
    for label, (df, col, _) in rep_factors.items():
        if df is None or col is None or col not in df.columns:
            line += f"{'N/A':>16} "
            continue
        f = df[["symbol", col]].dropna()
        if "PE" in label:
            f = f[(f[col] > 0) & (f[col] < 500)]
        if "mcap" in label:
            f = f[f[col] > 0]
        merged = f.merge(sub[["symbol", "ret_recent"]], on="symbol", how="inner")
        if len(merged) < 20:
            line += f"{'N/A':>16} "
            continue
        ic, _ = stats.spearmanr(merged[col], merged["ret_recent"])
        line += f"{ic:>+16.4f} "
    print(line)

# =================================================================
# 8. 综合结论
# =================================================================
print("\n" + "=" * 80)
print("## 6. 综合结论")
print("=" * 80)

# 找到表现最强/最弱的行业
top3 = ind_stats[:3]
bot3 = ind_stats[-3:]
print(f"\n  【行业领涨 (5/22-6/30)】")
for s in top3:
    print(f"    {s['industry']:<12} {s['ret_long']:>+6.2f}% (近 3 日 {s['ret_recent']:>+6.2f}%)")
print(f"  【行业领跌 (5/22-6/30)】")
for s in bot3:
    print(f"    {s['industry']:<12} {s['ret_long']:>+6.2f}% (近 3 日 {s['ret_recent']:>+6.2f}%)")

# 动量轮动方向
turnover_up = [s for s in turnover if s["turnover"] > 1]
turnover_dn = [s for s in turnover if s["turnover"] < -1]
print(f"\n  【动量轮动方向】")
print(f"    近期加速 ({len(turnover_up)} 个): " + ", ".join(s["industry"] for s in turnover_up[:5]))
print(f"    近期减速 ({len(turnover_dn)} 个): " + ", ".join(s["industry"] for s in turnover_dn[:5]))

# 概念领涨
top_concept = concept_stats[:3]
print(f"\n  【概念领涨 (近 3 日)】")
for s in top_concept:
    cn = GN_TO_CN.get(s["concept"], s["concept"])
    print(f"    {cn:<8} {s['ret_recent']:>+6.2f}% (5/22-6/30: {s['ret_long']:>+6.2f}%)")

# 防御 vs 进攻 板块
defense_inds = ["banking", "utilities", "social_services", "food_beverage", "household_appliances"]
offense_inds = ["electronics", "computer", "communications", "pharmaceutical_biotech", "power_equipment", "media"]

def avg_ret(inds, ret_col):
    s = [x for x in ind_stats if x["col"] in inds]
    if not s:
        return 0
    return np.mean([x[ret_col] for x in s])

print(f"\n  【防御 vs 进攻】")
print(f"    防御 (银行/公用/食饮/家电):  5/22-6/30={avg_ret(defense_inds, 'ret_long'):>+6.2f}%, 6/26-6/30={avg_ret(defense_inds, 'ret_recent'):>+6.2f}%")
print(f"    进攻 (电子/计算机/通信/医药/电力/传媒):  5/22-6/30={avg_ret(offense_inds, 'ret_long'):>+6.2f}%, 6/26-6/30={avg_ret(offense_inds, 'ret_recent'):>+6.2f}%")

# 全市场参考
print(f"\n  【全市场参考】")
print(f"    5/22-6/30 收益: 中位={fwd['ret_long'].median():+.2f}%, 均值={fwd['ret_long'].mean():+.2f}%")
print(f"    6/26-6/30 收益: 中位={fwd['ret_recent'].median():+.2f}%, 均值={fwd['ret_recent'].mean():+.2f}%")
print(f"    防御/进攻差: 5/22-6/30={avg_ret(defense_inds, 'ret_long')-avg_ret(offense_inds, 'ret_long'):+.2f}%, 6/26-6/30={avg_ret(defense_inds, 'ret_recent')-avg_ret(offense_inds, 'ret_recent'):+.2f}%")

print("\n" + "=" * 80)
print("分析完成")
print("=" * 80)

"""全指数 + 行业板块分析（直接读取缓存数据）"""

import pandas as pd
import pyarrow.dataset as ds

from analysis_v2.core.field_mapping import normalize_symbol
from analysis_v2.core.symbols import STOCK_POOL_CONFIG

# ── 1. Load index components from cache ──
# Use latest available data per index
cache_dates = [
    "data_cache/market_data/snapshot/index_components/date=2026-06-22",
    "data_cache/market_data/snapshot/index_components/date=2026-05-31",
]

all_idx = {}
for cd in cache_dates:
    dataset = ds.dataset(cd, format="parquet")
    df = dataset.to_table().to_pandas()
    for _, row in df.iterrows():
        idx = row["index_code"]
        sym = row["symbol"].upper()
        if idx not in all_idx:
            all_idx[idx] = set()
        all_idx[idx].add(sym)

# Define pool → index code mapping
POOL_TO_INDEX = {
    "HS300": ["000300.SH"],  # 沪深300
    "ZZ500": ["000905.SH"],  # 中证500
    "ZZ800": ["000906.SH"],  # 中证800
    "SZ50": ["000016.SH"],  # 上证50
    "ZZ1000": ["000852.SH"],  # 中证1000
    "CYBZ": ["399006.SZ"],  # 创业板指
    "KC50": ["000688.SH"],  # 科创50
    "GZ2000": ["399303.SZ"],  # 国证2000
    "CYBZ_ALL": ["399102.SZ"],  # 创业板综
    "ZXBZ": ["399005.SZ"],  # 中小板指
    "A": ["000002.SH", "399107.SZ"],  # 全A
}

POOL_NAMES = {
    "HS300": "沪深300",
    "ZZ500": "中证500",
    "ZZ800": "中证800",
    "SZ50": "上证50",
    "ZZ1000": "中证1000",
    "CYBZ": "创业板指",
    "KC50": "科创50",
    "GZ2000": "国证2000",
    "CYBZ_ALL": "创业板综",
    "ZXBZ": "中小板指",
    "A": "全A",
}

# Build pool memberships from cached index data
pool_members = {}
for pname, idx_codes in POOL_TO_INDEX.items():
    members = set()
    for ic in idx_codes:
        if ic in all_idx:
            members |= all_idx[ic]
    pool_members[pname] = members
    print(f"{POOL_NAMES.get(pname, pname)}: {len(members)} members")

# ── 2. Load factor data ──
df = pd.read_csv(
    "data_cache/ml_data/factors_all/2026/factors_20260626.csv", low_memory=False
)
df.columns = [c.lower() for c in df.columns]
df["instrument_norm"] = df["instrument"].apply(normalize_symbol)

# ── 3. Load industry data ──
ind_ds = ds.dataset("data_cache/market_data/meta/industry", format="parquet")
ind_df = ind_ds.to_table().to_pandas()
# Use the partition with the most data, not the latest
fetch_counts = ind_df["fetch_date"].value_counts()
print(f"Industry fetch dates: {dict(fetch_counts)}")
best_fetch = fetch_counts.idxmax()
ind_df = ind_df[ind_df["fetch_date"] == best_fetch].copy()
ind_df["symbol"] = ind_df["symbol"].str.upper()
df = df.merge(
    ind_df[["symbol", "industry_l1"]],
    left_on="instrument_norm",
    right_on="symbol",
    how="left",
)
has_ind = df["industry_l1"].notna().sum()
print(f"\nIndustry data: {has_ind} stocks matched ({best_fetch})")

# ══════════════════════════════════════════════
#  ANALYSIS
# ══════════════════════════════════════════════

print("=" * 110)
print("  A股全指数 + 行业板块分析 (2026-06-26)")
print("=" * 110)

# ── Part 1: By Index ──
available_pools = [
    (p, pool_members[p]) for p in POOL_TO_INDEX if len(pool_members[p]) >= 20
]
available_pools.sort(
    key=lambda x: STOCK_POOL_CONFIG.get(x[0].upper(), {}).get("type") == "filtered"
)
available_pools.sort(key=lambda x: -len(x[1]))

print(f"\n{'─' * 110}")
print(f"  一、按指数分组 ({len(available_pools)}个指数)")
print(f"{'─' * 110}")

header = f"{'指标':<28}"
for pname, _ in available_pools:
    desc = STOCK_POOL_CONFIG.get(pname.upper(), {}).get("desc", pname)
    header += f" {desc:<12}"
print(header)
print("─" * 110)

metrics = [
    ("数量", lambda g: f"{len(g)}"),
    ("CCI中位数", lambda g: f"{g['cci20'].median():.1f}"),
    (
        "CCI超卖%",
        lambda g: f"{100 * (g['cci20'] < -100).sum() / g['cci20'].notna().sum():.1f}%",
    ),
    (
        "CCI超买%",
        lambda g: f"{100 * (g['cci20'] > 100).sum() / g['cci20'].notna().sum():.1f}%",
    ),
    (
        "MACD多头%",
        lambda g: f"{100 * (g['macdc'] > 0).sum() / g['macdc'].notna().sum():.1f}%",
    ),
    (
        "BIAS20>0%",
        lambda g: f"{100 * (g['bias20'] > 0).sum() / g['bias20'].notna().sum():.1f}%",
    ),
    ("ROC20中位数", lambda g: f"{g['roc20'].median():.2f}"),
    (
        "ROC20<0占比",
        lambda g: f"{100 * (g['roc20'] < 0).sum() / g['roc20'].notna().sum():.1f}%",
    ),
    (
        "PE中位数",
        lambda g: (
            f"{(1.0 / g['earnings_to_price_ratio'].dropna()[g['earnings_to_price_ratio'].dropna() > 0]).median():.1f}"
        ),
    ),
    (
        "PB中位数",
        lambda g: (
            f"{(1.0 / g['book_to_price_ratio'].dropna()[g['book_to_price_ratio'].dropna() > 0]).median():.2f}"
        ),
    ),
    ("市值中位数", lambda g: f"{g['market_cap'].median() / 1e8:.0f}亿"),
]

for mname, mfunc in metrics:
    line = f"  {mname:<26}"
    for pname, pm in available_pools:
        gdf = df[df["instrument_norm"].isin(pm)]
        try:
            line += f" {mfunc(gdf):>12}"
        except:
            line += f" {'N/A':>12}"
    print(line)

# Index top/bottom stocks
print(f"\n{'─' * 110}")
print("  各指数最强/最弱3只 (ROC20)")
print(f"{'─' * 110}")

for pname, pm in available_pools[:6]:
    gdf = df[df["instrument_norm"].isin(pm)]
    desc = STOCK_POOL_CONFIG.get(pname.upper(), {}).get("desc", pname)
    strong = gdf.nlargest(3, "roc20")
    weak = gdf.nsmallest(3, "roc20")
    print(f"\n{desc} ({len(gdf)}只):")
    top_str = " | ".join(
        f"{r['instrument'][-6:]}({r['roc20']:+.0f}%)" for _, r in strong.iterrows()
    )
    bot_str = " | ".join(
        f"{r['instrument'][-6:]}({r['roc20']:+.0f}%)" for _, r in weak.iterrows()
    )
    print(f"  TOP:  {top_str}")
    print(f"  BOT:  {bot_str}")

# ── Part 2: By Industry ──
print(f"\n\n{'=' * 110}")
print(
    f"  二、按申万一级行业 (有数据: {has_ind}只, {df['industry_l1'].nunique()}个行业)"
)
print("=" * 110)

ind_groups = df[df["industry_l1"].notna()].groupby("industry_l1")
ind_stats = []
for ind, gdf in ind_groups:
    if len(gdf) < 3:
        continue
    ind_stats.append(
        {
            "industry": ind,
            "count": len(gdf),
            "roc_median": gdf["roc20"].median(),
            "roc_mean": gdf["roc20"].mean(),
            "cci_median": gdf["cci20"].median(),
            "cci_oversold": 100
            * (gdf["cci20"] < -100).sum()
            / gdf["cci20"].notna().sum(),
            "macd_bull": 100 * (gdf["macdc"] > 0).sum() / gdf["macdc"].notna().sum(),
            "bias_pos": 100 * (gdf["bias20"] > 0).sum() / gdf["bias20"].notna().sum(),
            "mc_median": gdf["market_cap"].median() / 1e8,
        }
    )

ind_df = pd.DataFrame(ind_stats).sort_values("roc_median", ascending=False)

print(
    f"\n{'排名':>4} {'行业':<16} {'数量':>5} {'ROC20中位':>10} {'均值':>8} {'CCI中位':>8} {'超卖%':>7} {'MACD多%':>8} {'BIAS>0%':>8} {'市值中位':>9}"
)
print("─" * 95)
for i, (_, row) in enumerate(ind_df.iterrows()):
    print(
        f"{i + 1:>4} {row['industry']:<16} {row['count']:>5} {row['roc_median']:>10.2f} {row['roc_mean']:>8.2f} {row['cci_median']:>8.1f} {row['cci_oversold']:>6.1f}% {row['macd_bull']:>7.1f}% {row['bias_pos']:>7.1f}% {row['mc_median']:>8.1f}亿"
    )

# ── Part 3: Summary ──
print(f"\n{'=' * 110}")
print("  三、综合结论")
print("=" * 110)

# Generate summary
idx_summary = []
for pname, pm in available_pools:
    gdf = df[df["instrument_norm"].isin(pm)]
    desc = STOCK_POOL_CONFIG.get(pname.upper(), {}).get("desc", pname)
    roc = gdf["roc20"].median()
    macd_pct = 100 * (gdf["macdc"] > 0).sum() / gdf["macdc"].notna().sum()
    os_pct = 100 * (gdf["cci20"] < -100).sum() / gdf["cci20"].notna().sum()
    idx_summary.append((desc, len(gdf), roc, macd_pct, os_pct))

print("\n📊 指数概览:")
print(f"{'指数':<12} {'数量':>6} {'ROC20中位':>10} {'MACD多%':>8} {'超卖%':>7}")
for desc, n, roc, macd, os_pct in idx_summary:
    arrow = "🟢" if roc > 0 else ("🟡" if roc > -5 else "🔴")
    print(f"{arrow} {desc:<10} {n:>6} {roc:>10.2f} {macd:>7.1f}% {os_pct:>6.1f}%")

top3 = ind_df.head(3)
bot3 = ind_df.tail(3)
top3_str = " | ".join(
    f"{r['industry']}(ROC20={r['roc_median']:.1f})" for _, r in top3.iterrows()
)
bot3_str = " | ".join(
    f"{r['industry']}(ROC20={r['roc_median']:.1f})" for _, r in bot3.iterrows()
)
print(f"\n🏭 行业最强3: {top3_str}")
print(f"🏭 行业最弱3: {bot3_str}")

# Cross-index pattern analysis
print("\n📌 跨指数模式:")
large_pools = ["SZ50", "HS300", "ZZ800", "ZZ500"]
small_pools = ["GZ2000", "CYBZ_ALL", "ZZ1000"]
print("  大盘指数 (SZ50/HS300/ZZ800/ZZ500):")
for pname in large_pools:
    if pname in pool_members and len(pool_members[pname]) > 0:
        gdf = df[df["instrument_norm"].isin(pool_members[pname])]
        desc = POOL_NAMES.get(pname, pname)
        print(
            f"    {desc:<10} ROC20={gdf['roc20'].median():>7.2f}  MACD多头={100 * (gdf['macdc'] > 0).sum() / gdf['macdc'].notna().sum():>5.1f}%  超卖={100 * (gdf['cci20'] < -100).sum() / gdf['cci20'].notna().sum():>5.1f}%"
        )
print("  小盘指数 (GZ2000/创业板综/ZZ1000):")
for pname in small_pools:
    if pname in pool_members and len(pool_members[pname]) > 0:
        gdf = df[df["instrument_norm"].isin(pool_members[pname])]
        desc = POOL_NAMES.get(pname, pname)
        print(
            f"    {desc:<10} ROC20={gdf['roc20'].median():>7.2f}  MACD多头={100 * (gdf['macdc'] > 0).sum() / gdf['macdc'].notna().sum():>5.1f}%  超卖={100 * (gdf['cci20'] < -100).sum() / gdf['cci20'].notna().sum():>5.1f}%"
        )
print("  科创50:  0 members in factor data (科创板688开头股票未包含)")

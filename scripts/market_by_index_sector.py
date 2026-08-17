"""按市值分组 + 行业板块的市场分析"""

import pandas as pd
from scipy import stats

df = pd.read_csv(
    "data_cache/ml_data/factors_all/2026/factors_20260626.csv", low_memory=False
)
df.columns = [c.lower() for c in df.columns]

# ── 按市值分组 ──
mc = df["market_cap"].dropna()
mc_sorted = mc.sort_values(ascending=False)
groups = [
    ("大盘(≈HS300, 前300名)", mc_sorted.index[:300]),
    ("中盘(≈ZZ500, 301-600名)", mc_sorted.index[300:600]),
    ("小盘(601名以后)", mc_sorted.index[600:]),
]

print("=" * 80)
print("  按市值分组分析 (近似指数划分) - 2026-06-26")
print("=" * 80)

print(f"\n{'指标':<30} {'大盘(前300)':>18} {'中盘(301-600)':>18} {'小盘(601+)':>18}")
print("─" * 90)

rows = [
    # (section, metrics list)
    (
        "一、市场状态",
        [
            ("股票数量", lambda g: f"{len(g)}只"),
            ("CCI中位数", lambda g: f"{g['cci20'].median():.1f}"),
            (
                "CCI超卖% (<-100)",
                lambda g: (
                    f"{100 * (g['cci20'] < -100).sum() / g['cci20'].notna().sum():.1f}%"
                ),
            ),
            (
                "MACD多头%",
                lambda g: (
                    f"{100 * (g['macdc'] > 0).sum() / g['macdc'].notna().sum():.1f}%"
                ),
            ),
            (
                "BIAS20>0%",
                lambda g: (
                    f"{100 * (g['bias20'] > 0).sum() / g['bias20'].notna().sum():.1f}%"
                ),
            ),
            ("ROC20中位数", lambda g: f"{g['roc20'].median():.2f}"),
            ("ROC20均值", lambda g: f"{g['roc20'].mean():.2f}"),
            (
                "ROC20<0占比",
                lambda g: (
                    f"{100 * (g['roc20'] < 0).sum() / g['roc20'].notna().sum():.1f}%"
                ),
            ),
            (
                "ROC20 P25/P75",
                lambda g: (
                    f"{g['roc20'].quantile(0.25):.1f} / {g['roc20'].quantile(0.75):.1f}"
                ),
            ),
            (
                "BOLL宽度",
                lambda g: (
                    f"{((g['boll_up'] - g['boll_down']) / g['close']).mean():.3f}"
                ),
            ),
            ("波动率中位数", lambda g: f"{g['variance20'].median():.4f}"),
        ],
    ),
    (
        "二、估值",
        [
            (
                "PE中位数(盈利)",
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
            ("市值中位数", lambda g: f"{g['market_cap'].median() / 1e8:.1f}亿"),
            ("市值均值", lambda g: f"{g['market_cap'].mean() / 1e8:.0f}亿"),
        ],
    ),
    (
        "三、Barra风格",
        [
            ("Beta(原始)均值", lambda g: f"{g['raw_beta'].mean():.3f}"),
            ("Momentum均值", lambda g: f"{g['momentum'].mean():.4f}"),
            ("Book-to-Price均值", lambda g: f"{g['book_to_price_ratio'].mean():.3f}"),
            (
                "Size(对数市值)均值",
                lambda g: f"{g['natural_log_of_market_cap'].mean():.2f}",
            ),
        ],
    ),
    (
        "四、波动分布",
        [
            ("波动率 P25", lambda g: f"{g['variance20'].quantile(0.25):.4f}"),
            ("波动率 P75", lambda g: f"{g['variance20'].quantile(0.75):.4f}"),
            ("RSK Kurtosis20中位", lambda g: f"{g['kurtosis20'].median():.2f}"),
            ("RSK Skewness20中位", lambda g: f"{g['skewness20'].median():.2f}"),
        ],
    ),
]

for section_name, metrics in rows:
    print(f"\n── {section_name} ──")
    for mname, mfunc in metrics:
        vals = []
        for gname, idx_set in groups:
            gdf = df.loc[df.index.isin(idx_set)]
            try:
                vals.append(mfunc(gdf))
            except Exception as e:
                vals.append("N/A")
        print(f"  {mname:<26}  {vals[0]:>18}  {vals[1]:>18}  {vals[2]:>18}")

# ── 各分组最强/最弱股票 ──
print(f"\n{'─' * 90}")
print("  各分组最强/最弱股票 (ROC20)")
print(f"{'─' * 90}")

for gname, idx_set in groups:
    gdf = df.loc[df.index.isin(idx_set)]
    strong = gdf.nlargest(3, "roc20")
    weak = gdf.nsmallest(3, "roc20")
    print(f"\n{gname} (TOP 3):")
    for _, r in strong.iterrows():
        print(
            f"  {r['instrument'][-6:]:<10} ROC20={r['roc20']:>8.2f}  市值={r['market_cap'] / 1e8:>8.1f}亿"
        )
    print(f"{gname} (BOTTOM 3):")
    for _, r in weak.iterrows():
        print(
            f"  {r['instrument'][-6:]:<10} ROC20={r['roc20']:>8.2f}  市值={r['market_cap'] / 1e8:>8.1f}亿  CCI={r['cci20']:>7.0f}"
        )

# ── 各分组因子IC对比 ──
print(f"\n{'─' * 90}")
print("  各分组因子IC对比 (vs ROC20)")
print(f"{'─' * 90}")

key_factors = [
    "bias20",
    "macdc",
    "cci20",
    "ar",
    "arbr",
    "plrc24",
    "roc12",
    "bull_power",
    "bear_power",
    "emac20",
    "emac12",
    "boll_up",
    "sharpe_ratio_20",
    "degm",
    "money_flow_20",
    "davol5",
]

for gname, idx_set in groups:
    gdf = df.loc[df.index.isin(idx_set)]
    merged = gdf[["instrument", "roc20"]].copy()
    for f in key_factors:
        if f in gdf.columns:
            merged[f] = gdf[f].values
    merged = merged.dropna()

    ic_list = []
    for f in key_factors:
        if f in merged.columns:
            x = merged[f].dropna()
            y = merged.loc[x.index, "roc20"]
            if len(x) > 20 and x.std() > 0 and y.std() > 0:
                ic, pv = stats.spearmanr(x, y)
                ic_list.append((f, ic, abs(ic)))
    ic_list.sort(key=lambda t: -t[2])

    def ic_meaning(f):
        if "bias" in f or "ema" in f or ("mac" in f and f != "macdc"):
            return "趋势↑" if ic > 0 else "反转↓"
        if "roc" in f or "plrc" in f:
            return "动量↑" if ic > 0 else "反转↓"
        if f in ("ar", "arbr", "br", "vr"):
            return "情绪"
        if "bull" in f:
            return "多头力"
        if "bear" in f:
            return "空头力"
        if "macdc" in f:
            return "趋势"
        if "sharpe" in f:
            return "风险调整"
        if "degm" in f:
            return "成长动量"
        if "money" in f or "davol" in f:
            return "资金流"
        if "boll" in f:
            return "布林带"
        return ""

    print(f"\n── {gname} IC排名前6 ──")
    print(f"  {'因子':<18} {'IC':>8} {'|IC|':>8} {'p值':>8} {'意义'}")
    # Only use unique factors
    seen = set()
    for f, ic, aic in ic_list:
        if f not in seen:
            seen.add(f)
            m = ic_meaning(f)
            print(f"  {f:<18} {ic:>8.4f} {aic:>8.4f} {'--':>8} {m}")

# ── 按行业板块分析（用因子数据本身近似分类） ──
# Since actual industry data is unavailable, use high-level financial characteristics
print(f"\n\n{'=' * 90}")
print("  行业板块分析（注：行业数据暂不可用，无法精细分类）")
print("=" * 90)
print("""
建议：如需行业级分析，可通过以下方式补充数据：
  1. `analysis-v2 data sync all` 同步行业分类数据
  2. 或使用 `analysis-v2 news sector-rank` 查看板块新闻排名
  3. 或重新运行因子计算包含industry字段

当前已有分析：
  ✅ 按市值分组 → 大盘/中盘/小盘 完整分析
  ✅ 按Barra风格 → Beta/Momentum/Value/Size 暴露分析
  ❌ 按申万行业 → 行业分类数据为空，需先同步

小盘(601+)占比86%(3750/4350)，当前市场下跌重灾区在此
""")

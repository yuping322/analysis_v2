"""验证主题结构改进的效果

1. 当前概念主题的股票池规模分布
2. 多主题归属的股票数量
3. 去掉行业主题后对验证的影响
4. 估算如果补全概念主题会改变多少判断量
"""

import duckdb
import numpy as np

from analysis_v2.attribution.judgment_log import JudgmentLog
from analysis_v2.core.theme_config import ThemeRegistry

print("=" * 72)
print("  主题结构分析 — 概念主题规模 / 多主题 / 去行业")
print("=" * 72)

reg = ThemeRegistry()

# ── 1. 主题规模分布 ──
print(f"\n{'─' * 60}")
print("1. 主题规模分布")
print(f"{'─' * 60}")

all_themes = reg.list_themes()
concept = sorted([t for t in all_themes if not t.startswith("行业_")])
industry = sorted([t for t in all_themes if t.startswith("行业_")])

concept_sizes = [(t, len(reg.get_basket(t))) for t in concept]
industry_sizes = [(t, len(reg.get_basket(t))) for t in industry]

print(f"  总数: {len(all_themes)} (概念={len(concept)}, 行业={len(industry)})")
print("\n  概念主题规模:")
for t, s in sorted(concept_sizes, key=lambda x: -x[1]):
    bar = "█" * max(1, s // 2)
    print(f"    {t:<20s} {s:>3d} stocks {bar}")

print("\n  行业主题规模 (前15):")
for t, s in sorted(industry_sizes, key=lambda x: -x[1])[:15]:
    bar = "█" * max(1, s // 10)
    print(f"    {t:<20s} {s:>3d} stocks {bar}")

# ── 2. 多主题归属 ──
print(f"\n{'─' * 60}")
print("2. 多主题归属分析")
print(f"{'─' * 60}")

# 检查symbol_to_themes
symbol_themes = {}
for t in all_themes:
    for s in reg.get_basket(t):
        s_lower = s.lower()
        if s_lower not in symbol_themes:
            symbol_themes[s_lower] = []
        symbol_themes[s_lower].append(t)

theme_counts = [len(v) for v in symbol_themes.values()]
multi = [(s, v) for s, v in symbol_themes.items() if len(v) >= 2]
triple = [(s, v) for s, v in symbol_themes.items() if len(v) >= 3]

print(f"  独立股票: {len(symbol_themes)}")
print(f"  仅属1个主题: {(np.array(theme_counts) == 1).sum()}")
print(f"  属2个主题: {(np.array(theme_counts) == 2).sum()}")
print(f"  属3+个主题: {(np.array(theme_counts) >= 3).sum()}")
print(f"  平均归属: {np.mean(theme_counts):.2f}")

if multi:
    print("\n  多主题股票样例 (前10):")
    for sym, themes in sorted(multi, key=lambda x: -len(x[1]))[:10]:
        print(f"    {sym:<12s} → {', '.join(themes)}")

# 概念主题内的多主题归属
concept_symbols = set()
for t in concept:
    for s in reg.get_basket(t):
        concept_symbols.add(s.lower())

concept_only_themes = {s: symbol_themes[s] for s in concept_symbols}
multi_concept = sum(1 for v in concept_only_themes.values() if len(v) >= 2)
print(f"\n  概念主题内股票: {len(concept_symbols)}")
print(f"  其中多主题: {multi_concept}")

# ── 3. 去掉行业主题后对验证的影响 ──
print(f"\n{'─' * 60}")
print("3. 去行业主题的影响")
print(f"{'─' * 60}")

# 查看现有 judgments 中来自行业主题的比例
log = JudgmentLog()
try:
    j = log._conn.execute(
        "SELECT theme, COUNT(*) as n FROM judgments GROUP BY theme ORDER BY n DESC"
    ).fetchdf()
    total_judgments = len(j)
    industry_judgments = (
        j[j["theme"].str.startswith("行业_", na=False)]["n"].sum() if not j.empty else 0
    )
    concept_judgments = (
        j[~j["theme"].str.startswith("行业_", na=False)]["n"].sum()
        if not j.empty
        else 0
    )

    print(f"  总判断数: {j['n'].sum() if not j.empty else 0}")
    print(
        f"  来自行业主题: {industry_judgments} (占比: {industry_judgments / (j['n'].sum()) * 100:.0f}%)"
        if j["n"].sum() > 0
        else "  无数据"
    )
    print(
        f"  来自概念主题: {concept_judgments} (占比: {concept_judgments / (j['n'].sum()) * 100:.0f}%)"
        if j["n"].sum() > 0
        else ""
    )

    # Top 10 主题
    print("\n  Top 10 主题 (按判断数):")
    for _, r in j.head(10).iterrows():
        marker = " [CONCEPT]" if not r["theme"].startswith("行业_") else ""
        print(f"    {r['theme']:<20s} {int(r['n']):>4d}{marker}")
except Exception as e:
    print(f"  读取 judgments 失败: {e}")

# ── 4. 估算概念主题补全后的效果 ──
print(f"\n{'─' * 60}")
print("4. 概念主题补全估算")
print(f"{'─' * 60}")

# 获取所有 A 股
try:
    stock_pool = duckdb.sql("""
        SELECT DISTINCT LOWER(symbol) as symbol
        FROM read_parquet('data_cache/market_data/daily/stock_daily/*/*.parquet')
        WHERE date >= '2025-01-01'
    """).fetchdf()
    all_symbols = set(stock_pool["symbol"].tolist())

    # 当前覆盖
    current_covered = set()
    for t in concept:
        for s in reg.get_basket(t):
            current_covered.add(s.lower())

    # 行业主题总数规模
    industry_covered = set()
    for t in industry:
        for s in reg.get_basket(t):
            industry_covered.add(s.lower())

    uncovered = all_symbols - current_covered - industry_covered

    print(f"  A股总数: {len(all_symbols)}")
    print(
        f"  被概念主题覆盖: {len(current_covered)} ({len(current_covered) / len(all_symbols) * 100:.1f}%)"
    )
    print(
        f"  被行业主题覆盖: {len(industry_covered)} ({len(industry_covered) / len(all_symbols) * 100:.1f}%)"
    )
    print(
        f"  未被覆盖: {len(uncovered)} ({len(uncovered) / len(all_symbols) * 100:.1f}%)"
    )

    # 概念主题内平均每主题股票数 vs 如果把行业股票按合理方式分配
    avg_concept_size = np.mean([s for _, s in concept_sizes]) if concept_sizes else 0
    print(f"\n  概念主题平均规模: {avg_concept_size:.0f} 只")
    print(
        f"  如果补全到每主题30只: +{sum(max(0, 30 - s) for _, s in concept_sizes)} 只"
    )
    print(
        f"  如果补全到每主题50只: +{sum(max(0, 50 - s) for _, s in concept_sizes)} 只"
    )

except Exception as e:
    print(f"  估算失败: {e}")

# ── 5. 验证信号覆盖差异 ──
print(f"\n{'─' * 60}")
print("5. 信号覆盖对比")
print(f"{'─' * 60}")

for jd in ["2025-12-31", "2026-03-31"]:
    year = jd[:4]
    raw_path = f"data_cache/factors/{year}/{jd}/factors_raw_daily.parquet"

    try:
        raw_df = duckdb.sql(
            f"SELECT symbol FROM read_parquet('{raw_path}') WHERE symbol IS NOT NULL"
        ).fetchdf()
        raw_df["symbol"] = raw_df["symbol"].str.lower()
        all_stocks = set(raw_df["symbol"].tolist())

        # 概念主题内股票
        concept_stocks = set()
        for t in concept:
            for s in reg.get_basket(t):
                concept_stocks.add(s.lower())

        # 行业主题内股票
        industry_stocks = set()
        for t in industry:
            for s in reg.get_basket(t):
                industry_stocks.add(s.lower())

        in_concept = all_stocks & concept_stocks
        only_industry = all_stocks & industry_stocks - concept_stocks
        uncovered = all_stocks - concept_stocks - industry_stocks

        print(f"\n  {jd}:")
        print(f"    全市场: {len(all_stocks)}")
        print(f"    概念主题内: {len(in_concept)}")
        print(f"    仅行业主题内: {len(only_industry)}")
        print(f"    无主题覆盖: {len(uncovered)}")

    except Exception as e:
        print(f"\n  {jd}: ⚠️ {e}")

print(f"\n{'=' * 72}")
print("  完成")
print(f"{'=' * 72}")

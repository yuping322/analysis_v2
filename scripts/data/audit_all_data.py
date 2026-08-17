"""全面的数据层审计脚本

扫描 data_cache/market_data/daily/ 下所有表，统计：
- 日期范围、分区数
- 列完整性（NaN%）
- 符号格式一致性
- 各表健康度评分
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"

SCHEMA_TABLES = [
    "stock_daily",
    "stock_valuation",
    "index_daily",
    "index_valuation",
    "adj_factor",
    "stock_minute",
    "stock_weekly",
    "stock_monthly",
    "index_weekly",
    "index_monthly",
    "index_weight",
    "money_flow",
    "north_money",
    "north_holdings",
    "margin_trading",
    "limit_data",
    "limit_up_pool",
    "limit_down_pool",
    "block_trade",
    "block_deal_summary",
    "dragon_tiger",
    "dragon_tiger_detail",
    "bond_yield",
    "shibor_rate",
    "gold_price",
    "crude_oil",
    "currency_exchange_rate",
    "commodity_futures_daily",
    "cpi_data",
    "ppi_data",
    "pmi_index",
    "gdp_data",
    "foreign_trade",
    "m2_supply",
    "social_financing",
    "etf_hist",
    "fund_nav",
    "fund_portfolio",
    "industry_daily",
    "market_spot",
    "daily_basic",
    "stk_limit_price",
    "ah_premium",
    "macro_indicator",
    "industry_news_sentiment",
    "concept_sentiment",
]


def get_table_stats(table_dir: str) -> dict | None:
    dpath = os.path.join(DATA_DIR, table_dir)
    if not os.path.isdir(dpath):
        return None

    # List all entries
    entries = sorted(os.listdir(dpath))
    partitions = sorted(
        [
            p
            for p in entries
            if not p.startswith(".") and os.path.isdir(os.path.join(dpath, p))
        ]
    )
    flat_files = sorted(
        [
            p
            for p in entries
            if not p.startswith(".")
            and p.endswith(".parquet")
            and os.path.isfile(os.path.join(dpath, p))
        ]
    )

    first_date = last_date = None
    total_rows = 0
    col_stats: dict[str, dict] = {}
    symbol_formats: set = set()
    source_values: set = set()
    schemas_seen: set = set()

    # Sample up to 60 partitions: first 50 + last 10
    sample_set = set(partitions[:50])
    if len(partitions) > 50:
        sample_set.update(partitions[-10:])
    sample_partitions = sorted(sample_set)

    for p in sample_partitions:
        ppath = os.path.join(dpath, p)
        if not os.path.isdir(ppath):
            continue
        parquet_files = sorted([f for f in os.listdir(ppath) if f.endswith(".parquet")])
        if not parquet_files:
            continue

        date_str = p.replace("date=", "") if p.startswith("date=") else p
        if first_date is None:
            first_date = date_str
        last_date = date_str

        df = pd.read_parquet(os.path.join(ppath, parquet_files[0]))
        total_rows += len(df)

        # Track column stats
        for col in df.columns:
            nulls = df[col].isna().sum()
            nan_pct = nulls / max(len(df), 1) * 100
            if col not in col_stats:
                col_stats[col] = {
                    "dtype": str(df[col].dtype),
                    "nan_pct": nan_pct,
                    "total_nulls": int(nulls),
                }
            else:
                col_stats[col]["nan_pct"] = max(col_stats[col]["nan_pct"], nan_pct)
                col_stats[col]["total_nulls"] += int(nulls)

        # Symbol format samples
        for c in ["symbol", "index_code", "etf_code", "fund_code"]:
            if c in df.columns:
                samples = df[c].dropna().unique().tolist()[:10]
                for s in samples:
                    symbol_formats.add(str(s))

        if "_source" in df.columns:
            vals = df["_source"].dropna().unique().tolist()
            for v in vals:
                source_values.add(str(v))

    # Determine symbol format issues
    sym_issues = set()
    for fmt in symbol_formats:
        if fmt == "":
            sym_issues.add("EMPTY")
        elif fmt == "nan" or fmt == "<NA>":
            sym_issues.add("NULL")
        elif isinstance(fmt, str):
            if ".sh" in fmt.lower() and "sh" not in fmt:
                sym_issues.add("LOWERCASE_SUFFIX")
            elif fmt.startswith("sh") or fmt.startswith("sz"):
                sym_issues.add("PREFIXED")
            elif "." not in fmt and fmt.isdigit():
                sym_issues.add("NO_SUFFIX")
            elif fmt.upper() == fmt and "." in fmt:
                sym_issues.add("UPPERCASE")

    serious_nan = {}
    for col, s in col_stats.items():
        if s["nan_pct"] > 80 and col != "_source":
            serious_nan[col] = round(s["nan_pct"], 1)

    health = 100
    if serious_nan:
        health -= min(len(serious_nan) * 8, 40)
    if sym_issues:
        health -= min(len(sym_issues) * 10, 30)
    if total_rows == 0:
        health = 10
    if last_date:
        try:
            dt = datetime.strptime(last_date[:10], "%Y-%m-%d")
            days = (datetime.now() - dt).days
            if days > 30:
                health -= 15
            elif days > 7:
                health -= 5
        except ValueError:
            pass
    if not source_values:
        health -= 5
    health = max(0, min(100, health))

    return {
        "table": table_dir,
        "partitions": len(partitions),
        "first_date": first_date,
        "last_date": last_date,
        "rows_sampled": total_rows,
        "n_columns": len(col_stats),
        "columns": {k: v for k, v in sorted(col_stats.items())},
        "symbol_samples": sorted(symbol_formats)[:10],
        "symbol_issues": sorted(sym_issues),
        "source_values": sorted(source_values),
        "serious_nan": serious_nan,
        "health": health,
    }


def main():
    print("=" * 70)
    print("  📊 全面数据层审计报告")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  数据目录: {DATA_DIR}")
    print("=" * 70)

    results = {}
    missing = []

    for t in SCHEMA_TABLES:
        r = get_table_stats(t)
        if r is None:
            missing.append(t)
        else:
            results[t] = r

    # Print by health score
    sorted_tables = sorted(results.items(), key=lambda x: x[1]["health"])

    for table, r in sorted_tables:
        h = r["health"]
        icon = "✅" if h >= 80 else "⚠️" if h >= 50 else "❌"
        issues = []
        if r.get("symbol_issues"):
            issues.append(f"符号({','.join(r['symbol_issues'])})")
        if r.get("serious_nan"):
            issues.append(f"NaN列({len(r['serious_nan'])})")
        if r.get("last_date") and r["last_date"]:
            try:
                dt = datetime.strptime(r["last_date"][:10], "%Y-%m-%d")
                days = (datetime.now() - dt).days
                if days > 7:
                    issues.append(f"过期{days}d")
            except ValueError:
                pass
        extra = f" [{', '.join(issues)}]" if issues else ""
        date_range = f"{r['first_date'][:10] if r['first_date'] else '?'} → {r['last_date'][:10] if r['last_date'] else '?'}"
        print(
            f"  {icon} {table:30s} {r['health']:3d}/100  {date_range:25s} {r['partitions']:5d}分区{r['rows_sampled']:6d}行{extra}"
        )

    # Missing tables
    if missing:
        print(f"\n  ❌ 缺失表 ({len(missing)}):")
        for t in missing:
            print(f"     - {t}")

    # Detailed symbol issues
    print(f"\n{'=' * 70}")
    print("  🔤 符号格式详细分析")
    print("=" * 70)
    for table, r in sorted_tables:
        if r.get("symbol_issues"):
            print(f"  ⚠ {table:30s} issues={r['symbol_issues']}")
            print(f"     samples={r['symbol_samples'][:5]}")

    # Detailed NaN columns
    print(f"\n{'=' * 70}")
    print("  📈 高 NaN 列 (>80%)")
    print("=" * 70)
    for table, r in sorted_tables:
        if r.get("serious_nan"):
            for col, pct in sorted(r["serious_nan"].items()):
                dtype = r["columns"][col]["dtype"]
                print(f"  ⚠ {table:30s} {col:30s} {pct:5.1f}%  NaN  dtype={dtype}")

    # Summary
    print(f"\n{'=' * 70}")
    print("  📋 总结")
    healths = [r["health"] for r in results.values()]
    avg = sum(healths) / max(len(healths), 1) if healths else 0
    print(f"  平均健康分: {avg:.1f}/100")
    print(f"  表总数: {len(results)}")
    print(f"  缺失表: {len(missing)}")
    print(
        f"  符号问题: {sum(1 for r in results.values() if r.get('symbol_issues'))} 张表"
    )
    print(f"  高NaN列: {sum(1 for r in results.values() if r.get('serious_nan'))} 张表")
    print(
        f"  数据过期(>7d): {sum(1 for r in results.values() if r.get('last_date') and (lambda d: (datetime.now() - datetime.strptime(d[:10], '%Y-%m-%d')).days > 7)(r['last_date']))} 张表"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()

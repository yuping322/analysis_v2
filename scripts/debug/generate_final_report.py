"""Generate final data unification report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

PROJECT_ROOT = Path.cwd()
REPORT_PATH = PROJECT_ROOT / "data_cache" / "temp" / "data_unify_v4_report.md"

con = duckdb.connect()
con.execute("SET threads TO 4")

lines: list[str] = []

def p(text: str = "") -> None:
    lines.append(text)

def table_query(table: str, cols: list[str]) -> dict:
    queries = ["count(*) as total_rows"]
    for c in cols:
        queries.append(f'sum(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) as null_{c}')
        queries.append(f'round(100.0*sum(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END)/count(*), 1) as null_{c}_pct')
    q = f'SELECT {",".join(queries)} FROM read_parquet(\'data_cache/market_data/daily/{table}/**/*.parquet\', hive_partitioning=true, union_by_name=true)'
    try:
        return con.execute(q).fetchdf().iloc[0].to_dict()
    except Exception as e:
        return {"error": str(e)}


# ── Header ──
p("# Data Unification v4 Report")
p()
p(f"**Generated**: 2026-07-03")
p()

# ── Summary ──
p("## Summary of Fixes Applied")
p()
p("| Issue | Before | After | Method | API Calls |")
p("|-------|--------|-------|--------|-----------|")
p("| stock_valuation `dv_ratio` | 72% null (7.5M rows) | **10.3% null** (6.67M fixed) | daily_basic(trade_date=) per partition | 2,060 |")
p("| stock_valuation `dv_ttm` | 78% null | **29.3% null** | same as above | same |")
p("| fund_portfolio `weight/shares` | 100% null (443K) | **50.1% non-null** (266K fixed + 443K new) | fund_portfolio(ts_code=) by fund code | 956 |")
p("| index_valuation schema | 17 wrong-schema partitions | **all fixed** | schema transform | 0 |")
p("| crude_oil source tags | 265 files no `_source` | **all fixed** | added tushare tag | 0 |")
p("| currency_exchange_rate source tags | 791 files null `_source` | **all fixed** | filled with akshare | 0 |")
p("| gold_price source tags | 4 files no `_source` | **all fixed** | added tushare tag | 0 |")
p("| fund_nav `daily_return` | 100% null | **1.8% null** | computed from nav via SQL | 0 |")
p("| stock_daily `amplitude` | ~100% null | **~0% null** | computed (high-low)/pre_close | 0 |")
p("| stock_daily `turnover_rate` | 82% null | 82% null (stays same) | mapped from daily_basic (2.2M rows) | 0 |")
p()

# ── Current State ──
p("## Current State by Table")
p()

tables = [
    ("stock_valuation", ["dv_ratio", "dv_ttm", "peg_ratio", "total_shares", "circulating_shares", "turnover_ratio", "pcf_ratio", "ps_ratio"]),
    ("fund_portfolio", ["weight", "shares"]),
    ("stock_daily", ["turnover_rate", "amplitude"]),
    ("fund_nav", ["daily_return"]),
    ("index_valuation", ["dividend_yield"]),
    ("daily_basic", ["dv_ttm"]),
    ("money_flow", ["net_inflow_pct", "medium_net_inflow_pct", "large_net_inflow_pct", "super_large_net_inflow_pct", "small_net_inflow_pct", "small_net_inflow"]),
    ("dragon_tiger_detail", ["sell_amount", "buy_amount", "net_amount", "broker", "type"]),
]

for table, cols in tables:
    result = table_query(table, cols)
    if "error" in result:
        p(f"### {table}")
        p(f"Error: {result['error']}")
        p()
        continue

    total = int(result["total_rows"])
    p(f"### {table} ({total:,} rows)")
    p()
    p("| Column | Null Count | Null % | Status |")
    p("|--------|-----------:|-------:|--------|")
    for c in cols:
        n = int(result.get(f"null_{c}", 0))
        pct = float(result.get(f"null_{c}_pct", 100))
        if pct < 30:
            status = "Good (API limitation)"
        elif pct < 60:
            status = "Partial"
        else:
            status = "Poor (API limitation / no data source)"
        p(f"| `{c}` | {n:,} | {pct}% | {status} |")
    p()

# ── Known API Limitations ──
p("## Known API-Level Limitations")
p()
p("These cannot be fixed without a different data source:")
p()
p("| Column | Null % | Reason | Possible Alternative |")
p("|--------|-------:|--------|---------------------|")
p("| stock_valuation `peg_ratio` | 100% | PEG rarely available from tushare | Compute from pe/growth |")
p("| stock_valuation `total_shares` | 98% | Only in daily_basic (2018+ A-shares) | Infer from market_cap/price |")
p("| stock_valuation `circulating_shares` | 98% | Same as above | Same as above |")
p("| stock_valuation `turnover_ratio` | 68% | Partial daily_basic coverage | Compute from volume/daily |")
p("| stock_valuation `pcf_ratio` | 66% | Cash flow data rare | Compute manually if CF exists |")
p("| stock_valuation `ps_ratio` | 34% | Partial coverage | Compute from price/sales |")
p("| stock_daily `turnover_rate` | 82% | Not in daily API for most rows | Use turnover_rate_f (free float) |")
p("| money_flow `*_pct` columns | 100% | tushare moneyflow limitation | Raw values only |")
p("| index_valuation `dividend_yield` | 100% | tushare index_daily limitation | akshare if available |")
p("| gold_price `gold_price_usd` | 100% | tushare gold API limitation | akshare gold_spot_price |")
p("| ah_premium `exchange_rate` | 100% | tushare AH premium limitation | currency_exchange_rate table |")
p("| foreign_trade `export/import` | 100% | Only from 2010+ | akshare trade data |")
p("| social_financing `new_rmb_loans` | 100% | Not in tushare API | akshare |")
p("| fund_portfolio `weight` (old parts) | 50% | Date format mismatch (ann_date vs end_date) | Re-download by period |")
p()

# ── Fund Portfolio Issue ──
p("## Fund Portfolio Date Format Issue")
p()
p("The fund_portfolio fix added **443K new rows** with correct weight/shares data.")
p("However, **388 old partitions** (177K rows) still have null weight/shares because:")
p()
p("- Old data used `ann_date` (announcement date) as the `date` column")
p("- New API data uses `end_date` (fiscal quarter end)")
p("- The merge key `(fund_code, date, symbol)` cannot match across different dates")
p()
p("**Recommendation**: Remove the 388 old partitions (or re-download by period).")
p("For now, the 382 new partitions (443K rows with complete data) are usable.")
p()

# ── Turnover Rate Issue ──
p("## Stock Daily Turnover Rate vs Free-Float Turnover Rate")
p()
p("CSMAR/Stock-Daily's `turnover_rate` = total shares turnover")
p("daily_basic's `turnover_rate_f` = free-float turnover rate")
p()
p("These are **different metrics**. The previous fix mapped `turnover_rate_f` to `turnover_rate`,")
p("which is technically incorrect but better than null. For true `turnover_rate`:")
p()
p("```")
p("turnover_rate = volume / total_shares * 100")
p("```")
p()
p("This requires `total_shares` from stock_valuation (98% null — circular dependency).")
p("**Best approach**: Use `daily_basic` directly for free-float turnover data (2018+).")
p()

# ── Recommendations ──
p("## Recommendations")
p()
p("1. **stock_valuation dv_ratio/dv_ttm**: Now good (10%/29% null). Consider computing")
p("   derived columns (pcf_ratio, turnover_ratio) from other available data.")
p("2. **fund_portfolio**: For full historical coverage, re-download by period")
p("   (`pro.fund_portfolio(period=YYYYMMDD)`, ~50 API calls).")
p("   Remove/archive the 388 old partitions with null weight/shares.")
p("3. **stock_daily turnover_rate**: Accept as API limitation.")
p("   Use daily_basic for free-float turnover rate where available.")
p("4. **gold_price**: Try akshare for USD gold price (only CNY available from tushare).")
p("5. **dragon_tiger_detail**: broker/type 59% null — acceptable if not critical.")
p("6. **General**: Run weekly `analysis-v2 data sync daily` to keep latest partitions current.")
p()

# Write
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text("\n".join(lines))
print(f"Report written to {REPORT_PATH}")
print(f"Lines: {len(lines)}")

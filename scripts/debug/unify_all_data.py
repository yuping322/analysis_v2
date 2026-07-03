#!/usr/bin/env python3
"""数据统一修复脚本 V2 - 高效批量修复所有数据问题

修复内容:
1. 日期类型统一: date32[day]/timestamp[ns] -> timestamp[us]
2. 添加 _source 字段追踪数据来源
3. 清理 stock_monthly/weekly 的 adjust 垃圾值
4. 清理空目录

用法:
    uv run python scripts/debug/unify_all_data.py          # 执行修复
    uv run python scripts/debug/unify_all_data.py --dry-run  # 预览
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"
BACKUP_ROOT = PROJECT_ROOT / "data_cache" / "_backups_v2"

DRY_RUN = True

KNOWN_SOURCES: dict[str, str] = {
    "adj_factor": "tushare", "ah_premium": "tushare",
    "block_deal_summary": "tushare", "block_trade": "tushare",
    "bond_yield": "tushare", "concept_sentiment": "akshare",
    "cpi_data": "tushare", "crude_oil": "tushare",
    "currency_exchange_rate": "tushare", "daily_basic": "tushare",
    "dragon_tiger_detail": "tushare", "dragon_tiger": "tushare",
    "etf_hist": "tushare", "foreign_trade": "tushare",
    "fund_nav": "tushare", "fund_portfolio": "tushare",
    "gdp_data": "tushare", "gold_price": "tushare",
    "index_daily": "tushare", "index_monthly": "tushare",
    "index_valuation": "tushare", "index_weekly": "tushare",
    "index_weight": "tushare", "industry": "tushare",
    "industry_daily": "tushare", "industry_news_sentiment": "akshare",
    "limit_data": "tushare", "limit_down_pool": "akshare",
    "limit_list": "akshare", "limit_stats": "tushare",
    "limit_up_pool": "tushare", "m2_supply": "tushare",
    "macro_indicator": "tushare", "margin_trading": "tushare",
    "market_spot": "tushare", "money_flow": "tushare",
    "news_sentiment_daily": "akshare", "north_holdings": "tushare",
    "north_money": "tushare", "pmi_index": "tushare",
    "ppi_data": "tushare", "premium": "normalized",
    "shibor_rate": "tushare", "social_financing": "tushare",
    "stk_limit_price": "tushare", "stock_daily": "tushare",
    "stock_minute": "tushare", "stock_monthly": "tushare",
    "stock_valuation": "tushare", "stock_weekly": "tushare",
    "achievement_xq": "xueqiu", "concept_list": "akshare",
    "convert_bond_list": "tushare", "dividend": "tushare",
    "etf_fees": "tushare", "etf_list": "tushare",
    "etf_spot": "tushare", "fund_list": "tushare",
    "fund_rank": "tushare", "fund_ratings": "tushare",
    "industry": "tushare", "lof_list": "tushare",
    "name_history": "tushare", "reits_spot": "tushare",
    "st_history": "tushare", "stock_info": "tushare",
    "trading_calendar": "tushare",
    "analyst_forecast": "tushare", "finance_indicators": "tushare",
    "financial_balance": "tushare", "financial_cashflow": "tushare",
    "financial_income": "tushare", "goodwill": "tushare",
    "institution_holdings": "tushare", "shareholder": "tushare",
    "top10_float_shareholders": "tushare", "top_shareholders": "tushare",
    "analyst_report": "tushare", "audit_opinion": "tushare",
    "dividend_plan": "tushare", "equity_pledge": "tushare",
    "insider_trade": "tushare", "institutional_research": "tushare",
    "major_contract": "tushare", "management_holdings": "tushare",
    "performance_express": "tushare", "performance_forecast": "tushare",
    "repurchase": "tushare", "restricted_release": "tushare",
    "revenue_composition": "tushare", "share_structure": "tushare",
    "shareholder_changes": "tushare", "stock_announcement": "tushare",
}

DATE_COLUMN_NAMES = frozenset({
    "date", "report_date", "fetch_date", "ex_date", "listing_date",
    "pub_date", "trade_date", "survey_date", "announce_date",
    "change_date", "release_date", "effective_date", "found_date",
    "issue_date", "nav_date", "record_date", "update_time",
    "list_date",
})


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def read_table_robust(path: Path) -> pa.Table | None:
    """Read parquet using ParquetFile (handles encoding inconsistencies)."""
    try:
        pf = pq.ParquetFile(path)
        # Read all row groups
        tables = [pf.read_row_group(i) for i in range(pf.metadata.num_row_groups)]
        if len(tables) == 1:
            return tables[0]
        return pa.concat_tables(tables, promote_options="permissive")
    except Exception as e:
        log(f"  ERROR reading {path}: {e}")
        return None


def check_schema(path: Path) -> dict[str, str] | None:
    """Fast schema check using ParquetFile (handles inconsistencies)."""
    try:
        pf = pq.ParquetFile(path)
        return {f.name: str(f.type) for f in pf.schema_arrow}
    except Exception:
        return None


def needs_fix(file_path: Path, name: str) -> tuple[bool, bool, bool, list[str]]:
    schema = check_schema(file_path)
    if schema is None:
        return False, False, False, []

    needs_date = False
    date_cols: list[str] = []
    needs_source = "_source" not in schema
    needs_adjust = False

    for cname, ctype in schema.items():
        if cname in DATE_COLUMN_NAMES and ctype in ("date32[day]", "timestamp[ns]"):
            needs_date = True
            date_cols.append(cname)
        if cname == "adjust" and ctype == "string":
            needs_adjust = True

    # Special: index_daily has _source but all NaN
    if not needs_source and name == "index_daily":
        needs_source = True

    return needs_date, needs_source, needs_adjust, list(set(date_cols))


def fix_one_file(file_path: Path, source: str, name: str,
                 fix_date: bool, fix_source: bool, fix_adjust: bool,
                 date_cols: list[str]) -> bool:
    table = read_table_robust(file_path)
    if table is None:
        return False

    modified = False

    if fix_date and date_cols:
        for col_name in date_cols:
            if col_name not in table.schema.names:
                continue
            idx = table.schema.get_field_index(col_name)
            col_type = str(table.schema.field(idx).type)
            if col_type in ("date32[day]", "timestamp[ns]"):
                try:
                    new_col = table.column(col_name).cast(pa.timestamp("us"))
                    table = table.set_column(idx, col_name, new_col)
                    modified = True
                except Exception as e:
                    log(f"  WARN: {col_name} cast fail in {file_path}: {e}")

    if fix_source:
        if "_source" not in table.schema.names:
            table = table.append_column(
                "_source", pa.array([source] * len(table), type=pa.string()))
            modified = True
        elif source == "tushare" and name == "index_daily":
            idx = table.schema.get_field_index("_source")
            if table.column(idx).null_count == len(table):
                table = table.set_column(
                    idx, "_source",
                    pa.array([source] * len(table), type=pa.string()))
                modified = True

    if fix_adjust and "adjust" in table.schema.names:
        idx = table.schema.get_field_index("adjust")
        vals = table.column(idx).to_pylist()
        changed = False
        for i in range(len(vals)):
            if vals[i] in (None, "__NULL__", "nan", ""):
                vals[i] = "none"
                changed = True
        if changed:
            table = table.set_column(
                idx, "adjust", pa.array(vals, type=pa.string()))
            modified = True

    if modified and not DRY_RUN:
        try:
            pq.write_table(table, file_path, compression="zstd")
            return True
        except Exception as e:
            log(f"  ERROR writing {file_path}: {e}")
            return False

    return modified


def backup_dir(dir_path: Path, rel_path: str) -> str | None:
    if not dir_path.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = BACKUP_ROOT / f"{rel_path.replace('/', '_')}_pre_{ts}"
    try:
        shutil.copytree(dir_path, bak, dirs_exist_ok=True)
        return str(bak)
    except Exception as e:
        log(f"  Backup fail: {rel_path}: {e}")
        return None


def process_dataset(layer: str, name: str) -> dict:
    path = MARKET_DATA / layer / name
    if not path.is_dir():
        return {"layer": layer, "name": name, "status": "not_found", "total": 0}
    parqs = sorted(path.rglob("*.parquet"))
    if not parqs:
        return {"layer": layer, "name": name, "status": "empty", "total": 0}

    source = KNOWN_SOURCES.get(name, "unknown")
    total_files = len(parqs)

    # Phase 1: sample-check schemas
    needs_date = needs_source = needs_adjust = False
    date_cols: list[str] = []
    for f in parqs[:3]:
        dn, sn, an, dc = needs_fix(f, name)
        needs_date = needs_date or dn
        needs_source = needs_source or sn
        needs_adjust = needs_adjust or an
        date_cols.extend(dc)
    date_cols = list(set(date_cols))

    if not needs_date and not needs_source and not needs_adjust:
        return {"layer": layer, "name": name, "status": "clean", "total": total_files}

    # Phase 2: backup
    if not DRY_RUN:
        backup_dir(path, f"{layer}/{name}")

    # Phase 3: fix
    fixed = 0
    checked = 0
    for f in parqs:
        dn, sn, an, _ = needs_fix(f, name)
        checked += 1
        if not dn and not sn and not an:
            continue
        try:
            if fix_one_file(f, source, name, dn, sn, an, date_cols):
                fixed += 1
        except Exception as e:
            log(f"  ERROR fixing {f}: {e}")

    ops = []
    if needs_date:
        ops.append(f"date({','.join(date_cols)}:->us)")
    if needs_source:
        ops.append(f"_source={source}")
    if needs_adjust:
        ops.append("adjust->none")

    return {"layer": layer, "name": name, "status": "fixed",
            "total": total_files, "fixed": fixed,
            "ops": ", ".join(ops), "needs_source": needs_source,
            "needs_date": needs_date, "needs_adjust": needs_adjust}


def handle_garbage() -> list[str]:
    cleaned = []
    for layer, name in [("daily", "limit_up_pool_enriched"),
                        ("meta", "fund_ratings"),
                        ("meta", "reits_spot")]:
        p = MARKET_DATA / layer / name
        if p.is_dir() and not list(p.rglob("*.parquet")):
            if DRY_RUN:
                log(f"  空目录: {layer}/{name}")
            else:
                shutil.rmtree(p)
                log(f"  已清理: {layer}/{name}")
                cleaned.append(f"{layer}/{name}")

    mp = MARKET_DATA / "daily" / "stock_minute"
    if mp.is_dir():
        parqs = sorted(mp.rglob("*.parquet"))
        if parqs:
            try:
                t = read_table_robust(parqs[0])
                if t and "time" in t.schema.names:
                    vals = t.column("time").unique().to_pylist()
                    ok = any(v and str(v).strip() not in ("nan", "__NULL__", "")
                             for v in vals if v is not None)
                    if not ok:
                        sz = sum(f.stat().st_size for f in parqs)
                        log(f"  stock_minute: {len(parqs)} files garbage ({sz/1024:.0f}KB)")
            except Exception:
                pass
    return cleaned


def main():
    global DRY_RUN
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--layers", nargs="+", default=["daily", "meta", "quarterly", "event"])
    p.add_argument("--quick", action="store_true", help="只修复 daily 层")
    args = p.parse_args()
    DRY_RUN = args.dry_run
    if args.quick:
        args.layers = ["daily"]

    log(f"{'预览' if DRY_RUN else '修复'} 模式")

    all_r = []
    t_fixed = t_total = 0
    t_start = time.time()

    for layer in args.layers:
        ld = MARKET_DATA / layer
        if not ld.is_dir():
            continue
        names = sorted(os.listdir(ld))
        log(f"\n--- {layer} ({len(names)} datasets) ---")
        for name in names:
            p = ld / name
            if not p.is_dir() or name == "_locks":
                continue

            r = process_dataset(layer, name)
            all_r.append(r)
            t_total += r.get("total", 0)
            t_fixed += r.get("fixed", 0)

            if r["status"] == "fixed":
                log(f"  {name:<30} {r['ops']:<50} ({r['fixed']}/{r['total']})")
            elif r["status"] == "clean":
                pass  # silent for clean datasets
            elif r["status"] == "empty":
                log(f"  {name:<30} (empty)")
            else:
                pass

    log(f"\n--- 空/垃圾数据 ---")
    cleaned = handle_garbage()

    elapsed = time.time() - t_start
    n_fixed = sum(1 for r in all_r if r["status"] == "fixed")
    n_clean = sum(1 for r in all_r if r["status"] == "clean")
    log(f"\n{'='*50}")
    log(f"耗时: {elapsed:.0f}s")
    log(f"总数据集: {len(all_r)}  已修复: {n_fixed}  无需修复: {n_clean}")
    log(f"修复文件: {t_fixed}/{t_total}")

    # Count by type
    date_need = sum(1 for r in all_r if r.get("needs_date"))
    src_need = sum(1 for r in all_r if r.get("needs_source"))
    adj_need = sum(1 for r in all_r if r.get("needs_adjust"))
    log(f"日期修复: {date_need}   _source: {src_need}   adjust: {adj_need}")

    if not DRY_RUN and cleaned:
        log(f"已清理空目录: {len(cleaned)}")
    if DRY_RUN and (n_fixed > 0 or date_need > 0 or src_need > 0 or adj_need > 0):
        log(f"\n运行: uv run python scripts/debug/unify_all_data.py")


if __name__ == "__main__":
    main()

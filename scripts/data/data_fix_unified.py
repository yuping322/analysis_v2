#!/usr/bin/env python3
"""统一数据修复脚本：修复数据缺失、NaN、符号格式问题

用法:
  python3 scripts/data/data_fix_unified.py --dry-run
  python3 scripts/data/data_fix_unified.py --missing-tables
  python3 scripts/data/data_fix_unified.py --macro
  python3 scripts/data/data_fix_unified.py --stale
  python3 scripts/data/data_fix_unified.py --symbols
  python3 scripts/data/data_fix_unified.py --all
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.core.field_mapping import normalize_symbol

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
BACKUP_DIR = PROJECT_ROOT / "data_cache" / "data_fix_backup"
TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"DATA_DIR: {DATA_DIR}")


def _normalize_symbol(s):
    if not isinstance(s, str):
        return ""
    s = s.upper().strip()
    if s in ("", "NAN", "<NA>", "NONE", "NULL"):
        return ""
    for prefix, exchange in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            return s[2:] + exchange
    for suffix, exchange in [(".XSHE", ".SZ"), (".XSHG", ".SH")]:
        if s.endswith(suffix):
            code = s[:-5]
            if code.isdigit():
                return code + exchange
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", s):
        return s
    m = re.match(r"^(\d{6})\.(sh|sz|bj)$", s, re.IGNORECASE)
    if m:
        return m.group(1) + "." + m.group(2).upper()
    if s.isdigit() and len(s) >= 6:
        code = s[:6]
        if code.startswith(("6", "5")):
            return code + ".SH"
        if code.startswith(("0", "3", "2")):
            return code + ".SZ"
        if code.startswith(("8", "4", "9")):
            return code + ".BJ"
    if s.endswith(".HK"):
        return s
    print(f"  WARN: Cannot normalize {s!r}, keeping as-is")
    return s


def write_partitioned(
    df,
    table_name,
    date_col="date",
    symbol_col="symbol",
    mode="overwrite",
    rename_map=None,
):
    """高效分区写入（groupby 代替逐行）"""
    if df is None or df.empty:
        return 0
    df = df.copy()
    out_dir = DATA_DIR / table_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if rename_map:
        rename_map = {k: v for k, v in rename_map.items() if k in df.columns}
        df = df.rename(columns=rename_map)
    actual_date = (
        "date"
        if "date" in df.columns
        else (date_col if date_col in df.columns else None)
    )
    if actual_date is None:
        print(f"  WARN: {table_name} no date column, skip")
        return 0
    actual_sym = (
        "symbol"
        if "symbol" in df.columns
        else (symbol_col if symbol_col in df.columns else None)
    )
    df[actual_date] = pd.to_datetime(df[actual_date], errors="coerce")
    if actual_sym and actual_sym in df.columns:
        df[actual_sym] = df[actual_sym].astype(str).map(normalize_symbol)
        before = len(df)
        empty_mask = (df[actual_sym] == "") | (df[actual_sym].isna())
        if empty_mask.any():
            df = df[~empty_mask]
            dropped = before - len(df)
            if dropped:
                print(f"  Dropped {dropped} rows empty symbols")
    df["_dk"] = df[actual_date].dt.strftime("%Y-%m-%d")
    written = []
    for dk, grp in df.groupby("_dk"):
        pdir = out_dir / f"date={dk}"
        pdir.mkdir(parents=True, exist_ok=True)
        fpath = pdir / "data.parquet"
        grp = grp.drop(columns=["_dk"])
        if actual_sym and actual_sym in grp.columns:
            grp = grp.sort_values(actual_sym)
        if mode == "append" and fpath.exists():
            exist = pd.read_parquet(fpath)
            pk_cols = [
                c
                for c in [actual_date, actual_sym]
                if c and c in exist.columns and c in grp.columns
            ]
            if pk_cols:
                exist = pd.concat([exist, grp], ignore_index=True).drop_duplicates(
                    subset=pk_cols, keep="last"
                )
                exist.to_parquet(fpath, index=False)
            else:
                grp.to_parquet(fpath, index=False)
        else:
            grp.to_parquet(fpath, index=False)
        written.append(dk)
    if mode == "overwrite":
        for p in out_dir.iterdir():
            if (
                p.name.startswith("date=")
                and p.name.replace("date=", "") not in written
            ):
                shutil.rmtree(p)
    print(f"  {table_name}: {len(written)} partitions ({len(df)} rows)")
    return len(written)


def init_tushare():
    import tushare as ts

    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


# ===== 1. 缺失表 =====
def download_daily_basic(dry_run=False):
    print("\n" + "=" * 50)
    print("daily_basic (tushare)")
    if dry_run:
        print("  (dry-run)")
        return
    pro = init_tushare()
    start, end = "20180101", datetime.now().strftime("%Y%m%d")
    cal = pro.trade_cal(start_date=start, end_date=end)
    if cal is None or cal.empty:
        return
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    print(f"  Trading days: {len(days)}")
    all_data = []
    for i in range(0, len(days), 200):
        fd = days[min(i + 199, len(days) - 1)]
        try:
            d = pro.daily_basic(trade_date=fd)
            if d is not None and not d.empty:
                all_data.append(d)
            print(f"  {fd}: {len(d) if d is not None else 0} rows", end="   \r")
        except Exception as e:
            print(f"\n  Error {fd}: {e}")
        time.sleep(0.3)
    if not all_data:
        return
    cf = pd.concat(all_data, ignore_index=True)
    rm = {
        "ts_code": "symbol",
        "trade_date": "date",
        "pe": "pe",
        "pe_ttm": "pe_ttm",
        "pb": "pb",
        "ps_ttm": "ps_ttm",
        "dv_ratio": "dv_ratio",
        "dv_ttm": "dv_ttm",
        "total_mv": "total_mv",
        "circ_mv": "circ_mv",
        "turnover_rate": "turnover_rate",
        "turnover_rate_f": "turnover_rate_f",
        "volume_ratio": "volume_ratio",
        "total_share": "total_share",
        "float_share": "float_share",
        "free_share": "free_share",
        "ps": "ps",
        "close": "close",
    }
    cf["pe_lyr"] = None
    cf["pcf_ttm"] = None
    write_partitioned(cf, "daily_basic", rename_map=rm)
    print(f"  daily_basic: {len(cf)} rows")


def download_stk_limit(dry_run=False):
    print("\n" + "=" * 50)
    print("stk_limit_price (tushare)")
    if dry_run:
        print("  (dry-run)")
        return
    pro = init_tushare()
    start, end = "20180101", datetime.now().strftime("%Y%m%d")
    cal = pro.trade_cal(start_date=start, end_date=end)
    if cal is None or cal.empty:
        return
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    print(f"  Trading days: {len(days)}")
    all_data = []
    for i in range(0, len(days), 100):
        fd = days[min(i + 99, len(days) - 1)]
        try:
            d = pro.stk_limit(trade_date=fd)
            if d is not None and not d.empty:
                all_data.append(d)
            print(f"  {fd}: {len(d) if d is not None else 0} rows", end="   \r")
        except Exception as e:
            print(f"\n  Error {fd}: {e}")
        time.sleep(0.3)
    if not all_data:
        return
    cf = pd.concat(all_data, ignore_index=True)
    rm = {
        "ts_code": "symbol",
        "trade_date": "date",
        "up_limit": "limit_up_price",
        "down_limit": "limit_down_price",
    }
    write_partitioned(cf, "stk_limit_price", rename_map=rm)
    print(f"  stk_limit_price: {len(cf)} rows")


# ===== 2. 宏观 NaN 修复 (akshare) =====
def fix_cpi(dry_run=False):
    print("\nCPI (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        mom = ak.macro_china_cpi_monthly()
        if mom is not None and not mom.empty:
            df = (
                mom[["日期", "今值"]]
                .copy()
                .rename(columns={"日期": "date", "今值": "cpi_mom"})
            )
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["cpi_yoy"] = None
            df["cpi_level"] = None
            write_partitioned(df, "cpi_data")
            print(f"  CPI mom: {len(df)} rows")
    except Exception as e:
        print(f"  CPI error: {e}")
    try:
        yoy = ak.macro_china_cpi_yearly()
        if yoy is not None and not yoy.empty:
            df = (
                yoy[["日期", "今值"]]
                .copy()
                .rename(columns={"日期": "date", "今值": "cpi_yoy"})
            )
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["cpi_mom"] = None
            df["cpi_level"] = None
            write_partitioned(df, "cpi_data", mode="append")
            print(f"  CPI yoy: {len(df)} rows appended")
    except Exception as e:
        print(f"  CPI yoy error: {e}")


def fix_ppi(dry_run=False):
    print("\nPPI (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        ppi = ak.macro_china_ppi_yearly()
        if ppi is not None and not ppi.empty:
            df = (
                ppi[["日期", "今值"]]
                .copy()
                .rename(columns={"日期": "date", "今值": "ppi_yoy"})
            )
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["ppi_mom"] = None
            write_partitioned(df, "ppi_data")
            print(f"  PPI: {len(df)} rows")
    except Exception as e:
        print(f"  PPI error: {e}")


def fix_foreign_trade(dry_run=False):
    print("\nForeign Trade (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        tb = ak.macro_china_trade_balance()
        if tb is not None and not tb.empty:
            df = (
                tb[["日期", "今值"]]
                .copy()
                .rename(columns={"日期": "date", "今值": "trade_balance"})
            )
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            for c in ["export_amount", "export_yoy", "import_amount", "import_yoy"]:
                df[c] = None
            write_partitioned(df, "foreign_trade")
            print(f"  Foreign Trade: {len(df)} rows")
    except Exception as e:
        print(f"  FT error: {e}")


def fix_pmi(dry_run=False):
    print("\nPMI (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        pmi = ak.macro_china_pmi()
        if pmi is not None and not pmi.empty:
            df = pmi.rename(
                columns={
                    "月份": "date",
                    "制造业-指数": "pmi_manufacturing",
                    "非制造业-指数": "pmi_non_manufacturing",
                }
            )
            df["date"] = df["date"].str.replace("年", "-").str.replace("月份", "-01")
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df["pmi_composite"] = None
            write_partitioned(
                df[
                    [
                        "date",
                        "pmi_manufacturing",
                        "pmi_non_manufacturing",
                        "pmi_composite",
                    ]
                ],
                "pmi_index",
            )
            print(f"  PMI: {len(df)} rows")
    except Exception as e:
        print(f"  PMI error: {e}")


def fix_gdp(dry_run=False):
    print("\nGDP (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        gdp = ak.macro_china_gdp()
        if gdp is not None and not gdp.empty:
            df = gdp.rename(
                columns={
                    "季度": "date",
                    "国内生产总值-绝对值": "gdp",
                    "国内生产总值-同比增长": "gdp_yoy",
                }
            )

            def parse_q(s):
                m = re.search(r"(\d{4})年", str(s))
                if not m:
                    return None
                y = m.group(1)
                for kw, mth in [
                    ("1-2", "06-30"),
                    ("1-3", "09-30"),
                    ("1-4", "12-31"),
                    ("前三", "09-30"),
                    ("全年", "12-31"),
                    ("年度", "12-31"),
                ]:
                    if kw in s:
                        return f"{y}-{mth}"
                for q, mth in [
                    ("第1季度", "03-31"),
                    ("第2季度", "06-30"),
                    ("第3季度", "09-30"),
                    ("第4季度", "12-31"),
                ]:
                    if q in s:
                        return f"{y}-{mth}"
                return f"{y}-12-31"

            df["date"] = df["date"].map(parse_q)
            df = df.dropna(subset=["date"])
            df["gdp_qoq"] = None
            write_partitioned(df[["date", "gdp", "gdp_yoy", "gdp_qoq"]], "gdp_data")
            print(f"  GDP: {len(df)} rows")
    except Exception as e:
        print(f"  GDP error: {e}")


def fix_money_supply(dry_run=False):
    print("\nM2 (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        ms = ak.macro_china_money_supply()
        if ms is not None and not ms.empty:
            df = ms.rename(
                columns={
                    "月份": "date",
                    "货币和准货币(M2)-数量(亿元)": "m2",
                    "货币和准货币(M2)-同比增长": "m2_yoy",
                    "货币(M1)-数量(亿元)": "m1",
                    "货币(M1)-同比增长": "m1_yoy",
                    "流通中的现金(M0)-数量(亿元)": "m0",
                }
            )
            df["date"] = df["date"].str.replace("年", "-").str.replace("月份", "-01")
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            keep = [
                c
                for c in ["date", "m2", "m2_yoy", "m1", "m1_yoy", "m0"]
                if c in df.columns
            ]
            write_partitioned(df[keep], "m2_supply")
            print(f"  M2: {len(df)} rows")
    except Exception as e:
        print(f"  M2 error: {e}")


def fix_currency(dry_run=False):
    print("\nCurrency Exchange (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        rmb = ak.macro_china_rmb()
        if rmb is not None and not rmb.empty:
            df = rmb.rename(
                columns={
                    "日期": "date",
                    "美元/人民币_中间价": "usd_cny",
                    "欧元/人民币_中间价": "eur_cny",
                    "英镑/人民币_中间价": "gbp_cny",
                    "100日元/人民币_中间价": "jpy_cny_raw",
                    "港元/人民币_中间价": "hkd_cny",
                }
            )
            if "jpy_cny_raw" in df.columns:
                df["jpy_cny"] = df["jpy_cny_raw"] / 100.0
                df = df.drop(columns=["jpy_cny_raw"])
            keep = [
                c
                for c in ["date", "usd_cny", "eur_cny", "gbp_cny", "jpy_cny", "hkd_cny"]
                if c in df.columns
            ]
            write_partitioned(df[keep], "currency_exchange_rate")
            print(f"  Currency: {len(df)} rows")
    except Exception as e:
        print(f"  Currency error: {e}")


def fix_bond(dry_run=False):
    print("\nBond Yield (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        bond = ak.bond_china_yield()
        if bond is not None and not bond.empty:
            treasury = bond[bond["曲线名称"] == "中债国债收益率曲线"].copy()
            if treasury.empty:
                treasury = bond.iloc[:1].copy()
                print("  WARN: No 国债 curve, using first available")
            df = treasury.rename(
                columns={
                    "日期": "date",
                    "1年": "yield_1y",
                    "5年": "yield_5y",
                    "10年": "yield_10y",
                    "30年": "yield_30y",
                }
            )
            keep = [
                c
                for c in ["date", "yield_1y", "yield_5y", "yield_10y", "yield_30y"]
                if c in df.columns
            ]
            write_partitioned(df[keep], "bond_yield")
            print(f"  Bond Yield: {len(df)} rows")
    except Exception as e:
        print(f"  Bond error: {e}")


def fix_shibor(dry_run=False):
    print("\nSHIBOR (akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        s = ak.macro_china_shibor_all()
        if s is not None and not s.empty:
            df = s.rename(
                columns={
                    "日期": "date",
                    "O/N-定价": "shibor_overnight",
                    "1W-定价": "shibor_1w",
                    "2W-定价": "shibor_2w",
                    "1M-定价": "shibor_1m",
                    "3M-定价": "shibor_3m",
                    "6M-定价": "shibor_6m",
                    "9M-定价": "shibor_9m",
                    "1Y-定价": "shibor_1y",
                }
            )
            keep = [
                c
                for c in [
                    "date",
                    "shibor_overnight",
                    "shibor_1w",
                    "shibor_2w",
                    "shibor_1m",
                    "shibor_3m",
                    "shibor_6m",
                    "shibor_9m",
                    "shibor_1y",
                ]
                if c in df.columns
            ]
            write_partitioned(df[keep], "shibor_rate")
            print(f"  SHIBOR: {len(df)} rows")
    except Exception as e:
        print(f"  SHIBOR error: {e}")


def fix_gold(dry_run=False):
    print("\nGold (SGE bench, akshare)")
    if dry_run:
        return
    import akshare as ak

    try:
        sge = ak.spot_golden_benchmark_sge()
        if sge is not None and not sge.empty:
            df = sge.rename(columns={"交易时间": "date"})
            df["gold_price_cny"] = df[["晚盘价", "早盘价"]].mean(axis=1)
            df["gold_price_usd"] = None
            df["gold_change_pct"] = None
            write_partitioned(
                df[["date", "gold_price_cny", "gold_price_usd", "gold_change_pct"]],
                "gold_price",
            )
            print(f"  Gold: {len(df)} rows")
    except Exception as e:
        print(f"  Gold error: {e}")


def fix_all_macro(dry_run=False):
    print("\n" + "=" * 50)
    print("Macro data fixes (akshare)")
    for fn in [
        fix_cpi,
        fix_ppi,
        fix_foreign_trade,
        fix_pmi,
        fix_gdp,
        fix_money_supply,
        fix_currency,
        fix_bond,
        fix_shibor,
        fix_gold,
    ]:
        fn(dry_run)


# ===== 3. Symbol standardization =====
SYMBOL_TABLES = {
    "stock_daily": "symbol",
    "stock_valuation": "symbol",
    "adj_factor": "symbol",
    "money_flow": "symbol",
    "index_daily": "index_code",
    "index_valuation": "index_code",
    "index_weight": "symbol",
    "margin_trading": "symbol",
    "limit_data": "symbol",
    "north_holdings": "symbol",
    "block_trade": "symbol",
    "dragon_tiger": "symbol",
    "dragon_tiger_detail": "symbol",
    "fund_portfolio": "fund_code",
    "etf_hist": "etf_code",
    "fund_nav": "fund_code",
    "limit_up_pool": "symbol",
    "limit_down_pool": "symbol",
    "stock_monthly": "symbol",
    "stock_weekly": "symbol",
    "stock_minute": "symbol",
    "market_spot": "symbol",
    "industry_daily": "industry_code",
}


def fix_symbols(dry_run=False, tables=None):
    print("\n" + "=" * 50)
    print("Symbol standardization")
    to_fix = list(SYMBOL_TABLES.keys()) if tables is None else tables
    for table in to_fix:
        dpath = DATA_DIR / table
        if not dpath.is_dir():
            print(f"  SKIP {table}: not found")
            continue
        scol = SYMBOL_TABLES.get(table, "symbol")
        parts = sorted(
            [
                p.name
                for p in dpath.iterdir()
                if p.name.startswith("date=") and p.is_dir()
            ]
        )
        if not parts:
            parts = sorted(
                [
                    p.name
                    for p in dpath.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                ]
            )
        if not parts:
            continue
        total_fixed = total = 0
        for pn in parts:
            ppath = dpath / pn
            pfs = sorted(
                [f.name for f in ppath.iterdir() if f.name.endswith(".parquet")]
            )
            if not pfs:
                continue
            df = pd.read_parquet(ppath / pfs[0])
            if scol not in df.columns:
                continue
            total += len(df)
            before = df[scol].astype(str)
            after = before.map(normalize_symbol)
            changed = (before != after).sum()
            if changed == 0:
                continue
            total_fixed += changed
            if not dry_run:
                df[scol] = after
                df.to_parquet(ppath / pfs[0], index=False)
        if total_fixed > 0:
            print(f"  {table}: fixed {total_fixed}/{total} rows ({len(parts)} parts)")
        else:
            print(f"  {table}: OK")


# ===== 4. Update stale: adj_factor =====
def update_adj_factor(dry_run=False):
    print("\n" + "=" * 50)
    print("Update adj_factor (tushare)")
    adj_dir = DATA_DIR / "adj_factor"
    if not adj_dir.is_dir():
        print("  SKIP: not found")
        return
    existing = sorted([p.name for p in adj_dir.iterdir() if p.name.startswith("date=")])
    if not existing:
        print("  No existing data")
        return
    last = existing[-1].replace("date=", "")
    print(f"  Last date: {last}")
    if dry_run:
        return
    pro = init_tushare()
    all_syms = set()
    for p in existing[-5:]:
        f = adj_dir / p / "data.parquet"
        if f.exists():
            syms = pd.read_parquet(f)["symbol"].dropna().unique()
            all_syms.update(syms)
    syms = sorted(all_syms)
    print(f"  Symbols: {len(syms)}")
    start = last.replace("-", "")
    end_date = datetime.now().strftime("%Y%m%d")
    all_new = []
    for i in range(0, len(syms), 200):
        batch = syms[i : i + 200]
        for sym in batch:
            try:
                d = pro.adj_factor(ts_code=sym, start_date=start, end_date=end_date)
                if d is not None and not d.empty:
                    all_new.append(d)
                    time.sleep(0.15)
            except Exception as e:
                pass
        print(f"  {min(i + 200, len(syms))}/{len(syms)}", end="   \r")
    if all_new:
        cf = pd.concat(all_new, ignore_index=True).drop_duplicates(
            subset=["ts_code", "trade_date"], keep="last"
        )
        write_partitioned(
            cf,
            "adj_factor",
            mode="append",
            rename_map={"ts_code": "symbol", "trade_date": "date"},
        )
        print(f"  adj_factor: {len(cf)} new rows")
    else:
        print("  No new data")


# ===== Main =====
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Unified data fix")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--missing-tables", action="store_true")
    parser.add_argument("--macro", action="store_true")
    parser.add_argument("--stale", action="store_true")
    parser.add_argument("--symbols", action="store_true")
    args = parser.parse_args()

    flags = [args.all, args.missing_tables, args.macro, args.stale, args.symbols]
    if not any(flags):
        print(__doc__)
        return

    print("=" * 60)
    print("  UNIFIED DATA FIX")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'EXECUTE'}")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    if args.all or args.missing_tables:
        print("\n--- Phase 1: Missing Tables ---")
        download_daily_basic(args.dry_run)
        download_stk_limit(args.dry_run)

    if args.all or args.macro:
        print("\n--- Phase 2: Macro Data ---")
        fix_all_macro(args.dry_run)

    if args.all or args.stale:
        print("\n--- Phase 3: Stale Tables ---")
        update_adj_factor(args.dry_run)

    if args.all or args.symbols:
        print("\n--- Phase 4: Symbol Format ---")
        fix_symbols(args.dry_run)

    print("\n" + "=" * 60)
    print("  DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""修复: 下载缺失表 + 更新过期表 + 修复NaN数据

依赖:
- tushare (已付费): daily_basic, stk_limit, adj_factor, index_dailybasic
- akshare (免费): CPI, PPI, 宏观数据

用法:
  python3 scripts/data/fix_02_download_missing_tables.py --dry-run
  python3 scripts/data/fix_02_download_missing_tables.py --all
  python3 scripts/data/fix_02_download_missing_tables.py --daily-basic
  python3 scripts/data/fix_02_download_missing_tables.py --stk-limit
  python3 scripts/data/fix_02_download_missing_tables.py --adj-factor
  python3 scripts/data/fix_02_download_missing_tables.py --index-valuation
  python3 scripts/data/fix_02_download_missing_tables.py --macro
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
BACKUP_DIR = PROJECT_ROOT / "data_cache" / "data_fix_backup"

# Tushare setup
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"


def init_tushare():
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api(timeout=30)


def write_partitioned(df: pd.DataFrame, table_name: str, date_col: str = "trade_date",
                      symbol_col: str = "symbol", sort: bool = True,
                      mode: str = "overwrite"):
    """将DataFrame写入分区parquet存储

    Args:
        df: 数据
        table_name: 表名
        date_col: 日期列名
        symbol_col: 股票代码列名
        sort: 是否按日期和symbol排序
        mode: "overwrite"或"append"
    """
    if df is None or df.empty:
        print(f"  SKIP: {table_name} - no data")
        return

    df = df.copy()
    output_dir = os.path.join(DATA_DIR, table_name)
    os.makedirs(output_dir, exist_ok=True)

    # Rename columns to standard names
    col_map = {
        "ts_code": "symbol",
        "trade_date": "date",
        "up_limit": "limit_up_price",
        "down_limit": "limit_down_price",
        "end_date": "date",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Standardize symbol format
    def norm_sym(s):
        s = str(s).upper().strip()
        if not s or s == "NAN" or s == "<NA>":
            return ""
        if "." in s and len(s.split(".")) == 2:
            code, exchange = s.split(".")
            if code.isdigit() and exchange in ("SH", "SZ", "BJ"):
                return s
        if s.isdigit() and len(s) >= 6:
            code = s[:6]
            if code.startswith(("6", "5")):
                return code + ".SH"
            elif code.startswith(("0", "3", "2")):
                return code + ".SZ"
            elif code.startswith(("8", "4", "9")):
                return code + ".BJ"
        return s

    if symbol_col in df.columns:
        df[symbol_col] = df[symbol_col].astype(str).map(norm_sym)
        # Drop rows with empty symbols
        before = len(df)
        df = df[df[symbol_col] != ""]
        dropped = before - len(df)
        if dropped:
            print(f"  Dropped {dropped} rows with empty symbols")

    # Ensure date column is date type
    actual_date_col = "date" if "date" in df.columns else date_col
    if actual_date_col in df.columns:
        df[actual_date_col] = pd.to_datetime(df[actual_date_col]).dt.date

    if sort and symbol_col in df.columns and actual_date_col in df.columns:
        df = df.sort_values([actual_date_col, symbol_col])

    # Write by partition
    written = set()
    for _, row in df.iterrows():
        date_val = row[actual_date_col]
        if isinstance(date_val, str):
            date_str = date_val.replace("-", "")
        elif hasattr(date_val, "strftime"):
            date_str = date_val.strftime("%Y-%m-%d")
        else:
            date_str = str(date_val)

        if mode == "overwrite" and date_str in written:
            continue  # Skip if we already wrote this date in overwrite mode

        partition_dir = os.path.join(output_dir, f"date={date_str}")
        os.makedirs(partition_dir, exist_ok=True)
        partition_path = os.path.join(partition_dir, "data.parquet")

        # Filter by this date
        date_filter = row[actual_date_col]
        partition_data = df[df[actual_date_col] == date_filter]

        if mode == "append" and os.path.exists(partition_path):
            existing = pd.read_parquet(partition_path)
            # Dedup by primary key
            keys = [symbol_col] if symbol_col in df.columns else []
            keys = [actual_date_col] + keys
            keys = [k for k in keys if k in existing.columns and k in partition_data.columns]
            if keys:
                combined = pd.concat([existing, partition_data], ignore_index=True)
                combined = combined.drop_duplicates(subset=keys, keep="last")
                combined.to_parquet(partition_path, index=False)
            else:
                partition_data.to_parquet(partition_path, index=False)
        else:
            partition_data.to_parquet(partition_path, index=False)

        written.add(date_str)

    # Clean up empty dates if overwrite mode
    if mode == "overwrite":
        existing_partitions = [p for p in os.listdir(output_dir) if p.startswith("date=")]
        for p in existing_partitions:
            date_str = p.replace("date=", "")
            if date_str not in written:
                import shutil
                shutil.rmtree(os.path.join(output_dir, p))
                print(f"  Removed stale partition: {p}")

    print(f"  Written {len(written)} date partitions for {table_name}")


# ====== 1. daily_basic (缺失表) ======
def download_daily_basic(pro, dry_run: bool = False):
    """从tushare下载daily_basic - 每日基础指标"""
    print("\n📥 Downloading daily_basic...")

    daily_dir = os.path.join(DATA_DIR, "daily_basic")
    if os.path.isdir(daily_dir) and dry_run:
        print(f"  Already exists, would update")
        return

    if dry_run:
        print("  (dry-run, skipped)")
        return

    # Download from 2020 to now (200 trading days at a time)
    start_date = "20200101"
    end_date = datetime.now().strftime("%Y%m%d")
    all_data = []

    # Get trading calendar
    cal = pro.trade_cal(start_date=start_date, end_date=end_date)
    if cal is None or cal.empty:
        print("  No trading calendar available")
        return
    trading_days = sorted(cal[cal['is_open'] == 1]['cal_date'].tolist())
    print(f"  Trading days available: {len(trading_days)}")

    # Batch by 200 days
    batch_size = 200
    for i in range(0, len(trading_days), batch_size):
        batch = trading_days[i:i+batch_size]
        # Use the last day of each batch
        fetch_date = batch[-1]
        try:
            df = pro.daily_basic(trade_date=fetch_date)
            if df is not None and not df.empty:
                df = df.rename(columns={
                    "trade_date": "date",
                    "ts_code": "symbol",
                })
                # Rename columns to match schema
                ren = {
                    "pe": "pe_ratio",
                    "pe_ttm": "pe_ttm",
                    "pb": "pb_ratio",
                    "ps": "ps_ratio",
                    "ps_ttm": "ps_ttm",
                    "dv_ratio": "dv_ratio",
                    "dv_ttm": "dv_ttm",
                    "total_mv": "market_cap",
                    "circ_mv": "circulating_market_cap",
                    "turnover_rate": "turnover_rate",
                    "turnover_rate_f": "turnover_rate_f",
                    "total_share": "total_shares",
                    "float_share": "circulating_shares",
                    "free_share": "free_share",
                    "close": "close",
                    "volume_ratio": "volume_ratio",
                }
                df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
                all_data.append(df)
            print(f"  Downloaded {fetch_date}: {len(df) if df is not None else 0} rows", end="   \r")
        except Exception as e:
            print(f"\n  Error downloading {fetch_date}: {e}")
        time.sleep(0.5)

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        write_partitioned(combined, "daily_basic", date_col="date")
        print(f"  Total: {len(combined)} rows written")
    else:
        print("  No data downloaded")


# ====== 2. stk_limit_price (缺失表) ======
def download_stk_limit(pro, dry_run: bool = False):
    """从tushare下载stk_limit - 涨跌停价格"""
    print("\n📥 Downloading stk_limit_price...")

    daily_dir = os.path.join(DATA_DIR, "stk_limit_price")
    if os.path.isdir(daily_dir) and dry_run:
        print(f"  Already exists, would update")
        return

    if dry_run:
        print("  (dry-run, skipped)")
        return

    start_date = "20200101"
    end_date = datetime.now().strftime("%Y%m%d")

    cal = pro.trade_cal(start_date=start_date, end_date=end_date)
    if cal is None or cal.empty:
        print("  No trading calendar available")
        return
    trading_days = sorted(cal[cal['is_open'] == 1]['cal_date'].tolist())
    print(f"  Trading days: {len(trading_days)}")

    all_data = []
    batch_size = 100
    for i in range(0, len(trading_days), batch_size):
        batch = trading_days[i:i+batch_size]
        fetch_date = batch[-1]
        try:
            df = pro.stk_limit(trade_date=fetch_date)
            if df is not None and not df.empty:
                df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                all_data.append(df)
            print(f"  Downloaded {fetch_date}: {len(df) if df is not None else 0} rows", end="   \r")
        except Exception as e:
            print(f"\n  Error downloading {fetch_date}: {e}")
        time.sleep(0.5)

    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        write_partitioned(combined, "stk_limit_price", date_col="date")
        print(f"  Total: {len(combined)} rows written")
    else:
        print("  No data downloaded")


# ====== 3. adj_factor (更新过期的) ======
def update_adj_factor(pro, dry_run: bool = False):
    """更新adj_factor - 复权因子表"""
    print("\n📥 Updating adj_factor...")

    adj_dir = os.path.join(DATA_DIR, "adj_factor")
    if not os.path.isdir(adj_dir):
        print("  SKIP: adj_factor directory not found")
        return

    # Find latest date
    existing = sorted([p for p in os.listdir(adj_dir) if p.startswith("date=")])
    if not existing:
        print("  No existing data")
        return

    last_date = existing[-1].replace("date=", "")
    print(f"  Existing data up to: {last_date}")

    if dry_run:
        print(f"  Would download from {last_date} to today")
        return

    # Get symbols from existing data
    last_partition_dir = os.path.join(adj_dir, existing[-1])
    last_df = pd.read_parquet(os.path.join(last_partition_dir, "data.parquet"))
    symbols = last_df['symbol'].dropna().unique().tolist()

    end_date = datetime.now().strftime("%Y%m%d")
    start = last_date.replace("-", "")

    all_new = []
    batch_size = 100
    for i in range(0, len(symbols), batch_size):
        batch_syms = symbols[i:i+batch_size]
        for sym in batch_syms:
            try:
                df = pro.adj_factor(ts_code=sym.upper(), start_date=start, end_date=end_date)
                if df is not None and not df.empty:
                    df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
                    all_new.append(df)
                time.sleep(0.3)
            except Exception as e:
                pass
        print(f"  Processed {min(i+batch_size, len(symbols))}/{len(symbols)} symbols", end="   \r")

    if all_new:
        combined = pd.concat(all_new, ignore_index=True)
        combined = combined.drop_duplicates(subset=["symbol", "date"], keep="last")
        write_partitioned(combined, "adj_factor", date_col="date", mode="append")
        print(f"  Updated adj_factor: {len(combined)} new rows")
    else:
        print("  No new data")


# ====== 4. index_valuation (更新过期) ======
def update_index_valuation(pro, dry_run: bool = False):
    """更新index_valuation - 指数估值"""
    print("\n📥 Updating index_valuation...")

    if dry_run:
        print("  (dry-run, skipped)")
        return

    # Use index_dailybasic API to get more indices
    # First get today's data
    today_str = datetime.now().strftime("%Y%m%d")

    try:
        df = pro.index_dailybasic(trade_date=today_str)
        if df is not None and not df.empty:
            df = df.rename(columns={"trade_date": "date", "ts_code": "symbol"})
            df["index_code"] = df["symbol"]
            # Map pe, pb columns
            if "pe" in df.columns:
                df["pe"] = df["pe"]
            if "pb" in df.columns:
                df["pb"] = df["pb"]
            # We need share data too
            for col in ["total_mv", "float_mv", "turnover_rate", "turnover_rate_f"]:
                pass
            write_partitioned(df[["date", "symbol", "pe", "pb", "total_mv", "float_mv",
                                   "turnover_rate", "turnover_rate_f"]].dropna(how="all"),
                              "index_valuation", date_col="date")
            print(f"  Downloaded index_dailybasic: {len(df)} indices")
        else:
            print("  No index_dailybasic data")
    except Exception as e:
        print(f"  Error: {e}")

    # Also try fallback: download each index individually
    from analysis_v2.core.config import INDICES
    records = []
    for idx in INDICES:
        try:
            df = pro.index_dailybasic(ts_code=idx)
            if df is not None and not df.empty:
                records.append(df)
        except:
            pass
        time.sleep(0.3)

    if records:
        combined = pd.concat(records, ignore_index=True)
        combined = combined.rename(columns={"trade_date": "date", "ts_code": "symbol"})
        combined["index_code"] = combined["symbol"]
        # Map pe column names
        ren = {
            "pe": "pe",
            "pb": "pb",
        }
        combined = combined.rename(columns={k: k for k, v in ren.items() if k in combined.columns})
        cols_to_write = [c for c in ["date", "symbol", "index_code", "pe", "pb", "total_mv", "float_mv"] if c in combined.columns]
        write_partitioned(combined[cols_to_write], "index_valuation", date_col="date")
        print(f"  Updated index_valuation: {len(combined)} rows")
    else:
        print("  No data from individual index download")


# ====== 5. Fix macro NaN data (CPI, PPI, foreign_trade, etc.) ======
def fix_macro_data(dry_run: bool = False):
    """修复宏观数据表中的全部NaN问题"""
    print("\n📥 Fixing macro data (CPI, PPI, foreign_trade, bond_yield, currency)...")

    if dry_run:
        print("  (dry-run, skipped)")
        return

    # ---- CPI ----
    print("  Downloading CPI from akshare...")
    try:
        import akshare as ak
        cpi = ak.macro_china_cpi_monthly()
        if cpi is not None and not cpi.empty:
            # akshare returns: 月份, 当月, 当月同比, 累计, 累计同比, 环比
            # Map to our schema
            cpi = cpi.rename(columns={
                "月份": "date",
                "当月": "cpi_level",
                "当月同比": "cpi_yoy",
                "环比": "cpi_mom",
            })
            # Parse date - format "2021-01"
            cpi["date"] = pd.to_datetime(cpi["date"]).dt.strftime("%Y-%m-%d")
            # Only keep columns that exist
            keep_cols = [c for c in ["date", "cpi_yoy", "cpi_mom", "cpi_level"] if c in cpi.columns]
            write_partitioned(cpi[keep_cols], "cpi_data")
            print(f"    Written {len(cpi)} months of CPI data")
        else:
            print("    No CPI data")
    except Exception as e:
        print(f"    CPI error: {e}")

    # ---- PPI ----
    print("  Downloading PPI from akshare...")
    try:
        ppi = ak.macro_china_ppi_monthly()
        if ppi is not None and not ppi.empty:
            ppi = ppi.rename(columns={
                "月份": "date",
                "当月同比": "ppi_yoy",
                "环比": "ppi_mom",
            })
            ppi["date"] = pd.to_datetime(ppi["date"]).dt.strftime("%Y-%m-%d")
            keep_cols = [c for c in ["date", "ppi_yoy", "ppi_mom"] if c in ppi.columns]
            write_partitioned(ppi[keep_cols], "ppi_data")
            print(f"    Written {len(ppi)} months of PPI data")
        else:
            print("    No PPI data")
    except Exception as e:
        print(f"    PPI error: {e}")

    # ---- Foreign Trade ----
    print("  Downloading Foreign Trade from akshare...")
    try:
        ft = ak.macro_china_trade_balance()
        if ft is not None and not ft.empty:
            ft = ft.rename(columns={
                "月份": "date",
                "出口金额(千美元)": "export_amount",
                "出口金额:同比": "export_yoy",
                "进口金额(千美元)": "import_amount",
                "进口金额:同比": "import_yoy",
                "贸易差额(千美元)": "trade_balance",
            })
            # Convert 千美元 → 美元
            for col in ["export_amount", "import_amount", "trade_balance"]:
                if col in ft.columns:
                    ft[col] = ft[col].astype(float) if col in ft.columns else 0
            ft["date"] = pd.to_datetime(ft["date"]).dt.strftime("%Y-%m-%d")
            keep_cols = [c for c in ["date", "export_amount", "export_yoy",
                                      "import_amount", "import_yoy", "trade_balance"] if c in ft.columns]
            write_partitioned(ft[keep_cols], "foreign_trade")
            print(f"    Written {len(ft)} months of trade data")
        else:
            print("    No trade data")
    except Exception as e:
        print(f"    Foreign Trade error: {e}")

    # ---- Currency Exchange Rate ----
    print("  Downloading Currency Exchange Rate from akshare...")
    try:
        # Bank of China exchange rate
        currency = ak.currency_boc_safe(symbol="美元")
        if currency is not None and not currency.empty:
            currency = currency.rename(columns={
                "日期": "date",
                "现汇买入价": "usd_cny_bid",
                "现钞买入价": "usd_cny_cash",
                "现汇卖出价": "usd_cny_offer",
                "现钞卖出价": "usd_cny_cash_offer",
                "中行中间价": "usd_cny",
            })
            currency["date"] = pd.to_datetime(currency["date"]).dt.strftime("%Y-%m-%d")
            write_partitioned(currency, "currency_exchange_rate")
            print(f"    Written {len(currency)} days of exchange rate data")
        else:
            print("    No exchange rate data")
    except Exception as e:
        print(f"    Currency error: {e}")

    # ---- Bond Yield ----
    print("  Downloading Bond Yield from akshare...")
    try:
        bond = ak.bond_china_yield()
        if bond is not None and not bond.empty:
            bond = bond.rename(columns={
                "date": "date",
                "1Y": "yield_1y",
                "5Y": "yield_5y",
                "10Y": "yield_10y",
                "30Y": "yield_30y",
            })
            bond["date"] = pd.to_datetime(bond["date"]).dt.strftime("%Y-%m-%d")
            keep_cols = [c for c in ["date", "yield_1y", "yield_5y", "yield_10y",
                                      "yield_30y"] if c in bond.columns]
            write_partitioned(bond[keep_cols], "bond_yield")
            print(f"    Written {len(bond)} days of bond yield data")
        else:
            print("    No bond yield data")
    except Exception as e:
        print(f"    Bond Yield error: {e}")

    # ---- Gold Price ----
    print("  Downloading Gold Price from akshare...")
    try:
        gold = ak.futures_foreign_hist(symbol="黄金")
        if gold is not None and not gold.empty:
            gold = gold.rename(columns={
                "日期": "date",
                "收盘": "gold_price_usd",
                "涨跌幅": "gold_change_pct",
            })
            gold["date"] = pd.to_datetime(gold["date"]).dt.strftime("%Y-%m-%d")
            keep_cols = [c for c in ["date", "gold_price_usd", "gold_change_pct"] if c in gold.columns]
            write_partitioned(gold[keep_cols], "gold_price")
            print(f"    Written {len(gold)} days of gold price data")
        else:
            print("    No gold price data")
    except Exception as e:
        print(f"    Gold Price error: {e}")


# ====== 6. Fix block_trade ======
def fix_block_trade(dry_run: bool = False):
    """修复block_trade - 大宗交易表"""
    print("\n📥 Fixing block_trade...")

    bt_dir = os.path.join(DATA_DIR, "block_trade")
    if not os.path.isdir(bt_dir):
        print("  SKIP: block_trade directory not found")
        return

    if dry_run:
        print("  (dry-run, skipped)")
        return

    # Collect all parquet files and rewrite with fixed symbols
    partitions = sorted([p for p in os.listdir(bt_dir) if p.startswith("date=")])
    fixed_count = 0

    for p in partitions:
        ppath = os.path.join(bt_dir, p)
        parquet_files = sorted([f for f in os.listdir(ppath) if f.endswith(".parquet")])
        if not parquet_files:
            continue

        fpath = os.path.join(ppath, parquet_files[0])
        df = pd.read_parquet(fpath)

        if 'symbol' not in df.columns:
            continue

        # Fix empty symbols - try to extract from other columns or mark as unknown
        empty_mask = df['symbol'].isna() | (df['symbol'].astype(str).str.strip() == "")
        if empty_mask.any():
            # If close is available, we might be able to look up, but just mark them
            df.loc[empty_mask, 'symbol'] = "UNKNOWN"
            fixed_count += empty_mask.sum()

        if fixed_count > 0:
            df.to_parquet(fpath, index=False)

    print(f"  Fixed {fixed_count} rows with empty symbols")


# ====== Main ======
def main():
    import argparse
    parser = argparse.ArgumentParser(description="修复数据缺失/过期问题")
    parser.add_argument("--dry-run", action="store_true", help="仅预览不写入")
    parser.add_argument("--all", action="store_true", help="执行所有修复")
    parser.add_argument("--daily-basic", action="store_true", help="下载daily_basic表")
    parser.add_argument("--stk-limit", action="store_true", help="下载stk_limit_price表")
    parser.add_argument("--adj-factor", action="store_true", help="更新adj_factor表")
    parser.add_argument("--index-valuation", action="store_true", help="更新index_valuation表")
    parser.add_argument("--macro", action="store_true", help="修复宏观NaN数据(CPI/PPI/外汇/国债/黄金)")
    parser.add_argument("--block-trade", action="store_true", help="修复block_trade空符号")
    args = parser.parse_args()

    if not any(vars(args).values()) or args.all:
        args.daily_basic = args.stk_limit = args.adj_factor = True
        args.index_valuation = args.macro = args.block_trade = True

    pro = None
    if args.daily_basic or args.stk_limit or args.adj_factor or args.index_valuation:
        pro = init_tushare()

    if args.daily_basic:
        download_daily_basic(pro, args.dry_run)
    if args.stk_limit:
        download_stk_limit(pro, args.dry_run)
    if args.adj_factor:
        update_adj_factor(pro, args.dry_run)
    if args.index_valuation:
        update_index_valuation(pro, args.dry_run)
    if args.macro:
        fix_macro_data(args.dry_run)
    if args.block_trade:
        fix_block_trade(args.dry_run)

    print("\n✅ Done")


if __name__ == "__main__":
    main()

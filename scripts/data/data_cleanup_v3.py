#!/usr/bin/env python3
"""
数据综合修复 v3：修复 v2 回填后的所有遗留问题。

检查项：
1. Artifact 清理：stock_valuation_backup/, daily/daily/fund_nav/, 空分区, 重复空文件
2. Schema 归一化：bond_yield date 类型 (timestamp[ns] → date32)
3. 数据回填：margin_trading, money_flow, north_holdings, shibor_rate, bond_yield yield_1y
4. 最终验证

用法:
  python3 scripts/data/data_cleanup_v3.py [--dry-run] [--skip-backfill]
  --dry-run:      不下数据，只检查和报告问题
  --skip-backfill: 跳过数据回填（只做清理和 schema 修复）
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

DATA_DIR = Path("data_cache/market_data/daily")
DRY_RUN = "--dry-run" in sys.argv
SKIP_BACKFILL = "--skip-backfill" in sys.argv
TUSHARE_SLEEP = 0.35
TODAY = datetime.now().strftime("%Y-%m-%d")

# Stats
stats = {"cleanup": 0, "schema_fix": 0, "backfill": 0}


def log_action(action: str, msg: str):
    prefix = "[DRY-RUN] " if DRY_RUN else ""
    log.info(f"{prefix}{action}: {msg}")


def delete_path(path: Path, label: str) -> bool:
    """Delete a file or directory."""
    if DRY_RUN:
        log_action("DELETE", f"{label}: {path}")
        return True
    if path.is_file():
        path.unlink()
        stats["cleanup"] += 1
        log.info(f"  DELETED file: {path}")
        return True
    if path.is_dir():
        shutil.rmtree(path)
        stats["cleanup"] += 1
        log.info(f"  DELETED dir: {path}")
        return True
    return False


# ── Phase 1: Cleanup Artifacts ────────────────────────────────────


def phase1_cleanup():
    log.info("=" * 60)
    log.info("Phase 1: Artifact Cleanup")
    log.info("=" * 60)

    # 1a. stock_valuation_backup_20260702/
    backup_dir = DATA_DIR / "stock_valuation_backup_20260702"
    if backup_dir.exists():
        delete_path(backup_dir, "Duplicate stock_valuation backup")
    else:
        log.info("  stock_valuation_backup: already cleaned")

    # 1b. daily/daily/fund_nav/ (double-nested artifact)
    nested_fund_nav = DATA_DIR / "daily" / "fund_nav"
    if nested_fund_nav.exists():
        delete_path(nested_fund_nav, "Misplaced fund_nav")
    else:
        log.info("  daily/daily/fund_nav: already cleaned")

    # Also delete empty daily dir if it exists
    daily_dir = DATA_DIR / "daily"
    if daily_dir.exists() and not any(daily_dir.iterdir()):
        delete_path(daily_dir, "Empty daily dir after fund_nav removal")

    # 1c. shibor_rate/date=20260702 (empty partition, wrong format)
    bad_shibor = DATA_DIR / "shibor_rate" / "date=20260702"
    if bad_shibor.exists():
        has_files = len(list(bad_shibor.rglob("*.parquet"))) > 0
        if not has_files:
            delete_path(bad_shibor, "Empty shibor_rate partition")
        else:
            # Has data but wrong date format — rename
            log.warning(
                "  shibor/date=20260702 has data! Renaming needed (see Phase 3)"
            )
    else:
        log.info("  shibor/date=20260702: already cleaned")

    # 1d. stock_daily empty data.parquet duplicates
    sd_dir = DATA_DIR / "stock_daily"
    if sd_dir.exists():
        duplicates_found = 0
        for part_dir in sorted(sd_dir.iterdir()):
            if not part_dir.name.startswith("date="):
                continue
            files = sorted(part_dir.rglob("*.parquet"))
            if len(files) > 1:
                # Find empty files
                zero_rows = [
                    f for f in files if pq.ParquetFile(f).metadata.num_rows == 0
                ]
                for zf in zero_rows:
                    delete_path(zf, f"Empty {part_dir.name}/{zf.name}")
                    duplicates_found += 1
        if duplicates_found == 0:
            log.info("  stock_daily: no empty duplicates found")

    # 1e. pmi_index/data.parquet (all data already in partitions)
    pmi_flat = DATA_DIR / "pmi_index" / "data.parquet"
    if pmi_flat.exists():
        pf = pq.ParquetFile(pmi_flat)
        partition_dates = set(
            d.name.replace("date=", "")
            for d in (DATA_DIR / "pmi_index").iterdir()
            if d.name.startswith("date=")
        )
        df = pf.read().to_pandas()
        df["ds"] = df["date"].astype(str)
        all_in_partitions = df["ds"].isin(partition_dates).all()
        if all_in_partitions:
            delete_path(pmi_flat, "pmi_index/data.parquet (all data in partitions)")
        else:
            missing = df[~df["ds"].isin(partition_dates)]["ds"].tolist()
            log.warning(
                f"  pmi_index/data.parquet has {len(missing)} dates not in partitions: {missing[:5]}..."
            )
    else:
        log.info("  pmi_index/data.parquet: already cleaned")

    # 1f. etf_hist/data.parquet -> move to partitions
    etf_flat = DATA_DIR / "etf_hist" / "data.parquet"
    if etf_flat.exists():
        pf = pq.ParquetFile(etf_flat)
        df = pf.read().to_pandas()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        partition_dates = set(
            d.name.replace("date=", "")
            for d in (DATA_DIR / "etf_hist").iterdir()
            if d.name.startswith("date=")
        )
        moved = 0
        for _, row in df.iterrows():
            ds = str(row["date"])[:10]
            if ds in partition_dates:
                continue
            # Save to proper partition
            save_dir = DATA_DIR / "etf_hist" / f"date={ds}"
            save_path = save_dir / "data.parquet"
            if not DRY_RUN:
                save_dir.mkdir(parents=True, exist_ok=True)
                row_df = pd.DataFrame([row.to_dict()])
                # Ensure proper types
                if "etf_code" in row_df.columns:
                    row_df["etf_code"] = row_df["etf_code"].astype(str)
                row_df.to_parquet(save_path, index=False)
            log_action("MOVE", f"etf_hist {ds} → partition")
            moved += 1
            stats["cleanup"] += 1
        if moved > 0:
            delete_path(etf_flat, "etf_hist/data.parquet (moved to partitions)")
        else:
            log.info(
                "  etf_hist/data.parquet: all dates already in partitions, deleting flat file"
            )
            delete_path(etf_flat, "etf_hist/data.parquet (redundant)")
    else:
        log.info("  etf_hist/data.parquet: already cleaned")

    log.info(f"Phase 1 done: {stats['cleanup']} actions")


# ── Phase 2: Schema Normalization ─────────────────────────────────


def normalize_date_column(
    filepath: Path, target_type: pa.DataType = pa.date32()
) -> bool:
    """Normalize date column in a single parquet file to target_type."""
    try:
        pf = pq.ParquetFile(filepath)
        schema = pf.schema_arrow
        date_idx = schema.get_field_index("date")
        if date_idx < 0:
            return False
        field_type = pf.schema_arrow.field(date_idx).type
        if field_type == target_type:
            return False
        # Different type — need to convert
        table = pf.read()
        if table.num_rows > 0:
            date_col = table.column(date_idx)
            table = table.set_column(date_idx, "date", date_col.cast(target_type))
        else:
            # Empty table — just change schema
            new_fields = []
            for i in range(len(schema)):
                if i == date_idx:
                    new_fields.append(pa.field("date", target_type))
                else:
                    f = schema.field(i)
                    new_fields.append(pa.field(f.name, f.type))
            new_schema = pa.schema(new_fields)
            table = pa.table({f.name: pa.array([], type=f.type) for f in new_schema})
        pq.write_table(table, str(filepath), compression="snappy")
        return True
    except Exception as e:
        log.warning(f"  ERROR normalizing {filepath}: {e}")
        return False


def phase2_schema_normalization():
    log.info("=" * 60)
    log.info("Phase 2: Schema Normalization")
    log.info("=" * 60)

    # 2a. bond_yield: normalize date column to date32()
    bond_dir = DATA_DIR / "bond_yield"
    if not bond_dir.exists():
        log.warning("  bond_yield dir missing!")
        return

    parquet_files = sorted(bond_dir.rglob("*.parquet"))
    log.info(
        f"  bond_yield: checking {len(parquet_files)} files for date type mismatches..."
    )
    ts_ns_files = []
    date32_files = []
    for fp in parquet_files:
        try:
            pf = pq.ParquetFile(fp)
            date_idx = pf.schema_arrow.get_field_index("date")
            if date_idx >= 0:
                ft = str(pf.schema_arrow.field(date_idx).type)
                if "timestamp" in ft:
                    ts_ns_files.append(fp)
                else:
                    date32_files.append(fp)
        except Exception as e:
            log.warning(f"  ERROR reading {fp}: {e}")

    n_fix = len(ts_ns_files)
    log.info(f"  bond_yield: {len(date32_files)} date32(), {n_fix} timestamp[ns] files")
    if n_fix > 0:
        if DRY_RUN:
            log_action(
                "SCHEMA",
                f"Would fix {n_fix} bond_yield files: {ts_ns_files[0].parent.name}...{ts_ns_files[-1].parent.name}",
            )
        else:
            fixed = 0
            for fp in ts_ns_files:
                if normalize_date_column(fp, pa.date32()):
                    fixed += 1
            stats["schema_fix"] = fixed
            log.info(f"  bond_yield: fixed {fixed}/{n_fix} files")

    # 2b. Check all tables for date type mismatches
    log.info("  Checking all tables for date type mismatches...")
    for table_dir in sorted(DATA_DIR.iterdir()):
        if (
            not table_dir.is_dir()
            or table_dir.name.startswith("_")
            or table_dir.name.startswith(".")
        ):
            continue
        if table_dir.name in ("bond_yield",):  # already handled
            continue
        parquet_files = sorted(table_dir.rglob("*.parquet"))
        type_map = {}
        for fp in parquet_files:
            try:
                pf = pq.ParquetFile(fp)
                date_idx = pf.schema_arrow.get_field_index("date")
                if date_idx >= 0:
                    ft = str(pf.schema_arrow.field(date_idx).type)
                    type_map.setdefault(ft, []).append(fp)
            except Exception:
                pass
        if len(type_map) > 1:
            log.warning(f"  ** {table_dir.name}: {len(type_map)} date types found!")
            for ft, files in sorted(type_map.items(), key=lambda x: -len(x[1])):
                log.warning(f"    {ft}: {len(files)} files")

    log.info(f"Phase 2 done: {stats['schema_fix']} files fixed")


# ── Phase 3: Data Backfill ────────────────────────────────────────


def get_missing_list(table: str, start_after: str | None = None) -> list[str]:
    """Get list of dates that are missing data files (in partitions but no .parquet)."""
    tp = DATA_DIR / table
    if not tp.exists():
        return []
    missing: list[str] = []
    for d in sorted(tp.iterdir()):
        if not d.name.startswith("date="):
            continue
        ds = d.name.replace("date=", "")
        if start_after and ds <= start_after:
            continue
        parquet_files = list(d.rglob("*.parquet"))
        if not parquet_files:
            missing.append(ds)
    return missing


def backfill_margin_trading(pro) -> int:
    """Backfill empty margin_trading partitions via tushare margin_detail."""
    missing = get_missing_list("margin_trading", start_after="2026-05-07")
    if not missing:
        log.info("  margin_trading: no empty partitions")
        return 0

    today_s = TODAY.replace("-", "")
    try:
        cal = pro.trade_cal(start_date="20260101", end_date=today_s)
        trading_cal = (
            set(cal[cal["is_open"] == 1]["cal_date"].tolist())
            if "is_open" in cal.columns
            else set(cal["cal_date"].tolist())
        )
    except Exception:
        trading_cal = set()

    log.info(f"  margin_trading: backfilling {len(missing)} partitions...")
    total = 0
    for date_str in sorted(missing):
        ts_date = date_str.replace("-", "")
        if ts_date not in trading_cal:
            # Non-trading day — skip
            target_dir = DATA_DIR / "margin_trading" / f"date={date_str}"
            if not DRY_RUN and target_dir.exists() and not any(target_dir.iterdir()):
                target_dir.rmdir()
                log_action(
                    "CLEANUP",
                    f"margin_trading {date_str}: non-trading day, removed empty dir",
                )
            continue
        if DRY_RUN:
            log_action("BACKFILL", f"margin_trading {date_str}")
            total += 1
            continue
        try:
            df = pro.margin_detail(trade_date=ts_date)
            if df is None or df.empty:
                log.warning(f"  margin_trading {date_str}: no data")
                continue
            df = df.rename(
                columns={
                    "ts_code": "symbol",
                    "trade_date": "date",
                    "rzye": "margin_balance",
                    "rzmre": "margin_buy",
                    "rzche": "margin_repay",
                    "rqye": "short_balance",
                    "rqmcl": "short_sell",
                }
            )
            df["date"] = pd.to_datetime(date_str)
            result = df[
                [
                    "symbol",
                    "date",
                    "margin_balance",
                    "margin_buy",
                    "margin_repay",
                    "short_balance",
                    "short_sell",
                ]
            ].copy()
            result = result.dropna(subset=["symbol"])
            if not result.empty:
                save_dir = DATA_DIR / "margin_trading" / f"date={date_str}"
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / "data.parquet"
                # Use pyarrow for proper types
                arrow_table = pa.Table.from_pandas(result, preserve_index=False)
                pq.write_table(arrow_table, str(save_path), compression="snappy")
                total += 1
                log.info(f"    margin_trading {date_str}: {len(result)} rows")
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  margin_trading {date_str}: {e}")
            time.sleep(2)
    if total > 0:
        stats["backfill"] += total
    log.info(f"  margin_trading: saved {total} dates")
    return total


def backfill_money_flow(pro) -> int:
    """Backfill empty money_flow partition."""
    missing = get_missing_list("money_flow")
    if not missing:
        log.info("  money_flow: no empty partitions")
        return 0
    log.info(f"  money_flow: backfilling {len(missing)} partitions...")
    total = 0
    for date_str in sorted(missing):
        ts_date = date_str.replace("-", "")
        if DRY_RUN:
            log_action("BACKFILL", f"money_flow {date_str}")
            total += 1
            continue
        try:
            df = pro.moneyflow(trade_date=ts_date)
            if df is None or df.empty:
                continue
            df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
            df["date"] = pd.to_datetime(date_str)
            net_inflow = df.get("net_mf_amount", np.nan)
            result = pd.DataFrame(
                {
                    "symbol": df["symbol"],
                    "date": df["date"],
                    "net_inflow": net_inflow,
                    "super_large_net_inflow": df.get("buy_elg_amount", 0)
                    - df.get("sell_elg_amount", 0),
                    "large_net_inflow": df.get("buy_lg_amount", 0)
                    - df.get("sell_lg_amount", 0),
                    "medium_net_inflow": df.get("buy_md_amount", 0)
                    - df.get("sell_md_amount", 0),
                    "small_net_inflow": df.get("buy_sm_amount", 0)
                    - df.get("sell_sm_amount", 0),
                    "net_inflow_pct": np.nan,
                    "super_large_net_inflow_pct": np.nan,
                    "large_net_inflow_pct": np.nan,
                    "medium_net_inflow_pct": np.nan,
                    "small_net_inflow_pct": np.nan,
                    "_source": "tushare",
                }
            ).dropna(subset=["symbol"])
            if not result.empty:
                arrow_table = pa.Table.from_pandas(result, preserve_index=False)
                save_dir = DATA_DIR / "money_flow" / f"date={date_str}"
                save_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    arrow_table, str(save_dir / "data.parquet"), compression="snappy"
                )
                total += 1
                log.info(f"    money_flow {date_str}: {len(result)} rows")
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  money_flow {date_str}: {e}")
            time.sleep(2)
    if total > 0:
        stats["backfill"] += total
    log.info(f"  money_flow: saved {total} dates")
    return total


def backfill_north_holdings(pro) -> int:
    """Backfill empty north_holdings partitions."""
    missing = get_missing_list("north_holdings")
    if not missing:
        log.info("  north_holdings: no empty partitions")
        return 0
    log.info(f"  north_holdings: backfilling {len(missing)} partitions...")
    total = 0
    for date_str in sorted(missing):
        ts_date = date_str.replace("-", "")
        if DRY_RUN:
            log_action("BACKFILL", f"north_holdings {date_str}")
            total += 1
            continue
        try:
            df = pro.hk_hold(trade_date=ts_date)
            if df is None or df.empty:
                continue
            df = df.rename(
                columns={
                    "ts_code": "symbol",
                    "trade_date": "date",
                    "vol": "hold_shares",
                    "ratio": "hold_ratio",
                }
            )
            df["date"] = pd.to_datetime(date_str)
            result = pd.DataFrame(
                {
                    "symbol": df["symbol"],
                    "date": df["date"],
                    "hold_shares": df.get("hold_shares", np.nan),
                    "hold_ratio": df.get("hold_ratio", np.nan),
                    "hold_amount": np.nan,
                    "change_ratio": np.nan,
                }
            ).dropna(subset=["symbol"])
            if not result.empty:
                arrow_table = pa.Table.from_pandas(result, preserve_index=False)
                save_dir = DATA_DIR / "north_holdings" / f"date={date_str}"
                save_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    arrow_table, str(save_dir / "data.parquet"), compression="snappy"
                )
                total += 1
                log.info(f"    north_holdings {date_str}: {len(result)} rows")
            time.sleep(TUSHARE_SLEEP)
        except Exception as e:
            log.warning(f"  north_holdings {date_str}: {e}")
            time.sleep(2)
    if total > 0:
        stats["backfill"] += total
    log.info(f"  north_holdings: saved {total} dates")
    return total


def backfill_shibor_rate(trading_cal: set[str]) -> int:
    """Backfill missing shibor_rate dates. Try akshare first, then tushare."""
    # Get latest valid date
    tp = DATA_DIR / "shibor_rate"
    valid_dates = sorted(
        [
            d.name.replace("date=", "")
            for d in tp.iterdir()
            if d.name.startswith("date=")
            and "-" in d.name
            and list((d).rglob("*.parquet"))
        ],
        reverse=True,
    )
    latest_valid = valid_dates[0] if valid_dates else None
    if latest_valid is None:
        log.info("  shibor_rate: no valid data")
        return 0

    # Compute missing dates from latest_valid to today
    missing: list[str] = []
    current = pd.Timestamp(latest_valid) + pd.Timedelta(days=1)
    end = pd.Timestamp(TODAY)
    while current <= end:
        ds = current.strftime("%Y-%m-%d")
        ds_no_dash = current.strftime("%Y%m%d")
        if (
            not (tp / f"date={ds}").exists()
            and not (tp / f"date={ds_no_dash}").exists()
        ):
            if ds_no_dash in trading_cal:
                missing.append(ds)
        current += pd.Timedelta(days=1)

    if not missing:
        log.info("  shibor_rate: no missing dates")
        return 0

    log.info(f"  shibor_rate: backfilling {len(missing)} dates...")

    # Try akshare first
    try:
        import akshare as ak

        log.info("  shibor_rate: trying akshare...")
        sd = missing[0].replace("-", "")
        ed = missing[-1].replace("-", "")
        df = ak.rate_interbank(
            market="上海银行间同业拆放利率", symbol="Shibor人民币", indicator="全部"
        )
        if df is not None and not df.empty:
            log.info(f"    akshare: {len(df)} rows, cols={list(df.columns)}")
            # Map columns
            date_col = [c for c in df.columns if "日期" in c or "date" in c.lower()][0]
            total = 0
            for _, row in df.iterrows():
                raw_d = row[date_col]
                if isinstance(raw_d, str):
                    ds = raw_d[:10] if " " in raw_d else raw_d
                else:
                    ds = pd.Timestamp(raw_d).strftime("%Y-%m-%d")
                if ds not in missing:
                    continue
                result = pd.DataFrame(
                    [
                        {
                            "date": pd.to_datetime(ds),
                            "shibor_overnight": _safe_float(
                                row.get("ON", row.get("隔夜", np.nan))
                            ),
                            "shibor_1w": _safe_float(
                                row.get("1W", row.get("1周", np.nan))
                            ),
                            "shibor_2w": _safe_float(
                                row.get("2W", row.get("2周", np.nan))
                            ),
                            "shibor_1m": _safe_float(
                                row.get("1M", row.get("1月", np.nan))
                            ),
                            "shibor_3m": _safe_float(
                                row.get("3M", row.get("3月", np.nan))
                            ),
                            "shibor_6m": _safe_float(
                                row.get("6M", row.get("6月", np.nan))
                            ),
                            "shibor_9m": _safe_float(
                                row.get("9M", row.get("9月", np.nan))
                            ),
                            "shibor_1y": _safe_float(
                                row.get("1Y", row.get("1年", np.nan))
                            ),
                        }
                    ]
                )
                save_dir = DATA_DIR / "shibor_rate" / f"date={ds}"
                if not DRY_RUN:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    arrow_table = pa.Table.from_pandas(result, preserve_index=False)
                    pq.write_table(
                        arrow_table,
                        str(save_dir / "data.parquet"),
                        compression="snappy",
                    )
                total += 1
            if total > 0:
                stats["backfill"] += total
                log.info(f"    shibor_rate: saved {total} dates via akshare")
                return total
    except ImportError:
        log.info("    akshare not available, trying tushare...")
    except Exception as e:
        log.warning(f"    akshare failed: {e}")

    # Fallback: tushare
    try:
        import tushare as ts

        pro = ts.pro_api()
        sd = missing[0].replace("-", "")
        ed = missing[-1].replace("-", "")
        log.info(f"  shibor_rate: trying tushare {sd}–{ed}...")
        df = pro.shibor(start_date=sd, end_date=ed)
        if df is not None and not df.empty:
            total = 0
            for _, row in df.iterrows():
                raw = str(row["date"])
                ds = raw[:10] if " " in raw else raw
                result = pd.DataFrame(
                    [
                        {
                            "date": pd.to_datetime(ds),
                            "shibor_overnight": row.get("on", np.nan),
                            "shibor_1w": row.get("1w", np.nan),
                            "shibor_2w": row.get("2w", np.nan),
                            "shibor_1m": row.get("1m", np.nan),
                            "shibor_3m": row.get("3m", np.nan),
                            "shibor_6m": row.get("6m", np.nan),
                            "shibor_9m": row.get("9m", np.nan),
                            "shibor_1y": row.get("1y", np.nan),
                        }
                    ]
                )
                save_dir = DATA_DIR / "shibor_rate" / f"date={ds}"
                if not DRY_RUN:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    arrow_table = pa.Table.from_pandas(result, preserve_index=False)
                    pq.write_table(
                        arrow_table,
                        str(save_dir / "data.parquet"),
                        compression="snappy",
                    )
                total += 1
            if total > 0:
                stats["backfill"] += total
                log.info(f"    shibor_rate: saved {total} dates via tushare")
                return total
    except Exception as e:
        log.warning(f"    tushare shibor_rate failed: {e}")

    log.warning(f"    shibor_rate: all sources failed for {len(missing)} dates")
    return 0


def backfill_bond_yield_yield_1y() -> int:
    """Backfill yield_1y column from akshare bond_china_yield."""
    try:
        import akshare as ak
    except ImportError:
        log.warning("  bond_yield yield_1y: akshare not available")
        return 0

    log.info("  bond_yield yield_1y: fetching from akshare bond_china_yield...")
    try:
        df = ak.bond_china_yield()
    except Exception as e:
        log.warning(f"    failed: {e}")
        return 0

    # Filter to treasury curve only
    curve_col = [c for c in df.columns if "曲线名称" in c or "名称" in c]
    if curve_col:
        df = df[df[curve_col[0]].str.contains("国债", na=False)]

    total = 0
    for _, row in df.iterrows():
        raw_d = row["日期"]
        if isinstance(raw_d, (datetime, pd.Timestamp)):
            ds = raw_d.strftime("%Y-%m-%d")
        else:
            ds = str(raw_d)[:10]

        target_dir = DATA_DIR / "bond_yield" / f"date={ds}"
        target_file = target_dir / "data.parquet"
        if not target_file.exists():
            continue

        if DRY_RUN:
            log_action("BACKFILL", f"bond_yield {ds}: yield_1y")
            total += 1
            continue

        try:
            table = pq.read_table(target_file)
            df_existing = table.to_pandas()
            y1y = _safe_float(row.get("1年", np.nan))
            if pd.isna(y1y):
                continue  # no useful data for this date
            df_existing["yield_1y"] = y1y
            new_table = pa.Table.from_pandas(df_existing, preserve_index=False)
            # Fix date column type
            if new_table.schema.get_field_index("date") >= 0:
                ft = new_table.schema.field(
                    new_table.schema.get_field_index("date")
                ).type
                if str(ft) != "date32[day]":
                    new_table = new_table.set_column(
                        new_table.schema.get_field_index("date"),
                        "date",
                        new_table.column(new_table.schema.get_field_index("date")).cast(
                            pa.date32()
                        ),
                    )
            pq.write_table(new_table, str(target_file), compression="snappy")
            total += 1
        except Exception as e:
            log.warning(f"    bond_yield {ds}: error {e}")

    if total > 0:
        stats["backfill"] += total
        log.info(f"  bond_yield yield_1y: backfilled {total} dates")
    else:
        log.info(
            f"  bond_yield yield_1y: {total} dates backfilled (all had yield_1y=NaN from bond_china_yield)"
        )
    return total


def _safe_float(val):
    try:
        return float(val)
    except (ValueError, TypeError):
        return np.nan


# ── Phase 4: Verification ─────────────────────────────────────────


def phase4_verify():
    log.info("=" * 60)
    log.info("Phase 4: Verification")
    log.info("=" * 60)

    issues_found = 0

    for table_dir in sorted(DATA_DIR.iterdir()):
        if not table_dir.is_dir() or table_dir.name.startswith("_"):
            continue

        # Count partitions vs files
        partitions = sorted(
            [d.name for d in table_dir.iterdir() if d.name.startswith("date=")]
        )
        parquet_files = sorted(table_dir.rglob("*.parquet"))

        # Check for non-partition files
        non_partition = [
            f for f in parquet_files if "date=" not in str(f.relative_to(table_dir))
        ]

        # Check for empty partitions
        empty_partitions = []
        for p in partitions:
            pd_ = table_dir / p
            if not list(pd_.rglob("*.parquet")):
                empty_partitions.append(p)

        if non_partition:
            log.warning(
                f"  ** {table_dir.name}: {len(non_partition)} non-partition files"
            )
            issues_found += 1
        if empty_partitions:
            log.warning(
                f"  ** {table_dir.name}: {len(empty_partitions)} empty partitions"
            )
            issues_found += 1
        if (
            len(parquet_files) != len(partitions)
            and not non_partition
            and not empty_partitions
        ):
            log.warning(
                f"  ** {table_dir.name}: {len(partitions)} partitions vs {len(parquet_files)} files"
            )

    # Check for leftover artifact dirs
    artifacts = ["stock_valuation_backup_20260702", "daily"]
    for a in artifacts:
        if (DATA_DIR / a).exists():
            log.warning(f"  ** Artifact still exists: {a}")
            issues_found += 1

    if issues_found == 0:
        log.info("  ✓ All tables clean!")
    else:
        log.info(f"  ⚠ {issues_found} issue(s) remain")
    return issues_found


# ── Main ──────────────────────────────────────────────────────────


def main():
    log.info(f"Data Cleanup v3 (DRY_RUN={DRY_RUN}, SKIP_BACKFILL={SKIP_BACKFILL})")
    log.info(f"DATA_DIR={DATA_DIR}")

    phase1_cleanup()

    phase2_schema_normalization()

    if not SKIP_BACKFILL:
        import tushare as ts

        from analysis_v2.core.config import TUSHARE_TOKEN

        ts.set_token(TUSHARE_TOKEN)
        pro = ts.pro_api()

        log.info("=" * 60)
        log.info("Phase 3: Data Backfill")
        log.info("=" * 60)

        # Get trading calendar
        today_s = TODAY.replace("-", "")
        try:
            cal = pro.trade_cal(start_date="20200101", end_date=today_s)
            trading_cal = (
                set(cal[cal["is_open"] == 1]["cal_date"].tolist())
                if "is_open" in cal.columns
                else set(cal["cal_date"].tolist())
            )
        except Exception:
            trading_cal = set()
        log.info(f"  Trading calendar: {len(trading_cal)} days")

        backfill_margin_trading(pro)
        backfill_money_flow(pro)
        backfill_north_holdings(pro)
        backfill_shibor_rate(trading_cal)
        backfill_bond_yield_yield_1y()
    else:
        log.info("Skipping data backfill (--skip-backfill)")

    issues = phase4_verify()

    log.info("=" * 60)
    log.info("Summary:")
    log.info(f"  Phase 1 (cleanup): {stats['cleanup']} actions")
    log.info(f"  Phase 2 (schema):  {stats['schema_fix']} files fixed")
    log.info(f"  Phase 3 (backfill): {stats['backfill']} dates saved")
    log.info(f"  Phase 4 (verify):  {issues} issue(s) remain")
    log.info("=" * 60)


if __name__ == "__main__":
    main()

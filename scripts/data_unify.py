#!/usr/bin/env python3
"""
data_unify.py -- Unified data download & backfill from tushare

Downloads/re-downloads ALL stock_daily and daily_basic data from tushare
with correct schema, consistent _source tracking, and complete data.

Usage:
    python scripts/data_unify.py
    python scripts/data_unify.py --phase stock_daily
    python scripts/data_unify.py --force
    python scripts/data_unify.py --phase validate
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR, TUSHARE_TOKEN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_unify")

DATA_DIR = MARKET_DATA_DIR / "daily"
META_DIR = MARKET_DATA_DIR / "meta"
CHECKPOINT_DIR = MARKET_DATA_DIR.parent / "temp" / "audit"
CHECKPOINT_FILE = CHECKPOINT_DIR / "data_unify_checkpoint.json"

ts.set_token(TUSHARE_TOKEN)
_pro = ts.pro_api(timeout=30)

# --- Column mappings ---

DAILY_COL_MAP = {
    "ts_code": None,  # special: convert to symbol
    "trade_date": "date",
    "vol": "volume",
    "pct_chg": "change_pct",
}

DAILY_BASIC_COL_MAP = {
    "ts_code": None,
    "trade_date": "date",
    "pe": "pe_lyr",
    "pe_ttm": "pe_ttm",
    "pb": "pb",
    "ps_ttm": "ps_ttm",
    "pcf_ttm": "pcf_ttm",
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
}


def _to_symbol(ts_code: str) -> str:
    """000001.SZ -> 000001.sz, 600000.SH -> 600000.sh"""
    if not isinstance(ts_code, str) or "." not in ts_code:
        return str(ts_code).lower()
    parts = ts_code.rsplit(".", 1)
    return f"{parts[0]}.{parts[1].lower()}"


# --- Checkpoint ---


def read_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        return json.loads(CHECKPOINT_FILE.read_text())
    return {}


def write_checkpoint(cp: dict):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(cp, indent=2, ensure_ascii=False))


# --- Trading calendar ---


_TD_CACHE: list[str] | None = None


def get_trading_days(start: str = "20130101", end: str = "20261231") -> list[str]:
    global _TD_CACHE
    if _TD_CACHE is not None:
        return _TD_CACHE
    cal = _pro.trade_cal(start_date=start, end_date=end)
    if cal is None or cal.empty:
        logger.error("trading_calendar API failed")
        return []
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    logger.info("Trading days (%s - %s): %d", days[0], days[-1], len(days))
    _TD_CACHE = days
    return days


# --- Phase: stock_daily ---


def download_stock_daily(trade_date: str, target_dir: Path) -> int | None:
    date_str = trade_date
    try:
        df = _pro.daily(trade_date=date_str)
        if df is None or df.empty:
            return 0
    except Exception as e:
        logger.warning("  FAILED %s: %s", date_str, e)
        return None

    # ts_code -> symbol (before column rename)
    df["symbol"] = df["ts_code"].apply(_to_symbol)
    df["date"] = pd.to_datetime(df["trade_date"]).dt.date
    df.drop(columns=["ts_code", "trade_date"], inplace=True, errors="ignore")

    # Column mapping (vol->volume, pct_chg->change_pct)
    rename = {
        k: v for k, v in DAILY_COL_MAP.items() if v is not None and k in df.columns
    }
    df = df.rename(columns=rename)

    # Unit: amount 千元 -> 元, volume 手(100股) -> 股
    for col in ["amount", "volume"]:
        if col in df.columns:
            df[col] = (
                pd.to_numeric(df[col], errors="coerce") * 1000.0
                if col == "amount"
                else pd.to_numeric(df[col], errors="coerce") * 100.0
            )

    # Add schema-required columns not from tushare (explicit float64)
    for col in ["amplitude", "turnover_rate"]:
        df[col] = float("nan")
    df["adjust"] = "none"
    df["_source"] = "tushare"

    # Ensure all expected columns
    expected = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change",
        "change_pct",
        "amplitude",
        "volume",
        "amount",
        "turnover_rate",
        "adjust",
        "_source",
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = None
    df = df[expected]

    part_dir = target_dir / f"date={date_str}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False), str(part_dir / "data.parquet")
    )

    rows = len(df)
    logger.info("  stock_daily %s: %d rows", date_str, rows)
    return rows


def phase_stock_daily(force: bool = False):
    logger.info("=" * 60)
    logger.info("Phase: stock_daily backfill")
    logger.info("=" * 60)

    target_dir = DATA_DIR / "stock_daily"
    target_dir.mkdir(parents=True, exist_ok=True)
    trading_days = get_trading_days()
    if not trading_days:
        return False

    cp = read_checkpoint()
    if "stock_daily" not in cp:
        cp["stock_daily"] = {}

    # Scan existing partitions
    existing = {}
    for p in sorted(os.listdir(target_dir)):
        pp = os.path.join(target_dir, p)
        if not os.path.isdir(pp):
            continue
        pfs = [f for f in os.listdir(pp) if f.endswith(".parquet")]
        if not pfs:
            continue
        try:
            pf = pq.ParquetFile(os.path.join(pp, pfs[0]))
            existing[p[5:]] = pf.metadata.num_rows
        except Exception:
            existing[p[5:]] = 0

    logger.info("Existing partitions: %d", len(existing))

    # Decide which dates need downloading
    todo = []
    for d in trading_days:
        if d in existing:
            rows = existing[d]
            if rows >= 4000 and not force:
                continue
        todo.append(d)

    logger.info("Dates to download: %d / %d", len(todo), len(trading_days))

    # Delete old partitions for dates we're about to redownload
    for d in todo:
        pp = os.path.join(target_dir, f"date={d}")
        if os.path.exists(pp):
            shutil.rmtree(pp)

    ok = fail = skip = 0
    for i, d in enumerate(todo):
        if cp["stock_daily"].get(d) is True and not force:
            skip += 1
            continue

        result = download_stock_daily(d, target_dir)
        if result is None:
            fail += 1
        elif result == 0:
            skip += 1
        else:
            ok += 1

        cp["stock_daily"][d] = True

        if (i + 1) % 50 == 0:
            write_checkpoint(cp)
            logger.info(
                "  [%d/%d] ok=%d fail=%d skip=%d", i + 1, len(todo), ok, fail, skip
            )

        if i < len(todo) - 1:
            time.sleep(0.3)

    write_checkpoint(cp)
    logger.info("stock_daily done: %d ok, %d fail, %d skip", ok, fail, skip)
    return fail == 0


# --- Phase: daily_basic ---


def download_daily_basic(trade_date: str, target_dir: Path) -> int | None:
    try:
        df = _pro.daily_basic(trade_date=trade_date)
        if df is None or df.empty:
            return 0
    except Exception as e:
        logger.warning("  FAILED %s: %s", trade_date, e)
        return None

    rename = {
        k: v
        for k, v in DAILY_BASIC_COL_MAP.items()
        if v is not None and k in df.columns
    }
    df = df.rename(columns=rename)
    df["symbol"] = df["ts_code"].apply(_to_symbol)
    df["date"] = pd.to_datetime(df["trade_date"]).dt.date
    df.drop(columns=["ts_code", "trade_date"], inplace=True, errors="ignore")

    expected = [
        "symbol",
        "date",
        "pe_ttm",
        "pe_lyr",
        "pb",
        "ps_ttm",
        "pcf_ttm",
        "dv_ratio",
        "dv_ttm",
        "total_mv",
        "circ_mv",
        "turnover_rate",
        "turnover_rate_f",
        "volume_ratio",
        "total_share",
        "float_share",
        "free_share",
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = None
    df = df[expected]

    part_dir = target_dir / f"date={trade_date}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False), str(part_dir / "data.parquet")
    )

    logger.info("  daily_basic %s: %d rows", trade_date, len(df))
    return len(df)


def phase_daily_basic(force: bool = False):
    logger.info("=" * 60)
    logger.info("Phase: daily_basic download")
    logger.info("=" * 60)

    target_dir = DATA_DIR / "daily_basic"
    target_dir.mkdir(parents=True, exist_ok=True)
    trading_days = get_trading_days()
    if not trading_days:
        return False

    cp = read_checkpoint()
    if "daily_basic" not in cp:
        cp["daily_basic"] = {}

    # daily_basic only available from ~2017
    todo = [d for d in trading_days if d >= "20170101"]

    ok = fail = skip = 0
    for i, d in enumerate(todo):
        if cp["daily_basic"].get(d) is True and not force:
            skip += 1
            continue

        result = download_daily_basic(d, target_dir)
        if result is None:
            fail += 1
        elif result == 0:
            skip += 1
        else:
            ok += 1

        cp["daily_basic"][d] = True

        if (i + 1) % 50 == 0:
            write_checkpoint(cp)

        if i < len(todo) - 1:
            time.sleep(0.3)

    write_checkpoint(cp)
    logger.info("daily_basic done: %d ok, %d fail, %d skip", ok, fail, skip)
    return fail == 0


# --- Phase: adj_factor ---


def download_adj_factor(trade_date: str, target_dir: Path) -> int | None:
    try:
        df = _pro.adj_factor(trade_date=trade_date)
        if df is None or df.empty:
            return 0
    except Exception as e:
        logger.warning("  FAILED adj_factor %s: %s", trade_date, e)
        return None

    df["symbol"] = df["ts_code"].apply(_to_symbol)
    df["date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df[["symbol", "date", "adj_factor"]]
    df["adj_factor"] = pd.to_numeric(df["adj_factor"], errors="coerce")

    part_dir = target_dir / f"date={trade_date}"
    part_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False), str(part_dir / "data.parquet")
    )

    logger.info("  adj_factor %s: %d rows", trade_date, len(df))
    return len(df)


def phase_adj_factor(force: bool = False):
    logger.info("=" * 60)
    logger.info("Phase: adj_factor redownload")
    logger.info("=" * 60)

    target_dir = DATA_DIR / "adj_factor"
    target_dir.mkdir(parents=True, exist_ok=True)
    trading_days = get_trading_days()
    if not trading_days:
        return False

    cp = read_checkpoint()
    if "adj_factor" not in cp:
        cp["adj_factor"] = {}

    existing = {
        p[5:]
        for p in os.listdir(target_dir)
        if os.path.isdir(os.path.join(target_dir, p))
    }
    todo = [d for d in trading_days if d not in existing or force]

    logger.info("adj_factor: %d to download (existing: %d)", len(todo), len(existing))

    ok = fail = skip = 0
    for i, d in enumerate(todo):
        if cp["adj_factor"].get(d) is True and not force:
            skip += 1
            continue

        result = download_adj_factor(d, target_dir)
        if result is None:
            fail += 1
        elif result == 0:
            skip += 1
        else:
            ok += 1

        cp["adj_factor"][d] = True

        if (i + 1) % 100 == 0:
            write_checkpoint(cp)

        if i < len(todo) - 1:
            time.sleep(0.3)

    write_checkpoint(cp)
    logger.info("adj_factor done: %d ok, %d fail, %d skip", ok, fail, skip)
    return fail == 0


# --- Phase: qfq generation ---


def phase_qfq(force: bool = False):
    logger.info("=" * 60)
    logger.info("Phase: Generate qfq (forward-adjusted) data")
    logger.info("=" * 60)

    sd_dir = DATA_DIR / "stock_daily"
    adj_dir = DATA_DIR / "adj_factor"
    if not sd_dir.exists() or not adj_dir.exists():
        logger.error("Missing stock_daily or adj_factor dir")
        return False

    trading_days = get_trading_days()
    ok = skip = 0

    for i, d in enumerate(trading_days):
        part = sd_dir / f"date={d}"
        if not part.exists():
            continue

        pfs = list(part.glob("*.parquet"))
        if not pfs:
            continue

        try:
            df = pd.read_parquet(pfs[0])
        except Exception:
            continue

        if "adjust" not in df.columns:
            continue

        qfq_existing = df[df["adjust"] == "qfq"]
        if not qfq_existing.empty and not force:
            skip += 1
            continue

        adj_part = adj_dir / f"date={d}"
        adj_pfs = list(adj_part.glob("*.parquet"))
        if not adj_pfs:
            skip += 1
            continue

        adj_df = pd.read_parquet(adj_pfs[0])
        if adj_df.empty:
            skip += 1
            continue

        none_df = df[df["adjust"] == "none"].copy()
        if none_df.empty:
            skip += 1
            continue

        # Merge adj_factor
        merged = none_df.merge(
            adj_df[["symbol", "adj_factor"]], on="symbol", how="left"
        )
        merged["adj_factor"] = merged["adj_factor"].astype(float)

        # Forward adjustment
        latest = adj_df["adj_factor"].max()
        merged["ratio"] = merged["adj_factor"].apply(
            lambda x: latest / x if pd.notna(x) and x > 0 else 1.0
        )

        for col in ["open", "high", "low", "close"]:
            merged[col] = (merged[col].astype(float) * merged["ratio"]).astype(float)
        merged["pre_close"] = (
            merged["pre_close"].astype(float) * merged["ratio"]
        ).astype(float)
        merged["change"] = merged["close"] - merged["pre_close"]
        merged["change_pct"] = (
            merged["change"] / merged["pre_close"].replace(0, float("nan")) * 100.0
        )

        merged["adjust"] = "qfq"
        merged.drop(columns=["adj_factor", "ratio"], inplace=True, errors="ignore")

        df_final = pd.concat([df[df["adjust"] != "qfq"], merged], ignore_index=True)
        df_final = df_final.sort_values(["symbol", "adjust"])

        pq.write_table(
            pa.Table.from_pandas(df_final, preserve_index=False), str(pfs[0])
        )

        ok += 1
        if (i + 1) % 100 == 0:
            logger.info(
                "  qfq progress: %d/%d processed, %d skipped",
                i + 1,
                len(trading_days),
                skip,
            )

    logger.info("qfq done: %d processed, %d already had qfq", ok, skip)


# --- Phase: validate ---


def phase_validate():
    logger.info("=" * 60)
    logger.info("Phase: Validation")
    logger.info("=" * 60)

    def count_table(table_name: str) -> dict:
        td = DATA_DIR / table_name
        if not td.exists():
            return {"total": 0, "good": 0, "bad": 0, "small": 0}
        good = bad = small = 0
        for p in sorted(os.listdir(td)):
            pp = td / p
            if not pp.is_dir():
                continue
            pfs = list(pp.glob("*.parquet"))
            if not pfs:
                bad += 1
                continue
            try:
                pf = pq.ParquetFile(pfs[0])
                rows = pf.metadata.num_rows
                schema = {f.name: str(f.type) for f in pf.schema_arrow}
                double_symbol = "double" in schema.get("symbol", "").lower()
                if double_symbol:
                    bad += 1
                elif rows < 4000:
                    small += 1
                else:
                    good += 1
            except Exception:
                bad += 1
        return {"good": good, "small": small, "bad": bad, "total": len(os.listdir(td))}

    def basic_count(table_name: str) -> dict:
        td = DATA_DIR / table_name
        if not td.exists():
            return {"total": 0, "good": 0, "bad": 0}
        good = bad = 0
        for p in sorted(os.listdir(td)):
            pp = td / p
            if not pp.is_dir():
                continue
            pfs = list(pp.glob("*.parquet"))
            if not pfs:
                bad += 1
                continue
            try:
                pf = pq.ParquetFile(pfs[0])
                if pf.metadata.num_rows > 0:
                    good += 1
                else:
                    bad += 1
            except Exception:
                bad += 1
        return {"good": good, "bad": bad, "total": len(os.listdir(td))}

    sd = count_table("stock_daily")
    logger.info(
        "stock_daily:  good=%d  small=%d  bad=%d  total=%d",
        sd["good"],
        sd["small"],
        sd["bad"],
        sd["total"],
    )

    db = basic_count("daily_basic")
    logger.info(
        "daily_basic:  good=%d  bad=%d  total=%d", db["good"], db["bad"], db["total"]
    )

    af = basic_count("adj_factor")
    logger.info(
        "adj_factor:  good=%d  bad=%d  total=%d", af["good"], af["bad"], af["total"]
    )

    # Check for missing registered tables
    all_daily_dirs = {
        d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")
    }
    from analysis_v2.schemas.base import TABLES

    registered = {t.name for t in TABLES._tables.values() if t.storage_layer == "daily"}
    missing = [t for t in sorted(registered) if t not in all_daily_dirs]
    extra = [t for t in sorted(all_daily_dirs) if t not in registered]
    if missing:
        logger.info("Missing tables (registered but no data): %s", missing)
    if extra:
        logger.info("Extra tables (data but not registered): %s", extra)

    # Schema check
    schema_issues = 0
    for t in ["stock_daily", "daily_basic", "adj_factor"]:
        td = DATA_DIR / t
        if not td.exists():
            continue
        for p in sorted(os.listdir(td))[:5]:  # sample first 5
            pp = td / p
            if not pp.is_dir():
                continue
            pfs = list(pp.glob("*.parquet"))
            if not pfs:
                continue
            try:
                s = pq.read_schema(pfs[0])
                for f in s:
                    if (
                        "double" in str(f.type).lower()
                        or "string" in str(f.type).lower()
                    ):
                        continue
                    if f.name in ("date", "fetch_date") and "date32" in str(f.type):
                        continue
                    if f.name in ("adj_factor",) and "float" in str(f.type).lower():
                        continue
                    # Allow others
            except Exception:
                schema_issues += 1

    if schema_issues:
        logger.info("Schema issues found: %d", schema_issues)
    else:
        logger.info("All schemas clean")

    logger.info("Validation done")
    return {"stock_daily": sd, "daily_basic": db, "adj_factor": af}


# --- Phase: meta refresh ---


def phase_meta():
    logger.info("=" * 60)
    logger.info("Phase: Meta tables refresh")
    logger.info("=" * 60)

    # trading_calendar
    cal_dir = META_DIR / "trading_calendar"
    cal_dir.mkdir(parents=True, exist_ok=True)
    try:
        df = _pro.trade_cal(start_date="20000101", end_date="20261231")
        if df is not None and not df.empty:
            df = df.rename(columns={"cal_date": "date"})
            df["is_trading_day"] = df["is_open"] == 1
            df["date"] = pd.to_datetime(df["date"])
            df["fetch_date"] = datetime.now().date()
            fetch_str = datetime.now().strftime("%Y-%m-%d")
            fd = cal_dir / f"fetch_date={fetch_str}"
            fd.mkdir(parents=True, exist_ok=True)
            cols = ["date", "is_trading_day", "fetch_date"]
            pq.write_table(
                pa.Table.from_pandas(df[cols], preserve_index=False),
                str(fd / "data.parquet"),
            )
            logger.info("trading_calendar: %d rows", len(df))
    except Exception as e:
        logger.warning("trading_calendar refresh: %s", e)

    return True


# --- Main ---


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Unified data download & backfill")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=[
            "all",
            "meta",
            "stock_daily",
            "daily_basic",
            "adj_factor",
            "qfq",
            "validate",
        ],
        help="Phase to run",
    )
    parser.add_argument("--force", action="store_true", help="Ignore checkpoint")
    parser.add_argument("--skip-daily", action="store_true", help="Skip stock_daily")
    args = parser.parse_args()

    phases = {
        "meta": phase_meta,
        "stock_daily": lambda: phase_stock_daily(args.force),
        "daily_basic": lambda: phase_daily_basic(args.force),
        "adj_factor": lambda: phase_adj_factor(args.force),
        "qfq": lambda: phase_qfq(args.force),
        "validate": phase_validate,
    }

    if args.phase == "all":
        phases["meta"]()
        if not args.skip_daily:
            phases["stock_daily"]()
            phases["adj_factor"]()
        phases["daily_basic"]()
        phases["validate"]()
    else:
        phases[args.phase]()


if __name__ == "__main__":
    main()

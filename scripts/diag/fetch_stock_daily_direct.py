"""Direct tushare batch fetch for stock_daily, bypassing router fallback.

Strategy: call tushare pro.daily(trade_date=...) once for full market,
then for each adjust (qfq/hfq/none) compute OHLC and upsert_write.

Usage:
  uv run python3 scripts/diag/fetch_stock_daily_direct.py --dates 2026-07-20 2026-07-21
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.core.store.normalize import compute_missing_derived_fields
from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.data_download.config import DEFAULT_BASE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fetch_stock_daily_direct")

ADJ_FACTORS = {"qfq", "hfq", "none"}
SOURCE = "tushare"


def _table_dir(mgr: StoreManager, date: str) -> Path:
    p = mgr._partition.raw_partition_path(
        "stock_daily",
        storage_layer="daily",
        partition_by="date",
        partition_value=date,
    )
    if p is None:
        raise RuntimeError(f"cannot resolve table_dir for {date}")
    return p


def _is_corrupt_or_incomplete(table_dir: Path, expected_min_rows: int = 15000) -> tuple[bool, int]:
    if not table_dir.exists():
        return True, 0
    files = sorted(table_dir.glob("*.parquet"))
    if not files:
        return True, 0
    total = 0
    for f in files:
        try:
            total += pq.read_table(str(f)).num_rows
        except Exception as exc:
            log.warning("  %s is corrupt: %s", f.name, exc)
            return True, total
    if total < expected_min_rows:
        log.warning("  total rows %d < %d, will replace", total, expected_min_rows)
        return True, total
    return False, total


def _clean(table_dir: Path, date: str) -> int:
    if not table_dir.exists():
        return 0
    n = 0
    for f in table_dir.glob("*.parquet"):
        log.warning("[%s] removing %s", date, f.name)
        f.unlink()
        n += 1
    return n


def _fetch_one_adjust(adapter: TushareDataSource, ts_date: str, symbols: list[str], adj: str) -> pd.DataFrame:
    """Fetch one adjust via pro.daily batch + adj_factor; return unified-schema DataFrame."""
    t0 = time.time()
    raw = adapter._pro.daily(trade_date=ts_date)
    log.info("  pro.daily(%s) -> %d rows in %.1fs", ts_date, 0 if raw is None else len(raw), time.time() - t0)
    if raw is None or raw.empty:
        return pd.DataFrame()
    # daily_basic: turnover_rate, total_share, circ_mv
    t0 = time.time()
    db = adapter._pro.daily_basic(
        trade_date=ts_date,
        fields="ts_code,turnover_rate,total_share,circ_mv",
    )
    log.info("  daily_basic(%s) -> %d rows in %.1fs", ts_date, 0 if db is None else len(db), time.time() - t0)
    db_map_tr: dict[str, float] = {}
    if db is not None and not db.empty:
        for _, r in db.iterrows():
            sym = str(r["ts_code"]).upper()
            tr = r.get("turnover_rate")
            if pd.notna(tr):
                db_map_tr[sym] = float(tr)
    df = raw.copy()
    df["symbol"] = df["ts_code"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d").dt.date

    symbol_set = set(s.upper() for s in symbols)
    df = df[df["symbol"].isin(symbol_set)].copy()
    log.info("  after pool filter (%d symbols): %d rows", len(symbol_set), len(df))
    df["turnover_rate"] = df["symbol"].map(db_map_tr)

    if adj in ("qfq", "hfq"):
        t0 = time.time()
        adj_raw = adapter._pro.adj_factor(trade_date=ts_date)
        log.info("  adj_factor(%s) -> %d rows in %.1fs", ts_date, 0 if adj_raw is None else len(adj_raw), time.time() - t0)
        if adj_raw is None or adj_raw.empty:
            log.warning("  adj_factor empty, fall back to none pricing for %s", adj)
        else:
            adj_raw = adj_raw.copy()
            adj_raw["symbol"] = adj_raw["ts_code"].astype(str).str.upper()
            af_map = dict(zip(adj_raw["symbol"], adj_raw["adj_factor"].astype(float)))
            df["af"] = df["symbol"].map(af_map)
            if adj == "hfq":
                scale = df["af"]
            else:  # qfq: scale to latest factor
                latest = (
                    df.sort_values(["symbol", "trade_date"])
                    .groupby("symbol")["af"]
                    .last()
                )
                scale = df["symbol"].map(latest) / df["af"]
            for col in ("open", "high", "low", "close"):
                df[col] = pd.to_numeric(df[col], errors="coerce") * scale

    # Base columns
    df["pre_close"] = pd.to_numeric(df["pre_close"], errors="coerce")
    df["change"] = pd.to_numeric(df["change"], errors="coerce")
    df["change_pct"] = pd.to_numeric(df["pct_chg"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["high"] = pd.to_numeric(df["high"], errors="coerce")
    df["low"] = pd.to_numeric(df["low"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["vol"], errors="coerce") * 100  # hand -> share
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000  # k yuan -> yuan
    df["amplitude"] = (
        (df["high"] - df["low"]) / df["pre_close"].replace(0, np.nan) * 100
    ).round(2)
    df["adjust"] = adj
    df["_source"] = SOURCE
    return df


def _combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    wanted = [
        "symbol", "date", "open", "high", "low", "close",
        "pre_close", "change", "change_pct", "amplitude",
        "volume", "amount", "turnover_rate", "adjust", "_source",
    ]
    for c in wanted:
        if c not in out.columns:
            out[c] = None
    out = out[wanted]
    out["symbol"] = out["symbol"].astype(str).str.upper()
    # date must be datetime64[ns] for schema; .dt.date produces python object which writes as null
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["adjust"] = out["adjust"].astype(str)
    out = compute_missing_derived_fields(out)
    return out


def fix_one_date(date: str, symbols: list[str]) -> dict:
    mgr = StoreManager(base_dir=DEFAULT_BASE_DIR, table_registry=TABLES)
    table_dir = _table_dir(mgr, date)
    needs, current = _is_corrupt_or_incomplete(table_dir)
    if needs:
        log.info("[%s] needs replace (current rows=%d)", date, current)
        _clean(table_dir, date)
    else:
        log.info("[%s] already OK (rows=%d), skip", date, current)
        df = mgr.read("stock_daily", where={"date": date})
        return {
            "date": date, "rows": int(df.shape[0]), "ok": True,
            "skipped": True,
            "adjust_counts": df["adjust"].value_counts().to_dict() if "adjust" in df.columns else {},
        }

    adapter = TushareDataSource()
    adapter._ensure_pro()
    ts_date = date.replace("-", "")
    parts = []
    for adj in sorted(ADJ_FACTORS):
        try:
            part = _fetch_one_adjust(adapter, ts_date, symbols, adj)
            if not part.empty:
                parts.append(part)
                log.info("  adjust=%s: %d rows", adj, len(part))
        except Exception as exc:
            log.error("  adjust=%s failed: %s", adj, exc)
            import traceback
            log.error(traceback.format_exc())
    combined = _combine(parts)
    if combined.empty:
        log.error("[%s] no data fetched", date)
        return {"date": date, "rows": 0, "ok": False}
    n = mgr.upsert_write("stock_daily", combined, partition_value=date)
    log.info("[%s] upsert_write returned %d", date, n)
    df = mgr.read("stock_daily", where={"date": date})
    out = {"date": date, "rows": int(df.shape[0]), "cols": int(df.shape[1]), "ok": True}
    if "adjust" in df.columns:
        out["adjust_counts"] = df["adjust"].value_counts().to_dict()
    nulls = df.isna().sum()
    out["null_cols"] = {k: int(v) for k, v in nulls.items() if v > 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--pool", default="SMALL")
    args = ap.parse_args()

    from analysis_v2.core.symbols import get_stock_pool
    symbols = get_stock_pool(args.pool, date=args.dates[-1])
    log.info("Using pool=%s: %d symbols", args.pool, len(symbols))

    overall = time.time()
    for d in args.dates:
        log.info("=== Fixing %s ===", d)
        t0 = time.time()
        try:
            r = fix_one_date(d, symbols)
            log.info("[%s] done in %.1fs: %s", d, time.time() - t0, r)
        except Exception as exc:
            log.error("[%s] failed: %s", d, exc)
            import traceback
            log.error(traceback.format_exc())
    log.info("=== All dates done in %.1fs ===", time.time() - overall)


if __name__ == "__main__":
    main()

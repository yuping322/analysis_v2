"""stock_valuation backfill from daily_basic.

Earlier bug run dropped 13 columns (only 5 left: symbol,date,pe_ratio,pb_ratio,ps_ratio).
This script recovers ALL columns that have a daily_basic equivalent.

Column mapping (target in sv <- source in db):
- pe_ratio              <- pe_ttm
- pb_ratio              <- pb
- ps_ratio              <- ps_ttm
- pe_ttm                <- pe_ttm
- dv_ratio              <- dv_ratio
- dv_ttm                <- dv_ttm
- turnover_rate         <- turnover_rate
- market_cap            <- total_mv
- circulating_market_cap<- circ_mv
- total_shares          <- total_share
- circulating_shares    <- circulating_shares
- _source               <- _source

Columns NOT recoverable (db has no equivalent):
- pub_date, pcf_ratio, peg_ratio, turnover_ratio

Usage:
    uv run python3 scripts/data/backfill_valuation_pe_pb_ps.py \
        --start 2013-01-04 --end 2026-07-22
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import duckdb
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.core.config import MARKET_DATA_DIR

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("backfill_pepbps")

SV_ROOT = MARKET_DATA_DIR / "daily" / "stock_valuation"
DB_ROOT = MARKET_DATA_DIR / "daily" / "daily_basic"

# (target_col, source_col_in_db)
# db field name -> sv field name. Identity columns marked with same name.
LOCAL_COLS = [
    ("pe_ratio", "pe_ttm"),
    ("pb_ratio", "pb"),
    ("ps_ratio", "ps_ttm"),
    ("pe_ttm", "pe_ttm"),
    ("dv_ratio", "dv_ratio"),
    ("dv_ttm", "dv_ttm"),
    ("turnover_rate", "turnover_rate"),
    ("market_cap", "total_mv"),
    ("circulating_market_cap", "circ_mv"),
    ("total_shares", "total_share"),
    ("circulating_shares", "circulating_shares"),
    ("_source", "_source"),
]


def _month_ranges(start: str, end: str) -> list[tuple[str, str]]:
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    months: list[tuple[str, str]] = []
    cur = start_dt.replace(day=1)
    while cur <= end_dt:
        nxt = cur + pd.offsets.MonthBegin(1)
        m_end = min(nxt - pd.Timedelta(days=1), end_dt)
        months.append((cur.strftime("%Y-%m-%d"), m_end.strftime("%Y-%m-%d")))
        cur = nxt
    return months


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-04")
    parser.add_argument("--end", default="2026-07-22")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    con = duckdb.connect()
    months = _month_ranges(args.start, args.end)
    print(f"{len(months)} months to process", flush=True)

    sv_glob = str(SV_ROOT / "date=*" / "data.parquet")
    db_glob = str(DB_ROOT / "date=*" / "data.parquet")

    # Discover full sv schema
    sv_cols_df = con.execute(
        f"""
        SELECT column_name FROM (
          DESCRIBE SELECT * FROM read_parquet('{sv_glob}', hive_partitioning=1, union_by_name=true)
        )
        """
    ).fetchall()
    sv_cols = [c[0] for c in sv_cols_df]
    print(f"sv schema ({len(sv_cols)} cols): {sv_cols}", flush=True)

    db_cols_df = con.execute(
        f"""
        SELECT column_name FROM (
          DESCRIBE SELECT * FROM read_parquet('{db_glob}', hive_partitioning=1, union_by_name=true)
        )
        """
    ).fetchall()
    db_cols = [c[0] for c in db_cols_df]
    print(f"db schema ({len(db_cols)} cols): {db_cols}", flush=True)

    total_filled = 0
    n_partitions_updated = 0
    per_col_totals = {tgt: 0 for tgt, _ in LOCAL_COLS}

    for m_start, m_end in months:
        t = time.time()
        sv = con.execute(
            f"""
            SELECT * FROM read_parquet('{sv_glob}', hive_partitioning=1, union_by_name=true)
            WHERE date >= DATE '{m_start}' AND date <= DATE '{m_end}'
            """
        ).df()
        src_cols_needed = sorted({s for _, s in LOCAL_COLS})
        db_cols_sql = ", ".join(["symbol", "date", *src_cols_needed])
        db = con.execute(
            f"""
            SELECT {db_cols_sql} FROM read_parquet('{db_glob}', hive_partitioning=1, union_by_name=true)
            WHERE date >= DATE '{m_start}' AND date <= DATE '{m_end}'
            """
        ).df()

        if sv.empty:
            print(
                f"  [{m_start} ~ {m_end}] no sv data ({time.time() - t:.1f}s)",
                flush=True,
            )
            continue
        if db.empty:
            print(
                f"  [{m_start} ~ {m_end}] no db data ({time.time() - t:.1f}s)",
                flush=True,
            )
            continue

        out = sv.copy()
        for tgt, src in LOCAL_COLS:
            if tgt not in out.columns:
                # Add missing target column (e.g. dropped in earlier bad run)
                out[tgt] = pd.NA
            if src not in db.columns:
                continue
            joined = out.merge(
                db[["date", "symbol", src]].rename(columns={src: "_src"}),
                on=["date", "symbol"],
                how="left",
            )
            mask = joined[tgt].isna() & joined["_src"].notna()
            n_filled = int(mask.sum())
            joined.loc[mask, tgt] = joined.loc[mask, "_src"]
            joined = joined.drop(columns=["_src"])
            out = joined
            per_col_totals[tgt] += n_filled
            total_filled += n_filled

        # Ensure all sv_cols present in correct order (preserve canonical schema)
        for c in sv_cols:
            if c not in out.columns:
                out[c] = pd.NA
        out = out[sv_cols]

        out["date"] = pd.to_datetime(out["date"])
        for date_val, df_part in out.groupby("date"):
            partition_str = date_val.strftime("%Y-%m-%d")
            if not args.dry_run:
                import os

                tmp_path = SV_ROOT / f"date={partition_str}" / "data.tmp.parquet"
                final_path = SV_ROOT / f"date={partition_str}" / "data.parquet"
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                con.register("df_part_view", df_part)
                con.execute(
                    f"COPY (SELECT * FROM df_part_view) TO '{tmp_path}' (FORMAT PARQUET)"
                )
                os.replace(tmp_path, final_path)
                con.unregister("df_part_view")
            n_partitions_updated += 1

        print(
            f"  [{m_start} ~ {m_end}] done in {time.time() - t:.1f}s "
            f"(filled={total_filled} parts={n_partitions_updated})",
            flush=True,
        )

    print(flush=True)
    for tgt, _ in LOCAL_COLS:
        print(f"  {tgt}: {per_col_totals[tgt]} filled", flush=True)
    if args.dry_run:
        print(
            f"[DRY-RUN] would fill {total_filled} values across {n_partitions_updated} partitions",
            flush=True,
        )
    else:
        print(
            f"DONE: filled {total_filled} values across {n_partitions_updated} partitions",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

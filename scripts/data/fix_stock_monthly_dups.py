"""一次性脚本：去重 stock_monthly 表的 PK 重复行。

Bug：76/87 partition 在过去写入时未做 PK 去重，导致每个 partition 50% 重复行
（每个 symbol×date 组合出现 2 次，所有字段完全相同）。

修复：读 → drop_duplicates → 原子写回。

用法：
  uv run python3 scripts/data/fix_stock_monthly_dups.py --dry-run
  uv run python3 scripts/data/fix_stock_monthly_dups.py
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("fix_stock_monthly")

TABLE = "stock_monthly"
PK = ["symbol", "date"]


def fix_one(fp: str) -> dict:
    fp = Path(fp)
    try:
        df = pq.ParquetFile(fp).read().to_pandas()
        if df.empty:
            return {"path": str(fp), "action": "skipped", "reason": "empty"}

        if not all(c in df.columns for c in PK):
            return {"path": str(fp), "action": "skipped", "reason": "missing PK cols"}

        n_before = len(df)
        n_dups = df.duplicated(subset=PK).sum()
        # Also check if re-type is needed (large_string → string)
        pf = pq.ParquetFile(fp)
        needs_type_fix = any(
            str(f.type) == "large_string"
            for f in pf.schema_arrow
            if f.name in {"symbol", "_source", "adjust"}
        )
        # And check if column order matches schema order
        schema_order = [
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "turnover_rate",
            "adjust",
            "_source",
            "date",
        ]
        actual_order = [f.name for f in pf.schema_arrow]
        needs_order_fix = actual_order != [c for c in schema_order if c in actual_order]
        if n_dups == 0 and not needs_type_fix and not needs_order_fix:
            return {
                "path": str(fp),
                "action": "skipped",
                "reason": "no dups, schema ok",
                "rows": n_before,
            }

        if n_dups > 0:
            df = df.drop_duplicates(subset=PK, keep="last").reset_index(drop=True)
        n_after = len(df)

        # Write back with explicit schema matching the registered schema types
        # stock_monthly schema order (matches registered schema):
        #   symbol, open, high, low, close, volume, amount,
        #   turnover_rate, adjust, _source, date
        schema_order = [
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "turnover_rate",
            "adjust",
            "_source",
            "date",
        ]
        present_cols = [c for c in schema_order if c in df.columns]

        # Build schema from present cols
        type_map = {
            "symbol": pa.string(),
            "open": pa.float64(),
            "high": pa.float64(),
            "low": pa.float64(),
            "close": pa.float64(),
            "volume": pa.float64(),
            "amount": pa.float64(),
            "turnover_rate": pa.float64(),
            "adjust": pa.string(),
            "date": pa.date32(),
            "_source": pa.string(),
        }
        fields = [pa.field(c, type_map[c]) for c in present_cols]
        schema = pa.schema(fields)
        table = pa.Table.from_pandas(
            df[present_cols], preserve_index=False, schema=schema
        )

        tmp_fp = fp.with_suffix(".tmp")
        pq.write_table(table, tmp_fp, compression="snappy")
        tmp_fp.replace(fp)

        return {
            "path": str(fp),
            "action": "fixed",
            "rows_before": n_before,
            "rows_after": n_after,
            "dups_removed": n_dups,
        }
    except Exception as e:
        return {"path": str(fp), "action": "error", "reason": str(e)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = sorted(
        glob.glob("data_cache/market_data/daily/stock_monthly/date=*/data.parquet")
    )
    print(f"partitions: {len(files)}")

    if args.dry_run:
        total_dups = 0
        n_parts_with_dups = 0
        for fp in files:
            try:
                df = pq.ParquetFile(fp).read().to_pandas()
                if not all(c in df.columns for c in PK):
                    continue
                d = df.duplicated(subset=PK).sum()
                if d > 0:
                    total_dups += d
                    n_parts_with_dups += 1
            except Exception:
                pass
        print(f"partitions with dups: {n_parts_with_dups}")
        print(f"total dup rows: {total_dups}")
        return 0

    t0 = time.time()
    fixed = 0
    skipped = 0
    errors = 0
    total_dups_removed = 0
    for fp in files:
        r = fix_one(fp)
        action = r["action"]
        if action == "fixed":
            fixed += 1
            total_dups_removed += r["dups_removed"]
            logger.info(
                f"fixed {r['path']}: {r['rows_before']} → {r['rows_after']} "
                f"(removed {r['dups_removed']} dups)"
            )
        elif action == "skipped":
            skipped += 1
        else:
            errors += 1
            logger.error(f"error: {r}")
    print()
    print(f"DONE in {time.time() - t0:.0f}s")
    print(f"  fixed: {fixed}, skipped: {skipped}, errors: {errors}")
    print(f"  total dup rows removed: {total_dups_removed}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

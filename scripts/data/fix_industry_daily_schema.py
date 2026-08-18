"""一次性脚本：修复 industry_daily 表 12 个 schema drift partition。

Bug 现场：
  - 12 个 partition (2026-07-02~07-17 期间) 写入时 tushare 适配器只把
    `trade_date → date` 做了映射，没把 `ts_code → industry_code` 等映射到
    schema 标准字段。结果是磁盘上列名是 tushare raw (`ts_code/name/pct_change/vol`)
    而 schema 期望 (`industry_code/industry_name/change_pct/volume`)。

修复策略：
  并行 IO 读 12 个 partition，原地做 col_map 然后原子写回。

用法：
  uv run python3 scripts/data/fix_industry_daily_schema.py --dry-run
  uv run python3 scripts/data/fix_industry_daily_schema.py
"""

from __future__ import annotations

import argparse
import glob
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("fix_industry_daily")

TABLE = "industry_daily"
SCHEMA_COLS = {
    "industry_code",
    "industry_name",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "change_pct",
    "_source",
}
COL_MAP = {
    "ts_code": "industry_code",
    "name": "industry_name",
    "pct_change": "change_pct",
    "vol": "volume",
    # 'change' 丢弃 (schema 没有对应字段)
}


def fix_one(fp: str) -> dict:
    fp = Path(fp)
    try:
        df = pq.ParquetFile(fp).read().to_pandas()
        if df.empty:
            return {"path": str(fp), "action": "skipped", "reason": "empty"}

        cols = set(df.columns)
        forbidden = {
            "ts_code",
            "pct_change",
            "vol",
            "name",
            "change",
            "float_mv",
            "total_mv",
            "pe",
            "pb",
        }
        has_tushare_raw = bool(cols & forbidden)

        # If no tushare raw cols AND schema cols already present → still check
        # column physical type (large_string vs string).
        if not has_tushare_raw:
            missing_schema = SCHEMA_COLS - cols
            if not missing_schema - {"_source"}:
                # Check if any string column is large_string (physical type mismatch)
                pf = pq.ParquetFile(fp)
                needs_type_fix = False
                for field in pf.schema_arrow:
                    if field.name in {"industry_code", "industry_name", "_source"}:
                        if str(field.type) == "large_string":
                            needs_type_fix = True
                            break
                if not needs_type_fix:
                    return {
                        "path": str(fp),
                        "action": "skipped",
                        "reason": "already schema-aligned",
                    }

        # Apply col_map (only renames raw tushare cols to schema)
        df = df.rename(columns={k: v for k, v in COL_MAP.items() if k in df.columns})

        # Drop extras (any col still not in SCHEMA_COLS)
        extras = [c for c in df.columns if c not in SCHEMA_COLS]
        if extras:
            df = df.drop(columns=extras)

        # If duplicated columns after rename (e.g., schema col existed alongside raw)
        # the .rename above may have produced duplicates. Strip them.
        if df.columns.duplicated().any():
            df = df.loc[:, ~df.columns.duplicated(keep="first")]

        # Reorder to schema order + ensure all expected cols present
        for c in SCHEMA_COLS:
            if c not in df.columns:
                df[c] = pd.NA
        ordered = [
            c
            for c in [
                "industry_code",
                "industry_name",
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "change_pct",
                "_source",
            ]
            if c in df.columns
        ]
        df = df[ordered]

        # Convert to Arrow Table for write — explicit schema so column types
        # match the registered schema (string vs large_string etc.).
        import pyarrow as pa

        schema = pa.schema(
            [
                ("industry_code", pa.string()),
                ("industry_name", pa.string()),
                ("date", pa.date32()),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
                ("amount", pa.float64()),
                ("change_pct", pa.float64()),
                ("_source", pa.string()),
            ]
        )
        table = pa.Table.from_pandas(df, preserve_index=False, schema=schema)

        # Atomic write
        tmp_fp = fp.with_suffix(".tmp")
        pq.write_table(table, tmp_fp, compression="snappy")
        tmp_fp.replace(fp)

        return {
            "path": str(fp),
            "action": "fixed",
            "rows": len(df),
            "cols": df.columns.tolist(),
        }
    except Exception as e:
        return {"path": str(fp), "action": "error", "reason": str(e)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = sorted(
        glob.glob("data_cache/market_data/daily/industry_daily/date=*/data.parquet")
    )
    print(f"partitions found: {len(files)}")

    if args.dry_run:
        bad = []
        for fp in files:
            try:
                cols = set(pq.ParquetFile(fp).schema_arrow.names)
                missing = SCHEMA_COLS - cols
                if missing - {"_source"}:
                    bad.append((Path(fp).parent.name, sorted(missing)))
            except Exception as e:
                print(f"  err {fp}: {e}")
        print(f"partitions to fix: {len(bad)}")
        for name, miss in bad:
            print(f"  {name}: missing {miss}")
        return 0

    t0 = time.time()
    fixed = 0
    skipped = 0
    errors = 0
    for fp in files:
        r = fix_one(fp)
        action = r["action"]
        if action == "fixed":
            fixed += 1
            logger.info(f"fixed {r['path']}: rows={r['rows']}, cols={r['cols']}")
        elif action == "skipped":
            skipped += 1
        else:
            errors += 1
            logger.error(f"error: {r}")

    print()
    print(f"DONE in {time.time() - t0:.0f}s")
    print(f"  fixed:   {fixed}")
    print(f"  skipped: {skipped}")
    print(f"  errors:  {errors}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

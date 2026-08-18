"""迁移时间估算 — 采样各表读写耗时，外推到全表。

策略：对每个关键表（或所有表），读 100 个随机 parquet 文件，
测量 read → process → write 耗时，再按总文件数外推。

Exit codes:
  0 = ok
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.schemas import get_table_schema

CACHE_DIR = Path("data_cache/market_data")
LAYERS = ["daily", "meta", "snapshot", "quarterly", "event"]

CRITICAL_TABLES = [
    "stock_daily",
    "stock_valuation",
    "daily_basic",
    "index_daily",
    "index_valuation",
    "money_flow",
    "north_money",
    "market_spot",
    "financial_income",
    "financial_balance",
    "financial_cashflow",
]


def discover_all_tables() -> dict[str, dict[str, Any]]:
    """Discover all tables with data and their metadata."""
    meta: dict[str, dict[str, Any]] = {}
    for layer in LAYERS:
        path = CACHE_DIR / layer
        if not path.is_dir():
            continue
        for d in sorted(path.iterdir()):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            tablespec = get_table_schema(d.name)
            partition_by = tablespec.partition_by if tablespec else None

            files: list[Path] = []
            if partition_by is None or d.name in {"theme_meta", "theme_stock"}:
                files = sorted(d.glob("*.parquet"))
            else:
                # Recursively find parquet files in partition dirs
                files = sorted(d.rglob("*.parquet"))

            meta[d.name] = {
                "layer": layer,
                "partition_by": partition_by,
                "total_files": len(files),
                "file_paths_sample": random.sample(files, min(100, len(files))),
                "total_size_bytes": sum(f.stat().st_size for f in files),
            }
    return meta


def benchmark_table(
    table: str,
    meta: dict[str, Any],
    n_sample: int = 100,
) -> dict[str, Any]:
    """Benchmark read + process + write for sample files."""
    files = meta["file_paths_sample"]
    if not files:
        return {"table": table, "total_files": 0, "error": "no files"}

    read_times = []
    process_times = []
    write_times = []
    n_rows = 0
    n_read = 0

    files = [f for f in files if f.suffix == ".parquet" and not f.name.endswith(".tmp")]
    files = files[:n_sample]

    schema_def = get_table_schema(table)
    if schema_def:
        cols = list(schema_def.schema.keys())
    else:
        cols = None

    for f in files:
        try:
            t0 = time.perf_counter()
            df = pd.read_parquet(f)
            t1 = time.perf_counter()
            read_times.append(t1 - t0)
            n_rows += len(df)
            n_read += 1

            t2 = time.perf_counter()
            if cols:
                for c in cols:
                    if c in df.columns:
                        if schema_def and schema_def.schema.get(c) in ("float64",):
                            df[c] = pd.to_numeric(df[c], errors="coerce")
            t3 = time.perf_counter()
            process_times.append(t3 - t2)

            t4 = time.perf_counter()
            tmp = f.with_suffix(".benchmark_tmp.parquet")
            df.to_parquet(tmp, compression="snappy", index=False)
            t5 = time.perf_counter()
            tmp.unlink(missing_ok=True)
            write_times.append(t5 - t4)
        except Exception:
            pass

    if not read_times:
        return {"table": table, "total_files": len(files), "error": "all files failed"}

    read_avg = sum(read_times) / len(read_times)
    process_avg = sum(process_times) / len(process_times) if process_times else 0
    write_avg = sum(write_times) / len(write_times) if write_times else 0

    total_files = meta["total_files"]
    total_size_mb = meta["total_size_bytes"] / (1024 * 1024)

    return {
        "table": table,
        "total_files": total_files,
        "total_size_mb": round(total_size_mb, 1),
        "n_sampled": n_read,
        "n_rows_sampled": n_rows,
        "read_avg_s": round(read_avg, 4),
        "process_avg_s": round(process_avg, 4),
        "write_avg_s": round(write_avg, 4),
        "estimated_read_m": round(read_avg * total_files / 60, 1),
        "estimated_process_m": round(process_avg * total_files / 60, 1),
        "estimated_write_m": round(write_avg * total_files / 60, 1),
        "estimated_total_m": round(
            (read_avg + process_avg + write_avg) * total_files / 60, 1
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate data migration time by sampling parquet files"
    )
    parser.add_argument(
        "--tables",
        nargs="*",
        help="Specific tables to benchmark (default: critical tables)",
    )
    parser.add_argument(
        "--n-sample", type=int, default=100, help="Files to sample per table"
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Only scan file counts; skip actual read benchmarks",
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_false",
        dest="dry_run",
    )
    args = parser.parse_args()

    t0 = time.time()
    all_meta = discover_all_tables()

    if args.tables:
        tables = [t for t in args.tables if t in all_meta]
        missing = [t for t in args.tables if t not in all_meta]
        if missing:
            print(f"Warning: tables not found on disk: {missing}", file=sys.stderr)
    else:
        tables = [t for t in CRITICAL_TABLES if t in all_meta]

    results = []
    grand_total_m = 0.0
    grand_total_size_mb = 0.0

    for table in tables:
        meta = all_meta[table]
        if args.dry_run:
            results.append(
                {
                    "table": table,
                    "total_files": meta["total_files"],
                    "total_size_mb": round(meta["total_size_bytes"] / (1024 * 1024), 1),
                    "dry_run": True,
                }
            )
            grand_total_size_mb += meta["total_size_bytes"] / (1024 * 1024)
        else:
            res = benchmark_table(table, meta, n_sample=args.n_sample)
            results.append(res)
            if "estimated_total_m" in res:
                grand_total_m += res["estimated_total_m"]
            if "total_size_mb" in res:
                grand_total_size_mb += res["total_size_mb"]

    elapsed = time.time() - t0

    if args.json:
        output = {
            "elapsed_seconds": round(elapsed, 1),
            "dry_run": args.dry_run,
            "tables_checked": len(tables),
            "grand_total_size_mb": round(grand_total_size_mb, 1),
            "grand_total_estimated_minutes": round(grand_total_m, 1),
            "results": results,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print("=== Migration Time Estimate ===")
        if args.dry_run:
            print("DRY RUN — file counts only")
        header = f"{'Table':<30} {'Files':>8} {'Size(MB)':>10}"
        if not args.dry_run:
            header += (
                f" {'Read(m)':>10} {'Proc(m)':>10} {'Write(m)':>10} {'Total(m)':>10}"
            )
        print(header)
        print("-" * (88 if not args.dry_run else 50))
        for r in results:
            line = f"{r['table']:<30} {r['total_files']:>8} {r['total_size_mb']:>10.1f}"
            if not args.dry_run:
                line += (
                    f" {r.get('estimated_read_m', 0):>10.1f}"
                    f" {r.get('estimated_process_m', 0):>10.1f}"
                    f" {r.get('estimated_write_m', 0):>10.1f}"
                    f" {r.get('estimated_total_m', 0):>10.1f}"
                )
            print(line)

        if not args.dry_run:
            total_files = sum(r.get("total_files", 0) for r in results)
            print("-" * 88)
            print(
                f"{'GRAND TOTAL':<30} {total_files:>8} {grand_total_size_mb:>10.1f}"
                f" {'':>10} {'':>10} {'':>10} {grand_total_m:>10.1f}"
            )
        print(f"\nElapsed: {elapsed:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())

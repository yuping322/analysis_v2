"""Fast scan: single-pass over parquet schemas to build factor→dates mapping."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"


def main():
    # Load FAIL factors
    results_tsv = (
        PROJECT_ROOT
        / "data_cache"
        / "temp"
        / "research"
        / "html_reports"
        / "summary"
        / "results.tsv"
    )
    fail_factors = set()
    with open(results_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[0] == "FAIL":
                fail_factors.add(parts[1])
    print(f"FAIL factors to find: {len(fail_factors)}")

    # Scan parquet schemas across 2024-2026 (and 2023 as fallback)
    factor_dates: dict[str, list[str]] = defaultdict(list)
    t0 = time.time()
    files_scanned = 0

    for year in ["2023", "2024", "2025", "2026"]:
        yr_dir = FACTOR_CACHE / year
        if not yr_dir.exists():
            continue
        date_dirs = sorted(
            d for d in yr_dir.iterdir() if d.is_dir() and d.name[0].isdigit()
        )
        print(f"  {year}: {len(date_dirs)} date dirs")

        for ddir in date_dirs:
            date_str = ddir.name
            for pf in sorted(ddir.glob("*.parquet")):
                try:
                    schema = pq.read_schema(str(pf))
                    for col_name in schema.names:
                        if col_name == "symbol":
                            continue
                        if col_name in fail_factors:
                            factor_dates[col_name].append(date_str)
                    files_scanned += 1
                except Exception:
                    pass

    elapsed = time.time() - t0
    print(f"\nScanned {files_scanned} parquet files in {elapsed:.0f}s")
    print(f"Found {len(factor_dates)} FAIL factors with data")

    # Deduplicate and sort dates for each factor
    results = {}
    for factor, dates in factor_dates.items():
        unique_dates = sorted(set(dates))
        results[factor] = {
            "first_date": unique_dates[0],
            "last_date": unique_dates[-1],
            "n_dates": len(unique_dates),
            "dates": unique_dates,
        }

    # Print summary
    has_enough = {f: d for f, d in results.items() if d["n_dates"] >= 30}
    has_some = {f: d for f, d in results.items() if d["n_dates"] < 30}
    truly_none = fail_factors - set(results.keys())

    print("\n=== RESULTS ===")
    print(f"  >= 30 dates (can evaluate): {len(has_enough)}")
    print(f"  < 30 dates (too few):       {len(has_some)}")
    print(f"  0 dates (truly no data):    {len(truly_none)}")

    # Show samples
    if has_enough:
        print("\n  Sample >= 30 dates:")
        for f, d in sorted(has_enough.items(), key=lambda x: -x[1]["n_dates"])[:10]:
            print(
                f"    {f}: {d['first_date']} ~ {d['last_date']} ({d['n_dates']} dates)"
            )
    if has_some:
        print("\n  Sample < 30 dates:")
        for f, d in sorted(has_some.items(), key=lambda x: -x[1]["n_dates"])[:10]:
            print(
                f"    {f}: {d['first_date']} ~ {d['last_date']} ({d['n_dates']} dates)"
            )

    # Save
    out = Path("/tmp/scan_results_fast.json")
    out.write_text(
        json.dumps(
            {
                "has_enough": {
                    f: {k: v for k, v in d.items() if k != "dates"}
                    for f, d in has_enough.items()
                },
                "has_some": {
                    f: {k: v for k, v in d.items() if k != "dates"}
                    for f, d in has_some.items()
                },
                "truly_none": sorted(truly_none),
            },
            indent=2,
        )
    )
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

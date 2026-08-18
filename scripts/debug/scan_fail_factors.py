"""Phase 1: Quick-scan all FAIL factors with FactorCache to find which have data."""

from __future__ import annotations

import json
import time
from pathlib import Path

from analysis_v2.core import FactorCache


def main():
    results_tsv = (
        Path(__file__).resolve().parent.parent.parent
        / "data_cache"
        / "temp"
        / "research"
        / "html_reports"
        / "summary"
        / "results.tsv"
    )

    # Get FAIL factor names
    fail_factors = []
    with open(results_tsv) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[0] == "FAIL":
                fail_factors.append(parts[1])
    fail_factors = sorted(set(fail_factors))
    print(f"Total FAIL factors to scan: {len(fail_factors)}")

    cache = FactorCache()
    has_data = []
    no_data = []
    t0 = time.time()

    for i, factor in enumerate(fail_factors, 1):
        try:
            df = cache.get(factor, "2018-01-01", "2026-12-31", ohlcv_fallback=False)
            if df is None or df.empty:
                no_data.append(factor)
                continue
            non_na = df.notna().any(axis=1)
            valid = df.index[non_na]
            n = len(valid)
            if n == 0:
                no_data.append(factor)
            else:
                start = valid[0].strftime("%Y-%m-%d")
                end = valid[-1].strftime("%Y-%m-%d")
                has_data.append((factor, start, end, n))
                print(
                    f"  [{i}/{len(fail_factors)}] {factor}: {start} ~ {end} ({n} dates)"
                )
        except Exception as e:
            no_data.append(factor)
            print(f"  [{i}/{len(fail_factors)}] {factor}: ERROR {e}")

        if i % 50 == 0:
            elapsed = time.time() - t0
            print(
                f"  --- Progress: {i}/{len(fail_factors)}, {len(has_data)} with data, {len(no_data)} without, {elapsed:.0f}s ---"
            )

    elapsed = time.time() - t0
    print(f"\n=== SCAN DONE ({elapsed:.0f}s) ===")
    print(f"Has data: {len(has_data)}")
    print(f"No data:  {len(no_data)}")

    # Save results
    out = Path("/tmp/scan_results.json")
    out.write_text(
        json.dumps(
            {
                "has_data": [[f, s, e, n] for f, s, e, n in has_data],
                "no_data": no_data,
            },
            indent=2,
        )
    )
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()

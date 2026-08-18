"""一次性覆盖率扫描：per-year per-date 组文件 x 列数统计。用完即删。"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BASE = Path("data_cache/factors")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("coverage_scan.json")

# year -> group -> {n_dates, col_counts: Counter, dates_missing: int}
stats: dict[str, dict[str, dict]] = defaultdict(
    lambda: defaultdict(lambda: {"n_dates": 0, "col_counts": defaultdict(int)})
)
year_dates: dict[str, int] = {}

for year_dir in sorted(BASE.iterdir()):
    if not year_dir.is_dir() or not year_dir.name.isdigit():
        continue
    year = year_dir.name
    date_dirs = [d for d in year_dir.iterdir() if d.is_dir()]
    year_dates[year] = len(date_dirs)
    for d in date_dirs:
        for fp in d.glob("factors_*.parquet"):
            group = fp.stem
            try:
                n_cols = len(pq.read_schema(fp).names) - 2  # minus date/symbol
            except Exception:
                n_cols = -1
            rec = stats[year][group]
            rec["n_dates"] += 1
            rec["col_counts"][n_cols] += 1

result = {}
for year, groups in sorted(stats.items()):
    result[year] = {
        "total_dates": year_dates[year],
        "groups": {
            g: {
                "n_dates": r["n_dates"],
                "coverage_pct": round(r["n_dates"] / year_dates[year] * 100, 1),
                "col_counts": dict(sorted(r["col_counts"].items())),
            }
            for g, r in sorted(groups.items())
        },
    }

OUT.write_text(json.dumps(result, indent=2))
print(f"written: {OUT}")
for year, data in result.items():
    print(f"\n=== {year} ({data['total_dates']} dates) ===")
    for g, r in data["groups"].items():
        print(
            f"  {g:40s} {r['n_dates']:4d} dates ({r['coverage_pct']:5.1f}%)  cols={r['col_counts']}"
        )

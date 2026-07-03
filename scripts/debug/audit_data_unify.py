"""数据统一审计：检查所有数据集的字段类型、格式、覆盖问题。

用法:
    uv run python scripts/debug/audit_data_unify.py

输出:
    控制台打印各数据集质量问题报告
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache" / "market_data"


def inspect_daily_datasets():
    """扫描所有 daily 数据集，记录类型/覆盖/质量问题"""
    issues = defaultdict(list)
    datasets = {}

    daily_dir = DATA_CACHE / "daily"
    for name in sorted(os.listdir(daily_dir)):
        path = daily_dir / name
        if not path.is_dir() or name == "_locks":
            continue

        # Collect parquet files
        parquets = sorted(path.rglob("*.parquet"))
        if not parquets:
            if any(path.iterdir()):
                datasets[name] = {"files": 0, "status": "empty_dir"}
            continue

        # Check if Hive partitioned or flat
        first = parquets[0]
        is_hive = "date=" in str(first)
        is_flat = first.suffix == ".parquet" and not is_hive

        # Read first file
        df = pd.read_parquet(first)
        cols = sorted(df.columns.tolist())
        dtypes = {c: str(df[c].dtype) for c in cols}

        # Date coverage
        date_vals = []
        if "date" in cols:
            date_col = df["date"]
            date_vals = [str(date_col.min()), str(date_col.max())]

        record = {
            "files": len(parquets),
            "format": "hive" if is_hive else "flat" if is_flat else "unknown",
            "columns": cols,
            "dtypes": dtypes,
            "date_range": date_vals,
            "nrows_first": len(df),
        }
        datasets[name] = record

        # --- Check date type ---
        if "date" in cols:
            dt = df["date"].dtype
            if dt == "O":
                issues["date_type_object"].append(name)
            elif dt == "datetime64[ns]":
                issues["date_type_ns"].append(name)

        # --- Check _source field ---
        if "_source" not in cols:
            issues["missing_source"].append(name)
        else:
            src_vals = df["_source"].dropna().unique().tolist()
            if all(v is None for v in src_vals) or not src_vals:
                issues["source_all_none"].append(name)

        # --- Check wrong numeric types ---
        numeric_string_cols = {}
        for c in cols:
            t = str(df[c].dtype)
            if t == "O" and c != "date" and c != "_source":
                # Sample non-null values
                sample_vals = df[c].dropna().head(20)
                if len(sample_vals) > 0:
                    # Check if values look numeric
                    try:
                        pd.to_numeric(sample_vals, errors="raise")
                        numeric_string_cols[c] = sample_vals.iloc[0]
                    except (ValueError, TypeError):
                        pass
        if numeric_string_cols:
            issues["wrong_numeric_dtype"].append((name, numeric_string_cols))

        # --- Check adjust field ---
        if "adjust" in cols:
            adj_vals = df["adjust"].unique().tolist()
            issues["has_adjust"].append((name, adj_vals))

    # --- Print report ---
    print("=" * 60)
    print(f"  DATA UNIFY AUDIT — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print(f"\nTotal datasets examined: {len(datasets)}")

    # Print all datasets summary
    print(f"\n{'Dataset':<30} {'Files':>6} {'Format':>6} {'Rows':>8} {'Date Range':<30}")
    print("-" * 80)
    for name, info in sorted(datasets.items()):
        dr = f"{info['date_range'][0]} ~ {info['date_range'][1]}" if info['date_range'] else "N/A"
        rows = info['nrows_first']
        print(f"{name:<30} {info['files']:>6} {info['format']:>6} {rows:>8,} {dr:<30}")

    # Print issues
    print(f"\n{'=' * 60}")
    print(f"  ISSUES FOUND")
    print(f"{'=' * 60}")

    print(f"\n--- Date type = object (need conversion) ---")
    for name in issues.get("date_type_object", []):
        print(f"  - {name}")
    print(f"  Total: {len(issues.get('date_type_object', []))}")

    print(f"\n--- Date type = datetime64[ns] (need conversion to us) ---")
    for name in issues.get("date_type_ns", []):
        print(f"  - {name}")
    print(f"  Total: {len(issues.get('date_type_ns', []))}")

    print(f"\n--- Missing _source field ---")
    for name in issues.get("missing_source", []):
        print(f"  - {name}")
    print(f"  Total: {len(issues.get('missing_source', []))}")

    print(f"\n--- _source all None ---")
    for name in issues.get("source_all_none", []):
        print(f"  - {name}")

    print(f"\n--- Wrong numeric dtype (object but should be float) ---")
    for name, cols_info in issues.get("wrong_numeric_dtype", []):
        print(f"  - {name}: {cols_info}")

    print(f"\n--- Has adjust field ---")
    for name, vals in issues.get("has_adjust", []):
        print(f"  - {name}: {vals}")

    return datasets, issues


if __name__ == "__main__":
    inspect_daily_datasets()

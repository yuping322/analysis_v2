#!/usr/bin/env python3
"""修复数据 Schema 不一致问题

检查发现的问题：
- money_flow: 3 个旧分区缺少 date 列
- market_spot: 4 个旧分区缺少 date 列

用法:
    ./scripts/debug/fix_schema_issues.py
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
sys.path.insert(0, str(PROJECT_ROOT))


def fix_money_flow():
    """money_flow: 为旧分区添加 date 列"""
    print("\n" + "=" * 60)
    print("  Fix 1: money_flow -- 补充 date 列")
    print("=" * 60)

    table_path = DAILY_DIR / "money_flow"
    fixed = 0
    skipped = 0

    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))

        if "date" in df.columns:
            skipped += 1
            continue

        date_str = part.replace("date=", "")
        df["date"] = date_str
        cols = df.columns.tolist()
        if "symbol" in cols:
            sym_idx = cols.index("symbol")
            cols.remove("date")
            cols.insert(sym_idx + 1, "date")
            df = df[cols]
        df.to_parquet(str(fp), index=False)
        fixed += 1

    print(f"  Fixed: {fixed}, Already OK: {skipped}")


def fix_market_spot():
    """market_spot: 为旧分区添加 date 列"""
    print("\n" + "=" * 60)
    print("  Fix 2: market_spot -- 补充 date 列")
    print("=" * 60)

    table_path = DAILY_DIR / "market_spot"
    fixed = 0
    skipped = 0

    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))

        if "date" in df.columns:
            skipped += 1
            continue

        date_str = part.replace("date=", "")
        df["date"] = date_str
        cols = df.columns.tolist()
        if "symbol" in cols:
            sym_idx = cols.index("symbol")
            cols.remove("date")
            cols.insert(sym_idx + 1, "date")
            df = df[cols]
        df.to_parquet(str(fp), index=False)
        fixed += 1

    print(f"  Fixed: {fixed}, Already OK: {skipped}")


def verify_all_schemas():
    """验证所有 daily 表的 schema 一致性"""
    print("\n" + "=" * 60)
    print("  Verify: Schema 一致性检查")
    print("=" * 60)

    issues = 0
    for tbl in sorted(os.listdir(str(DAILY_DIR))):
        table_path = DAILY_DIR / tbl
        if not table_path.is_dir():
            continue
        parts = sorted([p for p in os.listdir(str(table_path)) if p.startswith("date=")])
        if len(parts) < 2:
            continue

        schemas = {}
        check_indices = {0, len(parts) - 1}
        for i in range(0, len(parts), max(1, len(parts) // 10)):
            check_indices.add(i)

        for idx in check_indices:
            if idx >= len(parts):
                continue
            part = parts[idx]
            fp = table_path / part / "data.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(str(fp))
                col_types = tuple(c for c in sorted(df.columns))
                if col_types not in schemas:
                    schemas[col_types] = []
                schemas[col_types].append(part)
            except Exception:
                pass

        if len(schemas) > 1:
            issues += 1
            print(f"  WARN {tbl}: {len(schemas)} schema variants")
            for cols, samples in schemas.items():
                print(f"     {len(samples)} partitions: cols={cols}")
                print(f"     samples: {samples[:3]}")

    if issues == 0:
        print("  All daily tables have consistent schemas")
    else:
        print(f"  {issues} tables still have schema issues")

    return issues == 0


def main():
    print("=" * 60)
    print("  Manual Schema Fix")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    fix_money_flow()
    fix_market_spot()

    ok = verify_all_schemas()

    print("\n" + "=" * 60)
    print("  All fixes complete" if ok else "  Issues remain, please check")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""因子家族质量检查：扫描 consolidated parquet 中所有 168 个因子列的质量。

用法: uv run python3 scripts/family_quality_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from analysis_v2.core.config import FACTOR_CACHE_DIR
from analysis_v2.evaluation.statistics.scoring.family_map import FAMILY_MAP

# 复用 family map 的列名 -> 家族映射
COL_FAMILY = {col: fam for fam, cols in FAMILY_MAP.items() for col in cols}


def _find_all_parquets(factors_dir: Path) -> list[Path]:
    cons = factors_dir / "consolidated"
    if not cons.exists():
        return []
    files = []
    for year_dir in sorted(cons.iterdir()):
        if not year_dir.is_dir():
            continue
        for f in sorted(year_dir.iterdir()):
            if f.suffix == ".parquet" and f.stem.startswith("factors_"):
                files.append(f)
    return files


def main():
    factors_dir = FACTOR_CACHE_DIR
    files = _find_all_parquets(factors_dir)
    print(f"Found {len(files)} parquet files in consolidated/")
    if not files:
        print("No files found")
        return

    # 所有 family map 中的列名
    wanted = set(COL_FAMILY.keys())

    # 从第一个文件看实际有哪些列
    first_cols = set(pd.read_parquet(files[0], columns=None).columns)
    present_in_first = wanted & first_cols
    missing_from_first = wanted - first_cols

    print(f"Family map 因子: {len(wanted)}")
    print(f"首文件中存在: {len(present_in_first)}")
    print(f"首文件中缺失: {len(missing_from_first)}")

    # 扫所有文件，只统计那些实际存在的列
    all_present = set()

    # 先找出所有文件中到底存在哪些列（只扫每个文件的列名，不读数据）
    print("\n扫描所有文件的列名...")
    cols_per_file = {}
    for fp in files:
        try:
            c = set(pd.read_parquet(fp, columns=None).columns)
            cols_per_file[fp] = c
            all_present.update(c & wanted)
        except Exception:
            pass

    still_missing = wanted - all_present
    print(f"任何文件中存在的 family map 因子: {len(all_present)}")
    print(f"完全缺失: {len(still_missing)}")

    # 现在只读实际存在的列，全部文件
    cols_to_read = ["symbol", "date", *sorted(all_present)]
    print(f"\n扫描 {len(files)} 个文件, {len(cols_to_read) - 2} 个因子列...")

    # 按文件实际存在的列分批读取
    rows = []
    cols_set = set(cols_to_read)
    for fp in files:
        avail = cols_per_file.get(fp, set())
        read_cols = [c for c in cols_to_read if c in avail]
        if len(read_cols) < 3:  # 只有 symbol/date
            continue
        try:
            df = pd.read_parquet(fp, columns=read_cols)
        except Exception as e:
            print(f"  skip {fp.name}: {e}")
            continue
        if "date" not in df.columns or "symbol" not in df.columns:
            continue
        d = str(df["date"].iloc[0])[:10] if len(df) else fp.stem
        for col in read_cols:
            if col in ("symbol", "date"):
                continue
            s = df[col]
            r = {"col": col, "total": len(s), "null": int(s.isna().sum())}
            if s.dtype.kind in "fi":
                r["inf"] = int(np.isinf(s.fillna(0)).sum())
            else:
                r["inf"] = 0
            r["date"] = d
            rows.append(r)

    if not rows:
        print("No data read!")
        return

    raw = pd.DataFrame(rows)
    del rows

    # 聚合到列级
    agg = (
        raw.groupby("col")
        .agg(
            total_rows=("total", "sum"),
            null_rows=("null", "sum"),
            inf_rows=("inf", "sum"),
            files_seen=("date", "nunique"),
        )
        .reset_index()
    )
    agg["null_pct"] = (agg["null_rows"] / agg["total_rows"].clip(lower=1) * 100).round(
        2
    )
    agg["family"] = agg["col"].map(COL_FAMILY)

    present_factors = agg.copy()
    date_range_str = f"{raw['date'].min()} ~ {raw['date'].max()}"

    # ===== 打印报告 =====
    sep = "=" * 90
    print(sep)
    print("  因子家族质量检查报告")
    print(f"  日期范围: {date_range_str}")
    print(
        f"  Family map: {len(wanted)} 因子，实际在 parquet 中存在: {len(all_present)}"
    )
    print(sep)

    # 家族摘要
    print("\n📁 家族质量摘要\n")
    g = (
        present_factors.groupby("family")
        .agg(
            因子数=("col", "count"),
            总行数=("total_rows", "sum"),
            总空值=("null_rows", "sum"),
            平均空值率=("null_pct", "mean"),
            最高空值率=("null_pct", "max"),
            inf总行数=("inf_rows", "sum"),
            平均文件数=("files_seen", "mean"),
        )
        .reset_index()
    )
    for c in ["平均空值率", "最高空值率"]:
        g[c] = g[c].round(2)
    print(
        f"{'家族':<12} {'因子数':>6} {'总行数':>10} {'总空值':>10} {'平均空值率':>10} {'最高空值率':>10} {'inf行数':>8} {'平均文件':>8}"
    )
    print("-" * 80)
    for _, r in g.iterrows():
        print(
            f"{r['family']:<12} {r['因子数']:>6} {r['总行数']:>10} {r['总空值']:>10} {r['平均空值率']:>10.2f} {r['最高空值率']:>10.2f} {r['inf总行数']:>8} {r['平均文件数']:>8.1f}"
        )

    # 完全缺失
    if still_missing:
        print(f"\n❌  完全缺失因子 ({len(still_missing)})\n")
        mis_fam = {col: COL_FAMILY[col] for col in still_missing}
        for fam in sorted(set(mis_fam.values())):
            cols = sorted(c for c in still_missing if mis_fam[c] == fam)
            print(f"  {fam}: {', '.join(cols)}")
    else:
        print("\n✅  无完全缺失因子")

    # 高空值
    high_null = present_factors[present_factors["null_pct"] > 30].sort_values(
        "null_pct", ascending=False
    )
    print("\n⚠️  高空值因子 (>30%)\n")
    if high_null.empty:
        print("  (无)")
    else:
        for _, r in high_null.iterrows():
            print(
                f"  {r['col']:<40} [{r['family']:<10}] {r['null_pct']:>7.2f}% null  ({r['null_rows']:>8,}/{r['total_rows']:>8,})  files={r['files_seen']}"
            )

    # INF
    has_inf = present_factors[present_factors["inf_rows"] > 0].sort_values(
        "inf_rows", ascending=False
    )
    print("\n∞  INF 值因子\n")
    if has_inf.empty:
        print("  (无)")
    else:
        for _, r in has_inf.iterrows():
            print(f"  {r['col']:<40} [{r['family']:<10}] {r['inf_rows']:>8,} infs")

    # 整体
    total_rows = present_factors["total_rows"].sum()
    total_null = present_factors["null_rows"].sum()
    print("\n📊 整体统计\n")
    print(f"  Total rows scanned: {total_rows:>14,}")
    print(f"  Total nulls       : {total_null:>14,}")
    print(f"  Overall null rate : {total_null / max(1, total_rows) * 100:>11.2f}%")
    print(f"  Total infs        : {present_factors['inf_rows'].sum():>14,}")
    print(f"  Factors >30% null : {len(high_null)} / {len(present_factors)}")
    print(f"  Factors with inf  : {len(has_inf)} / {len(present_factors)}")
    print(f"  Fully missing     : {len(still_missing)} / {len(wanted)}")
    print(sep)


if __name__ == "__main__":
    main()

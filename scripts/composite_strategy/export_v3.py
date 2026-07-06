"""
export_v3.py — 将 composite factor 面板导出为 v3 训练 CSV 格式

从 output/composite_strategy/composites/*.parquet 读取,
转成 data_cache/ml_data/factors/{year}/factors_{YYYYMMDD}.csv 格式.

不动 analysis_v2/ 代码.

用法:
    # 从 parquet 导出全部日期
    uv run python3 scripts/composite_strategy/export_v3.py

    # 指定日期
    uv run python3 scripts/composite_strategy/export_v3.py --date 2026-06-30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

COMPOSITE_NAMES = ["mf_rev", "aplus_emac_gate", "champ_trend", "pure_mf_gate", "ens_equal"]
SRC_DIR = Path("output/composite_strategy/composites")
V3_DIR = Path("data_cache/ml_data/factors")


def export(from_parquet: str | None = None, target_date: str | None = None) -> list[str]:
    """Export composites to v3 CSV format.

    Args:
        from_parquet: Path to parquet file. None = auto-detect in SRC_DIR.
        target_date: Export only this date. None = all dates.

    Returns:
        List of generated CSV file paths.
    """
    V3_DIR.mkdir(parents=True, exist_ok=True)

    # ── 读取 composite 面板 ──
    panels: dict[str, pd.DataFrame] = {}
    if from_parquet:
        for fp_str in from_parquet.split(","):
            fp = Path(fp_str.strip())
            if fp.exists():
                name = fp.stem
                p = pd.read_parquet(str(fp))
                p.index = p.index.astype(str)
                panels[name] = p
    else:
        for name in COMPOSITE_NAMES:
            fp = SRC_DIR / f"{name}.parquet"
            if fp.exists():
                p = pd.read_parquet(str(fp))
                p.index = p.index.astype(str)
                panels[name] = p

    if not panels:
        print("ERROR: No panels found!")
        return []

    print(f"Loaded {len(panels)} composite panels")
    for n, p in panels.items():
        print(f"  {n}: {p.shape}")

    # ── 对齐日期和股票 ──
    all_dates = sorted(set.intersection(
        *(set(p.index) for p in panels.values())
    )) if len(panels) > 1 else sorted(next(iter(panels.values())).index)
    all_symbols = sorted(set.intersection(
        *(set(p.columns) for p in panels.values())
    )) if len(panels) > 1 else sorted(next(iter(panels.values())).columns)

    print(f"  Common dates: {len(all_dates)}, symbols: {len(all_symbols)}")

    if target_date:
        all_dates = [d for d in all_dates if d == target_date]
        if not all_dates:
            print(f"  Date {target_date} not found in panels!")
            return []
        print(f"  Filtered to 1 date: {target_date}")

    # ── 逐日导出 CSV ──
    generated: list[str] = []
    for dt in sorted(all_dates):
        year = dt[:4]
        date_str = dt.replace("-", "")
        out_dir = V3_DIR / year
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"factors_{date_str}.csv"

        rows = []
        for sym in all_symbols:
            row = {"trade_date": dt, "instrument": sym}
            for name in COMPOSITE_NAMES:
                if name in panels and sym in panels[name].columns and dt in panels[name].index:
                    row[name] = panels[name].loc[dt, sym]
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        generated.append(str(out_path))

    print(f"\nExported {len(generated)} CSV files to {V3_DIR}/")
    if generated:
        print(f"  Latest: {generated[-1]}")
    return generated


def main():
    parser = argparse.ArgumentParser(description="导出 composite factor 为 v3 CSV")
    parser.add_argument("--from-parquet", help="指定 parquet 文件路径")
    parser.add_argument("--date", help="只导出指定日期 YYYY-MM-DD")
    args = parser.parse_args()

    t0 = time.time()
    result = export(from_parquet=args.from_parquet, target_date=args.date)
    print(f"Done in {time.time() - t0:.1f}s: {len(result)} files")


if __name__ == "__main__":
    main()

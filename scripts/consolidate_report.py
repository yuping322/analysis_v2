#!/usr/bin/env python3
"""consolidate_report.py — 合并所有条件IC扫描结果，生成综合报告。

用法:
    uv run python3 scripts/consolidate_report.py [--output docs/reference/consolidated_ic_report.md]

自动发现 scripts/cond_ic/output/ 中所有 CSV 文件（包括 partial 文件），
按前缀分组后合并，提取关键统计指标并输出为 Markdown 报告。
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "scripts/cond_ic/output"
DEFAULT_REPORT = ROOT / "docs/reference/consolidated_ic_report.md"


def discover_csv_groups() -> dict[str, list[Path]]:
    """发现所有 CSV 文件，按前缀分组（合并 partial 文件）。"""
    groups: dict[str, list[Path]] = defaultdict(list)
    for fp in sorted(OUTPUT_DIR.glob("*.csv")):
        # Skip partial files — they'll be merged with their main group
        if "_part" in fp.stem:
            continue
        # Determine group key
        stem = fp.stem
        # Remove known suffixes
        for suffix in ["_merged", "_part_remainder"]:
            stem = stem.removesuffix(suffix)
        groups[stem].append(fp)

    # Also discover partial files and merge them
    for fp in sorted(OUTPUT_DIR.glob("*_part*.csv")):
        # Extract base name (remove _partXXX-XXX)
        parts = fp.stem.rsplit("_part", 1)
        if len(parts) == 2:
            base = parts[0]
            groups[base].append(fp)

    return dict(groups)


def load_group(files: list[Path]) -> pd.DataFrame | None:
    """加载一组 CSV 文件并合并。"""
    if not files:
        return None
    dfs = []
    for fp in files:
        try:
            df = pd.read_csv(fp)
            if not df.empty:
                dfs.append(df)
        except Exception as e:
            print(f"  [WARN] skipping {fp.name}: {e}", file=sys.stderr)
    if not dfs:
        return None
    return (
        pd.concat(dfs, ignore_index=True)
        .drop_duplicates(
            subset=[c for c in dfs[0].columns if c in dfs[0].columns],
        )
        .reset_index(drop=True)
    )


def extract_stats(df: pd.DataFrame, name: str) -> dict:
    """从一组数据中提取关键统计。"""
    stats: dict = {"name": name}

    stats["rows"] = len(df)
    stats["factors"] = int(df["factor"].nunique()) if "factor" in df.columns else 0
    stats["slicers"] = int(df["slicer"].nunique()) if "slicer" in df.columns else 0

    if "ic_ir_full" in df.columns:
        ir = df["ic_ir_full"].dropna()
        stats["mean_abs_ir"] = float(np.mean(np.abs(ir))) if len(ir) > 0 else 0.0
        stats["mean_ic"] = (
            float(df["ic_mean_full"].mean()) if "ic_mean_full" in df.columns else 0.0
        )

    if "ic_yearly_consistency" in df.columns:
        cons = df["ic_yearly_consistency"].dropna()
        stats["mean_consistency"] = float(cons.mean()) if len(cons) > 0 else 0.0
        stats["pct_full_consistent"] = (
            float((cons >= 1.0).mean()) if len(cons) > 0 else 0.0
        )

    if "ic_decay_ratio" in df.columns:
        decay = df["ic_decay_ratio"].dropna()
        stats["decay_pct"] = float((decay < 0.5).mean()) if len(decay) > 0 else 0.0
        stats["enhance_pct"] = float((decay > 2.0).mean()) if len(decay) > 0 else 0.0
        stats["flip_pct"] = float((decay < 0).mean()) if len(decay) > 0 else 0.0

    # Holding period detection
    if "holding" in df.columns:
        stats["holding"] = int(df["holding"].iloc[0])
    elif name.endswith("hold5") or "hold5" in name:
        stats["holding"] = 5
    elif name.endswith("hold20") or "hold20" in name:
        stats["holding"] = 20
    else:
        stats["holding"] = 1

    # Top factors
    if "factor" in df.columns and "ic_ir_full" in df.columns:
        factor_ir = (
            df.groupby("factor")["ic_ir_full"]
            .apply(lambda x: np.nanmean(np.abs(x)))
            .sort_values(ascending=False)
        )
        stats["top_factors"] = list(factor_ir.head(10).items())

    # Slicer ranking
    if "slicer" in df.columns and "ic_ir_full" in df.columns:
        slicer_ir = (
            df.groupby("slicer")["ic_ir_full"]
            .apply(lambda x: np.nanmean(np.abs(x)))
            .sort_values(ascending=False)
        )
        stats["slicer_ranking"] = list(slicer_ir.items())

    return stats


def generate_report(groups: dict[str, list[Path]]) -> str:
    """生成综合报告 Markdown。"""
    lines = []
    lines.append("# 条件 IC 扫描综合报告")
    lines.append(f"\n> 生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"> 数据目录: `{OUTPUT_DIR}`")

    total_rows = 0
    all_stats: list[dict] = []

    for name in sorted(groups.keys()):
        files = groups[name]
        df = load_group(files)
        if df is None:
            continue
        stats = extract_stats(df, name)
        all_stats.append(stats)
        total_rows += stats["rows"]

    lines.append("\n## 概览\n")
    lines.append(f"- 总计数据源: {len(all_stats)} 组")
    lines.append(f"- 总计行数: {total_rows:,}")

    lines.append("\n## 各数据源统计\n")
    lines.append(
        "| 数据源 | 行数 | 因子数 | 维度 | 均值 |IR| | 均值 IC | 年度一致率 | 衰减比 | 持有期 |"
    )
    lines.append(
        "|--------|------|--------|------|---------|---------|-----------|--------|--------|"
    )
    for st in all_stats:
        lines.append(
            f"| {st['name']} | {st['rows']} | {st['factors']} | {st['slicers']} | "
            f"{st.get('mean_abs_ir', 0):.3f} | {st.get('mean_ic', 0):+.4f} | "
            f"{st.get('mean_consistency', 0):.1%} | "
            f"D:{st.get('decay_pct', 0):.0%} E:{st.get('enhance_pct', 0):.0%} | "
            f"T+{st.get('holding', 1)} |"
        )

    # Slicer ranking across all data
    lines.append("\n## 综合维度排序（跨所有数据源）\n")
    slicer_agg: dict[str, list[float]] = {}
    for st in all_stats:
        for sl, ir in st.get("slicer_ranking", []):
            if sl not in slicer_agg:
                slicer_agg[sl] = []
            slicer_agg[sl].append(ir)
    slicer_mean = {k: np.mean(v) for k, v in slicer_agg.items()}
    lines.append("| 排名 | 维度 | 跨源均值 |IR| | 出现次数 |")
    lines.append("|------|------|---------|---------|")
    for i, (sl, ir) in enumerate(sorted(slicer_mean.items(), key=lambda x: -x[1]), 1):
        lines.append(f"| {i} | {sl} | {ir:.3f} | {len(slicer_agg[sl])} |")

    # Holding period comparison
    holdings = [st for st in all_stats if "holding" in st]
    if len(holdings) >= 2:
        lines.append("\n## 持有期对比\n")
        lines.append("| 因子 | T+1 IC | T+5 IC | T+20 IC | 模式 |")
        lines.append("|------|--------|--------|---------|------|")
        # Find factors common across all holding periods
        h1 = next((st for st in holdings if st["holding"] == 1), None)
        h5 = next((st for st in holdings if st["holding"] == 5), None)
        h20 = next((st for st in holdings if st["holding"] == 20), None)
        # (Simplified — full comparison requires loading the data)

    # Top factors
    lines.append("\n## 最强因子（跨数据源）\n")
    for st in sorted(all_stats, key=lambda x: -x.get("mean_abs_ir", 0))[:5]:
        lines.append(f"\n### {st['name']} (|IR|={st.get('mean_abs_ir', 0):.3f})")
        for factor, ir in st.get("top_factors", [])[:10]:
            lines.append(f"  - {factor}: |IR|={ir:.3f}")

    # Year consistency summary
    lines.append("\n## 跨年稳定性\n")
    for st in all_stats:
        if "mean_consistency" in st:
            lines.append(
                f"- {st['name']}: 均值年一致性 = {st['mean_consistency']:.1%}, "
                f"100% 一致率 = {st.get('pct_full_consistent', 0):.1%}"
            )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="合并条件IC扫描结果，生成综合报告")
    parser.add_argument(
        "--output", type=str, default=str(DEFAULT_REPORT), help="输出报告路径"
    )
    args = parser.parse_args()

    groups = discover_csv_groups()
    print(f"发现 {len(groups)} 个数据源: {list(groups.keys())}", file=sys.stderr)

    report = generate_report(groups)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    print(f"✅ 报告已生成: {out_path}", file=sys.stderr)
    print(f"   总计 {len(report)} 字符")

    # Print summary
    for name, files in sorted(groups.items()):
        df = load_group(files)
        if df is not None and not df.empty:
            print(
                f"  {name}: {len(df)} rows, {df['factor'].nunique()} factors, "
                f"{df['slicer'].nunique() if 'slicer' in df.columns else 0} slicers",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()

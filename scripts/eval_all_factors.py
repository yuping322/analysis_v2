#!/usr/bin/env python3
"""
全因子评测脚本 — 扫描所有分类因子，批量计算 IC/IR/评分。

用法:
  uv run python3 scripts/eval_all_factors.py

输出:
  data_cache/temp/evaluation/all_factors_eval/
    ├── result.json       — 结构化结果（每因子的 IC/IR/评分/评级）
    ├── report.md         — 汇总报告
    ├── manifest.json     — 运行元数据
    └── batches/          — 按分类的原始结果
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.api import load_market_data, quick_eval
from analysis_v2.core.config import TEMP_EVALUATION_DIR

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── 配置 ──
START = "2026-01-01"
END = "2026-07-06"
FACTORS_DIR = Path("data_cache/factors")
OUTPUT_DIR = TEMP_EVALUATION_DIR / "all_factors_eval"
BATCH_DIR = OUTPUT_DIR / "batches"


def discover_factors() -> dict[str, list[str]]:
    all_cols: dict[str, list[str]] = {}

    yr_dirs = sorted(FACTORS_DIR.glob("2026/*/"))
    if yr_dirs:
        scan_dir = yr_dirs[-1]
        logger.info("Scanning %s for factor columns", scan_dir)
        for f in sorted(scan_dir.glob("factors_*.parquet")):
            schema = pq.read_schema(f)
            cols = [c for c in schema.names if c not in ("symbol", "date")]
            if cols:
                cname = f.stem.replace("factors_", "")
                all_cols[cname] = cols
    else:
        msg = "No yearly factor directories found"
        raise RuntimeError(msg)

    return all_cols


def main():
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    run_id = f"eval_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Step 1: Discover all factors
    print(f"\n{'=' * 60}")
    print(f"全因子评测 — {START} ~ {END}")
    print(f"{'=' * 60}")

    categories = discover_factors()
    all_factor_names: list[str] = []
    for cat, names in sorted(categories.items()):
        all_factor_names.extend(names)

    print(
        f"\n发现 {sum(len(v) for v in categories.values())} 个因子，{len(categories)} 个分类"
    )
    for cat, names in sorted(categories.items()):
        print(f"  {cat}: {len(names)}")

    # Step 2: Load close once
    print("\n[1/3] 加载行情数据...")
    market = load_market_data(start=START, end=END)
    close_panel = market.get("close")
    if close_panel is None or close_panel.empty:
        print("ERROR: 无 close 数据")
        sys.exit(1)
    print(f"  close: {close_panel.shape}")

    # Step 3: Evaluate by category
    print("\n[2/3] 逐分类评估...")
    all_results: list[pd.DataFrame] = []

    for cat, names in sorted(categories.items()):
        logger.info("Evaluating %s (%d factors)...", cat, len(names))
        print(f"  {cat} ({len(names)} factors)...", end=" ", flush=True)

        cat_start = time.time()
        result = quick_eval(
            factors=names,
            start=START,
            end=END,
        )

        if result is not None and not result.empty:
            result = result.copy()
            result.insert(0, "category", cat)
            all_results.append(result)

            # save batch
            result.to_parquet(BATCH_DIR / f"{cat}.parquet", index=False)

        elapsed = time.time() - cat_start
        n = 0 if result is None else len(result)
        print(f"{n} ok, {elapsed:.1f}s")

    # Step 4: Merge and rank
    print("\n[3/3] 汇总结果...")
    if all_results:
        merged = pd.concat(all_results, ignore_index=True)
        merged = merged.sort_values("ic_ir", ascending=False)

        # grade mapping
        grade_map = {
            "A": "IC_IR>1.0",
            "B": "IC_IR>0.5",
            "C": "IC_IR>0.0",
            "D": "IC_IR<=0.0 或不足",
        }

        summary = pd.DataFrame()
        if "factor" in merged.columns:
            cols_to_keep = [
                "category",
                "factor",
                "ic_mean",
                "ic_std",
                "ic_ir",
                "total_score",
                "grade",
            ]
            keep = [c for c in cols_to_keep if c in merged.columns]
            summary = merged[keep].copy()

            # count grades
            grade_counts = {}
            if "grade" in summary.columns:
                grade_counts = summary["grade"].value_counts().to_dict()

        # Save result.json
        result_data = {
            "run_id": run_id,
            "start": START,
            "end": END,
            "n_categories": len(categories),
            "n_factors_total": len(all_factor_names),
            "n_factors_evaluated": len(merged),
            "n_factors_null": len(all_factor_names) - len(merged),
            "top_20": summary.head(20).to_dict("records") if not summary.empty else [],
            "bottom_20": summary.tail(20).to_dict("records")
            if not summary.empty
            else [],
            "grade_distribution": grade_counts,
            "elapsed_seconds": round(time.time() - start_time, 1),
            "timestamp": datetime.now().isoformat(),
        }
        (OUTPUT_DIR / "result.json").write_text(
            json.dumps(result_data, ensure_ascii=False, indent=2, default=str)
        )

        # Save summary CSV
        merged.to_csv(OUTPUT_DIR / "all_factors_eval.csv", index=False)
        if not summary.empty:
            summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

        # Generate report
        _write_report(OUTPUT_DIR, result_data, summary, grade_counts)

    # manifest
    manifest = {
        "command": "uv run python3 scripts/eval_all_factors.py",
        "args": {"start": START, "end": END},
        "exit_code": 0,
        "elapsed_seconds": round(time.time() - start_time, 1),
        "timestamp": datetime.now().isoformat(),
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    total = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"完成! {total:.1f}s")
    print(f"输出: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


def _write_report(
    output_dir: Path,
    result_data: dict,
    summary: pd.DataFrame,
    grade_counts: dict,
):
    lines = [
        "# 全因子评测报告",
        "",
        f"- 评测范围: {result_data['start']} ~ {result_data['end']}",
        f"- 因子总数: {result_data['n_factors_total']}",
        f"- 成功评测: {result_data['n_factors_evaluated']}",
        f"- 空结果: {result_data['n_factors_null']}",
        f"- 耗时: {result_data['elapsed_seconds']}s",
        "",
        "## 评级分布",
        "",
    ]
    for k in ("A", "B", "C", "D"):
        cnt = grade_counts.get(k, 0)
        lines.append(f"- **{k}**: {cnt}")
    lines.append("")

    lines.extend(
        [
            "## Top 20 因子 (按 IC_IR 排序)",
            "",
            "| 排名 | 分类 | 因子名 | IC均值 | IC_IR | 评分 | 评级 |",
            "|------|------|--------|--------|-------|------|------|",
        ]
    )
    for i, row in enumerate(summary.head(20).itertuples(), 1):
        lines.append(
            f"| {i} | {getattr(row, 'category', '')} | {getattr(row, 'factor', '')} | "
            f"{getattr(row, 'ic_mean', ''):.4f} | {getattr(row, 'ic_ir', ''):.2f} | "
            f"{getattr(row, 'total_score', '')} | {getattr(row, 'grade', '')} |"
        )

    lines.extend(
        [
            "",
            "## Bottom 20 因子",
            "",
            "| 排名 | 分类 | 因子名 | IC均值 | IC_IR | 评分 | 评级 |",
            "|------|------|--------|--------|-------|------|------|",
        ]
    )
    for i, row in enumerate(summary.tail(20).itertuples(), len(summary) - 19):
        lines.append(
            f"| {i} | {getattr(row, 'category', '')} | {getattr(row, 'factor', '')} | "
            f"{getattr(row, 'ic_mean', ''):.4f} | {getattr(row, 'ic_ir', ''):.2f} | "
            f"{getattr(row, 'total_score', '')} | {getattr(row, 'grade', '')} |"
        )

    (output_dir / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

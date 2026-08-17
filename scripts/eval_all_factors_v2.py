#!/usr/bin/env python3
"""
全因子评测 v2 — 扫描所有分类因子(24个日常分类+12-31快照)，批量计算 IC/IR。
直接用年份目录读取 Parquet，不依赖 API 的列名扫描。

用法:
  uv run python3 scripts/eval_all_factors.py

输出:
  data_cache/temp/evaluation/all_factors_eval_v2/
    ├── result.json       — 结构化结果
    ├── report.md         — 汇总报告
    ├── manifest.json     — 运行元数据
    └── all_factors_eval.csv  — 全量 CSV
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from analysis_v2.evaluation.unified.evaluator import FactorEval

from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.evaluation.statistics.enhanced_metrics import (
    compute_enhanced_metrics,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

START = "2025-01-01"
END = "2026-07-06"
OUTPUT_DIR = TEMP_EVALUATION_DIR / "all_factors_eval_v2"
FACTORS_BASE = Path("data_cache/factors")


import pyarrow.dataset as ds

MARKET_BASE = Path("data_cache/market_data/daily/stock_daily")


def load_market_close(start: str, end: str) -> pd.DataFrame:
    """直接从 Hive 分区目录读 close，比 API 快且内存可控。"""
    market_dir = MARKET_BASE
    if not market_dir.is_dir():
        raise RuntimeError(f"Market data dir not found: {market_dir}")

    dataset = ds.dataset(str(market_dir), format="parquet", partitioning="hive")
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    table = dataset.to_table(
        columns=["symbol", "date", "close"],
        filter=(
            (ds.field("date") >= s_dt.strftime("%Y-%m-%d"))
            & (ds.field("date") <= e_dt.strftime("%Y-%m-%d"))
        ),
    )
    df = table.to_pandas()
    df["symbol"] = df["symbol"].astype(str).str.lower()
    pivot = df.pivot_table(index="date", columns="symbol", values="close")
    pivot.index = pd.to_datetime(pivot.index)
    return pivot.sort_index().sort_index(axis=1)


def scan_all_factors(start: str, end: str) -> dict[str, list[str]]:
    """
    扫描日常 Parquet 目录，返回 {category: [factor_names]}。
    对于仅存在于 2026-12-31 的分类，也一并抓取。
    """
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    # 日常扫描
    category_cols: dict[str, set[str]] = defaultdict(set)
    for year in range(s_dt.year, e_dt.year + 1):
        year_dir = FACTORS_BASE / str(year)
        if not year_dir.is_dir():
            continue
        for subdir in sorted(year_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if dt < s_dt or dt > e_dt:
                    continue
            except Exception:
                continue
            for f in subdir.glob("factors_*.parquet"):
                s = pq.read_schema(f)
                cols = {c for c in s.names if c not in ("symbol", "date")}
                if cols:
                    cat = f.stem.replace("factors_", "")
                    category_cols[cat].update(cols)

    # 追加 2026-12-31 快照（覆盖少见的分类）
    snap_dir = FACTORS_BASE / "2026" / "2026-12-31"
    if snap_dir.is_dir():
        for f in sorted(snap_dir.glob("factors_*.parquet")):
            s = pq.read_schema(f)
            cols = {c for c in s.names if c not in ("symbol", "date")}
            if cols:
                cat = f.stem.replace("factors_", "")
                category_cols[cat].update(cols)

    # 去空 + 排序
    return {k: sorted(v) for k, v in sorted(category_cols.items()) if v}


def load_factor_panel(
    category: str, factor_names: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """逐日按列投影加载因子，返回 {name: DataFrame(date x symbol)}"""
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    # 收集日期目录
    date_dirs: list[Path] = []
    for year in range(s_dt.year, e_dt.year + 1):
        year_dir = FACTORS_BASE / str(year)
        if not year_dir.is_dir():
            continue
        for subdir in sorted(year_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    date_dirs.append(subdir)
            except Exception:
                pass

    if not date_dirs:
        return {}

    fname = f"factors_{category}.parquet"
    needed = set(factor_names)
    records: dict[str, list] = {n: [] for n in factor_names}

    for d in date_dirs:
        fp = d / fname
        if not fp.exists():
            continue
        try:
            schema = pq.read_schema(fp)
            available = needed & set(schema.names)
            if not available or "symbol" not in schema.names:
                continue
            cols_to_read = ["symbol", "date", *sorted(available)]
            df = pd.read_parquet(fp, columns=cols_to_read)
        except Exception:
            continue
        if df.empty:
            continue
        df["symbol"] = df["symbol"].astype(str).str.lower()
        df["date"] = pd.to_datetime(df["date"])

        for col in available:
            sub = df[["symbol", "date", col]].dropna(subset=[col])
            # Skip non-numeric columns
            if sub[col].dtype not in (
                "float64",
                "float32",
                "int64",
                "int32",
                "int16",
                "int8",
                "float16",
            ):
                continue
            records.setdefault(col, []).append(sub)

    result: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        if name not in records or not records[name]:
            continue
        panel = pd.concat(records[name], ignore_index=True)
        panel = panel.pivot_table(index="date", columns="symbol", values=name)
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index().sort_index(axis=1)
        result[name] = panel

    return result


SKIP_CATEGORIES = {"raw", "raw_daily", "cross_sectional"}


def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"eval_all_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"\n{'=' * 60}")
    print(f"全因子评测 v2 — {START} ~ {END}")
    print(f"{'=' * 60}")

    # Step 1: 扫描所有因子
    print("\n[1/4] 扫描所有因子...")
    categories = scan_all_factors(START, END)
    all_names = [n for names in categories.values() for n in names]
    print(
        f"  发现 {sum(len(v) for v in categories.values())} 个因子，{len(categories)} 个分类"
    )
    for cat, names in sorted(categories.items()):
        print(f"    {cat}: {len(names)}")

    # Step 2: 加载行情
    print("\n[2/4] 加载行情 close...")
    close = load_market_close(START, END)
    returns = close.pct_change().iloc[1:]
    print(f"  close: {close.shape}, returns: {returns.shape}")

    # Step 3: 逐分类加载 + 评估
    print("\n[3/4] 逐分类评测...")
    eval = FactorEval()
    all_rows: list[dict] = []

    for cat, names in sorted(categories.items()):
        if cat in SKIP_CATEGORIES:
            print(f"  {cat} ({len(names)} factors)... skip (raw data)")
            continue
        print(f"  {cat} ({len(names)} factors)...", end=" ", flush=True)
        t_cat = time.time()

        panels = load_factor_panel(cat, names, START, END)
        if not panels:
            print("no data, skip")
            continue

        # 过滤出和分析区间有交集的因子
        valid_panels = {}
        for n, panel in panels.items():
            if panel.empty:
                continue
            common = panel.index.intersection(returns.index)
            if len(common) >= 10:
                valid_panels[n] = panel

        if not valid_panels:
            print("0 valid (min 10 dates)")
            continue

        # enhanced_metrics
        metrics = compute_enhanced_metrics(
            valid_panels, close, min_dates=10, min_stocks=10
        )

        for _, row in metrics.iterrows():
            fname = row.get("factor", "")
            all_rows.append(
                {
                    "category": cat,
                    "factor": fname,
                    "ic_mean": row.get("ic_mean", np.nan),
                    "ic_std": row.get("ic_std", np.nan),
                    "ic_ir": row.get("ic_ir", np.nan),
                    "total_score": row.get("total_score", np.nan),
                    "grade": row.get("grade", ""),
                    "n_dates": row.get("n_dates", 0),
                    "n_stocks_mean": row.get("n_stocks_mean", 0),
                    "ic_pos_pct": row.get("ic_pos_pct", np.nan),
                }
            )

        print(f"{len(valid_panels)} evaluated, {time.time() - t_cat:.1f}s")

    # Step 4: 汇总
    print("\n[4/4] 汇总...")
    if not all_rows:
        print("无有效评测结果")
        return

    df = pd.DataFrame(all_rows)
    df = df.sort_values("ic_ir", ascending=False).reset_index(drop=True)

    grade_counts = df["grade"].value_counts().to_dict() if "grade" in df.columns else {}

    # 输出
    df.to_csv(OUTPUT_DIR / "all_factors_eval.csv", index=False)
    df.to_parquet(OUTPUT_DIR / "all_factors_eval.parquet", index=False)

    result = {
        "run_id": run_id,
        "start": START,
        "end": END,
        "n_categories": len(categories),
        "n_factors_total": len(all_names),
        "n_factors_evaluated": len(df),
        "grade_distribution": grade_counts,
        "top_20": df.head(20).replace({np.nan: None}).to_dict("records"),
        "bottom_20": df.tail(20).replace({np.nan: None}).to_dict("records"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "timestamp": datetime.now().isoformat(),
    }
    (OUTPUT_DIR / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str)
    )

    # 报告
    _write_report(OUTPUT_DIR, result, df, grade_counts)

    # manifest
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "command": "uv run python3 scripts/eval_all_factors.py",
                "args": {"start": START, "end": END},
                "exit_code": 0,
                "elapsed_seconds": round(time.time() - t0, 1),
                "timestamp": datetime.now().isoformat(),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )

    total = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"完成! {total:.1f}s")
    print(f"输出: {OUTPUT_DIR}")
    print(f"评测: {len(df)}/{len(all_names)} 因子")
    for g in ("A", "B", "C", "D"):
        print(f"  {g}: {grade_counts.get(g, 0)}")
    print(f"{'=' * 60}")


def _write_report(output_dir: Path, result: dict, df: pd.DataFrame, grade_counts: dict):
    lines = [
        "# 全因子评测报告 v2",
        "",
        f"- 评测范围: {result['start']} ~ {result['end']}",
        f"- 因子总数: {result['n_factors_total']}",
        f"- 成功评测: {result['n_factors_evaluated']}",
        f"- 耗时: {result['elapsed_seconds']}s",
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
            "| 排名 | 分类 | 因子名 | IC均值 | IC_IR | 评分 | 评级 | 有效天数 |",
            "|------|------|--------|--------|-------|------|------|----------|",
        ]
    )
    for i in range(min(20, len(df))):
        row = df.iloc[i]
        lines.append(
            f"| {i + 1} | {row['category']} | {row['factor']} | "
            f"{row['ic_mean']:.4f} | {row['ic_ir']:.2f} | "
            f"{row['total_score']:.0f} | {row['grade']} | {row['n_dates']:.0f} |"
        )

    (output_dir / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

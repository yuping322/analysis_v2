"""审计注册表存储数据中 "schema 声明但几乎全空/缺失" 的列（静默丢列的运行时证据）。

背景：docs/reference/adapter_change_retrospective.md 模式 C —— adapter 列映射与
白名单不同步会导致某列在存储层长期全空（如 money_flow 的 *_pct）。本脚本从
数据层反向取证：对每张注册表采样最多 N 个分区，用 pyarrow compute 统计
schema 每列的非空率与文件出现率，输出低于阈值的列。

区分两种形态：
- present_ratio < 1：列在部分采样 row group 中根本不存在（schema 漂移 / 写入路径分叉）
- present_ratio = 1 且 nonempty_ratio ≈ 0：列存在但全空（上游 adapter 静默丢列）

用法：
    uv run python3 scripts/data/audit_storage_null_columns.py
    uv run python3 scripts/data/audit_storage_null_columns.py --tables money_flow stock_valuation
    uv run python3 scripts/data/audit_storage_null_columns.py --threshold 0.05 --max-sample 30
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core.schemas import get_table_schema, list_tables  # noqa: E402

MARKET_DATA = ROOT / "data_cache" / "market_data"


def _sample_indices(n: int, max_sample: int) -> list[int]:
    """前 1 + 后 1 + 中间等距 → 最多 max_sample 个（沿用 audit_20260722 策略）。"""
    if n <= 0:
        return []
    if n <= max_sample:
        return list(range(n))
    idxs = {0, n - 1}
    step = max(1, (n - 2) // (max_sample - 2))
    i = 1
    while len(idxs) < max_sample and i < n - 1:
        idxs.add(i)
        i += step
    return sorted(idxs)


def _collect_sample_files(base: Path, max_sample: int) -> list[Path]:
    """分区表：每采样分区取第一个 parquet；非分区表：rglob 后采样。"""
    if not base.exists():
        return []
    parts = sorted(d for d in base.iterdir() if d.is_dir() and "=" in d.name)
    if not parts:
        files = sorted(base.rglob("*.parquet"))
        return [files[i] for i in _sample_indices(len(files), max_sample)]
    out: list[Path] = []
    for i in _sample_indices(len(parts), max_sample):
        pfiles = sorted(parts[i].glob("*.parquet"))
        if pfiles:
            out.append(pfiles[0])
    return out


@dataclass
class _ScanStats:
    schema_cols: list[str]
    valid: Counter[str]
    present: Counter[str]
    rows_total: int
    nbatches: int


def _flag_rows(table_name: str, stats: _ScanStats, threshold: float) -> list[dict]:
    rows: list[dict] = []
    for col in stats.schema_cols:
        nonempty_ratio = (
            stats.valid[col] / stats.rows_total if stats.rows_total else 0.0
        )
        present_ratio = stats.present[col] / stats.nbatches if stats.nbatches else 0.0
        if nonempty_ratio < threshold or present_ratio < 1.0:
            if present_ratio < 1.0:
                form = "column_absent_in_some_files"
            elif nonempty_ratio == 0.0:
                form = "present_but_all_null"
            else:
                form = "mostly_null"
            rows.append(
                {
                    "table": table_name,
                    "column": col,
                    "form": form,
                    "nonempty_ratio": round(nonempty_ratio, 6),
                    "present_ratio": round(present_ratio, 4),
                    "rows_sampled": stats.rows_total,
                    "batches_sampled": stats.nbatches,
                }
            )
    rows.sort(key=lambda r: (r["nonempty_ratio"], r["present_ratio"]))
    return rows


def audit_table(
    table_name: str, max_sample: int, threshold: float
) -> tuple[list[dict], str]:
    """返回 (低于阈值的列行, 错误信息)。行含全部受检列上下文便于定性。"""
    schema = get_table_schema(table_name)
    if schema is None:
        return [], "schema_not_found"
    base = MARKET_DATA / schema.storage_layer / table_name
    files = _collect_sample_files(base, max_sample)
    if not files:
        return [], "no_parquet_files"

    schema_cols = list(schema.schema.keys())
    valid: Counter[str] = Counter()
    present: Counter[str] = Counter()
    rows_total = 0
    batches_total = 0
    read_errors = 0

    for f in files:
        try:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches():
                batches_total += 1
                rows_total += batch.num_rows
                names = set(batch.schema.names)
                for col in schema_cols:
                    if col in names:
                        present[col] += 1
                        arr = batch.column(batch.schema.get_field_index(col))
                        valid[col] += pc.count(arr, mode="only_valid").as_py()
        except Exception:  # noqa: PERF203 — 坏文件必须跳过，性能影响可忽略
            read_errors += 1
            continue

    err = f"{read_errors}/{len(files)} files unreadable" if read_errors else ""
    stats = _ScanStats(
        schema_cols=schema_cols,
        valid=valid,
        present=present,
        rows_total=rows_total,
        nbatches=batches_total,
    )
    rows = _flag_rows(table_name, stats, threshold)
    return rows, err


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", nargs="*", default=None)
    parser.add_argument("--max-sample", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(f"data_cache/temp/research/adapter_audit_{datetime.now():%Y%m%d}")
        / "null_columns.csv",
    )
    args = parser.parse_args()

    tables = args.tables or list_tables()
    all_rows: list[dict] = []
    errors: dict[str, str] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(audit_table, t, args.max_sample, args.threshold): t
            for t in tables
        }
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                rows, err = fut.result()
            except Exception as e:  # 单表失败不阻塞全局
                errors[t] = f"worker exception: {e}"
                continue
            all_rows.extend(rows)
            if err:
                errors[t] = err

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_rows[0].keys())
            if all_rows
            else [
                "table",
                "column",
                "form",
                "nonempty_ratio",
                "present_ratio",
                "rows_sampled",
                "batches_sampled",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    all_null = [r for r in all_rows if r["form"] == "present_but_all_null"]
    absent = [r for r in all_rows if r["form"] == "column_absent_in_some_files"]
    print(f"tables: {len(tables)}, flagged columns: {len(all_rows)}")
    print(f"  present_but_all_null: {len(all_null)}  (上游静默丢列嫌疑)")
    print(f"  column_absent_in_some_files: {len(absent)}  (schema 漂移嫌疑)")
    if errors:
        print(f"  table errors: {len(errors)} -> {errors}")
    print(f"csv: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""审计 / 运维检测模块

从 pipeline.py 拆分 — 纯移动，不改行为。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import resource
from datetime import datetime

import pyarrow.parquet as pq

from ..core.config import TEMP_AUDIT_DIR

logger = logging.getLogger(__name__)


def _log_memory(phase: str) -> None:
    """Log current RSS after a pipeline phase."""
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mb = rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
        logger.info("Memory after %s: %.0f MB RSS", phase, mb)
    except Exception:
        pass


def _get_peak_memory_mb() -> float:
    """获取进程峰值内存（MB）"""
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024
    except Exception:
        return 0.0


def _write_audit_log(event_type: str, data: dict) -> None:
    """写入审计日志到 TEMP_AUDIT_DIR。"""
    try:
        _audit_dir = TEMP_AUDIT_DIR
        _audit_dir.mkdir(parents=True, exist_ok=True)
        log_file = _audit_dir / f"pipeline_{datetime.now().strftime('%Y%m%d')}.jsonl"
        record = {"ts": datetime.now().isoformat(), "event": event_type, **data}
        with open(log_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _audit_coverage(
    dates: list[str],
    file_groups: dict[str, list[str]],
    output_dir: str,
    result,
) -> dict:
    """跑后覆盖审计（轻量 schema 扫描，不读数据）。

    对每个目标文件组，统计 run 日期范围内：
    - 文件存在率（dates_present / dates_total）
    - 实际列覆盖 vs 期望因子集（大小写不敏感）

    缺口写入 result.warnings + audit log (event=coverage_audit)。
    返回 per-group 汇总 dict。
    """
    summary: dict[str, dict] = {}
    total_gap_groups = 0
    for fg_name, fg_factors in sorted(file_groups.items()):
        expected = {f.lower() for f in fg_factors}
        if not expected:
            continue
        n_present = 0
        min_hit: int | None = None
        col_union: set[str] = set()
        for d in dates:
            fp = os.path.join(output_dir, d[:4], d, f"factors_{fg_name}.parquet")
            if not os.path.exists(fp):
                continue
            try:
                cols = {c.lower() for c in pq.read_schema(fp).names} - {
                    "date",
                    "symbol",
                }
            except Exception:
                continue
            n_present += 1
            col_union |= cols
            hit = len(cols & expected)
            min_hit = hit if min_hit is None else min(min_hit, hit)
        missing = expected - col_union
        rec = {
            "expected_factors": len(expected),
            "dates_present": n_present,
            "dates_total": len(dates),
            "min_expected_cols_per_date": min_hit or 0,
            "n_missing_cols": len(missing),
            "missing_cols_sample": sorted(missing)[:20],
        }
        summary[fg_name] = rec
        if n_present < len(dates) or missing:
            total_gap_groups += 1
            result.warnings.append(
                f"coverage gap [{fg_name}]: files {n_present}/{len(dates)} dates, "
                f"{len(missing)}/{len(expected)} expected cols never written "
                f"(e.g. {sorted(missing)[:5]})"
            )
    _write_audit_log(
        "coverage_audit",
        {
            "dates_total": len(dates),
            "groups": summary,
            "gap_groups": total_gap_groups,
        },
    )
    if total_gap_groups:
        logger.warning(
            "Coverage audit: %d/%d file groups have gaps (see audit log)",
            total_gap_groups,
            len(summary),
        )
    return summary


def _detect_nan_columns(date: str, parquet_file: str, cols: set) -> set:
    """零 IO 检测全 NaN 列 — 读取 Parquet metadata null_count。

    不加载实际数据，仅通过 row group statistics 判断列是否全为 null。
    """
    try:
        pf = pq.ParquetFile(str(parquet_file))
        total_rows = pf.metadata.num_rows
        if total_rows == 0:
            return set()
        col_to_idx = {c: i for i, c in enumerate(pf.schema_arrow.names)}
        nan_cols: set = set()
        # 检查每列是否在所有 row group 中都为全 null
        for c in cols:
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            all_nan = True
            for rg in range(pf.metadata.num_row_groups):
                col_meta = pf.metadata.row_group(rg).column(idx)
                if col_meta.statistics is None:
                    continue
                if (
                    col_meta.statistics.null_count is not None
                    and col_meta.statistics.null_count < col_meta.num_values
                ):
                    all_nan = False
                    break
            if all_nan:
                nan_cols.add(c)
        for c in nan_cols:
            logger.debug("[%s] Column '%s' is all-null", date, c)
        return nan_cols
    except Exception:
        return set()


def _column_nonnan_ratio(pf: pq.ParquetFile, idx: int) -> float | None:
    """列非空率 (0~1)；无 statistics 返回 None。走 Parquet metadata，零数据 IO。"""
    null_count = 0
    counted = 0
    for rg in range(pf.metadata.num_row_groups):
        col_meta = pf.metadata.row_group(rg).column(idx)
        if col_meta.statistics is None:
            continue
        if col_meta.statistics.null_count is not None:
            null_count += col_meta.statistics.null_count
            counted += col_meta.num_values
    if counted == 0:
        return None
    return 1.0 - null_count / counted


def _detect_sparse_columns(
    date: str, parquet_file: str, cols: set, min_nonnan_ratio: float = 0.3
) -> set:
    """零 IO 检测"稀疏中毒"列 — 非空率 < min_nonnan_ratio 的列。

    与 _detect_nan_columns 同理走 Parquet metadata null_count，
    但判定阈值从"全 null"放宽到"非空率不足"。用于修复历史上
    薄文件覆盖 (列存在但只剩几十行非空) 导致的假"已计算"状态。
    """
    try:
        pf = pq.ParquetFile(str(parquet_file))
        if pf.metadata.num_rows == 0:
            return set()
        col_to_idx = {c: i for i, c in enumerate(pf.schema_arrow.names)}
        sparse_cols: set = set()
        for c in cols:
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            ratio = _column_nonnan_ratio(pf, idx)
            if ratio is not None and ratio < min_nonnan_ratio:
                sparse_cols.add(c)
        for c in sparse_cols:
            logger.info(
                "[%s] Column '%s' non-null ratio < %.0f%%, treating as not computed",
                date,
                c,
                min_nonnan_ratio * 100,
            )
        return sparse_cols
    except Exception:
        return set()

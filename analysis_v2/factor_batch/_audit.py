"""审计 / 运维检测模块

从 pipeline.py 拆分 — 纯移动，不改行为。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import resource
import time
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

"""计算进度跟踪器 — 结构化日志 + JSON Lines 指标输出。

使用方式:
    tracker = ComputeTracker(logger)
    tracker.start(5)                                   # 共 5 个日期
    tracker.date_start("2025-03-03", 1)
    tracker.date_done("2025-03-03", factors=1316, rows=600, errors=0, elapsed=312.5)
    tracker.done()
    tracker.flush("logs/runs/run_001/metrics.jsonl")   # 写入 JSON Lines
"""

from __future__ import annotations

import json
import logging
import time as _time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

TOTAL_FMT = "{:.0f}s ({:.1f}min)"


@dataclass
class ComputeTracker:
    """单次因子计算过程的进度跟踪器。

    跟踪维度：
      - 日期级别：开始/完成/跳过/失败
      - 指标级别：因子数、行数、错误数、耗时
      - 批次级别：批次索引、批次数、每批股票数

    所有指标同时以 INFO 日志和 JSON Lines 格式输出。
    """

    _logger: logging.Logger | None = None
    _total_dates: int = 0
    _run_start: float = 0.0
    _date_start: float = 0.0
    _records: list[dict] = field(default_factory=list)

    # ── 批次上下文 ──
    _batch_index: int = 0
    _total_batches: int = 0
    _batch_symbols: int = 0
    _batch_start: float = 0.0

    @property
    def log(self) -> logging.Logger:
        if self._logger is None:
            return logging.getLogger(__name__)
        return self._logger

    # ── 生命周期 ──────────────────────────────────────────────────

    def start(self, total_dates: int) -> ComputeTracker:
        self._total_dates = total_dates
        self._run_start = _time.time()
        self._emit(
            {
                "type": "run_start",
                "total_dates": total_dates,
            }
        )
        self.log.info("=" * 70)
        self.log.info("  开始计算 %d 个日期", total_dates)
        self.log.info("=" * 70)
        return self

    def done(self) -> ComputeTracker:
        elapsed = _time.time() - self._run_start
        self._emit(
            {
                "type": "run_done",
                "total_elapsed_s": round(elapsed, 1),
            }
        )
        self.log.info("=" * 70)
        self.log.info("  全部完成  total=%s", TOTAL_FMT.format(elapsed, elapsed / 60))
        self.log.info("=" * 70)
        return self

    # ── 批次 ──────────────────────────────────────────────────────

    def batch_start(
        self,
        index: int,
        total: int,
        symbols: int,
    ) -> ComputeTracker:
        self._batch_index = index
        self._total_batches = total
        self._batch_symbols = symbols
        self._batch_start = _time.time()
        self.log.info(
            "Batch %d/%d   %d symbols",
            index,
            total,
            symbols,
        )
        return self

    def batch_done(self) -> ComputeTracker:
        elapsed = _time.time() - self._batch_start
        self._emit(
            {
                "type": "batch_done",
                "batch_index": self._batch_index,
                "total_batches": self._total_batches,
                "symbols": self._batch_symbols,
                "elapsed_s": round(elapsed, 1),
            }
        )
        self.log.info(
            "  Batch %d/%d done %s",
            self._batch_index,
            self._total_batches,
            TOTAL_FMT.format(elapsed, elapsed / 60),
        )
        return self

    # ── 日期 ──────────────────────────────────────────────────────

    def date_start(self, date: str, index: int) -> ComputeTracker:
        self._date_start = _time.time()
        self.log.info("[%d/%d] %s 开始", index, self._total_dates, date)
        return self

    def date_done(
        self,
        date: str,
        *,
        factors: int = 0,
        rows: int = 0,
        errors: int = 0,
        elapsed: float | None = None,
    ) -> ComputeTracker:
        if elapsed is None:
            elapsed = _time.time() - self._date_start
        self._emit(
            {
                "type": "date_done",
                "date": date,
                "factors": factors,
                "rows": rows,
                "errors": errors,
                "elapsed_s": round(elapsed, 1),
            }
        )
        status = "" if errors == 0 else f"  errs={errors}"
        self.log.info(
            "[done] %s  factors=%d rows=%d%s  elapsed=%.0fs",
            date,
            factors,
            rows,
            status,
            elapsed,
        )
        return self

    def date_skip(self, date: str, reason: str = "") -> ComputeTracker:
        self._emit(
            {
                "type": "date_skip",
                "date": date,
                "reason": reason,
            }
        )
        self.log.info("[skip] %s  %s", date, reason)
        return self

    def date_fail(self, date: str, error: str) -> ComputeTracker:
        self.log.error("[FAIL] %s  %s", date, error)
        return self

    # ── 因子 ──────────────────────────────────────────────────────

    def factor_phase(
        self,
        phase: str,
        count: int,
        elapsed: float | None = None,
    ) -> ComputeTracker:
        elapsed_str = "" if elapsed is None else f"  {elapsed:.1f}s"
        self.log.info("  [%s] %d factors%s", phase, count, elapsed_str)
        return self

    # ── 序列化 ────────────────────────────────────────────────────

    def flush(self, path: str | Path) -> ComputeTracker:
        """将收集的指标写入 JSON Lines 文件。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(
                json.dumps(rec, ensure_ascii=False) + "\n" for rec in self._records
            )
        self.log.debug("metrics flushed: %d records → %s", len(self._records), p)
        return self

    @property
    def records(self) -> list[dict]:
        return self._records.copy()

    # ── internal ──────────────────────────────────────────────────

    def _emit(self, record: dict) -> None:
        record["timestamp"] = _time.strftime("%Y-%m-%dT%H:%M:%S")
        self._records.append(record)

"""statistics.audit — 审计主题包。

回答"算过什么、可不可追溯"：因子注册/别名/parquet 状态审计、批量审计的 FDR
校正、PIT（Point-In-Time）泄露审计、评估轨迹快照（trace）、研究提交账本
（ledger）、批次目录状态（eval_directory）。
"""

from __future__ import annotations

from .audit import check_parquet_status, run_audit, verify_factors_registered
from .batch_audit import BatchAuditResult, run_batch_audit
from .eval_directory import BatchState, EvalDirectory
from .ledger import Ledger
from .lookahead_audit import LookaheadAuditResult, classify_factor, run_lookahead_audit
from .pit_audit import PITAuditResult, run_pit_audit
from .trace import TraceResult, trace_snapshot

__all__ = [
    "BatchAuditResult",
    "BatchState",
    "EvalDirectory",
    "Ledger",
    "LookaheadAuditResult",
    "PITAuditResult",
    "TraceResult",
    "check_parquet_status",
    "classify_factor",
    "run_audit",
    "run_batch_audit",
    "run_lookahead_audit",
    "run_pit_audit",
    "trace_snapshot",
    "verify_factors_registered",
]

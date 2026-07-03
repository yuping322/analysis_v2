"""attribution — 主题验证成败归因矩阵

Sub-modules:
    judgment_log    — DuckDB 判断日志
    matrix          — 成败混淆矩阵 + 失败分类
    decomposition   — 收益分解
    reporting       — 归因报告生成
    cli             — 命令行入口
"""

from __future__ import annotations

from .judgment_log import JudgmentLog, JudgmentRecord, OutcomeRecord
from .matrix import AttributionMatrix
from .decomposition import ReturnDecomposer
from .reporting import generate_attribution_report

__all__ = [
    "JudgmentLog",
    "JudgmentRecord",
    "OutcomeRecord",
    "AttributionMatrix",
    "ReturnDecomposer",
    "generate_attribution_report",
]

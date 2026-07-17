"""attribution — 主题验证成败归因矩阵

Sub-modules:
    judgment_log    — DuckDB 判断日志
    matrix          — 成败混淆矩阵 + 失败分类
    decomposition   — 收益分解
    reporting       — 归因报告生成
    signal_ledger   — 信号账本（触发记录 + 前向收益回填）
    backtest        — 主题验证参数网格回测
"""

from __future__ import annotations

from .backtest import ThemeBacktestRunner
from .decomposition import ReturnDecomposer
from .judgment_log import JudgmentLog, JudgmentRecord, OutcomeRecord
from .matrix import AttributionMatrix
from .reporting import generate_attribution_report
from .signal_ledger import SignalLedger

__all__ = [
    "AttributionMatrix",
    "JudgmentLog",
    "JudgmentRecord",
    "OutcomeRecord",
    "ReturnDecomposer",
    "SignalLedger",
    "ThemeBacktestRunner",
    "generate_attribution_report",
]

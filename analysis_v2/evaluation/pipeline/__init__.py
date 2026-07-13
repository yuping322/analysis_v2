"""Evaluation pipeline module — evaluate, discover, load, report（评估流程编排）。

原 evaluation/cli/ 改名而来：这里是评估流程编排引擎库（EvaluationEngine 等），
真正的命令行参数解析在 analysis_v2/cli_commands/ 下。
"""

from __future__ import annotations

from analysis_v2.evaluation.pipeline.cmd_evaluate import cmd_evaluate
from analysis_v2.evaluation.pipeline.config import EvaluationConfig
from analysis_v2.evaluation.pipeline.discovery import FactorDiscovery
from analysis_v2.evaluation.pipeline.engine import EvaluationEngine
from analysis_v2.evaluation.pipeline.loader import DataLoader
from analysis_v2.evaluation.pipeline.reporter import ReportGenerator

__all__ = [
    "DataLoader",
    "EvaluationConfig",
    "EvaluationEngine",
    "FactorDiscovery",
    "ReportGenerator",
    "cmd_evaluate",
]

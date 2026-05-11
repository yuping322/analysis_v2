"""Evaluation CLI module — evaluate, discover, load, report."""

from __future__ import annotations

from analysis_v2.evaluation.cli.cmd_evaluate import cmd_evaluate
from analysis_v2.evaluation.cli.config import EvaluationConfig
from analysis_v2.evaluation.cli.discovery import FactorDiscovery
from analysis_v2.evaluation.cli.engine import EvaluationEngine
from analysis_v2.evaluation.cli.loader import DataLoader
from analysis_v2.evaluation.cli.reporter import ReportGenerator

__all__ = [
    "DataLoader",
    "EvaluationConfig",
    "EvaluationEngine",
    "FactorDiscovery",
    "ReportGenerator",
    "cmd_evaluate",
]

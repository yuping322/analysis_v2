"""CLI domain modules — each exposes a `register(subparsers)` function.

6 domains organized by 4-layer architecture:
- data:     Layer 0 · 数据管理 (data_download)
- signal:   Layer 2 · 信号检测 (signals)
- backtest: Layer 2 · 回测+组合+风控 (backtesting)
- timing:   Layer 2 · 择时引擎 (timing_engine)
- research: Layer 3 · 研究挖掘 (mining → ML → reports)
- viz:      Layer 3 · 可视化 (charts)
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

DOMAINS = []
_domain_names = ("data", "pool", "signal", "backtest", "timing", "research", "viz", "news", "market_assessment", "market_state")

data = signal = backtest = timing = research = viz = cli_test = factor_batch = factor = (
    None
)
external = None

# Factor batch domain — batch engine in factor_batch/cli/ (Layer 1)
try:
    from analysis_v2.factor_batch.cli import register as _factor_batch_register

    class _FactorBatchModule:
        def register(self, subparsers):
            _factor_batch_register(subparsers)

    factor_batch = _FactorBatchModule()
    DOMAINS.append(factor_batch)
except ImportError as e:
    logger.warning("Failed to load factor_batch domain: %s", e)

# Factor domain — cli_commands/factor/ (精简版, 无 factor_compute 依赖)
try:
    from analysis_v2.cli_commands.factor.adapter import register as _factor_register

    class _FactorModule:
        def register(self, subparsers):
            _factor_register(subparsers)

    factor = _FactorModule()
    DOMAINS.append(factor)
except ImportError as e:
    logger.warning("Failed to load factor domain: %s", e)

# CLI test domain — pipeline/_cli_test/ (Layer 3)
try:
    from analysis_v2.cli_commands.pipeline._cli_test.cli import (
        register as _cli_test_register,
    )

    class _CliTestModule:
        def register(self, subparsers):
            _cli_test_register(subparsers)

    cli_test = _CliTestModule()
    DOMAINS.append(cli_test)
except ImportError as e:
    logger.warning("Failed to load cli-test domain: %s", e)

# alpha_lab domain — non-ML A+ factor mining (Layer 3)
try:
    from analysis_v2.cli_commands.alpha_lab import register as _alpha_lab_register

    class _AlphaLabModule:
        def register(self, subparsers):
            _alpha_lab_register(subparsers)

    alpha_lab = _AlphaLabModule()
    DOMAINS.append(alpha_lab)
except ImportError as e:
    logger.warning("Failed to load alpha_lab domain: %s", e)

# evaluation domain — factor certification pipeline (Layer 2/3)
try:
    from analysis_v2.cli_commands.evaluation import register as _eval_register

    class _EvalModule:
        def register(self, subparsers):
            _eval_register(subparsers)

    evaluation = _EvalModule()
    DOMAINS.append(evaluation)
except ImportError as e:
    logger.warning("Failed to load evaluation domain: %s", e)

# unified domain — UnifiedEvaluator CLI (Layer 2/3)
try:
    from analysis_v2.cli_commands.cmd_unified import register as _unified_register

    class _UnifiedModule:
        def register(self, subparsers):
            _unified_register(subparsers)

    unified = _UnifiedModule()
    DOMAINS.append(unified)
except ImportError as e:
    logger.warning("Failed to load unified domain: %s", e)

# external domain — 外部因子导入 (expression/panel/stored)
try:
    from analysis_v2.cli_commands.external import register as _external_register

    class _ExternalModule:
        def register(self, subparsers):
            _external_register(subparsers)

    external = _ExternalModule()
    DOMAINS.append(external)
except ImportError as e:
    logger.warning("Failed to load external domain: %s", e)

for _name in _domain_names:
    try:
        mod = importlib.import_module(f".{_name}", __package__)
        DOMAINS.append(mod)
        if _name == "data":
            data = mod
        elif _name == "signal":
            signal = mod
        elif _name == "backtest":
            backtest = mod
        elif _name == "timing":
            timing = mod
        elif _name == "research":
            research = mod
        elif _name == "viz":
            viz = mod
    except ImportError as e:
        logger.warning("Failed to load domain '%s': %s", _name, e)
    except Exception as e:
        logger.error("Unexpected error loading domain '%s': %s", _name, e)

__all__ = [
    "DOMAINS",
    "alpha_lab",
    "backtest",
    "cli_test",
    "data",
    "evaluation",
    "external",
    "factor",
    "factor_batch",
    "research",
    "signal",
    "timing",
    "unified",
    "viz",
]

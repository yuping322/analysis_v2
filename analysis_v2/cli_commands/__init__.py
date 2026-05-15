"""CLI domain modules — each exposes a `register(subparsers)` function.

7 domains organized by 4-layer architecture:
- data:     Layer 0 · 数据管理 (data_download)
- factor:   Layer 1 · 因子计算与评估 (factors → evaluation)  [via factor_compute/cli/]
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
_domain_names = ("data", "pool", "signal", "backtest", "timing", "research", "viz")

data = factor = signal = backtest = timing = research = viz = audit = factor_batch = None

# Factor domain is now in factor_compute/cli/ (Layer 1 thin adapter)
try:
    from analysis_v2.factor_compute.cli import register as _factor_register

    class _FactorModule:
        def register(self, subparsers):
            _factor_register(subparsers)

    factor = _FactorModule()
    DOMAINS.append(factor)
except ImportError as e:
    logger.warning("Failed to load factor domain: %s", e)

# Factor batch domain — new batch engine in factor_batch/cli/ (Layer 1)
try:
    from analysis_v2.factor_batch.cli import register as _factor_batch_register

    class _FactorBatchModule:
        def register(self, subparsers):
            _factor_batch_register(subparsers)

    factor_batch = _FactorBatchModule()
    DOMAINS.append(factor_batch)
except ImportError as e:
    logger.warning("Failed to load factor_batch domain: %s", e)

# Audit domain — thin adapter in pipeline/audit/ (Layer 3)
try:
    from analysis_v2.pipeline.audit.cli import register as _audit_register

    class _AuditModule:
        def register(self, subparsers):
            _audit_register(subparsers)

    audit = _AuditModule()
    DOMAINS.append(audit)
except ImportError as e:
    logger.warning("Failed to load audit domain: %s", e)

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
    "audit",
    "backtest",
    "data",
    "factor",
    "factor_batch",
    "research",
    "signal",
    "timing",
    "viz",
]

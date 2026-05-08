"""CLI domain modules — each exposes a `register(subparsers)` function.

7 domains organized by 4-layer architecture:
- data:     Layer 0 · 数据管理 (data_fetch)
- factor:   Layer 1 · 因子计算与评估 (factors → evaluation)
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
_domain_names = ("data", "factor", "signal", "backtest", "timing", "research", "viz")

for _name in _domain_names:
    try:
        mod = importlib.import_module(f".{_name}", __package__)
        DOMAINS.append(mod)
    except ImportError as e:
        logger.warning("Failed to load domain '%s': %s", _name, e)
    except Exception as e:
        logger.error("Unexpected error loading domain '%s': %s", _name, e)

data, factor, signal, backtest, timing, research, viz = DOMAINS

__all__ = ["DOMAINS", "data", "factor", "signal", "backtest", "timing", "research", "viz"]

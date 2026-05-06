"""CLI domain modules — each exposes a `register(subparsers)` function.

5 domains organized by research chain:
- select:   因子选股 (factors → evaluation → backtest → portfolio → risk)
- time:     信号择时 (signals → timing_engine)
- research: 研究挖掘 (mining → ML → reports)
- data:     数据管理 (data_fetch)
- viz:      可视化 (charts only)
"""
from . import select, timing, research, data, viz

DOMAINS = [select, timing, research, data, viz]

__all__ = ["DOMAINS", "select", "timing", "research", "data", "viz"]

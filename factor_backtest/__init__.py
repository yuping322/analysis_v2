"""
通用选股因子回测框架

Usage:
    from factor_backtest import BacktestFramework
    
    framework = BacktestFramework(
        signal_dir="./signals",
        close_prices=close_df,
        holding_days=5,
    )
    results = framework.run()
    framework.generate_reports("./outputs")
"""

from .framework import BacktestFramework
from .engine.backtest_core import BacktestEngine
from .engine.signal_loader import SignalLoader, SignalLoaderWithFilter
from .engine.portfolio import EqualWeightAllocator, Portfolio, Position
from .metrics.performance import PerformanceMetrics
from .reporting.charts import ChartReporter
from .reporting.html_report import HTMLReporter
from .reporting.excel_report import ExcelReporter

__version__ = "1.0.0"

__all__ = [
    "BacktestFramework",
    "BacktestEngine",
    "SignalLoader",
    "SignalLoaderWithFilter",
    "EqualWeightAllocator",
    "Portfolio",
    "Position",
    "PerformanceMetrics",
    "ChartReporter",
    "HTMLReporter",
    "ExcelReporter",
]

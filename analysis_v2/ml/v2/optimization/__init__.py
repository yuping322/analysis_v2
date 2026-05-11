"""
Strategy Optimization Module

Provides tools for parameter optimization with overfitting prevention:
- Sensitivity analysis
- Walk-forward grid search
- Portfolio construction tuning
- Overfitting detection
"""

from __future__ import annotations

try:
    from .sensitivity import SensitivityAnalyzer
except ImportError:
    SensitivityAnalyzer = None  # seaborn not available

from .grid_search import GridSearchOptimizer
from .overfitting_detection import OverfittingDetector
from .portfolio_tuning import PortfolioTuner
from .utils import OptimizationConfig, load_phase_data

__all__ = [
    "GridSearchOptimizer",
    "OptimizationConfig",
    "OverfittingDetector",
    "PortfolioTuner",
    "SensitivityAnalyzer",
    "load_phase_data",
]

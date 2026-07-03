"""Optimization Components — vendored from v2/optimization/.

Grid search, overfitting detection, portfolio tuning, and sensitivity analysis.
"""

from analysis_v2.ml.platform.components.optimization.grid_search import (
    GridSearchOptimizer,
)
from analysis_v2.ml.platform.components.optimization.overfitting_detection import (
    OverfittingDetector,
)
from analysis_v2.ml.platform.components.optimization.portfolio_tuning import (
    PortfolioTuner,
)
from analysis_v2.ml.platform.components.optimization.sensitivity import (
    ParameterRange,
    SensitivityAnalyzer,
)
from analysis_v2.ml.platform.components.optimization.utils import (
    OptimizationConfig,
    calculate_ic_metrics,
    calculate_ic_series,
    calculate_portfolio_metrics,
    load_phase_data,
    load_predictions,
    save_results,
)

__all__ = [
    "GridSearchOptimizer",
    "OptimizationConfig",
    "OverfittingDetector",
    "ParameterRange",
    "PortfolioTuner",
    "SensitivityAnalyzer",
    "calculate_ic_metrics",
    "calculate_ic_series",
    "calculate_portfolio_metrics",
    "load_phase_data",
    "load_predictions",
    "save_results",
]

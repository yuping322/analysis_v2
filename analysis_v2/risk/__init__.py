"""
Risk 模块 - 风险管理

包含波动率计算、回撤分析、仓位管理、基准对比等风控功能。
"""

from .volatility import (
    compute_volatility_summary, compute_volatility_adjusted_position,
    calculate_tail_ratio, calculate_downside_deviation,
)
from .drawdown import (
    compute_drawdown, compute_max_drawdown, compute_recovery_time,
    compute_absolute_drawdown, compute_max_absolute_drawdown,
    calculate_ulcer_index, calculate_ulcer_index_series,
)
from .position import kelly_criterion, risk_parity_position
from .benchmark import (
    BenchmarkComparison, calculate_benchmark_comparison,
    calculate_alpha_beta, calculate_information_ratio,
    calculate_capture_ratios, calculate_rolling_beta,
)

__all__ = [
    "compute_volatility_summary",
    "compute_volatility_adjusted_position",
    "calculate_tail_ratio",
    "calculate_downside_deviation",
    "compute_drawdown",
    "compute_max_drawdown",
    "compute_recovery_time",
    "compute_absolute_drawdown",
    "compute_max_absolute_drawdown",
    "calculate_ulcer_index",
    "calculate_ulcer_index_series",
    "kelly_criterion",
    "risk_parity_position",
    "BenchmarkComparison",
    "calculate_benchmark_comparison",
    "calculate_alpha_beta",
    "calculate_information_ratio",
    "calculate_capture_ratios",
    "calculate_rolling_beta",
]

"""
analysis_v2.evaluation — 因子评估与分析模块

不 import analysis_v2 其他任何模块的代码。
所有代码基于 pandas/numpy/scipy/statsmodels/matplotlib。

子模块:
- core: Evaluator 统一入口
- quality_gate: 质量检验门 (IC/分组收益/稳定性/容量)
- fdr: FDR校正 + 数据挖掘检测
- overfitting: 过拟合检测 (IS/OOS/经济周期)
- monitoring: 生产监控 (IC衰减/覆盖率/换手率/分布漂移)
- registry: 因子库元数据管理
- scoring: 综合评分 + 因子筛选
- reporting: Tear Sheet 可视化
- data: 数据准备层
- types: 所有 dataclass 定义
"""

from .core import Evaluator
from .data import align_panels, build_factor_panel, build_returns_panel, multiindex_to_panel, panel_to_multiindex
from .fdr import FDRController
from .monitoring import FactorMonitor
from .overfitting import OverfittingDetector
from .quality_gate import QualityGate, ic_half_life, quantize_factor
from .registry import FactorRegistry
from .reporting import create_summary_table, create_tear_sheet, plot_ic_timeseries
from .scoring import FactorScorer, FactorSelector, compute_ic_weight, rank_factors
from .types import (
    AlertSeverity,
    CapacityResult,
    DataMiningResult,
    EconomicRobustness,
    EvaluationResult,
    FactorMetadata,
    FactorScore,
    FDRResult,
    GroupReturnResult,
    ICResult,
    ICType,
    MonitoringAlert,
    OutOfSampleResult,
    OverfittingResult,
    PerformanceComparison,
    QualityGateResult,
    RollingMonitorResult,
    StabilityResult,
)

__all__ = [
    "AlignmentResult",
    "AlertSeverity",
    "CapacityResult",
    "align_panels",
    "build_factor_panel",
    "build_returns_panel",
    "compute_ic_weight",
    "create_summary_table",
    "create_tear_sheet",
    "ic_half_life",
    "multiindex_to_panel",
    "panel_to_multiindex",
    "plot_ic_timeseries",
    "quantize_factor",
    "rank_factors",
]

"""analysis_v2.evaluation — 因子评估模块

五步流水线，每步一个子包:

    数据面板 (core/panel, data/panel_loader)
       |
    statistics/   "量" — 只算数字，输入面板、输出统计量，零副作用
       |
    gates/        "判" — 拿统计量对照阈值，输出 pass/fail
       |
    reporting/    "报" — 汇总成证书/报告/图表，唯一允许依赖 backtesting 的地方
       |
    pipeline/     "串" — 编排以上三层（原 evaluation/cli/）

对外只有一个统一入口 UnifiedEvaluator（FactorSpec → FactorCertificate 全流程）；
算单项指标（IC/IR/quality/...）用 statistics.FactorEval 门面。

新代码请走子包路径:
    from analysis_v2.evaluation.statistics import FactorEval, QualityGate
    from analysis_v2.evaluation.reporting import UnifiedEvaluator

本文件只保留核心符号（见 __all__）。其余历史导出经 _compat.py 惰性转发，
访问时会有 DeprecationWarning 提示新路径。
"""

from __future__ import annotations

from . import _compat
from .gates import Gate, GateRegistry, register_gate
from .protocol import load_protocol
from .reporting.oos_certificate import OOSCertificate, generate_oos_certificate
from .reporting.unified import UnifiedEvaluator
from .statistics import FactorEval
from .unified_types import (
    FactorCertificate,
    FactorSpec,
    GateContext,
    GateResult,
    UnifiedConfig,
)

__all__ = [
    "FactorCertificate",
    "FactorEval",
    "FactorSpec",
    "Gate",
    "GateContext",
    "GateRegistry",
    "GateResult",
    "OOSCertificate",
    "UnifiedConfig",
    "UnifiedEvaluator",
    "generate_oos_certificate",
    "load_protocol",
    "register_gate",
]


# ── 图表渲染（懒加载，避免 module import 时触发 visualization 依赖） ──
def _lazy_plot_ic_timeseries(*args, **kwargs):
    from analysis_v2.visualization.charts.factor_ic import plot_ic_timeseries as _f

    return _f(*args, **kwargs)


plot_ic_timeseries = _lazy_plot_ic_timeseries


def __getattr__(name: str):
    return _compat.resolve(name)

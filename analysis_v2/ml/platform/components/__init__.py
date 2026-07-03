"""Component Library — reusable strategy components."""

from analysis_v2.ml.platform.components.factor_eval import FactorEvalComponent
from analysis_v2.ml.platform.components.factor_wrappers import (
    Alpha158MA5,
    Alpha158MA10,
    Alpha158MACD,
    Alpha158RSI,
    BarraBeta,
    MomentumFactor,
    VolatilityFactor,
)
from analysis_v2.ml.platform.components.factor_wrappers import (
    RSRSSignal as RSRSSignalFactor,
)
from analysis_v2.ml.platform.components.signal_wrappers import (
    BreakoutSignal,
    CMFSignal,
    DeathCrossSignal,
    EMACrossSignal,
    GoldenCrossSignal,
    MACrossSignal,
    RSICrossSignal,
    RSIDivergence,
    RSRSSignal,
    SupportBounceSignal,
    VolumeBreakoutSignal,
    VolumeRatioSignal,
)
from analysis_v2.ml.platform.components.v3_adapters import (
    V3Momentum1m,
    V3Momentum3m,
    V3TurnoverRate,
    V3Volatility20d,
)

__all__ = [
    "Alpha158MA5",
    "Alpha158MA10",
    "Alpha158MACD",
    "Alpha158RSI",
    "BarraBeta",
    "BreakoutSignal",
    "CMFSignal",
    "DeathCrossSignal",
    "EMACrossSignal",
    "FactorEvalComponent",
    "GoldenCrossSignal",
    "MACrossSignal",
    "MomentumFactor",
    "RSICrossSignal",
    "RSIDivergence",
    "RSRSSignal",
    "RSRSSignalFactor",
    "SupportBounceSignal",
    "V3Momentum1m",
    "V3Momentum3m",
    "V3TurnoverRate",
    "V3Volatility20d",
    "VolatilityFactor",
    "VolumeBreakoutSignal",
    "VolumeRatioSignal",
]

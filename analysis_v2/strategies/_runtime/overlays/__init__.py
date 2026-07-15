"""Generic overlays (improvement I4 / tech spec §5).

Overlays mutate the weight matrix in place under fixed ordering rules
(tech spec §4.2). Each overlay is registered via @register_overlay and
called from the compiler in fixed order.

Per I7 v2 节制原则: a new overlay type is only added once **two** real
strategies need identical behavior AND extracting it shrinks the
``StrategyMeta`` field surface.
"""

from analysis_v2.strategies._runtime.overlays.breadth import BreadthOverlay
from analysis_v2.strategies._runtime.overlays.calendar import CalendarCashOverlay
from analysis_v2.strategies._runtime.overlays.industry import IndustryCapOverlay
from analysis_v2.strategies._runtime.overlays.limit_up import NearLimitUpOverlay
from analysis_v2.strategies._runtime.overlays.regime import RegimeCashOverlay
from analysis_v2.strategies._runtime.overlays.universe import UniverseOverlay

__all__ = [
    "BreadthOverlay",
    "CalendarCashOverlay",
    "IndustryCapOverlay",
    "NearLimitUpOverlay",
    "RegimeCashOverlay",
    "UniverseOverlay",
]

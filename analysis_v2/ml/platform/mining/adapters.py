"""Mining adapters — lazy re-export of GeneticMiner, RobustGeneticMiner for platform use.

Uses PEP 562 __getattr__ for lazy imports to avoid loading mining dependencies
at module-import time. The adapters define a stable platform interface; the
underlying implementations remain unchanged but can be swapped for platform-native
versions without changing consumers.

Usage:
    from analysis_v2.ml.platform.mining.adapters import GeneticMiner, RobustGeneticMiner
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from analysis_v2.mining.genetic import GeneticMiner, MiningResult
    from analysis_v2.mining.robust_miner import RobustGeneticMiner


def __getattr__(name: str):
    if name == "GeneticMiner":
        from analysis_v2.mining.genetic import GeneticMiner as _m
        return _m
    if name == "MiningResult":
        from analysis_v2.mining.genetic import MiningResult as _m
        return _m
    if name == "RobustGeneticMiner":
        from analysis_v2.mining.robust_miner import RobustGeneticMiner as _m
        return _m
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["GeneticMiner", "MiningResult", "RobustGeneticMiner"]

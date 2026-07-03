"""Strategy Components — vendored from v4/strategy.py + v4/config.py.

Combines v2 weekly factor scoring with v3 daily ML scoring
for dual-threshold consensus stock selection.
"""

from analysis_v2.ml.platform.components.strategy.config import (
    DEFAULT_V4_CONFIG,
    V4Config,
)
from analysis_v2.ml.platform.components.strategy.strategy import (
    CombinedStrategy,
    CombinedStrategyComponent,
)

__all__ = [
    "CombinedStrategy",
    "CombinedStrategyComponent",
    "DEFAULT_V4_CONFIG",
    "V4Config",
]

"""
[DEPRECATED] 策略定义中心 — 所有可回测策略的权威注册表。

注意：模块已迁移到 ``analysis_v2.ml.platform.components.strategy.strategy_registry``。
此文件保留为向后兼容的重导出口，将触发 DeprecationWarning。

用法（旧脚本兼容）：
  from strategy_definitions import ALL_STRATEGIES, get_weights, get_strategy_group

用法（新代码）：
  from analysis_v2.ml.platform.components.strategy.strategy_registry import (
      ALL_STRATEGIES, get_weights, get_strategies_by_group,
  )
"""
from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_a/src/strategy_definitions.py is deprecated. "
    "Use analysis_v2.ml.platform.components.strategy.strategy_registry instead.",
    DeprecationWarning,
    stacklevel=2,
)

from analysis_v2.ml.platform.components.strategy.strategy_registry import (  # noqa: E402, F401
    ALL_STRATEGIES,
    BASELINE_STRATEGIES,
    BT_PERIODS,
    COMBINED_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    StrategyMeta,
    get_factor_names,
    get_strategies_by_group,
    get_strategy_display,
    get_strategy_group,
    get_strategy_names,
    get_weights,
)

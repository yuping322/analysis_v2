"""Legacy JoinQuant-style strategies — Strat01..Strat12.

Migrated from ``analysis_v2.ml.strat_*`` to consolidate scattered
strategy prototypes under ``platform.components.strategy``.

Each module re-exports a ``BaseStrategy`` subclass plus helper functions.
This package also feeds ``legacy_strategies.py`` so every strategy is
discoverable via ``ALL_STRATEGIES``.
"""

from analysis_v2.ml.platform.components.strategy.legacy.strat_01_etf_premium import (
    Strat01_ETF_Premium,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_02_etf_momentum_epo import (
    DEFAULT_ETF_POOL,
    Strat02_ETF_Momentum_EPO,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_03_rsrs_timing import (
    RSRSConfig,
    Strat03_RSRS_Timing,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_04_fscore_rsrs import (
    Strat04_FScore_RSRS,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_05_consistency_risk import (
    Strat05_Consistency_Risk,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_06_multifactor_quantile import (
    Strat06_MultiFactor_Quantile,
    multifactor_quantile_screen,
    quantile_chain,
    quantile_filter,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_07_peg_growth_rsrs import (
    Strat07_PEG_Growth_RSRS,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_08_pb_poe_ma import (
    Strat08_PB_POE_MA,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_09_high_growth_peg import (
    Strat09_HighGrowth_PEG,
    calc_peg,
    high_growth_screen,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_10_three_round_screen import (
    Strat10_ThreeRound_Screen,
    ma_dip_signal,
    three_round_composite,
    three_round_screen,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_11_pb_value_dual_stop import (
    Strat11_PBValue_DualStop,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_12_breadth_gated_position import (
    DEFAULT_MAX_CAP,
    DEFAULT_MAX_PB,
    DEFAULT_MAX_PE,
    DEFAULT_MIN_CAP,
    Strat12_BreadthGatedPosition,
    calc_hs300_breadth,
    small_cap_value_universe,
    value_score,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import (
    DEFAULT_DIVIDEND_YEARS,
    DEFAULT_MIN_DIVIDEND_YIELD,
    Strat13_DividendStability,
    dividend_stability_mask,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import (
    DEFAULT_HOLD_NUM as DEFAULT_HOLD_NUM_13,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import (
    DEFAULT_MAX_CAP as DEFAULT_MAX_CAP_13,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import (
    DEFAULT_MAX_PE as DEFAULT_MAX_PE_13,
)
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import (
    DEFAULT_MIN_CAP as DEFAULT_MIN_CAP_13,
)

__all__ = [
    "DEFAULT_ETF_POOL",
    "DEFAULT_MAX_CAP",
    "DEFAULT_MAX_PB",
    "DEFAULT_MAX_PE",
    "DEFAULT_MIN_CAP",
    "RSRSConfig",
    "Strat01_ETF_Premium",
    "Strat02_ETF_Momentum_EPO",
    "Strat03_RSRS_Timing",
    "Strat04_FScore_RSRS",
    "Strat05_Consistency_Risk",
    "Strat06_MultiFactor_Quantile",
    "Strat07_PEG_Growth_RSRS",
    "Strat08_PB_POE_MA",
    "Strat09_HighGrowth_PEG",
    "Strat10_ThreeRound_Screen",
    "Strat11_PBValue_DualStop",
    "Strat12_BreadthGatedPosition",
    "Strat13_DividendStability",
    "calc_hs300_breadth",
    "calc_peg",
    "dividend_stability_mask",
    "high_growth_screen",
    "ma_dip_signal",
    "multifactor_quantile_screen",
    "quantile_chain",
    "quantile_filter",
    "small_cap_value_universe",
    "three_round_composite",
    "three_round_screen",
    "value_score",
]

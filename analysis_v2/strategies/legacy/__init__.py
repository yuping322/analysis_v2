"""StrategyMeta registry for legacy JoinQuant-style strategies (Strat01..Strat13).

Each ``BaseStrategy`` class in ``legacy/`` becomes a discoverable
``StrategyMeta`` entry. Merged into :data:`ALL_STRATEGIES` from
``strategy_registry`` so they appear in ``analysis-v2 strategy picks``
and the unified comparison runner.

Group label: ``"legacy"``. All entries share display/description metadata
to make their provenance obvious in reports.
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.ml.platform.components.strategy.legacy.strat_01_etf_premium import Strat01_ETF_Premium as _S01
from analysis_v2.ml.platform.components.strategy.legacy.strat_02_etf_momentum_epo import Strat02_ETF_Momentum_EPO as _S02
from analysis_v2.ml.platform.components.strategy.legacy.strat_03_rsrs_timing import Strat03_RSRS_Timing as _S03
from analysis_v2.ml.platform.components.strategy.legacy.strat_04_fscore_rsrs import Strat04_FScore_RSRS as _S04
from analysis_v2.ml.platform.components.strategy.legacy.strat_05_consistency_risk import Strat05_Consistency_Risk as _S05
from analysis_v2.ml.platform.components.strategy.legacy.strat_06_multifactor_quantile import Strat06_MultiFactor_Quantile as _S06
from analysis_v2.ml.platform.components.strategy.legacy.strat_07_peg_growth_rsrs import Strat07_PEG_Growth_RSRS as _S07
from analysis_v2.ml.platform.components.strategy.legacy.strat_08_pb_poe_ma import Strat08_PB_POE_MA as _S08
from analysis_v2.ml.platform.components.strategy.legacy.strat_09_high_growth_peg import Strat09_HighGrowth_PEG as _S09
from analysis_v2.ml.platform.components.strategy.legacy.strat_10_three_round_screen import Strat10_ThreeRound_Screen as _S10
from analysis_v2.ml.platform.components.strategy.legacy.strat_11_pb_value_dual_stop import Strat11_PBValue_DualStop as _S11
from analysis_v2.ml.platform.components.strategy.legacy.strat_12_breadth_gated_position import Strat12_BreadthGatedPosition as _S12
from analysis_v2.ml.platform.components.strategy.legacy.strat_13_dividend_stability_screen import Strat13_DividendStability as _S13

_LEGACY_STRATEGY_CLASSES = {
    "Strat01_ETF_Premium": _S01,
    "Strat02_ETF_Momentum_EPO": _S02,
    "Strat03_RSRS_Timing": _S03,
    "Strat04_FScore_RSRS": _S04,
    "Strat05_Consistency_Risk": _S05,
    "Strat06_MultiFactor_Quantile": _S06,
    "Strat07_PEG_Growth_RSRS": _S07,
    "Strat08_PB_POE_MA": _S08,
    "Strat09_HighGrowth_PEG": _S09,
    "Strat10_ThreeRound_Screen": _S10,
    "Strat11_PBValue_DualStop": _S11,
    "Strat12_BreadthGatedPosition": _S12,
    "Strat13_DividendStability": _S13,
}

_LEGACY_META: dict[str, dict] = {
    "Strat01_ETF_Premium": {
        "display": "ETF 折价溢价套利",
            "group": "legacy",
            "weights": {"__premium_factor__": 1.0},
            "description": "ETF 二级市场折价套利: 买入折价 ≤ -least_premium% 的 ETF, 等权持有。JoinQuant #33636 移植。",
            "factors_needed": ["__etf_premium__"],
        },
        "Strat02_ETF_Momentum_EPO": {
            "display": "ETF 动量轮动 + EPO",
            "group": "legacy",
            "weights": {"__etf_momentum__": 1.0},
            "description": "多品种 ETF 动量轮动 + EPO (Expected-Prescient Optimization), 协方差收缩。JoinQuant EPO 策略移植。",
            "factors_needed": ["__etf_momentum__"],
        },
        "Strat03_RSRS_Timing": {
            "display": "宽基 ETF RSRS 择时",
            "group": "legacy",
            "weights": {"__rsrs_slope__": 1.0},
            "description": "宽基 ETF 动量轮动 + RSRS 择时 + 动态止损 + 现金 ETF。DominicLiu 策略移植。",
            "factors_needed": ["__rsrs_slope__"],
        },
        "Strat04_FScore_RSRS": {
            "display": "F-Score + RSRS 择时",
            "group": "legacy",
            "weights": {"__fscore__": 0.7, "__rsrs_slope__": 0.3},
            "description": "Piotroski F-Score 9 信号选股 + RSRS 择时。",
            "factors_needed": ["__fscore__"],
        },
        "Strat05_Consistency_Risk": {
            "display": "一致性风控 + 微盘",
            "group": "legacy",
            "weights": {"__consistency_ratio__": 1.0},
            "description": "微盘小市值选股 + 一致性风控: 微盘内 ±1σ 占比监控, Bollinger 触发则清仓 (Shaohua 十九号)。",
            "factors_needed": ["__consistency_ratio__"],
        },
        "Strat06_MultiFactor_Quantile": {
            "display": "多因子分位",
            "group": "legacy",
            "weights": {"__multifactor_quantile__": 1.0},
            "description": "多因子分位法: 营收增长 top 10% + EBIT top 40% + 小市值 + EPS>0 过滤。",
            "factors_needed": ["__multifactor_quantile__"],
        },
        "Strat07_PEG_Growth_RSRS": {
            "display": "PEG 增长 + RSRS",
            "group": "legacy",
            "weights": {"__peg_growth__": 1.0},
            "description": "PEG 选股 + 增长过滤 + RSRS 择时。",
            "factors_needed": ["__peg_growth__"],
        },
        "Strat08_PB_POE_MA": {
            "display": "PB/POE + 双均线",
            "group": "legacy",
            "weights": {"__pb_poe_score__": 1.0},
            "description": "PB×POE 评分 + 大盘 + MA 双均线择时。",
            "factors_needed": ["__pb_poe_score__"],
        },
        "Strat09_HighGrowth_PEG": {
            "display": "高增长 PEG ≤ 1",
            "group": "legacy",
            "weights": {"__high_growth_peg__": 1.0},
            "description": "营收/利润 YoY 增长 + PEG ≤ 1 + 小市值 (JoinQuant #45110 移植)。",
            "factors_needed": ["__high_growth_peg__"],
        },
        "Strat10_ThreeRound_Screen": {
            "display": "极简三轮筛选",
            "group": "legacy",
            "weights": {"__three_round__": 1.0},
            "description": "中证全指 → ROE>4 → PB top 100 → 净利同比 top 50 + MA 回踩买点。JoinQuant #43194 移植。",
            "factors_needed": ["__three_round__"],
        },
        "Strat11_PBValue_DualStop": {
            "display": "PB 小盘双止损",
            "group": "legacy",
            "weights": {"__pb_value__": 1.0},
            "description": "小盘 PB/PE 价值选股 + 个股 15% 止损 + 组合 20% 止损 (testlixingren v3 移植)。",
            "factors_needed": ["__pb_value__"],
        },
        "Strat12_BreadthGatedPosition": {
            "display": "市场宽度门控小盘价值",
            "group": "legacy",
            "weights": {"__breadth_gated__": 1.0},
            "description": "小盘 PB 选股 + HS300 宽度门控 4 档仓位 (3/5/7/10 只) (testlixingren v2 移植)。",
            "factors_needed": ["__breadth_gated__"],
        },
        "Strat13_DividendStability": {
            "display": "小盘 + 分红稳定",
            "group": "legacy",
            "weights": {"__dividend_stability__": 1.0},
            "description": "小盘选股 + PE 过滤 + 连续分红≥3年 + 股息率≥2% (testlixingren smallcap_dividend_defense 移植)。",
            "factors_needed": ["__dividend_stability__"],
        },
}

LEGACY_STRATEGIES: dict[str, StrategyMeta] = {
    name: StrategyMeta(name=name, **meta)
    for name, meta in _LEGACY_META.items()
}

__all__ = ["LEGACY_STRATEGIES"]

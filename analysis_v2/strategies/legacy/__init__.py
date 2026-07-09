"""StrategyMeta registry for legacy strategies (Strat01..Strat19).

Each entry is a discoverable ``StrategyMeta`` with group="legacy".
Merged into :data:`ALL_STRATEGIES` from ``strategy_registry`` so they appear
in ``analysis-v2 strategy picks`` and the unified comparison runner.

All 19 strategies are BaseStrategy subclasses in this directory.
Strat01-10 migrated from ``ml/platform/components/strategy/legacy/``.
Strat11-13 migrated from testlixingren (refined copies).
Strat14-19 migrated from ``ml/strat_14_*`` (smallcap defense variants).
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta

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
    "Strat14_SmallCapV2": {
        "display": "小盘 V2 (窄市值+动量)",
        "group": "legacy",
        "weights": {"__smallcap_v2__": 1.0},
        "description": "小盘价值选股 + ROE 筛选 + 动量排序 + 多头等权。",
        "factors_needed": ["__smallcap_v2__"],
    },
    "Strat15_LowPBBaseline": {
        "display": "低 PB 基线",
        "group": "legacy",
        "weights": {"__low_pb__": 1.0},
        "description": "低 PB 选股 + ROE 筛选 + 小市值偏好 + 等权。",
        "factors_needed": ["__low_pb__"],
    },
    "Strat16_FreezeStop": {
        "display": "僵持止损",
        "group": "legacy",
        "weights": {"__freeze_stop__": 1.0},
        "description": "低波动率检测 + 价格僵持突破后再入场。",
        "factors_needed": ["__freeze_stop__"],
    },
    "Strat17_NormalOnly": {
        "display": "正常状态专用",
        "group": "legacy",
        "weights": {"__normal_only__": 1.0},
        "description": "仅在市场正常状态下运行选股策略。",
        "factors_needed": ["__normal_only__"],
    },
    "Strat18_ReducePosition": {
        "display": "降仓位风控",
        "group": "legacy",
        "weights": {"__reduce_position__": 1.0},
        "description": "市场压力信号降仓位（高波动/大幅回撤）。",
        "factors_needed": ["__reduce_position__"],
    },
    "Strat19_QualityDefense": {
        "display": "质量防御选股",
        "group": "legacy",
        "weights": {"__quality_defense__": 1.0},
        "description": "高质量公司筛选（ROE/毛利率/资产负债率）+ 大盘状态过滤。",
        "factors_needed": ["__quality_defense__"],
    },
}

LEGACY_STRATEGIES: dict[str, StrategyMeta] = {
    name: StrategyMeta(name=name, **meta) for name, meta in _LEGACY_META.items()
}

__all__ = ["LEGACY_STRATEGIES"]

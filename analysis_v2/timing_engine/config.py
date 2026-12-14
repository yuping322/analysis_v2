"""
实时择时引擎 - 配置模块

定义调度时间、信号子集、自选股、共振对等运行时配置。
"""

from __future__ import annotations

from dataclasses import dataclass

# =========================================================================
# 调度时间配置
# =========================================================================


@dataclass
class ScheduleConfig:
    """调度时间配置"""

    pre_market_time: str = "09:00"  # 盘前扫描时间
    intraday_interval_minutes: int = 5  # 盘中扫描间隔（分钟）
    after_hours_time: str = "15:30"  # 盘后汇总时间
    market_open_time: str = "09:30"  # 开盘时间
    market_close_time: str = "15:00"  # 收盘时间
    check_interval_seconds: int = 10  # 调度循环检查间隔（秒）
    enable_pre_market: bool = True
    enable_intraday: bool = True
    enable_after_hours: bool = True
    enable_realtime_bars: bool = False  # 启用实时K线驱动（禁用定时器盘中介入）


# =========================================================================
# 实时模式连接配置
# =========================================================================


@dataclass
class LiveConfig:
    """实时模式连接配置"""

    bestip: bool = False  # mootdx 自动选择最优服务器（默认关闭，避免卡死）
    timeout: int = 8  # 连接超时（秒）
    multithread: bool = True  # 线程安全模式（heartbeat 需要为 True）
    server_host: str | None = "110.41.147.114"  # 固定服务器IP (深圳双线主站1)
    server_port: int = 7709  # 固定服务器端口
    check_interval_seconds: int = 10  # 主循环检查间隔（秒）
    enable_pre_market: bool = True  # 启动时执行盘前扫描
    enable_after_hours: bool = True  # 收盘后执行盘后汇总


# =========================================================================
# 默认自选股
# =========================================================================

DEFAULT_WATCHLIST: tuple[str, ...] = (
    "002001.SZ",
    "002230.SZ",
    "002304.SZ",
    "002352.SZ",
    "002415.SZ",
    "002475.SZ",
    "002594.SZ",
    "002714.SZ",
)


# =========================================================================
# A股交易日历（用于 bar 对齐）
# =========================================================================

# 交易时段（分钟从 00:00 起算）
MARKET_OPEN: int = 9 * 60 + 30  # 09:30
MARKET_MORNING_CLOSE: int = 11 * 60 + 30  # 11:30
MARKET_AFTERNOON_OPEN: int = 13 * 60  # 13:00
MARKET_CLOSE: int = 15 * 60  # 15:00


# =========================================================================
# 信号子集配置
# =========================================================================

# 盘前扫描 - 跑全量信号（排除事件类、基本面类需财报的）
PRE_MARKET_SIGNALS: tuple[str, ...] = (
    # ── 均线交叉 ──
    "ma_cross",
    "ema_cross",
    "macd_cross",
    "vmacd_cross",
    # ── 趋势 ──
    "adx_trend",
    "dmi_cross",
    "sar_reversal",
    "super_trend",
    "aroon_signal",
    "donchian",
    "trix_signal",
    "ichimoku",
    # ── 突破 ──
    "breakout",
    "boll_breakout",
    "volume_breakout",
    "new_high_low",
    # ── 背离 ──
    "rsi_divergence",
    "macd_divergence",
    # ── 超买超卖 ──
    "rsi_signal",
    "bias_extreme",
    "kdj_signal",
    "cci_signal",
    "wr_signal",
    # ── 成交量 ──
    "obv_divergence",
    "mfi_extreme",
    "volume_climax",
    "chaikin_mf",
    "volume_ratio",
    "turnover_burst",
    # ── 金叉死叉 ──
    "golden_cross",
    "death_cross",
    # ── K线形态 ──
    "doji",
    "hammer",
    "engulfing",
    "morning_star",
    "evening_star",
    "hanging_man",
    "shooting_star",
    "harami",
    "piercing_line",
    "gap_up",
    "gap_down",
    "three_rising_candles",
    "three_falling_candles",
    "bullish_candle",
    # ── 支撑阻力 ──
    "support_bounce",
    "resistance_break",
    "pivot_points",
    "fibonacci",
    "round_number",
    # ── 波动率 ──
    "vol_regime",
    "relative_vol",
    "vol_breakout",
    "tail_risk",
    # ── 市场宽度 ──
    "adl_divergence",
    "mcclellan",
    "above_ma_ratio",
    "nhl_ratio",
    "breadth_thrust",
    # ── 市场情绪 ──
    "crowding_ratio",
    "gisi",
    "rsrs",
    # ── 多周期 ──
    "mtf_ma_cross",
    "mtf_rsi",
    "mtf_macd",
    "mtf_boll",
    # ── 新闻/事件信号 ──
    "news_burst",
    "sentiment_surge",
    "sentiment_crash",
    "sentiment_reversal",
    "hot_stock_entry",
    "analyst_upgrade",
    "analyst_downgrade",
    "insider_cluster_buy",
    "major_contract",
    "performance_warning",
    "policy_benefit",
    "policy_risk",
    # ── 打板信号 ──
    "second_board",
    "first_board_low_open",
    # ── 聪明钱信号 ──
    "dragon_tiger_timing",
)

# 盘中选择的快速信号子集（计算快，适合高频）
INTRADAY_SIGNALS: tuple[str, ...] = (
    "ma_cross",
    "ema_cross",
    "macd_cross",
    "rsi_signal",
    "sar_reversal",
    "super_trend",
    "volume_breakout",
    "volume_climax",
    "boll_breakout",
    "trix_signal",
    "mtf_ma_cross",
    "mtf_rsi",
    "mtf_macd",
    "mtf_boll",
    # ── 实时新闻信号 ──
    "news_burst",
    "realtime_news_spike",
    # ── 事件驱动决策规则 (v3) ──
    "rule_r01_consensus_positive_sentiment",
    "rule_r02_newsburst_llm_double_confirm",
    "rule_r04_news_intensity_surge",
    "rule_r08_llm_strong_negative",
    "rule_r10_event_density_attack",
)

# 盘中新闻/事件信号（计算快，适合高频）
INTRADAY_NEWS_SIGNALS: tuple[str, ...] = (
    "news_burst",
    "realtime_news_spike",
    "hot_stock_entry",
    # ── 事件驱动决策规则 (v3) ──
    "rule_r01_consensus_positive_sentiment",
    "rule_r02_newsburst_llm_double_confirm",
    "rule_r08_llm_strong_negative",
)

# 盘后事件信号（依赖公告/财报数据，日终跑）
AFTER_HOURS_NEWS_SIGNALS: tuple[str, ...] = (
    "analyst_upgrade",
    "analyst_downgrade",
    "analyst_cover_init",
    "insider_cluster_buy",
    "insider_large_sell",
    "major_contract",
    "performance_warning",
    "announcement_burst",
    "policy_benefit",
    "policy_risk",
    "news_drought",
    "hot_stock_exit",
    # ── 事件驱动决策规则 (v3) ──
    "rule_r03_policy_plus_industry",
    "rule_r05_earnings_analyst_double_confirm",
    "rule_r06_unlock_high_pb",
    "rule_r07_pledge_blacklist",
    "rule_r09_news_drought_weak",
)


# =========================================================================
# 分钟信号配置
# =========================================================================

MINUTE_SIGNALS: tuple[str, ...] = (
    "vwap",
    "intraday_momentum",
    "volume_profile",
    "intraday_breakout",
    "intraday_mtf",
    "minute_ma_cross",
    "minute_rsi",
    "minute_macd",
    "minute_bollinger_breakout",
    "minute_volume_breakout",
    "intraday_opening_gap",
    "intraday_volume_spike",
    "intraday_time_pattern",
    "intraday_pullback",
    "intraday_liquidity",
)

# 分钟共振信号对
MINUTE_RESONANCE_PAIRS: list[tuple[str, str, str]] = [
    ("vwap", "intraday_momentum", "VWAP+分钟动量共振"),
    ("minute_ma_cross", "minute_volume_breakout", "分钟均线金叉+放量突破共振"),
    ("intraday_breakout", "intraday_momentum", "分钟突破+动量确认共振"),
    ("vwap", "intraday_mtf", "VWAP+多周期RSI共振"),
    ("minute_rsi", "minute_macd", "分钟RSI+MACD双底/顶确认"),
    ("intraday_opening_gap", "intraday_momentum", "开盘跳空+分钟动量共振"),
    ("intraday_volume_spike", "intraday_breakout", "放量脉冲+突破共振"),
    ("intraday_mtf", "intraday_momentum", "多周期RSI+分钟动量共振"),
]

# 分钟信号权重
MINUTE_SIGNAL_WEIGHTS: dict[str, float] = {
    "vwap": 1.3,
    "intraday_momentum": 1.0,
    "volume_profile": 1.1,
    "intraday_breakout": 1.2,
    "intraday_mtf": 1.3,
    "minute_ma_cross": 0.9,
    "minute_rsi": 0.8,
    "minute_macd": 1.0,
    "minute_bollinger_breakout": 0.9,
    "minute_volume_breakout": 1.1,
    "intraday_opening_gap": 1.1,
    "intraday_volume_spike": 1.2,
    "intraday_time_pattern": 0.7,
    "intraday_pullback": 1.0,
    "intraday_liquidity": 1.0,
}


# =========================================================================
# 共振信号对配置
# =========================================================================

RESONANCE_PAIRS: list[tuple[str, str, str]] = [
    ("golden_cross", "rsi_divergence", "趋势金叉+RSI底背离共振买点"),
    ("ma_cross", "volume_breakout", "均线金叉+放量突破共振"),
    ("super_trend", "adx_trend", "SuperTrend+ADX双趋势确认"),
    ("support_bounce", "hammer", "支撑位反弹+锤子线确认"),
    ("death_cross", "macd_divergence", "死叉+MACD顶背离共振卖点"),
    ("rsi_signal", "volume_climax", "RSI超买+成交量高潮见顶信号"),
    ("macd_cross", "donchian", "MACD金叉+唐奇安突破共振"),
    ("morning_star", "rsi_divergence", "晨星形态+RSI底背离强反转"),
    ("mtf_rsi", "mtf_macd", "多周期RSI+MACD双共振"),
    ("ichimoku", "super_trend", "一目均衡表+SuperTrend趋势共振"),
    ("trix_signal", "adx_trend", "TRIX+ADX双趋势确认"),
    ("gap_up", "volume_breakout", "跳空高开+放量突破共振"),
    ("rsrs", "golden_cross", "RSRS+金叉动量共振"),
    ("three_rising_candles", "volume_breakout", "三红兵+放量突破"),
    ("support_bounce", "fibonacci", "支撑反弹+斐波那契回踩确认"),
    ("wr_signal", "rsi_divergence", "威廉超卖+RSI底背离共振"),
]


# =========================================================================
# 信号权重（用于加权投票）
# =========================================================================

SIGNAL_WEIGHTS: dict[str, float] = {
    # ── 趋势 ──
    "super_trend": 1.5,
    "adx_trend": 1.3,
    "ichimoku": 1.4,
    "trix_signal": 1.2,
    # ── 金叉死叉 ──
    "golden_cross": 1.5,
    "death_cross": 1.5,
    # ── 交叉 ──
    "macd_cross": 1.2,
    "ma_cross": 1.0,
    "ema_cross": 1.0,
    "vmacd_cross": 1.1,
    "dmi_cross": 0.9,
    # ── 背离 ──
    "rsi_divergence": 1.5,
    "macd_divergence": 1.5,
    "obv_divergence": 1.3,
    "adl_divergence": 1.2,
    # ── 突破 ──
    "volume_breakout": 1.2,
    "breakout": 0.9,
    "boll_breakout": 0.9,
    "new_high_low": 1.1,
    # ── 成交量 ──
    "volume_climax": 1.2,
    "mfi_extreme": 1.0,
    "chaikin_mf": 1.0,
    "volume_ratio": 0.9,
    "turnover_burst": 1.0,
    # ── 超买超卖 ──
    "rsi_signal": 0.8,
    "bias_extreme": 0.6,
    "kdj_signal": 0.7,
    "cci_signal": 0.7,
    "wr_signal": 0.8,
    # ── 波动率 ──
    "vol_regime": 1.0,
    "relative_vol": 0.8,
    "vol_breakout": 1.0,
    "tail_risk": 1.2,
    # ── 事件驱动决策规则 (v3) ──
    "rule_r01_consensus_positive_sentiment": 1.5,
    "rule_r02_newsburst_llm_double_confirm": 1.8,
    "rule_r03_policy_plus_industry": 1.2,
    "rule_r04_news_intensity_surge": 1.0,
    "rule_r05_earnings_analyst_double_confirm": 1.8,
    "rule_r06_unlock_high_pb": 1.5,
    "rule_r07_pledge_blacklist": 2.0,  # 风控权重高
    "rule_r08_llm_strong_negative": 1.8,
    "rule_r09_news_drought_weak": 0.8,
    "rule_r10_event_density_attack": 1.5,
    # ── K线形态 ──
    "morning_star": 1.3,
    "evening_star": 1.3,
    "engulfing": 1.2,
    "doji": 0.6,
    "hammer": 0.9,
    "hanging_man": 0.9,
    "shooting_star": 0.9,
    "harami": 0.7,
    "piercing_line": 1.0,
    "gap_up": 1.1,
    "gap_down": 1.1,
    "three_rising_candles": 1.0,
    "three_falling_candles": 1.0,
    "bullish_candle": 0.7,
    # ── 支撑阻力 ──
    "support_bounce": 1.1,
    "resistance_break": 1.1,
    "pivot_points": 0.9,
    "fibonacci": 0.9,
    "round_number": 0.7,
    # ── 趋势追踪 ──
    "sar_reversal": 0.9,
    "donchian": 0.8,
    "aroon_signal": 0.8,
    # ── 市场宽度 ──
    "mcclellan": 1.0,
    "above_ma_ratio": 0.9,
    "nhl_ratio": 1.0,
    "breadth_thrust": 1.1,
    # ── 市场情绪 ──
    "crowding_ratio": 0.8,
    "gisi": 0.8,
    "rsrs": 1.1,
    # ── 多周期 ──
    "mtf_ma_cross": 1.2,
    "mtf_rsi": 1.1,
    "mtf_macd": 1.2,
    "mtf_boll": 1.1,
}


from ..core.types import VoteThresholds

# =========================================================================
# 默认全局配置
# =========================================================================

schedule = ScheduleConfig()
vote_thresholds = VoteThresholds()

# 经 2026 实盘 SignalGauntlet 严选的正交核心原子信号池
CORE_ORTHOGONAL_SIGNALS: tuple[str, ...] = (
    "rsrs",
    "bias_extreme",
    "obv_divergence",
    "volume_breakout",
    "smart_money_accum",
    "cgo_overhang",
    "gap_drift_pead",
    "rs_vs_benchmark",
)

# 极低频狙击手模式核心信号（空仓吃货基收益，高确定性才出手）
SNIPER_SIGNALS: tuple[str, ...] = (
    "bias_extreme",
    "cgo_overhang",
    "gap_drift_pead",
    "rsrs",
)

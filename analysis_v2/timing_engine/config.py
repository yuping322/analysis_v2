"""
实时择时引擎 - 配置模块

定义调度时间、信号子集、自选股、共振对等运行时配置。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# =========================================================================
# 调度时间配置
# =========================================================================

@dataclass
class ScheduleConfig:
    """调度时间配置"""
    pre_market_time: str = "09:00"          # 盘前扫描时间
    intraday_interval_minutes: int = 5      # 盘中扫描间隔（分钟）
    after_hours_time: str = "15:30"         # 盘后汇总时间
    market_open_time: str = "09:30"         # 开盘时间
    market_close_time: str = "15:00"        # 收盘时间
    check_interval_seconds: int = 10        # 调度循环检查间隔（秒）
    enable_pre_market: bool = True
    enable_intraday: bool = True
    enable_after_hours: bool = True
    enable_realtime_bars: bool = False      # 启用实时K线驱动（禁用定时器盘中介入）


# =========================================================================
# 实时模式连接配置
# =========================================================================

@dataclass
class LiveConfig:
    """实时模式连接配置"""
    bestip: bool = True                     # mootdx 自动选择最优服务器
    timeout: int = 15                       # 连接超时（秒）
    multithread: bool = False               # 线程安全模式
    server_host: Optional[str] = None       # 固定服务器IP (None=自动)
    server_port: int = 7709                 # 固定服务器端口
    check_interval_seconds: int = 10        # 主循环检查间隔（秒）
    enable_pre_market: bool = True          # 启动时执行盘前扫描
    enable_after_hours: bool = True         # 收盘后执行盘后汇总


# =========================================================================
# 默认自选股
# =========================================================================

DEFAULT_WATCHLIST: List[str] = [
    "000001.SZ",
    "000002.SZ",
    "000858.SZ",
    "002415.SZ",
    "600000.SH",
    "600036.SH",
    "600519.SH",
    "600900.SH",
]


# =========================================================================
# 信号子集配置
# =========================================================================

# 盘前扫描 - 跑全量信号（排除事件类、基本面类需财报的）
PRE_MARKET_SIGNALS: List[str] = [
    "ma_cross", "ema_cross", "macd_cross", "vmacd_cross",
    "adx_trend", "dmi_cross", "sar_reversal", "super_trend",
    "aroon_signal", "donchian",
    "breakout", "bollinger_breakout", "volume_breakout",
    "high_low_signal",
    "rsi_divergence", "macd_divergence",
    "rsi_signal", "bias_extreme", "kdj_signal", "cci_signal",
    "obv_divergence", "mfi_extreme", "volume_climax",
    "golden_cross", "death_cross",
    "doji", "hammer", "engulfing", "morning_star", "evening_star",
    "support_bounce", "resistance_break", "pivot_point",
    "vol_regime", "rvol_signal", "vol_breakout", "tail_risk",
    "advance_decline", "mcclellan_osc", "stocks_above_ma",
    "new_high_low_ratio",
    "crowding_ratio", "gisi_signal",
    "mtf_rsi", "mtf_macd",
]

# 盘中选择的快速信号子集（计算快，适合高频）
INTRADAY_SIGNALS: List[str] = [
    "ma_cross", "ema_cross", "macd_cross", "rsi_signal",
    "sar_reversal", "super_trend", "volume_breakout",
    "volume_climax", "bollinger_breakout",
    "mtf_rsi", "mtf_macd",
]


# =========================================================================
# 分钟信号配置
# =========================================================================

MINUTE_SIGNALS: List[str] = [
    # 5 minute-native signals
    "vwap", "intraday_momentum", "volume_profile", "intraday_breakout", "intraday_mtf",
    # 5 enhanced daily signals on 5-min bars
    "minute_ma_cross", "minute_rsi", "minute_macd",
    "minute_bollinger_breakout", "minute_volume_breakout",
    # 5 new intraday signals
    "intraday_opening_gap", "intraday_volume_spike",
    "intraday_time_pattern", "intraday_pullback", "intraday_liquidity",
]

# 分钟共振信号对
MINUTE_RESONANCE_PAIRS: List[Tuple[str, str, str]] = [
    ("vwap", "intraday_momentum", "VWAP+分钟动量共振"),
    ("minute_ma_cross", "minute_volume_breakout", "分钟均线金叉+放量突破共振"),
    ("intraday_breakout", "intraday_momentum", "分钟突破+动量确认共振"),
    ("vwap", "intraday_mtf", "VWAP+多周期RSI共振"),
    ("minute_rsi", "minute_macd", "分钟RSI+MACD双底/顶确认"),
    ("intraday_opening_gap", "intraday_momentum", "开盘跳空+分钟动量共振"),
    ("intraday_volume_spike", "intraday_breakout", "放量脉冲+突破共振"),
]

# 分钟信号权重
MINUTE_SIGNAL_WEIGHTS: Dict[str, float] = {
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

RESONANCE_PAIRS: List[Tuple[str, str, str]] = [
    ("golden_cross", "rsi_divergence", "趋势金叉+RSI底背离共振买点"),
    ("ma_cross", "volume_breakout", "均线金叉+放量突破共振"),
    ("super_trend", "adx_trend", "SuperTrend+ADX双趋势确认"),
    ("support_bounce", "hammer", "支撑位反弹+锤子线确认"),
    ("death_cross", "macd_divergence", "死叉+MACD顶背离共振卖点"),
    ("rsi_signal", "volume_climax", "RSI超买+成交量高潮见顶信号"),
    ("macd_cross", "donchian", "MACD金叉+唐奇安突破共振"),
    ("morning_star", "rsi_divergence", "晨星形态+RSI底背离强反转"),
]


# =========================================================================
# 信号权重（用于加权投票）
# =========================================================================

SIGNAL_WEIGHTS: Dict[str, float] = {
    "super_trend": 1.5,
    "adx_trend": 1.3,
    "golden_cross": 1.5,
    "death_cross": 1.5,
    "macd_cross": 1.2,
    "ma_cross": 1.0,
    "ema_cross": 1.0,
    "rsi_divergence": 1.5,
    "macd_divergence": 1.5,
    "obv_divergence": 1.3,
    "volume_breakout": 1.2,
    "volume_climax": 1.2,
    "vol_breakout": 1.0,
    "tail_risk": 1.2,
    "morning_star": 1.3,
    "evening_star": 1.3,
    "engulfing": 1.2,
    "rsi_signal": 0.8,
    "bias_extreme": 0.6,
    "kdj_signal": 0.7,
    "cci_signal": 0.7,
    "breakout": 0.9,
    "bollinger_breakout": 0.9,
    "sar_reversal": 0.9,
    "donchian": 0.8,
    "aroon_signal": 0.8,
    "dmi_cross": 0.9,
}


# =========================================================================
# 投票决策阈值
# =========================================================================

@dataclass
class VoteThresholds:
    """投票决策阈值"""
    # buy > sell * MULTIPLIER → BULLISH
    bullish_multiplier: float = 2.0
    # sell > buy * MULTIPLIER → BEARISH
    bearish_multiplier: float = 2.0
    # 至少需要 N 个信号触发才出判断
    min_buy_signals: int = 3
    min_sell_signals: int = 3
    # 信号 strength 需高于此值才计入投票
    strength_threshold: float = 0.3


# =========================================================================
# 默认全局配置
# =========================================================================

schedule = ScheduleConfig()
vote_thresholds = VoteThresholds()

"""集中式配置模块

所有配置常量统一在此定义，其他模块通过从此模块导入来使用。

配置分类:
- 路径与存储: 项目路径、缓存目录、文件格式
- 交易日历: 年交易日数、默认日期范围
- 指数与标的: 默认指数、成分股列表
- 技术指标默认参数: MACD, RSI, BOLL, KDJ 等
- Barra 因子参数: 窗口、半衰期、权重
- 预处理参数: 去极值、标准化、中性化
- 风控参数: 波动率、回撤、止损
- 信号参数: 交叉、RSRS、超买超卖阈值
- 数据源参数: API 限流、默认周期
- 因子列表: 日批作业要计算的因子
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

# =====================================================================
# 1. 路径与存储配置
# =====================================================================

PROJECT_ROOT = Path(__file__).parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
RAW_CACHE_DIR = CACHE_DIR / "raw"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"

# Parquet 存储设置
PARQUET_ENGINE = "pyarrow"
PARQUET_COMPRESSION = "snappy"
PARQUET_DEFAULT_FILENAME = "factors.parquet"
PARQUET_TMP_SUFFIX = ".parquet.tmp"
PARQUET_ATOMIC_SUFFIX = ".parquet.atomic"

# 元数据文件
META_FILENAME = "_meta.json"
META_TMP_SUFFIX = ".json.tmp"

# 多进程临时文件命名模式
TEMP_FILE_PATTERN = "_tmp_{pid}_{category}.parquet"
DONE_FILE_PATTERN = "_done_{pid}_{category}"
MERGE_LOCK_PATTERN = "_merge_{category}.lock"

# DuckDB 设置
DUCKDB_THREADS = 4
DUCKDB_MEMORY = "4GB"
DUCKDB_DATABASE_MODE = ":memory:"

# 文件锁超时（秒）
FILE_LOCK_TIMEOUT = 30.0
MERGE_LOCK_TIMEOUT = 60.0

# =====================================================================
# 2. 交易日历
# =====================================================================

TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_QUARTER = 63

# =====================================================================
# 3. 指数与标的
# =====================================================================

# 默认基准指数（沪深300）
DEFAULT_BENCHMARK_INDEX = "000300.XSHG"

# 主要指数列表
INDICES = [
    "000300.SH",   # 沪深300
    "000016.SH",   # 上证50
    "000905.SH",   # 中证500
    "399006.SZ",   # 创业板指
]

# 默认股票列表（用于测试/演示）
DEFAULT_SYMBOLS = [
    "000001.SZ", "000002.SZ", "600000.SH",
]

# 指数代码映射（universe -> index code）
INDEX_MAP = {
    "hs300": "000300.XSHG",
    "csi500": "000905.XSHG",
    "csi1000": "000852.XSHG",
    "zz800": "000906.XSHG",
    "zzqz": "000985.XSHG",
}

# 指数中文名称映射
INDEX_NAME_MAP = {
    "000300": "沪深300",
    "000016": "上证50",
    "000905": "中证500",
    "000852": "中证1000",
    "399006": "创业板指",
    "000001": "上证指数",
}

# =====================================================================
# 4. 日批作业配置
# =====================================================================

LOOKBACK_DAYS = 250
MAX_WORKERS = 4

# =====================================================================
# 5. 技术指标默认参数
# =====================================================================

# MACD
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# 布林带
BOLL_WINDOW = 20
BOLL_NUM_STD = 2.0

# RSI
RSI_WINDOW = 14
RSI_UPPER_BOUND = 100
RSI_LOWER_BOUND = 0
RSI_SCALE_FACTOR = 100

# KDJ
KDJ_N = 9
KDJ_M1 = 3
KDJ_M2 = 3
KDJ_J_K_MULTIPLIER = 3
KDJ_J_D_MULTIPLIER = 2

# WR / CCI
WR_WINDOW = 14
CCI_WINDOW = 14
CCI_DIVISOR = 0.015

# ATR / MFI / ADX
ATR_WINDOW = 14
MFI_WINDOW = 14
ADX_WINDOW = 14

# SAR
SAR_AF_START = 0.02
SAR_AF_INCREMENT = 0.02
SAR_AF_MAX = 0.2

# VWMA
VWMA_WINDOW = 20

# ROC / Momentum
ROC_WINDOW = 12
MOMENTUM_WINDOW = 10

# 波动率
VOLATILITY_WINDOW = 20
VOLATILITY_ANNUALIZE = True

# 均线交叉信号默认值
MA_CROSS_FAST = 5
MA_CROSS_SLOW = 20
EMA_CROSS_FAST = 12
EMA_CROSS_SLOW = 26

# =====================================================================
# 6. Barra 因子参数
# =====================================================================

# Beta
BETA_WINDOW = 252
BETA_HALFLIFE = 63

# Momentum
MOMENTUM_WINDOW = 504
MOMENTUM_LAG = 21
MOMENTUM_HALFLIFE = 126

# Residual Volatility
RESIDUAL_VOL_WEIGHT_DAILY_STD = 0.74
RESIDUAL_VOL_WEIGHT_CUMULATIVE_RANGE = 0.16
RESIDUAL_VOL_WEIGHT_HISTORICAL_SIGMA = 0.10
RESIDUAL_VOL_WINDOW = 252

# Liquidity
LIQUIDITY_LOG_WEIGHT_MONTHLY = 0.35
LIQUIDITY_LOG_WEIGHT_QUARTERLY = 0.35
LIQUIDITY_LOG_WEIGHT_ANNUAL = 0.30
LIQUIDITY_MONTHLY_DAYS = 21
LIQUIDITY_QUARTERLY_DAYS = 63
LIQUIDITY_ANNUAL_DAYS = 252

# Non-linear Size
NON_LINEAR_SIZE_COEFF = 0.5
NON_LINEAR_SIZE_POWER = 3

# =====================================================================
# 7. 预处理参数
# =====================================================================

WINSORIZE_ENABLED = True
WINSORIZE_N = 3.0
MAD_TO_STD_CONVERSION = 1.4826

STANDARDIZE_ENABLED = True
STANDARDIZE_METHOD = "zscore"

NEUTRALIZE_ENABLED = False

RANK_ENABLED = False

POSTPROCESS = {
    "winsorize": {"enabled": WINSORIZE_ENABLED, "n": WINSORIZE_N},
    "standardize": {"enabled": STANDARDIZE_ENABLED, "method": STANDARDIZE_METHOD},
    "neutralize": {"enabled": NEUTRALIZE_ENABLED},
    "rank": {"enabled": RANK_ENABLED},
}

# =====================================================================
# 8. 风控参数
# =====================================================================

# 波动率仓位
TARGET_ANNUAL_VOLATILITY = 0.15

# ATR 止损
ATR_STOP_MULTIPLIER = 2.0
ATR_STOP_WINDOW = 14

# 回撤监控
DRAWDOWN_ALERT_THRESHOLD = 0.10
DRAWDOWN_DETECTION_EPSILON = 0.001
DRAWDOWN_LOOKBACK = 250

# =====================================================================
# 9. 信号参数
# =====================================================================

# RSI 超买超卖
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0

# RSRS
RSRS_WINDOW = 18
RSRS_UPPER_THRESHOLD = 0.7
RSRS_LOWER_THRESHOLD = -0.7
RSRS_RIGHT_SLOPE_THRESHOLD = 0.4

# 信号强度默认值
DEFAULT_SIGNAL_STRENGTH = 1.0

# =====================================================================
# 10. 数据源参数
# =====================================================================

# 默认数据源: "akshare" | "jk2bt"
DEFAULT_DATA_SOURCE = "akshare"

# API 限流（秒）
API_RATE_LIMIT_DELAY = 0.1

# 默认日期范围（腾讯 API）
TX_DEFAULT_START_DATE = "19000101"
TX_DEFAULT_END_DATE = "20500101"

# 行业数据默认起始日期
INDUSTRY_DEFAULT_START_DATE = "20200101"

# 财务指标默认起始年份
FINANCE_DEFAULT_START_YEAR = "2015"

# 融资融券默认周期
MARGIN_DEFAULT_PERIODS = 60
MARGIN_RECENT_DAYS = 20

# 交易日历默认周期
TRADING_CALENDAR_DEFAULT_PERIODS = 30

# 默认复权类型
DEFAULT_ADJUST_TYPE = "qfq"

# 默认行业分类级别
DEFAULT_INDUSTRY_LEVEL = "sw_l1"

# 默认报告周期
DEFAULT_REPORT_PERIOD = "quarterly"

# 默认分钟频率
DEFAULT_MINUTE_FREQ = "5min"

# 分钟频率映射
MINUTE_FREQ_MAP = {
    "1min": "1",
    "5min": "5",
    "15min": "15",
    "30min": "30",
    "60min": "60",
}

# =====================================================================
# 11. 因子计算默认参数
# =====================================================================

# 数据获取
DEFAULT_OHLCV_COUNT = 100
DEFAULT_WARMUP = 50

# 表达式因子
EXPRESSION_FACTOR_DEFAULT_CATEGORY = "expression"

# 错误处理策略
DEFAULT_ERROR_POLICY = "strict"

# TTM 滚动窗口（4个季度）
TTM_ROLLING_WINDOW = 4

# 数值容差
MIN_STD_THRESHOLD = 1e-12

# Fama-MacBeth 最大股票数
FAMA_MACBETH_MAX_STOCKS = 100
FAMA_MACBETH_MIN_STOCKS = 10
FAMA_MACBETH_RANDOM_SEED = 42

# 默认因子数据回看天数
FACTOR_RETURNS_DEFAULT_LOOKBACK = 365

# EWMA 默认半衰期
EWMA_DEFAULT_HALFLIFE = 20

# 因子协方差默认窗口
FACTOR_COV_DEFAULT_WINDOW = 252

# 流动性默认窗口
LIQUIDITY_DEFAULT_WINDOW = 20

# Beta/动量/波动率最小数据阈值
BETA_MIN_DATA_POINTS = 60
MOMENTUM_MIN_DATA_POINTS = 60
VOLATILITY_MIN_DATA_POINTS = 60

# =====================================================================
# 12. 因子列表（日批作业）
# =====================================================================

TECHNICAL_FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "ema_12", "ema_26",
    "rsi_6", "rsi_14",
    "macd",  # DataFrame -> 展开为 macd_dif, macd_dea, macd_hist
    "kdj",  # DataFrame -> 展开为 kdj_k, kdj_d, kdj_j
    "boll",  # DataFrame -> 展开为 boll_up, boll, boll_down, boll_width
    "atr_14", "atr_6",
    "adx_14",  # DataFrame -> 展开为 adx_14, plus_di_14, minus_di_14
    "volatility_20", "volatility_60",
    "momentum_10",
    "bias_6", "bias_12", "bias_24",
    "obv", "vwap",
    "mfi_14",
    "emac_10", "emac_20", "emac_60",
    "mac_60", "mac_120",
    "vol_ratio", "amount_ratio",
]

VALUATION_FACTORS = [
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
]

BARRA_FACTORS = [
    # "beta",  # 需要 get_financial
    "size", "book_to_price",
    # "earnings_yield",  # 需要财务数据
    # "profitability",  # 需要财务数据
    # "momentum",  # 需要大量历史数据
]

MOMENTUM_FACTORS: List[str] = []

VOLUME_FACTORS = [
    "share_turnover_monthly", "average_share_turnover_annual",
]

SENTIMENT_FACTORS: List[str] = []

ALL_FACTORS = (
    TECHNICAL_FACTORS
    + VALUATION_FACTORS
    + BARRA_FACTORS
    + MOMENTUM_FACTORS
    + VOLUME_FACTORS
    + SENTIMENT_FACTORS
)

FACTOR_CONFIG = {
    "factors": ALL_FACTORS,
    "postprocess": POSTPROCESS,
    "lookback_days": LOOKBACK_DAYS,
}

# =====================================================================
# 13. CNE6 风格因子
# =====================================================================

CNE6_STYLE_FACTORS: List[str] = [
    "size",
    "beta",
    "momentum",
    "volatility",
    "liquidity",
    "growth",
    "leverage",
    "earnings_yield",
    "book_to_price",
    "profitability",
]

# =====================================================================
# 14. 因子库描述
# =====================================================================

FACTOR_LIBRARY: Dict[str, Dict[str, Any]] = {
    "style": {
        "category_intro": "风格因子",
        "factors": {
            "beta": "Beta因子，衡量股票对市场波动的敏感度",
            "book_to_market": "账面市值比因子",
            "earnings_yield": "盈利收益率因子",
            "growth": "成长因子",
            "leverage": "杠杆因子",
            "liquidity": "流动性因子",
            "momentum": "动量因子",
            "non_linear_size": "非线性市值因子",
            "residual_volatility": "残余波动率因子",
            "size": "市值因子",
        },
    },
    "basic": {
        "category_intro": "基本面因子",
        "factors": {
            "administration_expense_ttm": "管理费用TTM",
            "asset_impairment_loss_ttm": "资产减值损失TTM",
            "EBIT": "息税前利润",
            "EBITDA": "息税折旧摊销前利润",
            "financial_expense_ttm": "财务费用TTM",
            "goods_sale_and_service_render_cash_ttm": "销售商品提供劳务收到的现金TTM",
            "net_operate_cash_flow_ttm": "经营活动净现金流TTM",
            "net_profit_ttm": "净利润TTM",
            "operating_profit_ttm": "营业利润TTM",
            "operating_revenue_ttm": "营业收入TTM",
            "total_operating_cost_ttm": "营业总成本TTM",
        },
    },
    "quality": {
        "category_intro": "质量因子",
        "factors": {
            "asset_turnover": "总资产周转率",
            "current_ratio": "流动比率",
            "gross_profit_margin": "毛利率",
            "net_profit_margin": "净利率",
            "roa": "总资产收益率",
            "roe": "净资产收益率",
            "roic": "投入资本回报率",
        },
    },
    "growth": {
        "category_intro": "成长因子",
        "factors": {
            "net_profit_growth_rate": "净利润增长率",
            "operating_revenue_growth_rate": "营业收入增长率",
            "total_profit_growth_rate": "利润总额增长率",
        },
    },
    "risk": {
        "category_intro": "风险因子",
        "factors": {
            "beta": "Beta系数",
            "volatility_20": "20日波动率",
            "volatility_60": "60日波动率",
            "volatility_120": "120日波动率",
            "volatility_250": "250日波动率",
        },
    },
    "emotion": {
        "category_intro": "情绪因子",
        "factors": {
            "average_turnover_20d": "20日平均换手率",
            "average_turnover_60d": "60日平均换手率",
            "average_turnover_120d": "120日平均换手率",
            "share_turnover_20d": "20日股份换手率",
            "share_turnover_60d": "60日股份换手率",
        },
    },
    "technical": {
        "category_intro": "技术因子",
        "factors": {
            "bias_5": "5日乖离率",
            "bias_10": "10日乖离率",
            "bias_20": "20日乖离率",
            "bias_60": "60日乖离率",
            "emac_10": "10日指数移动平均差",
            "emac_20": "20日指数移动平均差",
            "emac_26": "26日指数移动平均差",
            "emac_60": "60日指数移动平均差",
            "roc_6": "6日变动率",
            "roc_12": "12日变动率",
            "roc_20": "20日变动率",
            "roc_60": "60日变动率",
            "roc_120": "120日变动率",
            "mac_60": "60日移动平均",
            "mac_120": "120日移动平均",
            "vol_20": "20日成交量",
            "vol_240": "240日成交量",
            "vstd_20": "20日成交量标准差",
            "vroc_6": "6日成交量变动率",
            "cci_10": "10日顺势指标",
            "money_flow_20": "20日资金流向",
        },
    },
    "industry": {
        "category_intro": "行业因子(CSRC)",
        "factors": {
            "agriculture": "农、林、牧、渔业",
            "mining": "采矿业",
            "manufacturing": "制造业",
            "utilities": "电力、热力、燃气及水生产和供应业",
            "construction": "建筑业",
            "wholesale": "批发业",
            "retail": "零售业",
            "transport": "交通运输、仓储和邮政业",
            "hospitality": "住宿和餐饮业",
            "IT": "信息传输、软件和信息技术服务业",
            "finance": "金融业",
            "real_estate": "房地产业",
            "services": "居民服务、修理和其他服务业",
            "research": "科学研究和技术服务业",
            "water_environment": "水利、环境和公共设施管理业",
            "culture": "文化、体育和娱乐业",
            "conglomerate": "综合",
        },
    },
    "pershare": {
        "category_intro": "每股指标因子",
        "factors": {
            "adjusted_profit_per_share": "每股扣非净利润",
            "net_operate_cash_flow_per_share": "每股经营活动净现金流",
            "operating_revenue_per_share": "每股营业收入",
            "total_operating_cost_per_share": "每股营业总成本",
        },
    },
}

# =====================================================================
# 15. 因子 IC 基准
# =====================================================================

FACTOR_IC_BASE: Dict[str, Tuple[float, float]] = {
    "beta": (0.01, 0.6),
    "book_to_market": (0.04, 0.9),
    "earnings_yield": (0.05, 1.0),
    "growth": (0.03, 0.7),
    "leverage": (-0.02, 0.3),
    "liquidity": (-0.03, 0.4),
    "momentum": (0.04, 0.8),
    "non_linear_size": (0.01, 0.5),
    "residual_volatility": (-0.04, 0.5),
    "size": (0.02, 0.7),
    "administration_expense_ttm": (-0.01, 0.3),
    "asset_impairment_loss_ttm": (-0.02, 0.2),
    "EBIT": (0.03, 0.7),
    "EBITDA": (0.03, 0.7),
    "financial_expense_ttm": (-0.02, 0.3),
    "goods_sale_and_service_render_cash_ttm": (0.03, 0.6),
    "net_operate_cash_flow_ttm": (0.04, 0.8),
    "net_profit_ttm": (0.04, 0.8),
    "operating_profit_ttm": (0.03, 0.7),
    "operating_revenue_ttm": (0.02, 0.6),
    "total_operating_cost_ttm": (-0.01, 0.3),
    "asset_turnover": (0.03, 0.6),
    "current_ratio": (0.01, 0.4),
    "gross_profit_margin": (0.04, 0.8),
    "net_profit_margin": (0.04, 0.8),
    "roa": (0.05, 0.9),
    "roe": (0.05, 1.0),
    "roic": (0.05, 0.9),
    "net_profit_growth_rate": (0.03, 0.6),
    "operating_revenue_growth_rate": (0.02, 0.5),
    "total_profit_growth_rate": (0.03, 0.6),
    "volatility_20": (-0.03, 0.4),
    "volatility_60": (-0.03, 0.4),
    "volatility_120": (-0.04, 0.5),
    "volatility_250": (-0.04, 0.5),
    "average_turnover_20d": (-0.02, 0.3),
    "average_turnover_60d": (-0.02, 0.3),
    "average_turnover_120d": (-0.03, 0.4),
    "share_turnover_20d": (-0.02, 0.3),
    "share_turnover_60d": (-0.02, 0.3),
    "bias_5": (0.02, 0.5),
    "bias_10": (0.02, 0.5),
    "bias_20": (0.03, 0.6),
    "bias_60": (0.03, 0.6),
    "emac_10": (0.02, 0.5),
    "emac_20": (0.02, 0.5),
    "emac_26": (0.02, 0.5),
    "emac_60": (0.03, 0.6),
    "roc_6": (0.02, 0.5),
    "roc_12": (0.02, 0.5),
    "roc_20": (0.03, 0.6),
    "roc_60": (0.03, 0.6),
    "roc_120": (0.03, 0.6),
    "mac_60": (0.02, 0.5),
    "mac_120": (0.02, 0.5),
    "vol_20": (0.01, 0.3),
    "vol_240": (0.01, 0.3),
    "vstd_20": (0.01, 0.3),
    "vroc_6": (0.01, 0.3),
    "cci_10": (0.02, 0.4),
    "money_flow_20": (0.03, 0.6),
    "agriculture": (0.01, 0.3),
    "mining": (0.01, 0.3),
    "manufacturing": (0.02, 0.4),
    "utilities": (0.01, 0.3),
    "construction": (0.01, 0.3),
    "wholesale": (0.01, 0.3),
    "retail": (0.02, 0.4),
    "transport": (0.01, 0.3),
    "hospitality": (0.01, 0.3),
    "IT": (0.03, 0.5),
    "finance": (0.02, 0.4),
    "real_estate": (0.01, 0.3),
    "services": (0.01, 0.3),
    "research": (0.02, 0.4),
    "water_environment": (0.01, 0.3),
    "culture": (0.01, 0.3),
    "conglomerate": (0.0, 0.2),
    "adjusted_profit_per_share": (0.04, 0.8),
    "net_operate_cash_flow_per_share": (0.04, 0.8),
    "operating_revenue_per_share": (0.02, 0.6),
    "total_operating_cost_per_share": (-0.01, 0.3),
}

# =====================================================================
# __all__ 导出列表
# =====================================================================

__all__ = [
    # 路径与存储
    "PROJECT_ROOT",
    "CACHE_DIR",
    "RAW_CACHE_DIR",
    "FACTOR_CACHE_DIR",
    "PARQUET_ENGINE",
    "PARQUET_COMPRESSION",
    "PARQUET_DEFAULT_FILENAME",
    "PARQUET_TMP_SUFFIX",
    "PARQUET_ATOMIC_SUFFIX",
    "META_FILENAME",
    "META_TMP_SUFFIX",
    "TEMP_FILE_PATTERN",
    "DONE_FILE_PATTERN",
    "MERGE_LOCK_PATTERN",
    "DUCKDB_THREADS",
    "DUCKDB_MEMORY",
    "DUCKDB_DATABASE_MODE",
    "FILE_LOCK_TIMEOUT",
    "MERGE_LOCK_TIMEOUT",
    # 交易日历
    "TRADING_DAYS_PER_YEAR",
    "TRADING_DAYS_PER_MONTH",
    "TRADING_DAYS_PER_QUARTER",
    # 指数与标的
    "DEFAULT_BENCHMARK_INDEX",
    "INDICES",
    "DEFAULT_SYMBOLS",
    "INDEX_MAP",
    "INDEX_NAME_MAP",
    # 日批作业
    "LOOKBACK_DAYS",
    "MAX_WORKERS",
    # 技术指标
    "MACD_FAST",
    "MACD_SLOW",
    "MACD_SIGNAL",
    "BOLL_WINDOW",
    "BOLL_NUM_STD",
    "RSI_WINDOW",
    "RSI_UPPER_BOUND",
    "RSI_LOWER_BOUND",
    "RSI_SCALE_FACTOR",
    "KDJ_N",
    "KDJ_M1",
    "KDJ_M2",
    "KDJ_J_K_MULTIPLIER",
    "KDJ_J_D_MULTIPLIER",
    "WR_WINDOW",
    "CCI_WINDOW",
    "CCI_DIVISOR",
    "ATR_WINDOW",
    "MFI_WINDOW",
    "ADX_WINDOW",
    "SAR_AF_START",
    "SAR_AF_INCREMENT",
    "SAR_AF_MAX",
    "VWMA_WINDOW",
    "ROC_WINDOW",
    "MOMENTUM_WINDOW",
    "VOLATILITY_WINDOW",
    "VOLATILITY_ANNUALIZE",
    "MA_CROSS_FAST",
    "MA_CROSS_SLOW",
    "EMA_CROSS_FAST",
    "EMA_CROSS_SLOW",
    # Barra
    "BETA_WINDOW",
    "BETA_HALFLIFE",
    "MOMENTUM_WINDOW",
    "MOMENTUM_LAG",
    "MOMENTUM_HALFLIFE",
    "RESIDUAL_VOL_WEIGHT_DAILY_STD",
    "RESIDUAL_VOL_WEIGHT_CUMULATIVE_RANGE",
    "RESIDUAL_VOL_WEIGHT_HISTORICAL_SIGMA",
    "RESIDUAL_VOL_WINDOW",
    "LIQUIDITY_LOG_WEIGHT_MONTHLY",
    "LIQUIDITY_LOG_WEIGHT_QUARTERLY",
    "LIQUIDITY_LOG_WEIGHT_ANNUAL",
    "LIQUIDITY_MONTHLY_DAYS",
    "LIQUIDITY_QUARTERLY_DAYS",
    "LIQUIDITY_ANNUAL_DAYS",
    "NON_LINEAR_SIZE_COEFF",
    "NON_LINEAR_SIZE_POWER",
    # 预处理
    "WINSORIZE_ENABLED",
    "WINSORIZE_N",
    "MAD_TO_STD_CONVERSION",
    "STANDARDIZE_ENABLED",
    "STANDARDIZE_METHOD",
    "NEUTRALIZE_ENABLED",
    "RANK_ENABLED",
    "POSTPROCESS",
    # 风控
    "TARGET_ANNUAL_VOLATILITY",
    "ATR_STOP_MULTIPLIER",
    "ATR_STOP_WINDOW",
    "DRAWDOWN_ALERT_THRESHOLD",
    "DRAWDOWN_DETECTION_EPSILON",
    "DRAWDOWN_LOOKBACK",
    # 信号
    "RSI_OVERBOUGHT",
    "RSI_OVERSOLD",
    "RSRS_WINDOW",
    "RSRS_UPPER_THRESHOLD",
    "RSRS_LOWER_THRESHOLD",
    "RSRS_RIGHT_SLOPE_THRESHOLD",
    "DEFAULT_SIGNAL_STRENGTH",
    # 数据源
    "API_RATE_LIMIT_DELAY",
    "TX_DEFAULT_START_DATE",
    "TX_DEFAULT_END_DATE",
    "INDUSTRY_DEFAULT_START_DATE",
    "FINANCE_DEFAULT_START_YEAR",
    "MARGIN_DEFAULT_PERIODS",
    "MARGIN_RECENT_DAYS",
    "TRADING_CALENDAR_DEFAULT_PERIODS",
    "DEFAULT_ADJUST_TYPE",
    "DEFAULT_INDUSTRY_LEVEL",
    "DEFAULT_REPORT_PERIOD",
    "DEFAULT_MINUTE_FREQ",
    "MINUTE_FREQ_MAP",
    # 因子计算
    "DEFAULT_OHLCV_COUNT",
    "DEFAULT_WARMUP",
    "EXPRESSION_FACTOR_DEFAULT_CATEGORY",
    "DEFAULT_ERROR_POLICY",
    "TTM_ROLLING_WINDOW",
    "MIN_STD_THRESHOLD",
    "FAMA_MACBETH_MAX_STOCKS",
    "FAMA_MACBETH_MIN_STOCKS",
    "FAMA_MACBETH_RANDOM_SEED",
    "FACTOR_RETURNS_DEFAULT_LOOKBACK",
    "EWMA_DEFAULT_HALFLIFE",
    "FACTOR_COV_DEFAULT_WINDOW",
    "LIQUIDITY_DEFAULT_WINDOW",
    "BETA_MIN_DATA_POINTS",
    "MOMENTUM_MIN_DATA_POINTS",
    "VOLATILITY_MIN_DATA_POINTS",
    # 因子列表
    "TECHNICAL_FACTORS",
    "VALUATION_FACTORS",
    "BARRA_FACTORS",
    "MOMENTUM_FACTORS",
    "VOLUME_FACTORS",
    "SENTIMENT_FACTORS",
    "ALL_FACTORS",
    "FACTOR_CONFIG",
    # CNE6
    "CNE6_STYLE_FACTORS",
    # 因子库
    "FACTOR_LIBRARY",
    "FACTOR_IC_BASE",
]

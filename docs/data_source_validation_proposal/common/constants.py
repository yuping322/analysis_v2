"""常量定义模块

定义所有接口校验中使用的常量，包括：
- 枚举值合法范围
- 正则表达式模式
- 必需列定义
- 默认值
"""

from typing import Dict, FrozenSet, List, Set

# =============================================================================
# 枚举值定义
# =============================================================================

VALID_ADJUST_TYPES: FrozenSet[str] = frozenset({"qfq", "hfq", "none"})
"""复权类型合法值"""

VALID_MINUTE_FREQ: FrozenSet[str] = frozenset({"1min", "5min", "15min", "30min", "60min"})
"""分钟频率合法值"""

VALID_FINANCIAL_TABLE: FrozenSet[str] = frozenset({"income", "balance", "cashflow"})
"""财务报表类型合法值"""

VALID_REPORT_PERIOD: FrozenSet[str] = frozenset({"quarterly", "annual", "ttm"})
"""报告周期合法值"""

VALID_INDUSTRY_LEVEL: FrozenSet[str] = frozenset({"sw_l1", "sw_l2", "sw_l3"})
"""行业分类级别合法值"""

# =============================================================================
# 正则表达式模式
# =============================================================================

DATE_PATTERN_STR: str = r"^\d{4}-\d{2}-\d{2}$"
"""日期格式正则：YYYY-MM-DD"""

# =============================================================================
# 股票代码格式定义
# =============================================================================

# 支持的交易所后缀及其标准化映射
EXCHANGE_SUFFIX_MAP: Dict[str, str] = {
    # 大写下缀 → 标准后缀
    ".SH": ".XSHG",
    ".SZ": ".XSHE",
    ".BJ": ".BJ",
    # 小写下缀
    ".sh": ".XSHG",
    ".sz": ".XSHE",
    ".bj": ".BJ",
    # 标准后缀
    ".XSHG": ".XSHG",
    ".XSHE": ".XSHE",
    ".BJ": ".BJ",
}

# Sina格式前缀映射
SINA_PREFIX_MAP: Dict[str, str] = {
    "sh": ".XSHG",  # 上海
    "sz": ".XSHE",  # 深圳
    "bj": ".BJ",    # 北京
}

# 东方财富市场码映射
EM_MARKET_CODE_MAP: Dict[str, str] = {
    "1": ".XSHG",   # 上海
    "0": ".XSHE",   # 深圳
    "116": ".HK",   # 香港 (特例，保留)
}

# 股票代码前缀与市场对应关系
STOCK_CODE_PREFIX_MAP: Dict[str, str] = {
    # 上海主板 (6开头)
    "6": ".XSHG",
    # 深圳主板 (0开头，000开头为指数)
    "0": ".XSHE",
    # 创业板 (3开头)
    "3": ".XSHE",
    # 北京 (8开头)
    "8": ".BJ",
    # 北交所 (4开头，但代码规则待确认)
    "4": ".BJ",
}

# 非法前缀 (不存在的板块)
INVALID_PREFIXES: Set[str] = {"1", "2", "5", "7", "9"}
"""股票代码非法前缀"""

# =============================================================================
# 必需列定义
# =============================================================================

# 行情数据必需列
REQUIRED_COLUMNS_MARKET: FrozenSet[str] = frozenset({"open", "high", "low", "close"})
"""行情数据核心列（成交量和成交额可能为空）"""

# 行情数据所有列（包含可选）
ALL_COLUMNS_MARKET: FrozenSet[str] = frozenset({
    "open", "high", "low", "close", "volume", "amount", "turnover_rate"
})

# 估值数据必需列
REQUIRED_COLUMNS_VALUATION: FrozenSet[str] = frozenset({
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"
})

# 指数估值列
REQUIRED_COLUMNS_INDEX_VALUATION: FrozenSet[str] = frozenset({"pe", "pb"})

# 财务指标列
REQUIRED_COLUMNS_FINANCE_INDICATORS: FrozenSet[str] = frozenset({
    "roe", "roa", "gross_profit_margin", "net_profit_margin",
    "debt_to_asset", "current_ratio", "quick_ratio",
    "asset_turnover", "inventory_turnover", "receivables_turnover"
})

# 分红数据列
REQUIRED_COLUMNS_DIVIDEND: FrozenSet[str] = frozenset({
    "cash_dividend", "stock_dividend", "stock_split", "ex_date"
})

# 资金流向列
REQUIRED_COLUMNS_MONEY_FLOW: FrozenSet[str] = frozenset({
    "net_inflow", "net_inflow_small", "net_inflow_medium",
    "net_inflow_large", "net_inflow_super"
})

# 北向资金列
REQUIRED_COLUMNS_NORTH_MONEY: FrozenSet[str] = frozenset({
    "net_inflow", "buy_amount", "sell_amount"
})

# 北向持股列
REQUIRED_COLUMNS_NORTH_HOLDINGS: FrozenSet[str] = frozenset({
    "hold_shares", "hold_ratio", "hold_amount"
})

# 分析师预测列
REQUIRED_COLUMNS_ANALYST_FORECAST: FrozenSet[str] = frozenset({
    "year", "num_analysts", "eps_mean", "eps_min", "eps_max"
})

# 股东数据列
REQUIRED_COLUMNS_SHAREHOLDER: FrozenSet[str] = frozenset({
    "num_shareholders", "num_shareholders_change", "avg_hold_shares"
})

# 融资融券列
REQUIRED_COLUMNS_MARGIN_TRADING: FrozenSet[str] = frozenset({
    "margin_balance", "margin_buy", "margin_repay",
    "short_balance", "short_sell"
})

# AH溢价列
REQUIRED_COLUMNS_AH_PREMIUM: FrozenSet[str] = frozenset({
    "a_price", "h_price", "exchange_rate", "premium_rate"
})

# 涨跌停列
REQUIRED_COLUMNS_LIMIT_LIST: FrozenSet[str] = frozenset({
    "limit_type", "limit_count", "open_times", "limit_amount"
})

# 国债收益率列
REQUIRED_COLUMNS_BOND_YIELD: FrozenSet[str] = frozenset({
    "yield_1y", "yield_5y", "yield_10y", "yield_30y"
})

# 市场快照列
REQUIRED_COLUMNS_MARKET_SPOT: FrozenSet[str] = frozenset({
    "name", "close", "change_pct", "volume", "amount",
    "market_cap", "pe_ratio", "pb_ratio", "turnover_rate"
})

# 行业分类列
REQUIRED_COLUMNS_INDUSTRY_CLASSIFICATION: FrozenSet[str] = frozenset({
    "symbol", "industry", "industry_code"
})

# 集合竞价列
REQUIRED_COLUMNS_CALL_AUCTION: FrozenSet[str] = frozenset({
    "price", "volume", "amount", "bid_volume", "ask_volume"
})

# =============================================================================
# 宏观经济指标类型
# =============================================================================

VALID_MACRO_INDICATOR_TYPES: FrozenSet[str] = frozenset({
    "shibor",      # 上海银行间同业拆借利率
    "libor",       # 伦敦银行间同业拆借利率
    "hibor",       # 香港银行间同业拆借利率
    "cpi",         # 居民消费价格指数
    "ppi",         # 工业生产者出厂价格指数
    "pmi",         # 采购经理指数
    "gdp",         # 国内生产总值
    "industrial",  # 工业增加值
    "investment",   # 固定资产投资
    "consumption", # 社会消费品零售总额
    "export",      # 出口
    "import",      # 进口
    "foreign_reserve",  # 外汇储备
    "m2",          # 广义货币供应量
    "存款基准利率",   # 存款基准利率
    "贷款基准利率",   # 贷款基准利率
    "存款准备金率",   # 存款准备金率
})

# =============================================================================
# 数值范围限制
# =============================================================================

# 股票代码长度
STOCK_CODE_LENGTH: int = 6

# count参数最大值
MAX_COUNT: int = 10000

# 换手率范围 [0, 100]
TURNOVER_RATE_MIN: float = 0.0
TURNOVER_RATE_MAX: float = 100.0

# 收益率范围 [0, 100] (国债收益率不可能为负或大于100%)
YIELD_MIN: float = 0.0
YIELD_MAX: float = 100.0

# 持股比例范围 [0, 1]
HOLD_RATIO_MIN: float = 0.0
HOLD_RATIO_MAX: float = 1.0

# =============================================================================
# 默认值
# =============================================================================

DEFAULT_ADJUST: str = "qfq"
"""复权类型默认值"""

DEFAULT_MINUTE_FREQ: str = "5min"
"""分钟频率默认值"""

DEFAULT_INDUSTRY_LEVEL: str = "sw_l1"
"""行业级别默认值"""

DEFAULT_REPORT_PERIOD: str = "quarterly"
"""报告周期默认值"""
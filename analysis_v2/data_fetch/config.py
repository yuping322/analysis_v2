"""数据采集配置 — 控制 Fetcher 行为"""
from __future__ import annotations


from ..core.config import (
    INDICES,
    DEFAULT_ADJUST_TYPE,
    TRADING_DAYS_PER_YEAR,
    CACHE_DIR,
)

# 默认存储路径
DEFAULT_BASE_DIR = str(CACHE_DIR / "market_data")

# 默认标的（备选，正常通过外部参数传入）
DEFAULT_SYMBOLS = ["002001.SZ", "002415.SZ", "002594.SZ"]

# 复权类型
DEFAULT_ADJUST = DEFAULT_ADJUST_TYPE  # "qfq"
ADJUST_TYPES = ("qfq", "hfq", "none")

# 普通 fetch 最大并行线程数
FETCH_MAX_WORKERS = 8

# 全量回填最大并行线程数（少开点防压垮源）
BACKFILL_MAX_WORKERS = 4

# 全量回填默认年数
BACKFILL_YEARS = 5

# 缺乏 start_date 时每日模式的默认 count
DEFAULT_COUNT_FALLBACK = 400

# 交易日数基准（用于 range → count 估算）
FETCH_TRADING_DAYS_PER_YEAR = 250

# 行业级别
INDUSTRY_LEVEL = "sw_l1"

# 指数估值额外指数代码
INDEX_VALUATION_CODES = INDICES + ["000688.SH", "000852.SH"]

# 核心数据源表（失败时视为整体失败）
CORE_TABLES = frozenset({"stock_daily", "stock_valuation", "index_daily"})

# 财务数据回溯年限（用于够8年rolling窗口的因子）
FINANCIAL_LOOKBACK_YEARS = 10

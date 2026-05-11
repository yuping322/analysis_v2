"""核心配置 - 全局共享的基础配置

只保留被多处引用的基础配置。
各业务模块（factor_compute, data_download, signals, risk, factors）的参数在各自模块中管理。

配置分类:
- 路径与存储: 项目路径、缓存目录
- 交易日历: 年/月/季交易日数
- 指数与标的: 默认指数、默认股票、指数映射
- 数据源: 默认数据源、复权类型、行业分类级别

环境变量自动注入:
    所有配置项自动从环境变量读取，前缀为 ANALYSIS_
    例如: ANALYSIS_DATA_CACHE_MAX_ITEMS=500
         ANALYSIS_LOG_LEVEL=DEBUG
         ANALYSIS_DUCKDB_THREADS=8
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

ENV_PREFIX = "ANALYSIS_"


def get_env(name: str, default: Any) -> Any:
    """从环境变量读取配置，自动添加前缀"""
    return os.getenv(f"{ENV_PREFIX}{name}", default)


# =====================================================================
# 0. 环境配置
# =====================================================================

ENV = get_env("ENV", "prod")
IS_DEV = ENV == "dev"
IS_PROD = ENV == "prod"

# requests 库信任环境变量（代理设置）
# 设置为 false 可绕过系统代理
TRUST_ENV = get_env("TRUST_ENV", "true").lower() == "true"

if not TRUST_ENV:
    for _key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(_key, None)

# =====================================================================
# 1. 路径与存储
# =====================================================================

CACHE_DIR = PROJECT_ROOT / "data_cache"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"
MARKET_DATA_DIR = CACHE_DIR / "market_data"

# 日志目录
LOG_DIR = PROJECT_ROOT / "logs"

# 临时文件目录
TEMP_DIR = PROJECT_ROOT / "tmp"

# 通用输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"
EVALUATION_DIR = PROJECT_ROOT / "evaluation_results"

# 全量股票列表
ALL_SYMBOLS_FILE = PROJECT_ROOT / "analysis_v2" / "core" / "all_symbols.txt"

# =====================================================================
# 2. 交易日历
# =====================================================================

TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_QUARTER = 63

# 时区设置（中国A股市场）
TIMEZONE = "Asia/Shanghai"

# =====================================================================
# 3. 指数与标的
# =====================================================================

# 默认基准指数（沪深300）
DEFAULT_BENCHMARK_INDEX = "000300.SH"

# 主要指数列表
INDICES = [
    "000300.SH",  # 沪深300
    "000016.SH",  # 上证50
    "000905.SH",  # 中证500
    "000852.SH",  # 中证1000
    "399006.SZ",  # 创业板指
    "000001.SH",  # 上证指数
    "399001.SZ",  # 深证成指
    "000688.SH",  # 科创50
    "399673.SZ",  # 创业板50
]

# 指数代码映射（universe -> index code）
INDEX_MAP = {
    "hs300": "000300.SH",
    "csi500": "000905.SH",
    "csi1000": "000852.SH",
    "zz800": "000906.SH",
    "zzqz": "000985.SH",
    "sz50": "000016.SH",
    "cybz": "399006.SZ",
    "kc50": "000688.SH",
    "cyb50": "399673.SZ",
    "szcz": "399001.SZ",
    "szzs": "000001.SH",
}

# 指数中文名称映射（用于 stock_index_pe_lg / stock_index_pb_lg 等需要中文名的 API）
INDEX_NAME_MAP = {
    "000001": "上证指数",
    "000016": "上证50",
    "000300": "沪深300",
    "000688": "科创50",
    "000852": "中证1000",
    "000905": "中证500",
    "000906": "中证800",
    "000985": "中证全指",
    "399001": "深证成指",
    "399006": "创业板指",
    "399330": "深证100",
    "399005": "中小100",
    "399673": "创业板50",
    "399812": "中证养老",
    "000009": "上证380",
    "000010": "上证180",
    "000015": "红利指数",
}

# =====================================================================
# 4. 数据源
# =====================================================================

# 默认数据源: "akshare" | "eastmoney" | "baostock" | "tushare" | "efinance" | "jk2bt" | "lixinger" | "joinquant" | "storage" | "auto"
DEFAULT_DATA_SOURCE = get_env("DEFAULT_DATA_SOURCE", "storage")

# 默认复权类型
DEFAULT_ADJUST_TYPE = "qfq"

# 默认行业分类级别
DEFAULT_INDUSTRY_LEVEL = "sw_l1"

# Tushare Pro API Token (仅在 DEFAULT_DATA_SOURCE="tushare" 时需要)
TUSHARE_TOKEN = get_env("TUSHARE_TOKEN", "")

# =====================================================================
# 5. API 配置
# =====================================================================

# API 超时配置（秒）
API_CONNECT_TIMEOUT = int(get_env("API_CONNECT_TIMEOUT", "10"))
API_READ_TIMEOUT = int(get_env("API_READ_TIMEOUT", "30"))
API_REQUEST_TIMEOUT = int(get_env("API_REQUEST_TIMEOUT", "15"))

# API 重试配置
API_RETRY_MAX_ATTEMPTS = int(get_env("API_RETRY_MAX_ATTEMPTS", "3"))
API_RETRY_DELAY = float(get_env("API_RETRY_DELAY", "1.0"))

# API 速率限制（秒）
API_RATE_LIMIT_DELAY = float(get_env("API_RATE_LIMIT_DELAY", "0.1"))

# API 批次大小
API_BATCH_SIZE = int(get_env("API_BATCH_SIZE", "50"))

# =====================================================================
# 6. DuckDB 配置
# =====================================================================

DUCKDB_THREADS = int(get_env("DUCKDB_THREADS", "4"))
DUCKDB_MEMORY = get_env("DUCKDB_MEMORY", "4GB")
DUCKDB_DATABASE_MODE = get_env("DUCKDB_DATABASE_MODE", ":memory:")

# =====================================================================
# 7. 文件锁配置
# =====================================================================

FILE_LOCK_TIMEOUT = float(get_env("FILE_LOCK_TIMEOUT", "30.0"))
MERGE_LOCK_TIMEOUT = float(get_env("MERGE_LOCK_TIMEOUT", "60.0"))

# =====================================================================
# 8. 缓存配置
# =====================================================================

DATA_CACHE_MAX_ITEMS = int(get_env("DATA_CACHE_MAX_ITEMS", "2000"))
DATA_CACHE_TTL_SECONDS = int(get_env("DATA_CACHE_TTL_SECONDS", "7200"))

# =====================================================================
# 9. 日志配置
# =====================================================================

LOG_LEVEL = get_env("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_TO_CONSOLE = True
LOG_TO_FILE = get_env("LOG_TO_FILE", "false").lower() == "true"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5

# =====================================================================
# 10. Feature Flags
# =====================================================================

# Winsorize 是否在 Standardize 之前执行
WINSORIZE_FIRST = True

# Qlib 支持（Python < 3.13）
import sys

QLIB_ENABLED = (
    sys.version_info < (3, 13) and get_env("QLIB_ENABLED", "true").lower() == "true"
)

# =====================================================================
# 11. 商业数据源配置 (jk2bt)
# =====================================================================

JK2BT_API_KEY = get_env("JK2BT_API_KEY", "")
JK2BT_DATA_LICENSE = get_env("JK2BT_DATA_LICENSE", "")

# =====================================================================
# 11b. JoinQuant (聚宽) 数据源配置
# =====================================================================

JOINQUANT_USERNAME = get_env("JOINQUANT_USERNAME", "")
JOINQUANT_PASSWORD = get_env("JOINQUANT_PASSWORD", "")

# =====================================================================
# 11c. 理杏仁数据源配置 (lixinger)
# =====================================================================

LIXINGER_TOKEN = get_env("LIXINGER_TOKEN", "")

# AI-Gen 插件因子输出目录
# 环境变量: ANALYSIS_AI_GEN_DIR
# 默认: PROJECT_ROOT/../lixinger-openapi/output/daily (回退: tests/mock_ai_gen_output)
AI_GEN_OUTPUT_DIR = get_env("AI_GEN_DIR", "")

# =====================================================================
# 11c. Tushare 数据源配置
# =====================================================================

TUSHARE_TOKEN = get_env("TUSHARE_TOKEN", "")

# =====================================================================
# 11d. TickFlow 数据源配置
# =====================================================================

TICKFLOW_API_KEY = get_env("TICKFLOW_API_KEY", "")

# =====================================================================
# 11e. Mootdx (通达信) 数据源配置
# =====================================================================

# 是否启用自动最优服务器探测
MOOTDX_BESTIP = get_env("MOOTDX_BESTIP", "true").lower() == "true"
# 连接超时（秒）
MOOTDX_TIMEOUT = int(get_env("MOOTDX_TIMEOUT", "15"))

# =====================================================================
# 12. Daily Job 配置
# =====================================================================

# 因子计算回溯天数（交易日）
LOOKBACK_DAYS = 300

# 因子计算默认数据量（未指定 count 时的默认值）
DEFAULT_COUNT = 300

# 因子 count fallback（count 未指定或为 0 时使用的较大默认值）
FACTOR_FALLBACK_COUNT = 300

# 单次数据获取最大条数限制
MAX_FETCH_COUNT = 10000

MAX_WORKERS = 4

# =====================================================================
# 13. 默认时间配置（统一管理，避免代码中硬编码日期）
# =====================================================================

# 默认最早回溯日期（YYYY-MM-DD），未指定时间时数据最多追溯到该日
DEFAULT_EARLIEST_DATE = get_env("DEFAULT_EARLIEST_DATE", "2024-01-01")

# 同上，YYYYMMDD 格式（用于 akshare / 东方财富等数据源 API）
DEFAULT_EARLIEST_DATE_YMD = get_env("DEFAULT_EARLIEST_DATE_YMD", "20240101")

# 因子重算默认起始日期
DEFAULT_RECOMPUTE_START = get_env("DEFAULT_RECOMPUTE_START", "2022-06-01")

# 因子重算默认结束日期
DEFAULT_RECOMPUTE_END = get_env("DEFAULT_RECOMPUTE_END", "2026-05-04")

# 默认回测结束日期
DEFAULT_BACKTEST_END = get_env("DEFAULT_BACKTEST_END", "2025-12-31")

# 默认因子池/研究评估起止日期
DEFAULT_POOL_START = get_env("DEFAULT_POOL_START", "2025-05-01")
DEFAULT_POOL_END = get_env("DEFAULT_POOL_END", "2026-04-30")

# 默认测试股票列表（用于子Agent并行计算）
DEFAULT_TEST_STOCKS = [
    "002001.SZ",
    "002003.SZ",
    "002004.SZ",
    "002006.SZ",
    "002007.SZ",
    "002008.SZ",
    "002009.SZ",
    "002010.SZ",
    "002011.SZ",
    "002012.SZ",
]

# 默认因子校验/审计日期（通常是最近交易日）
DEFAULT_VERIFY_DATE = get_env("DEFAULT_VERIFY_DATE", "2026-04-29")

# 默认回看起始日期（用于 compare/lookback 场景）
DEFAULT_LOOKBACK_DATE = get_env("DEFAULT_LOOKBACK_DATE", "2025-06-01")

# 默认批量回填起止日期
DEFAULT_BATCH_BACKFILL_START = get_env("DEFAULT_BATCH_BACKFILL_START", "2026-02-08")
DEFAULT_BATCH_BACKFILL_END = get_env("DEFAULT_BATCH_BACKFILL_END", "2026-05-08")

# 基金持仓默认年份
DEFAULT_FUND_PORTFOLIO_YEAR = get_env("DEFAULT_FUND_PORTFOLIO_YEAR", "2024")

# 计算目标日期（如 run_all.py 等入口脚本用到的默认日期）
DEFAULT_COMPUTE_DATE = get_env("DEFAULT_COMPUTE_DATE", "2024-06-03")

# =====================================================================
# 导出列表
# =====================================================================

__all__ = [
    # 环境
    "ENV",
    "IS_DEV",
    "IS_PROD",
    # 路径
    "PROJECT_ROOT",
    "CACHE_DIR",
    "FACTOR_CACHE_DIR",
    "MARKET_DATA_DIR",
    "LOG_DIR",
    "TEMP_DIR",
    "OUTPUT_DIR",
    "EVALUATION_DIR",
    "ALL_SYMBOLS_FILE",
    # 交易日历
    "TRADING_DAYS_PER_YEAR",
    "TRADING_DAYS_PER_MONTH",
    "TRADING_DAYS_PER_QUARTER",
    "TIMEZONE",
    # 指数与标的
    "DEFAULT_BENCHMARK_INDEX",
    "INDICES",
    "INDEX_MAP",
    "INDEX_NAME_MAP",
    # 数据源
    "DEFAULT_DATA_SOURCE",
    "DEFAULT_ADJUST_TYPE",
    "DEFAULT_INDUSTRY_LEVEL",
    "TUSHARE_TOKEN",
    # API 配置
    "API_CONNECT_TIMEOUT",
    "API_READ_TIMEOUT",
    "API_REQUEST_TIMEOUT",
    "API_RETRY_MAX_ATTEMPTS",
    "API_RETRY_DELAY",
    "API_RATE_LIMIT_DELAY",
    "API_BATCH_SIZE",
    # DuckDB
    "DUCKDB_THREADS",
    "DUCKDB_MEMORY",
    "DUCKDB_DATABASE_MODE",
    # 文件锁
    "FILE_LOCK_TIMEOUT",
    "MERGE_LOCK_TIMEOUT",
    # 缓存
    "DATA_CACHE_MAX_ITEMS",
    "DATA_CACHE_TTL_SECONDS",
    # 日志
    "LOG_LEVEL",
    "LOG_FORMAT",
    "LOG_DATE_FORMAT",
    "LOG_TO_CONSOLE",
    "LOG_TO_FILE",
    "LOG_MAX_BYTES",
    "LOG_BACKUP_COUNT",
    # Feature Flags
    "WINSORIZE_FIRST",
    "QLIB_ENABLED",
    # 商业数据源
    "JK2BT_API_KEY",
    "JK2BT_DATA_LICENSE",
    "LIXINGER_TOKEN",
    "AI_GEN_OUTPUT_DIR",
    "TUSHARE_TOKEN",
    "TICKFLOW_API_KEY",
    # Mootdx
    "MOOTDX_BESTIP",
    "MOOTDX_TIMEOUT",
    # Daily Job
    "LOOKBACK_DAYS",
    "DEFAULT_COUNT",
    "FACTOR_FALLBACK_COUNT",
    "MAX_FETCH_COUNT",
    "MAX_WORKERS",
    # 默认时间
    "DEFAULT_EARLIEST_DATE",
    "DEFAULT_EARLIEST_DATE_YMD",
    "DEFAULT_RECOMPUTE_START",
    "DEFAULT_RECOMPUTE_END",
    "DEFAULT_BACKTEST_END",
    "DEFAULT_POOL_START",
    "DEFAULT_POOL_END",
    "DEFAULT_VERIFY_DATE",
    "DEFAULT_LOOKBACK_DATE",
    "DEFAULT_BATCH_BACKFILL_START",
    "DEFAULT_BATCH_BACKFILL_END",
    "DEFAULT_FUND_PORTFOLIO_YEAR",
    "DEFAULT_COMPUTE_DATE",
]

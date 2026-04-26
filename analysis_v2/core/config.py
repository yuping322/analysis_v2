"""核心配置 - 全局共享的基础配置

只保留被多处引用的基础配置。
各业务模块（daily_job, signals, risk, factors）的参数在各自模块中管理。

配置分类:
- 路径与存储: 项目路径、缓存目录
- 交易日历: 年/月/季交易日数
- 指数与标的: 默认指数、默认股票、指数映射
- 数据源: 默认数据源、复权类型、行业分类级别
"""

import os
from pathlib import Path

# =====================================================================
# 0. 环境配置
# =====================================================================

ENV = os.getenv("ENV", "prod")
IS_DEV = ENV == "dev"
IS_PROD = ENV == "prod"

# =====================================================================
# 1. 路径与存储
# =====================================================================

PROJECT_ROOT = Path(__file__).parent.parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
RAW_CACHE_DIR = CACHE_DIR / "raw"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"

# 日志目录
LOG_DIR = PROJECT_ROOT / "logs"

# 临时文件目录
TEMP_DIR = PROJECT_ROOT / "tmp"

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
# 4. 数据源
# =====================================================================

# 默认数据源: "akshare" | "jk2bt"
DEFAULT_DATA_SOURCE = os.getenv("DEFAULT_DATA_SOURCE", "akshare")

# 默认复权类型
DEFAULT_ADJUST_TYPE = "qfq"

# 默认行业分类级别
DEFAULT_INDUSTRY_LEVEL = "sw_l1"

# =====================================================================
# 5. API 配置
# =====================================================================

# API 超时配置（秒）
API_CONNECT_TIMEOUT = int(os.getenv("API_CONNECT_TIMEOUT", "10"))
API_READ_TIMEOUT = int(os.getenv("API_READ_TIMEOUT", "30"))
API_REQUEST_TIMEOUT = int(os.getenv("API_REQUEST_TIMEOUT", "15"))

# API 重试配置
API_RETRY_MAX_ATTEMPTS = int(os.getenv("API_RETRY_MAX_ATTEMPTS", "3"))
API_RETRY_DELAY = float(os.getenv("API_RETRY_DELAY", "1.0"))

# API 速率限制（秒）
API_RATE_LIMIT_DELAY = float(os.getenv("API_RATE_LIMIT_DELAY", "0.1"))

# API 批次大小
API_BATCH_SIZE = int(os.getenv("API_BATCH_SIZE", "50"))

# =====================================================================
# 6. DuckDB 配置
# =====================================================================

DUCKDB_THREADS = int(os.getenv("DUCKDB_THREADS", "4"))
DUCKDB_MEMORY = os.getenv("DUCKDB_MEMORY", "4GB")
DUCKDB_DATABASE_MODE = os.getenv("DUCKDB_DATABASE_MODE", ":memory:")

# =====================================================================
# 7. 文件锁配置
# =====================================================================

FILE_LOCK_TIMEOUT = float(os.getenv("FILE_LOCK_TIMEOUT", "30.0"))
MERGE_LOCK_TIMEOUT = float(os.getenv("MERGE_LOCK_TIMEOUT", "60.0"))

# =====================================================================
# 8. 缓存配置
# =====================================================================

DATA_CACHE_MAX_ITEMS = int(os.getenv("DATA_CACHE_MAX_ITEMS", "2000"))
DATA_CACHE_TTL_SECONDS = int(os.getenv("DATA_CACHE_TTL_SECONDS", "7200"))

# =====================================================================
# 9. 日志配置
# =====================================================================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_TO_CONSOLE = True
LOG_TO_FILE = os.getenv("LOG_TO_FILE", "false").lower() == "true"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUP_COUNT = 5

# =====================================================================
# 10. Feature Flags
# =====================================================================

# 中性化时跳过的因子（这些因子本身已经是行业/市值中性化的）
NEUTRALIZE_SKIP_FACTORS = {"size", "non_linear_size"}

# Winsorize 是否在 Standardize 之前执行
WINSORIZE_FIRST = True

# Qlib 支持（Python < 3.13）
import sys
QLIB_ENABLED = sys.version_info < (3, 13) and os.getenv("QLIB_ENABLED", "true").lower() == "true"

# =====================================================================
# 11. 商业数据源配置 (jk2bt)
# =====================================================================

JK2BT_API_KEY = os.getenv("JK2BT_API_KEY", "")
JK2BT_DATA_LICENSE = os.getenv("JK2BT_DATA_LICENSE", "")
JK2BT_USE_FALLBACK = os.getenv("JK2BT_USE_FALLBACK", "true").lower() == "true"

# =====================================================================
# 12. Daily Job 配置
# =====================================================================

LOOKBACK_DAYS = 250
MAX_WORKERS = 4

# =====================================================================
# 导出列表
# =====================================================================

__all__ = [
    # 环境
    "ENV", "IS_DEV", "IS_PROD",
    # 路径
    "PROJECT_ROOT", "CACHE_DIR", "RAW_CACHE_DIR", "FACTOR_CACHE_DIR",
    "LOG_DIR", "TEMP_DIR",
    # 交易日历
    "TRADING_DAYS_PER_YEAR", "TRADING_DAYS_PER_MONTH", "TRADING_DAYS_PER_QUARTER",
    "TIMEZONE",
    # 指数与标的
    "DEFAULT_BENCHMARK_INDEX", "INDICES", "DEFAULT_SYMBOLS", "INDEX_MAP", "INDEX_NAME_MAP",
    # 数据源
    "DEFAULT_DATA_SOURCE", "DEFAULT_ADJUST_TYPE", "DEFAULT_INDUSTRY_LEVEL",
    # API 配置
    "API_CONNECT_TIMEOUT", "API_READ_TIMEOUT", "API_REQUEST_TIMEOUT",
    "API_RETRY_MAX_ATTEMPTS", "API_RETRY_DELAY",
    "API_RATE_LIMIT_DELAY", "API_BATCH_SIZE",
    # DuckDB
    "DUCKDB_THREADS", "DUCKDB_MEMORY", "DUCKDB_DATABASE_MODE",
    # 文件锁
    "FILE_LOCK_TIMEOUT", "MERGE_LOCK_TIMEOUT",
    # 缓存
    "DATA_CACHE_MAX_ITEMS", "DATA_CACHE_TTL_SECONDS",
    # 日志
    "LOG_LEVEL", "LOG_FORMAT", "LOG_DATE_FORMAT", "LOG_TO_CONSOLE", "LOG_TO_FILE",
    "LOG_MAX_BYTES", "LOG_BACKUP_COUNT",
    # Feature Flags
    "NEUTRALIZE_SKIP_FACTORS", "WINSORIZE_FIRST", "QLIB_ENABLED",
    # 商业数据源
    "JK2BT_API_KEY", "JK2BT_DATA_LICENSE", "JK2BT_USE_FALLBACK",
    # Daily Job
    "LOOKBACK_DAYS", "MAX_WORKERS",
]
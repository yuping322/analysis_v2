# 因子计算系统 V2 重构 — 工作项清单

> 对应设计文档：`REFACTOR_V2_DESIGN.md`  
> 原则：**老代码尽量不动，新建 `factor_compute/` 模块，逐步切换**

---

## 阶段概览

```
P1: 基础设施搭建      (3 项)
P2: store/ 提升       (3 项)
P3: data_fetch/ 构建  (5 项)
P4: factor_compute/ 构建 (7 项)
P5: 数据迁移          (3 项)
P6: 清理 & 文档       (3 项)

总计: 24 项
```

---

## P1: 基础设施搭建

### T1.1 创建 `analysis_v2/store/` 目录

```
analysis_v2/store/
├── __init__.py
├── manager.py
├── parquet.py
├── duckdb.py
└── validator.py
```

**内容**：从 `daily_job/store/` **复制**文件到新路径，更新以下导入：

| 原导入 | 新导入 |
|--------|--------|
| `from .parquet import ...` | `from .parquet import ...` (不变) |
| `from .duckdb import ...` | `from .duckdb import ...` (不变) |
| `from .schemas import ...` | **删除**，改为接受参数 |
| `from ...core.cache.memory import DataCache` | `from ..core.cache.memory import DataCache` |

**核心改动（`manager.py`）**：

```python
# 改动前：硬依赖 schemas
from .schemas import get_table_schema

class StoreManager:
    def __init__(self, base_dir):
        ...
    def write(self, table, data, ...):
        schema_def = get_table_schema(table)  # ← 硬依赖
        ...

# 改动后：接受 registry 参数
class StoreManager:
    def __init__(self, base_dir: str | Path, table_registry=None):
        self._base_dir = Path(base_dir)
        self._table_registry = table_registry  # None 表示需要调用方手动传 metadata
        self._partition = PartitionManager(self._base_dir)
        ...

    def _get_table_meta(self, table):
        """获取表元数据，优先从 registry，否则抛出明确错误"""
        if self._table_registry:
            meta = self._table_registry.get_or_none(table)
            if meta:
                return meta
        raise ValueError(f"Unknown table: {table}. Provide table_registry to StoreManager.")
```

**验证**：`analysis_v2/store/` 可独立 import，不依赖 `daily_job/`

---

### T1.2 创建 `analysis_v2/data_fetch/` 目录骨架

```
analysis_v2/data_fetch/
├── __init__.py
├── schemas/
│   ├── __init__.py
│   ├── base.py
│   ├── daily.py
│   ├── monthly.py
│   ├── quarterly.py
│   ├── event.py
│   └── meta.py
```

所有文件创建为**空骨架**，只包含必要的 import 和 placeholder。

---

### T1.3 创建 `analysis_v2/factor_compute/` 目录骨架

```
analysis_v2/factor_compute/
├── __init__.py
├── runner.py
├── data.py
├── computer.py
├── config.py
├── raw_formatter.py
└── store.py
```

所有文件创建为**空骨架**。

---

## P2: store/ 提升

### T2.1 迁移 `store/manager.py`

**来源**：`daily_job/store/manager.py`  
**目标**：`analysis_v2/store/manager.py`

**改动**：
1. `CACHE_KEY_VERSION = "sv1"` → `"sv2"`
2. 移除 `from .schemas import get_table_schema`
3. `__init__` 增加 `table_registry` 参数
4. 新增 `_get_table_meta()` 方法（见 T1.1）
5. 所有使用 `get_table_schema(table)` 的地方改为 `self._get_table_meta(table)`

**不改**：核心逻辑（write/read/query/invalidate_cache）

---

### T2.2 迁移 `store/parquet.py`, `store/duckdb.py`, `store/validator.py`

**来源**：`daily_job/store/parquet.py`, `duckdb.py`, `validator.py`  
**目标**：`analysis_v2/store/`

**改动**：仅调整导入路径

| 原导入 | 新导入 |
|--------|--------|
| `from .validator import ...` | `from .validator import ...` (不变) |
| `from .schemas import get_table_schema` | 移除，从调用方参数获取 |

`AtomicWriter._validate_and_prepare()` 中 `get_table_schema(table)` 的调用改为接受 `table_schema` 参数。

---

### T2.3 创建 `store/__init__.py` + 添加兼容层

```python
# analysis_v2/store/__init__.py
from .manager import StoreManager
from .parquet import PartitionManager, AtomicWriter
from .duckdb import DuckDBEngine
from .validator import SchemaValidator, SchemaValidationError

__all__ = [
    "StoreManager", "PartitionManager", "AtomicWriter",
    "DuckDBEngine", "SchemaValidator", "SchemaValidationError",
]
```

**同时**在 `daily_job/store/__init__.py` 添加兼容导入（不改原有逻辑，只加兼容）：

```python
# daily_job/store/__init__.py (在原内容基础上追加)
# 兼容：新 store/ 路径
from analysis_v2.store import (  # noqa: F401
    StoreManager as _StoreManager,
    PartitionManager, AtomicWriter, DuckDBEngine,
    SchemaValidator, SchemaValidationError,
)
```

**验证**：
```python
from analysis_v2.store import StoreManager  # 新路径
from analysis_v2.daily_job.store import StoreManager  # 旧路径仍可用
```

---

## P3: data_fetch/ 构建

### T3.1 实现 `data_fetch/schemas/base.py`

**内容**：`CacheTable` dataclass 和 `TableRegistry` 类（从 `daily_job/store/schemas.py` 移入）

**新增字段**：
```python
@dataclass(frozen=True)
class CacheTable:
    name: str
    partition_by: str | None
    ttl_hours: int
    schema: dict[str, str]
    primary_key: list[str]
    aggregation_enabled: bool = True
    compaction_threshold: int = 20
    priority: str = "P0"
    storage_layer: str = "daily"       # daily|monthly|quarterly|meta|snapshot|event
    frequency: str = "daily"           # ★ NEW
```

---

### T3.2 拆分 `schemas.py` → `data_fetch/schemas/{daily,quarterly,event,meta}.py`

**来源**：`daily_job/store/schemas.py`（772 行，45 张表）  
**目标**：按 `storage_layer` 拆分

| 目标文件 | storage_layer | 表数量 | 示例表 |
|----------|---------------|--------|--------|
| `daily.py` | `daily` | ~17 | stock_daily, stock_valuation, index_daily, money_flow, north_money, north_holdings, bond_yield, macro_indicator, margin_trading, limit_data, block_trade, dragon_tiger, dragon_tiger_detail, ah_premium, industry_daily, index_valuation |
| `quarterly.py` | `quarterly` | ~9 | finance_indicators, financial_income, financial_balance, financial_cashflow, shareholder, analyst_forecast, goodwill, top_shareholders, institution_holdings |
| `event.py` | `event` | ~7 | equity_pledge, restricted_release, repurchase, performance_forecast, performance_express, institutional_research, shareholder_changes |
| `meta.py` | `meta` | ~8 | industry, stock_info, trading_calendar, dividend, concept_list, concept_member, name_history, st_history |
| `monthly.py` | `monthly` | 0 | **NEW** placeholder |
| `snapshot.py` | `snapshot` | 1 | index_components |

**每个文件的注册逻辑**：

```python
# daily.py
from .base import CacheTable, TABLES

STOCK_DAILY = CacheTable(
    name="stock_daily",
    partition_by="date",
    ttl_hours=0,
    storage_layer="daily",
    frequency="daily",
    schema={...},
    primary_key=["symbol", "date"],
)

# ... 其余日频表

_DAILY_TABLES = [STOCK_DAILY, STOCK_VALUATION, ...]
for t in _DAILY_TABLES:
    TABLES.register(t)
```

**季度表的 `storage_layer` 改动**：

```python
# quarterly.py — 关键变化：storage_layer 从 "daily" 改为 "quarterly"
FINANCIAL_INCOME = CacheTable(
    name="financial_income",
    partition_by="report_date",
    ttl_hours=2160,
    storage_layer="quarterly",  # ← 从 "daily" 改为 "quarterly"
    frequency="quarterly",
    schema={...},
    primary_key=["symbol", "report_date", "report_type"],
)
```

---

### T3.3 实现 `data_fetch/schemas/__init__.py`

```python
"""表注册中心 — 统一管理所有表定义"""
from .base import CacheTable, TableRegistry

TABLES = TableRegistry()

# 导入各频率模块，触发注册
from . import daily     # noqa: E402
from . import monthly   # noqa: E402
from . import quarterly # noqa: E402
from . import event     # noqa: E402
from . import meta      # noqa: E402
from . import snapshot  # noqa: E402


def get_table_schema(name: str) -> CacheTable | None:
    return TABLES.get_or_none(name)


def list_tables() -> list[str]:
    return sorted(TABLES.list_all().keys())
```

---

### T3.4 迁移 `fetcher.py` 和 `normalizers.py` 到 `data_fetch/`

**来源**：
- `daily_job/data_fetcher.py` → `data_fetch/fetcher.py`
- `daily_job/normalizers.py` → `data_fetch/normalizers.py`

**改动**：
1. 导入路径更新

```python
# 改动前
from .normalizers import DataNormalizer
from .store import StoreManager
from .store.schemas import get_table_schema
from ..data.abstract_data_source import DataSourceContext

# 改动后
from .normalizers import DataNormalizer
from ..store import StoreManager
from .schemas import get_table_schema, TABLES
from ..data_source.abstract import DataSourceContext  # 或 from ..data.abstract_data_source
```

2. `DataFetcher.__init__` 传入 table_registry

```python
class DataFetcher:
    def __init__(self, base_dir="data_cache/market_data"):
        self._manager = StoreManager(base_dir, table_registry=TABLES)
        ...
```

3. `_ALL_TABLES` 从 `schemas/` 动态获取

```python
from .schemas import list_tables
_ALL_TABLES = frozenset(list_tables())
```

---

### T3.5 创建 `data_fetch/cli.py`（CLI 入口）

从 `data_fetcher.py` 的 `main()` 函数移入，作为独立 CLI 入口：

```bash
python -m analysis_v2.data_fetch.cli --date 2026-04-28
python -m analysis_v2.data_fetch.cli --backfill --years 5
python -m analysis_v2.data_fetch.cli --backfill --table stock_daily
```

---

## P4: factor_compute/ 构建

### T4.1 实现 `factor_compute/config.py`

**内容**：从 `daily_job/config.py` 移入因子专用配置

**移入**：
- `POSTPROCESS`
- `FLATTEN_CONFIG`
- `DEFAULT_SYMBOLS`
- `FACTOR_CONFIG`

**移除**（不再需要）：
- `ALL_INDICES_SYMBOLS` 及 `_load_all_indices_symbols()`
- `HS300_SYMBOLS` 及 `_load_hs300_symbols()`
- `ALL_FACTORS` 改为从 `FactorRegistry` 懒加载

```python
"""因子计算模块配置"""
from ..core.config import LOOKBACK_DAYS, INDICES

DEFAULT_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH"]

def _load_all_registered_factors():
    """懒加载注册因子（排除日内因子）"""
    from ..factors import FactorRegistry
    return [f for f in FactorRegistry.list_factors()
            if FactorRegistry._factors.get(f) is not None
            and FactorRegistry._factors[f].category != "intraday"]

ALL_FACTORS = _load_all_registered_factors()

POSTPROCESS = {
    "winsorize": {"enabled": True},
    "standardize": {"enabled": True},
    "rank": {"enabled": False},
}

FLATTEN_CONFIG = {
    "daily": {"enabled": True, "max_lag": 60, "fields": ["close", "open", "high", "low", "volume", "amount"]},
    "valuation": {"enabled": True, "max_lag": 30, "fields": ["pe_ratio", "pb_ratio", "market_cap"]},
    "finance_indicators": {
        "enabled": True, "max_lag": 0,
        "fields": ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset",
                   "current_ratio", "quick_ratio", "asset_turnover", "inventory_turnover", "receivables_turnover"],
    },
    "money_flow": {"enabled": True, "max_lag": 20, "fields": ["net_inflow", "super_large_net_inflow", "large_net_inflow"]},
    "north_holdings": {"enabled": True, "max_lag": 0, "fields": ["hold_shares", "hold_ratio", "hold_amount"]},
    "industry": {"enabled": True, "max_lag": 0, "fields": ["industry", "industry_code"]},
    "shareholder": {"enabled": True, "max_lag": 0, "fields": ["num_shareholders", "num_shareholders_change"]},
    "analyst_forecast": {"enabled": True, "max_lag": 0, "fields": ["eps_mean", "num_analysts"]},
    "financial_income": {"enabled": True, "max_lag": 0, "fields": ["net_profit", "operating_revenue"]},
    "financial_balance": {"enabled": True, "max_lag": 0, "fields": ["total_assets", "total_liabilities"]},
}
```

---

### T4.2 实现 `factor_compute/data.py`

**内容**：StorageDataSource 创建封装

```python
"""因子计算数据读取封装"""
from pathlib import Path
from ..data_source.abstract import DataSourceContext
from ..data_source.storage import StorageDataSource  # 移自 daily_job/data_reader.py

DEFAULT_DATA_DIR = "data_cache/market_data"


def init_data_source(data_dir: str = DEFAULT_DATA_DIR) -> StorageDataSource:
    """初始化 StorageDataSource 并注册到 DataSourceContext

    后续 factors 通过 DataSourceContext.get_data_source()
    即可获取到 StorageDataSource，全部从本地 Parquet 读取。
    """
    market = Path(data_dir)
    if not market.exists():
        raise FileNotFoundError(
            f"Market data directory not found: {data_dir}\n"
            f"请先运行 data_fetch 下载数据。"
        )

    ds = StorageDataSource(data_dir)
    DataSourceContext.set_data_source(ds)
    return ds
```

---

### T4.3 实现 `factor_compute/computer.py`

**来源**：`daily_job/factor_computer.py`

**改动**：
1. 导入路径调整

```python
# 改动前
from ..factors.base import FactorRegistry
from ..factors.preprocess import Preprocessor, neutralize_cross_section
from ..factors.industry import INDUSTRY_FACTORS, NEUTRALIZE_SKIP_FACTORS, SKIP_NEUTRALIZE_FACTORS

# 改动后 (同一层级)
from ..factors.base import FactorRegistry
from ..factors.preprocess import Preprocessor, neutralize_cross_section
from ..factors.industry import INDUSTRY_FACTORS, NEUTRALIZE_SKIP_FACTORS, SKIP_NEUTRALIZE_FACTORS
```

2. `__init__` 中 config 导入调整

```python
# 改动前
from .config import ALL_FACTORS, POSTPROCESS

# 改动后
from ..factor_compute.config import ALL_FACTORS, POSTPROCESS
```

3. `_get_industry_data()` 和 `_get_size_data()` — **保持不变**。它们通过 `DataSourceContext.get_data_source()` 获取数据，在 factor_compute 模式下获取到的是 `StorageDataSource`。

4. 其余逻辑完全不变。

---

### T4.4 实现 `factor_compute/raw_formatter.py`

**内容**：`format_raw_data()` 独立出来，从 `data_loader.py` 移出

**核心逻辑**：

```python
"""将原始数据展开为 raw_ 前缀列，附加到因子结果中"""
import pandas as pd
from typing import List
from ..data_source.abstract import DataSourceContext
from .config import FLATTEN_CONFIG


def format_raw_data(date: str, symbols: List[str]) -> pd.DataFrame:
    """遍历 FLATTEN_CONFIG，获取原始数据并展开成列"""
    ds = DataSourceContext.get_data_source()
    rows = []

    for symbol in symbols:
        row = {"date": date, "symbol": symbol}

        # daily
        if FLATTEN_CONFIG.get("daily", {}).get("enabled"):
            _format_daily(row, ds, symbol, date, FLATTEN_CONFIG["daily"])
        # valuation
        if FLATTEN_CONFIG.get("valuation", {}).get("enabled"):
            _format_valuation(row, ds, symbol, date, FLATTEN_CONFIG["valuation"])
        # ... 其余 8 个数据源同理 ...

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _format_daily(row, ds, symbol, date, cfg):
    try:
        daily = ds.get_stock_daily(symbol, end_date=date, count=400, adjust="qfq")
        if not daily.empty:
            for i, (_, series) in enumerate(daily.tail(cfg["max_lag"]).iterrows()):
                for field in cfg["fields"]:
                    if field in series.index:
                        row[f"raw_daily_{field}_lag{i}"] = series[field]
    except Exception:
        pass

# ... _format_valuation, _format_finance_indicators, etc.
```

**关键改动**：
- 不再依赖 `DataLoader`，直接调用 `ds.get_xxx()`
- 所有数据源做 `try/except` 处理（本地无数据时不报错）
- 使用 `FLATTEN_CONFIG` 中的 `fields` 和 `max_lag`

---

### T4.5 实现 `factor_compute/store.py`

```python
"""因子结果存储封装"""
from ..core.config import FACTOR_CACHE_DIR
from ..core.cache import FactorStore


def get_factor_store(cache_dir: str = None) -> FactorStore:
    """获取 FactorStore 实例"""
    return FactorStore(cache_dir or FACTOR_CACHE_DIR)
```

---

### T4.6 实现 `factor_compute/runner.py`（核心）

**这是最重要的新代码**，合并 `run_from_storage.py` + `run_from_storage_factors.py`。

**功能模块**：

```
runner.py
├── _get_symbols_with_data()       # 自动检测：扫描 stock_daily Parquet
├── _get_available_dates()         # 自动检测：获取所有日期
├── compute_factors()              # 单日计算核心
└── main()                         # CLI 入口
    ├── --date → 单日模式
    ├── --start-date / --end-date → 日期范围模式
    └── (无参数) → 自动检测模式
```

**自动检测逻辑**（核心代码）：

```python
import duckdb
from pathlib import Path

def _get_symbols_with_data(data_dir: str, min_days: int) -> List[dict]:
    """从本地 Parquet 扫描有足够数据的股票"""
    base = str(Path(data_dir) / "daily" / "stock_daily")
    con = duckdb.connect()
    query = f"""
        SELECT symbol, MIN(date) as first_date, MAX(date) as last_date,
               COUNT(DISTINCT date) as num_dates
        FROM '{base}/**/*.parquet'
        GROUP BY symbol
        HAVING num_dates >= {min_days}
        ORDER BY num_dates DESC
    """
    rows = con.execute(query).fetchall()
    con.close()
    return [
        {"symbol": r[0], "first_date": r[1], "last_date": r[2], "num_dates": r[3]}
        for r in rows
    ]


def _get_available_dates(data_dir: str, symbols: List[str]) -> List[str]:
    """获取指定股票覆盖的所有日期"""
    base = str(Path(data_dir) / "daily" / "stock_daily")
    con = duckdb.connect()
    sym_list = ", ".join(f"'{s}'" for s in symbols)
    query = f"""
        SELECT DISTINCT date::VARCHAR as date_str
        FROM '{base}/**/*.parquet'
        WHERE symbol IN ({sym_list})
        ORDER BY date_str
    """
    rows = con.execute(query).fetchall()
    con.close()
    return [r[0] for r in rows]
```

**CLI 入口**（完整）：

```python
def main():
    parser = argparse.ArgumentParser(description="离线因子计算")
    parser.add_argument("--date", type=str)
    parser.add_argument("--start-date", type=str)
    parser.add_argument("--end-date", type=str)
    parser.add_argument("--data-dir", type=str, default="data_cache/market_data")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--min-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--symbols", type=str, nargs="*")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("duckdb").setLevel(logging.WARNING)

    # 初始化数据源
    init_data_source(args.data_dir)

    if args.date:
        symbols = args.symbols or DEFAULT_SYMBOLS
        result = compute_factors(args.date, symbols, args.force)
        return 0 if result["status"] in ("success", "already_exists") else 1

    elif args.start_date and args.end_date:
        symbols = args.symbols or DEFAULT_SYMBOLS
        dates = _generate_date_range(args.start_date, args.end_date)
        for date in dates:
            compute_factors(date, symbols, args.force)
        return 0

    else:
        # ── 自动检测模式 ──
        available = _get_symbols_with_data(args.data_dir, args.min_days)
        if not available:
            logger.error("No symbols with >= %d days of data", args.min_days)
            return 1

        symbols = [s["symbol"] for s in available]
        all_dates = _get_available_dates(args.data_dir, symbols)

        for i, date in enumerate(all_dates):
            logger.info("[%d/%d] %s", i + 1, len(all_dates), date)
            compute_factors(date, symbols, args.force)

        return 0
```

---

### T4.7 实现 `factor_compute/__init__.py`

```python
"""离线因子计算模块 — factor_compute

Usage:
    python -m analysis_v2.factor_compute.runner              # 自动检测模式
    python -m analysis_v2.factor_compute.runner --date 2026-04-28  # 单日
"""
from .runner import compute_factors, main
from .computer import FactorComputer, FactorResult
from .data import init_data_source
from .raw_formatter import format_raw_data

__all__ = [
    "compute_factors", "main",
    "FactorComputer", "FactorResult",
    "init_data_source", "format_raw_data",
]
```

---

## P5: 数据迁移

### T5.1 迁移 `data_reader.py` → `data_source/storage.py`

**来源**：`daily_job/data_reader.py`（828 行）  
**目标**：`analysis_v2/data_source/storage.py`

**改动**：
1. 导入路径：

```python
# 改动前
from .store import StoreManager

# 改动后
from ..store import StoreManager
```

2. `__init__` 中传入 table_registry：

```python
# 改动前
def __init__(self, base_dir: str = "data_cache/market_data"):
    self._manager = StoreManager(base_dir)

# 改动后
def __init__(self, base_dir: str = "data_cache/market_data", table_registry=None):
    self._manager = StoreManager(base_dir, table_registry=table_registry)
```

3. 其余逻辑不变。

---

### T5.2 迁移季频表文件（`daily/` → `quarterly/`）

**需要迁移的表**（`storage_layer` 从 `daily` 改为 `quarterly` 的表）：

| 旧路径 | 新路径 |
|--------|--------|
| `market_data/daily/finance_indicators/` | `market_data/quarterly/finance_indicators/` |
| `market_data/daily/financial_income/` | `market_data/quarterly/financial_income/` |
| `market_data/daily/financial_balance/` | `market_data/quarterly/financial_balance/` |
| `market_data/daily/financial_cashflow/` | `market_data/quarterly/financial_cashflow/` |
| `market_data/daily/shareholder/` | `market_data/quarterly/shareholder/` |
| `market_data/daily/analyst_forecast/` | `market_data/quarterly/analyst_forecast/` |
| `market_data/daily/goodwill/` | `market_data/quarterly/goodwill/` |
| `market_data/daily/top_shareholders/` | `market_data/quarterly/top_shareholders/` |
| `market_data/daily/institution_holdings/` | `market_data/quarterly/institution_holdings/` |

**迁移脚本**：

```bash
# 在 analysis_v2 目录下执行
cd data_cache/market_data
mkdir -p quarterly

for table in finance_indicators financial_income financial_balance financial_cashflow \
             shareholder analyst_forecast goodwill top_shareholders institution_holdings; do
    if [ -d "daily/$table" ]; then
        mv "daily/$table" "quarterly/$table"
        echo "Moved: $table"
    fi
done
```

---

### T5.3 新增 `core/config.py` 改动

```python
# 删除
- RAW_CACHE_DIR = CACHE_DIR / "raw"

# 新增（可选）
+ MARKET_DATA_DIR = CACHE_DIR / "market_data"
```

**移除 `__all__` 中的 `"RAW_CACHE_DIR"`**。

---

## P6: 清理 & 文档

### T6.1 添加 `daily_job/` deprecated 标记

在 `daily_job/__init__.py` 顶部添加：

```python
"""
DEPRECATED: 此模块已被 factor_compute/ 取代。

迁移指南：
    from analysis_v2.daily_job.runner import run_daily
    → from analysis_v2.factor_compute.runner import compute_factors

    from analysis_v2.daily_job.data_fetcher import DataFetcher
    → from analysis_v2.data_fetch.fetcher import DataFetcher

    from analysis_v2.daily_job.store import StoreManager
    → from analysis_v2.store import StoreManager

此模块将在后续版本中删除。
"""
import warnings
warnings.warn(
    "daily_job is deprecated, use factor_compute/ instead",
    DeprecationWarning, stacklevel=2,
)
```

---

### T6.2 验证清单

| 验证项 | 方法 |
|--------|------|
| `store/` 独立可用 | `from analysis_v2.store import StoreManager` 不触发 daily_job 导入 |
| `data_fetch/` 可下载 | `python -m analysis_v2.data_fetch.cli --date today` |
| `factor_compute/` 可计算 | `python -m analysis_v2.factor_compute.runner --date ...` |
| 因子结果正确 | 对比 `daily_job/` 和 `factor_compute/` 产出 |
| `daily_job/` 兼容可用 | 旧代码继续正常工作 |
| data_cache 目录结构 | `data_cache/market_data/quarterly/` 存在并有数据 |

---

### T6.3 补充文档

- `factor_compute/README.md` — 使用指南
- `data_fetch/README.md` — 数据下载指南

---

## 依赖关系图（工作项之间）

```
T1.1 (store/骨架)
 ├── T2.1 (manager.py)
 ├── T2.2 (parquet/duckdb/validator)
 └── T2.3 (__init__ + 兼容层)

T1.2 (data_fetch/骨架)
 ├── T3.1 (schemas/base.py)
 ├── T3.2 (拆分 schemas)
 └── T3.3 (schemas/__init__.py)
      ├── T3.4 (fetcher + normalizers)
      └── T3.5 (cli.py)

T1.3 (factor_compute/骨架)
 ├── T4.1 (config.py)
 ├── T4.2 (data.py)
 │    └── 依赖 T5.1 (data_source/storage.py)
 ├── T4.3 (computer.py)
 ├── T4.4 (raw_formatter.py)
 ├── T4.5 (store.py)
 ├── T4.6 (runner.py)  ← 核心
 │    └── 依赖 T4.1 ~ T4.5
 └── T4.7 (__init__.py)

T5.2 (文件迁移)
 └── 依赖 P3 完成（schemas 已更新 storage_layer）

P6 (清理文档)
 └── 依赖 P2~P5 全部完成
```

---

## 总工时估算

| 阶段 | 项数 | 估时 |
|------|------|------|
| P1: 基础设施 | 3 | 0.5h |
| P2: store/ 提升 | 3 | 2h |
| P3: data_fetch/ 构建 | 5 | 4h |
| P4: factor_compute/ 构建 | 7 | 6h |
| P5: 数据迁移 | 3 | 1h |
| P6: 清理文档 | 3 | 0.5h |
| **总计** | **24** | **~14h** |

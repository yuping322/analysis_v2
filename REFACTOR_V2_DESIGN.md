# 因子计算系统 V2 重构设计文档

> 状态：设计阶段，代码未改  
> 目标：创建一个新的 `factor_compute/` 模块替换 `daily_job/`，彻底离线化因子计算

---

## 一、背景 & 目标

### 现状问题

| 问题 | 说明 |
|------|------|
| **数据源不可控** | 网络不稳定、API 变更频繁，实时下载不可靠 |
| **职责混乱** | `data_loader.py` 既预热数据又格式化 raw 字段，还混合了下载和计算逻辑 |
| **存储散乱** | `store/` 放在 `daily_job/` 下，但应是共享层；`data_cachebak*` 散落多处 |
| **入口冗余** | `run_from_storage.py` 和 `run_from_storage_factors.py` 功能重叠 |
| **schemas 单文件** | 45+ 表定义在一个 770 行的 `schemas.py` 中，不易扩展 |
| **无频率分层** | 日频/月频/季频表混在 `storage_layer="daily"` 下 |
| **RAW_CACHE_DIR 空置** | `core/config.py` 定义了但从未使用 |

### 重构目标

1. **因子计算 100% 离线** — 全部从本地 Parquet 读取，零 API 调用
2. **彻底分离因子计算和数据获取** — 两个独立模块，互不依赖
3. **数据获取支持多频率** — `daily/` `monthly/` `quarterly/` 分层存储
4. **统一 data_cache/** — 一个目录包含所有数据，方便整体备份
5. **最小化侵入** — 现有 `daily_job/`、`factors/`、`data/` 尽量不动

---

## 二、总体架构

```
                         data_cache/ (唯一数据根)
                         ┌───────────┬────────────────┐
                         │market_data│    factors     │
                         │/daily     │    /YYYY/      │
                         │/monthly   │    YYYY-MM-DD  │
                         │/quarterly │                │
                         │/meta      │                │
                         │/snapshot  │                │
                         └─────┬─────┴────────┬───────┘
                               │ 读取         │ 写入
                   ┌───────────┘               └──────────────┐
                   │                                         │
   ┌───────────────┴─────────────┐          ┌────────────────┴─────────────┐
   │     factor_compute/         │          │      data_fetch/             │
   │  (离线因子计算模块)           │          │   (离线数据下载模块)           │
   │                             │          │                              │
   │  runner.py   统一入口        │          │  fetcher.py   数据下载器       │
   │  computer.py 因子计算        │          │  normalizers.py 标准化        │
   │  config.py   因子配置        │          │  cli.py       CLI入口         │
   │  data.py     数据读取        │          │  schemas/     表定义          │
   │  store.py    结果存储        │          │    daily.py                  │
   │  raw_formatter.py 原始字段   │          │    monthly.py   NEW          │
   │                             │          │    quarterly.py              │
   │  依赖: store/, core/,        │          │    meta.py                   │
   │        factors/, data_source/│          │                              │
   │                             │          │  依赖: store/, core/,         │
   │  set_data_source(            │          │        data_source/          │
   │    StorageDataSource())      │          │                              │
   └──────────────┬──────────────┘          └──────────────┬───────────────┘
                  │                                        │
                  │  共享依赖                               │ 调用 Router
                  │                                        │
      ┌───────────┴────────────────────┐    ┌──────────────┴──────────────┐
      │         store/                 │    │       data_source/          │
      │     (共享存储层)                 │    │    (数据源适配 + 桥接)        │
      │                                │    │                              │
      │  manager.py   StoreManager     │    │  abstract.py   AbstractDS    │
      │  parquet.py   AtomicWriter     │    │  router.py     AutoDS(Router)│
      │  duckdb.py    DuckDBEngine     │    │  storage.py    StorageDS     │
      │  validator.py SchemaValidator  │    │                              │
      │                                │    │  StorageDS 实现 AbstractDS,  │
      │  接收 table_registry 作为参数    │    │  底层通过 store/ 读 Parquet    │
      └────────────────────────────────┘    └──────────────────────────────┘
```

**关键规则**：
- `factor_compute/` 和 `data_fetch/` **互不 import**
- `store/` 是纯存储层，不 import `factor_compute/` 也不 import `data_fetch/`
- `data_source/storage.py` 是桥接层：用 `store/` 实现 `AbstractDataSource`
- factors 通过 `DataSourceContext.get_data_source()` → `StorageDataSource` 获取数据，完全不感知数据来源

---

## 三、模块设计

### 3.1 store/ — 共享存储层

**位置**：从 `daily_job/store/` 提升到 `analysis_v2/store/`

**职责**：提供通用的 Parquet 读/写能力，不关心表定义语义

**关键改动**：

```python
# store/manager.py
class StoreManager:
    def __init__(self, base_dir: str | Path,
                 table_registry: TableRegistry | None = None):
        """
        Args:
            base_dir: 数据存储根目录
            table_registry: 表注册表，提供 table_name → CacheTable 映射
                           如果为 None，则只能通过 metadata 参数手动指定
        """
        self._base_dir = Path(base_dir)
        self._registry = table_registry

    def read(self, table, *, metadata=None, **kwargs) -> pd.DataFrame:
        """metadata 参数允许调用方显式指定表配置，不依赖注册表"""
        ...

    def write(self, table, data, *, metadata=None, **kwargs) -> Path:
        ...
```

**设计原则**：`StoreManager` 接受 `table_registry` 作为构造函数参数，由调用方注入。`store/` 自身不持有表定义，只提供存储能力。

**文件清单**：

| 文件 | 说明 |
|------|------|
| `store/__init__.py` | 导出 StoreManager, PartitionManager, AtomicWriter, DuckDBEngine, SchemaValidator |
| `store/manager.py` | StoreManager |
| `store/parquet.py` | PartitionManager, AtomicWriter |
| `store/duckdb.py` | DuckDBEngine |
| `store/validator.py` | SchemaValidator, SchemaValidationError |

---

### 3.2 data_fetch/ — 离线数据下载模块

**位置**：`analysis_v2/data_fetch/`（新建）

**职责**：
- 定义所有表的 schema（`schemas/`）
- 通过 Router 下载数据并持久化到 `data_cache/market_data/`
- 支持日更新 (`--date`) 和历史回填 (`--backfill`)

**文件清单**：

| 文件 | 说明 |
|------|------|
| `data_fetch/__init__.py` | 导出 DataFetcher, DataNormalizer |
| `data_fetch/fetcher.py` | DataFetcher（从 `daily_job/data_fetcher.py` 移入） |
| `data_fetch/normalizers.py` | DataNormalizer（从 `daily_job/normalizers.py` 移入） |
| `data_fetch/cli.py` | CLI 入口（`python -m analysis_v2.data_fetch.cli --date ...`） |
| `data_fetch/schemas/__init__.py` | TableRegistry 单例 + `get_table_schema()` |
| `data_fetch/schemas/base.py` | `CacheTable` dataclass 定义 |
| `data_fetch/schemas/daily.py` | 日频表：`stock_daily`, `stock_valuation`, `index_daily`, `money_flow`, `north_money`, `north_holdings`, `bond_yield`, `macro_indicator`, `margin_trading`, `limit_data`, `block_trade`, `dragon_tiger`, `dragon_tiger_detail`, `ah_premium`, `industry_daily`, `index_valuation` |
| `data_fetch/schemas/monthly.py` | 月频表：**NEW** 后续新增 |
| `data_fetch/schemas/quarterly.py` | 季频表：`finance_indicators`, `financial_income`, `financial_balance`, `financial_cashflow`, `shareholder`, `analyst_forecast`, `goodwill`, `top_shareholders`, `institution_holdings` |
| `data_fetch/schemas/meta.py` | 无分区表：`industry`, `stock_info`, `trading_calendar`, `dividend`, `concept_list`, `concept_member`, `name_history`, `st_history` |
| `data_fetch/schemas/event.py` | 事件表：`equity_pledge`, `restricted_release`, `repurchase`, `performance_forecast`, `performance_express`, `institutional_research`, `shareholder_changes` |

**`CacheTable` 新增字段**：

```python
@dataclass(frozen=True)
class CacheTable:
    name: str
    partition_by: str | None             # 分区键
    ttl_hours: int                       # 缓存时效
    schema: dict[str, str]               # 列定义 {col: type}
    primary_key: list[str]               # 主键
    aggregation_enabled: bool = True     # 是否启用聚合
    compaction_threshold: int = 20       # 压缩阈值
    priority: str = "P0"                 # 下载优先级
    storage_layer: str = "daily"         # 存储子目录: daily|monthly|quarterly|meta|snapshot|event
    frequency: str = "daily"             # ★ NEW: 数据频率: daily|monthly|quarterly|none
```

**`storage_layer` 与目录映射**：

| storage_layer | 目录 | partition_by | 示例表 |
|---------------|------|-------------|--------|
| `daily` | `market_data/daily/` | `date` | stock_daily, index_daily, money_flow |
| `monthly` | `market_data/monthly/` | `report_date` | 月频财务、月频宏观（NEW） |
| `quarterly` | `market_data/quarterly/` | `report_date` | financial_income, finance_indicators 等 |
| `meta` | `market_data/meta/` | `None` | industry, stock_info |
| `snapshot` | `market_data/snapshot/` | `date` | index_components |
| `event` | `market_data/event/` | `date` | dragon_tiger, limit_data, block_trade |

---

### 3.3 factor_compute/ — 离线因子计算模块

**位置**：`analysis_v2/factor_compute/`（新建）

**职责**：
- 从本地 `data_cache/market_data/` 读取数据
- 批量计算因子（通过 `FactorRegistry`）
- 后处理（winsorize → neutralize → standardize）
- 附加 raw_ 前缀的原始数据字段
- 存储结果到 `data_cache/factors/`

**文件清单**：

| 文件 | 说明 | 来源 |
|------|------|------|
| `factor_compute/__init__.py` | 模块导出 | **新建** |
| `factor_compute/runner.py` | **统一入口**（合并 `run_from_storage.py` + `run_from_storage_factors.py`）| **新建** |
| `factor_compute/data.py` | 封装 StorageDataSource 的创建和配置 | **新建** |
| `factor_compute/computer.py` | FactorComputer（从 `daily_job/factor_computer.py` 移入，几乎不变） | 迁移 |
| `factor_compute/config.py` | 因子专用配置（从 `daily_job/config.py` 移入因子相关部分） | 迁移 |
| `factor_compute/raw_formatter.py` | `format_raw_data()` 重写 | **新建** |
| `factor_compute/store.py` | FactorStore 封装（因子结果写入） | **新建** |

#### 3.3.1 runner.py — 统一入口设计

```python
"""
离线因子计算入口

Usage:
    # 自动检测模式（默认）：扫描 data_cache 中有数据的股票和日期，自动批量计算
    python -m analysis_v2.factor_compute.runner

    # 单日模式
    python -m analysis_v2.factor_compute.runner --date 2026-04-28

    # 日期范围模式
    python -m analysis_v2.factor_compute.runner --start-date 2026-04-01 --end-date 2026-04-28

    # 自定义
    python -m analysis_v2.factor_compute.runner --date 2026-04-28 --data-dir /path/to/data_cache/market_data --force
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

from ..core.config import FACTOR_CACHE_DIR, LOOKBACK_DAYS
from ..core.cache import FactorStore
from ..data_source.abstract import DataSourceContext
from ..data_source.storage import StorageDataSource
from .computer import FactorComputer
from .config import DEFAULT_SYMBOLS, POSTPROCESS
from .raw_formatter import format_raw_data

logger = logging.getLogger(__name__)

# ─── 自动检测函数 ─────────────────────────────────────────────────

def _get_symbols_with_data(data_dir: str, min_days: int = LOOKBACK_DAYS) -> List[dict]:
    """扫描 data_cache 中有足够数据的股票"""
    ...

def _get_available_dates(data_dir: str, symbols: List[str]) -> List[str]:
    """获取指定股票覆盖的所有日期"""
    ...

# ─── 核心计算函数 ─────────────────────────────────────────────────

def compute_factors(date: str, symbols: List[str], force: bool = False) -> dict:
    """单日因子计算"""
    store = FactorStore(FACTOR_CACHE_DIR)
    
    if store.exists(date, category="factors") and not force:
        meta = store.read_meta(date)
        return {"status": "already_exists", "date": date, "meta": meta}

    computer = FactorComputer()
    result = computer.compute(date, symbols)

    if result.df.empty:
        return {"status": "error", "date": date, "reason": "no_factors"}

    raw_df = format_raw_data(date, symbols)
    factors_df = result.df.merge(raw_df, on=["date", "symbol"], how="left") if not raw_df.empty else result.df

    meta = {
        "symbol_count": factors_df["symbol"].nunique(),
        "factor_count": len([c for c in factors_df.columns if c not in ("date", "symbol") and not c.startswith("raw_")]),
        "raw_data_columns": len([c for c in factors_df.columns if c.startswith("raw_")]),
    }
    store.write(date, factors_df, meta)
    return {"status": "success", "date": date, "meta": meta}

# ─── 入口 ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="离线因子计算")
    parser.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    parser.add_argument("--start-date", type=str, help="开始日期")
    parser.add_argument("--end-date", type=str, help="结束日期")
    parser.add_argument("--data-dir", type=str, default="data_cache/market_data")
    parser.add_argument("--force", action="store_true", help="强制重算")
    parser.add_argument("--min-days", type=int, default=LOOKBACK_DAYS, help="最少数据天数")
    parser.add_argument("--symbols", type=str, nargs="*", help="指定股票")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 设置数据源 → StorageDataSource
    DataSourceContext.set_data_source(StorageDataSource(args.data_dir))

    if args.date:
        # ── 单日模式 ──
        symbols = args.symbols or DEFAULT_SYMBOLS
        result = compute_factors(args.date, symbols, force=args.force)
        logger.info("Result: %s", result)
        return 0 if result["status"] == "success" or result["status"] == "already_exists" else 1

    elif args.start_date and args.end_date:
        # ── 日期范围模式 ──
        symbols = args.symbols or DEFAULT_SYMBOLS
        # 生成日期列表（跳过周末和非交易日），逐日计算
        ...
        return 0

    else:
        # ── 自动检测模式 ──
        available = _get_symbols_with_data(args.data_dir, min_days=args.min_days)
        if not available:
            logger.error("No symbols found with sufficient data")
            return 1

        symbols = [s["symbol"] for s in available]
        all_dates = _get_available_dates(args.data_dir, symbols)

        success = 0
        skipped = 0
        for date in all_dates:
            result = compute_factors(date, symbols, force=args.force)
            if result["status"] == "success":
                success += 1
            elif result["status"] == "already_exists":
                skipped += 1

        logger.info("Done: total=%d, success=%d, skipped=%d", len(all_dates), success, skipped)
        return 0


if __name__ == "__main__":
    sys.exit(main())
```

#### 3.3.2 data.py — 数据读取封装

```python
"""因子计算模块的数据读取封装

封装 StorageDataSource 的创建和配置，
为 factor_compute/ 提供统一的数据入口。
"""

from typing import Optional, Dict, List
import pandas as pd
from pathlib import Path

from ..data_source.storage import StorageDataSource
from ..data_source.abstract import DataSourceContext


DEFAULT_DATA_DIR = "data_cache/market_data"


def get_data_source(data_dir: str = DEFAULT_DATA_DIR) -> StorageDataSource:
    """获取或创建 StorageDataSource 实例

    如果 DataSourceContext 中已经有了 StorageDataSource，直接返回。
    否则创建新的并注册。
    """
    try:
        ds = DataSourceContext.get_data_source()
        if isinstance(ds, StorageDataSource):
            return ds
    except RuntimeError:
        pass

    ds = StorageDataSource(data_dir)
    DataSourceContext.set_data_source(ds)
    return ds


def has_data(data_dir: str = DEFAULT_DATA_DIR) -> bool:
    """检查 data_cache 中是否有 downloadable 数据"""
    market = Path(data_dir)
    return market.exists() and any(market.iterdir())
```

#### 3.3.3 computer.py — FactorComputer（迁移）

从 `daily_job/factor_computer.py` 移入，改动点：
- 导入路径调整（`from ..factors.base import FactorRegistry` 等）
- `_get_industry_data()` 和 `_get_size_data()` 方法保持不变（已经通过 `DataSourceContext.get_data_source()` 获取数据）
- 其余逻辑不變

#### 3.3.4 config.py — 因子配置（迁移）

从 `daily_job/config.py` 移入因子相关部分：
- `POSTPROCESS`
- `FLATTEN_CONFIG`
- `ALL_FACTORS`（懒加载）
- `DEFAULT_SYMBOLS`
- `FACTOR_CONFIG`

**移除**：
- `ALL_INDICES_SYMBOLS`、`HS300_SYMBOLS`（网络获取逻辑去掉）
- `_load_all_indices_symbols()`、`_load_hs300_symbols()`（改为从本地 index_components 读取）
- `DataLoader` 相关配置（不再需要）

#### 3.3.5 raw_formatter.py — 原始数据格式化

```python
"""将原始数据展开为 raw_ 前缀列，附加到因子结果中

直接调用 ds.get_xxx() 方法，数据来自 StorageDataSource（本地 Parquet）。
"""

import pandas as pd
from typing import List
from ..data_source.abstract import DataSourceContext
from .config import FLATTEN_CONFIG


def format_raw_data(date: str, symbols: List[str]) -> pd.DataFrame:
    """获取原始数据并拉平成列

    遍历 FLATTEN_CONFIG 中 enabled=True 的数据源，
    对每只股票的最新值展开为 raw_{source}_{field}_{lag} 格式的列。

    数据源（来自 FLATTEN_CONFIG）：
        daily, valuation, finance_indicators, money_flow,
        north_holdings, industry, shareholder, analyst_forecast,
        financial_income, financial_balance
    """
    ds = DataSourceContext.get_data_source()
    rows = []

    for symbol in symbols:
        row = {"date": date, "symbol": symbol}

        for source_key, cfg in FLATTEN_CONFIG.items():
            if not cfg.get("enabled", False):
                continue

            try:
                handler = _SOURCE_HANDLERS.get(source_key)
                if handler:
                    handler(row, ds, symbol, date, cfg)
            except Exception:
                pass  # 数据不存在则跳过该字段

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()
```

#### 3.3.6 store.py — 因子结果存储

```python
"""因子结果存储封装"""

from ..core.config import FACTOR_CACHE_DIR
from ..core.cache import FactorStore


def get_factor_store(cache_dir: str = None) -> FactorStore:
    return FactorStore(cache_dir or FACTOR_CACHE_DIR)
```

---

### 3.4 data_source/ — 数据源适配层

**位置**：`analysis_v2/data_source/`（原名 `data/`，重命名）

> 注意：`data/` → `data_source/` 的重命名是一个独立任务。本次重构主要在 `factor_compute/` 中使用 `StorageDataSource`。重命名可以在后续单独执行。

**storage.py 改动**（从 `daily_job/data_reader.py` 迁移）：

```python
"""StorageDataSource - 从本地 Parquet 读取，实现 AbstractDataSource 接口

移自 daily_job/data_reader.py
改动：
- 导入路径：from .store → from ..store
- 其余逻辑不变
"""
from ..store import StoreManager
...
```

---

### 3.5 daily_job/ — 保持不动

整个 `daily_job/` 目录保持原样，不做任何修改。后续由维护者手动删除。

---

## 四、data_cache/ 目录结构

```
data_cache/                            # 唯一数据根目录
│
├── market_data/                       # 原始行情数据 (data_fetch/ 写入)
│   │
│   ├── daily/                         # 日频数据，partition_by="date"
│   │   ├── stock_daily/               # date=YYYY-MM-DD/*.parquet
│   │   ├── stock_valuation/
│   │   ├── index_daily/
│   │   ├── money_flow/
│   │   ├── north_money/
│   │   ├── north_holdings/
│   │   ├── bond_yield/
│   │   ├── macro_indicator/
│   │   ├── margin_trading/
│   │   ├── limit_data/
│   │   ├── block_trade/
│   │   ├── dragon_tiger/
│   │   ├── dragon_tiger_detail/
│   │   ├── ah_premium/
│   │   ├── industry_daily/
│   │   ├── index_valuation/
│   │   └── ...
│   │
│   ├── monthly/                       # ★ NEW：月频数据，partition_by="report_date"
│   │   ├── monthly_financials/        # report_date=YYYY-MM/*.parquet
│   │   └── monthly_macro/
│   │
│   ├── quarterly/                     # 季频数据，partition_by="report_date"
│   │   ├── finance_indicators/        # report_date=YYYY-QQ/*.parquet
│   │   ├── financial_income/
│   │   ├── financial_balance/
│   │   ├── financial_cashflow/
│   │   ├── shareholder/
│   │   ├── analyst_forecast/
│   │   ├── goodwill/
│   │   ├── top_shareholders/
│   │   ├── institution_holdings/
│   │   └── ...
│   │
│   ├── event/                         # 事件数据，partition_by="date"
│   │   ├── equity_pledge/             # announce_date=YYYY-MM-DD/*.parquet
│   │   ├── restricted_release/
│   │   ├── repurchase/
│   │   ├── performance_forecast/
│   │   ├── performance_express/
│   │   ├── institutional_research/
│   │   ├── shareholder_changes/
│   │   └── ...
│   │
│   ├── meta/                          # 无分区元数据表
│   │   ├── industry.parquet
│   │   ├── stock_info.parquet
│   │   ├── trading_calendar.parquet
│   │   ├── dividend.parquet
│   │   ├── concept_list.parquet
│   │   ├── concept_member.parquet
│   │   ├── name_history.parquet
│   │   └── st_history.parquet
│   │
│   └── snapshot/                      # 快照类表
│       └── index_components/
│
└── factors/                           # 因子计算结果 (factor_compute/ 写入)
    ├── 2020/
    │   └── 2020-12-17/
    │       ├── factors.parquet
    │       └── _meta.json
    ├── 2021/
    │   └── ...
    └── 2026/
        └── 2026-04-28/
            ├── factors.parquet
            └── _meta.json
```

**清理项**（由维护者手动执行）：

| 目录/文件 | 说明 |
|-----------|------|
| `data_cache/raw/` | 删除（从未使用） |
| `data/raw_lake/` | 删除（不再使用） |
| `data_cache8/` | 删除（备份） |
| `data_cachebak1/` ~ `data_cachebak10/` | 删除（备份） |

---

## 五、数据流图

### 5.1 离线下载流程（data_fetch/）

```
data_fetch/cli.py
  │
  └── DataFetcher(base_dir="data_cache/market_data")
        │
        ├── .fetch_daily(date, symbols)       # 增量日更新
        │     ├── ds.get_stock_daily(...)      # 通过 Router → API
        │     ├── ds.get_valuation(...)
        │     ├── ... (40+ 数据源)
        │     └── normalize() → _upsert_write()
        │           └── StoreManager.write()
        │                 └── Parquet 文件 (data_cache/market_data/daily/...)
        │
        └── .backfill(symbols, years, tables)  # 历史回填
              └── 同上
```

### 5.2 因子计算流程（factor_compute/）

```
factor_compute/runner.py
  │
  ├── DataSourceContext.set_data_source(StorageDataSource("data_cache/market_data"))
  │
  ├── [自动检测模式]
  │     ├── _get_symbols_with_data()    # DuckDB 扫描 stock_daily Parquet
  │     │     └── 返回有 >= LOOKBACK_DAYS 天数据的股票列表
  │     └── _get_available_dates()      # DuckDB 扫描所有日期
  │           └── 返回所有有数据的日期列表
  │
  ├── [手动模式]
  │     └── 直接使用 --date 或 --start-date/--end-date
  │
  └── compute_factors(date, symbols)
        │
        ├── FactorStore.exists(date) ? → 跳过
        │
        ├── FactorComputer.compute(date, symbols)
        │     ├── FactorRegistry.compute_factors_batch()
        │     │     └── 各因子调用 self.data_source.get_stock_daily() 等
        │     │           └── StorageDataSource → StoreManager → Parquet
        │     │
        │     └── _apply_postprocess()
        │           ├── _winsorize_cs()
        │           ├── _neutralize_cs()         # → get_industry_classification() / get_valuation()
        │           └── _standardize_cs()
        │
        ├── format_raw_data(date, symbols)       # 附加 raw_ 前缀列
        │
        └── FactorStore.write(date, factors_df, meta)
              └── Parquet 文件 (data_cache/factors/YYYY/YYYY-MM-DD/)
```

---

## 六、配置变更

### 6.1 core/config.py 变更

```diff
- RAW_CACHE_DIR = CACHE_DIR / "raw"        # 删除：从未使用
+ # RAW_CACHE_DIR 已移除，不再需要

# 不变：
CACHE_DIR = PROJECT_ROOT / "data_cache"
FACTOR_CACHE_DIR = CACHE_DIR / "factors"

# 新增（可选）：默认数据目录
+ MARKET_DATA_DIR = CACHE_DIR / "market_data"  # 新增：市场数据根目录
```

### 6.2 factor_compute/config.py 新增

```python
"""因子计算模块配置

从 daily_job/config.py 移入因子相关配置。
去除 DataLoader 相关、网络获取相关。
"""
from ..core.config import INDICES, LOOKBACK_DAYS

# 默认股票列表（用于未从本地检测到股票时的 fallback）
DEFAULT_SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH"]

# 后处理配置
POSTPROCESS = {
    "winsorize": {"enabled": True},
    "standardize": {"enabled": True},
    "rank": {"enabled": False},
}

# 原始数据展开配置（format_raw_data 使用）
FLATTEN_CONFIG = {
    "daily": {"enabled": True, "max_lag": 60, "fields": ["close", "open", "high", "low", "volume", "amount"]},
    "valuation": {"enabled": True, "max_lag": 30, "fields": ["pe_ratio", "pb_ratio", "market_cap"]},
    "finance_indicators": {"enabled": True, "max_lag": 0, "fields": ["roe", "roa", ...]},
    "money_flow": {"enabled": True, "max_lag": 20, "fields": ["net_inflow", ...]},
    "north_holdings": {"enabled": True, "max_lag": 0, "fields": ["hold_shares", "hold_ratio", "hold_amount"]},
    "industry": {"enabled": True, "max_lag": 0, "fields": ["industry", "industry_code"]},
    "shareholder": {"enabled": True, "max_lag": 0, "fields": ["num_shareholders", "num_shareholders_change"]},
    "analyst_forecast": {"enabled": True, "max_lag": 0, "fields": ["eps_mean", "num_analysts"]},
    "financial_income": {"enabled": True, "max_lag": 0, "fields": ["net_profit", "operating_revenue"]},
    "financial_balance": {"enabled": True, "max_lag": 0, "fields": ["total_assets", "total_liabilities"]},
}
```

---

## 七、关键设计决策

### 7.1 为什么不定义 FactorDataProvider 抽象？

Factors 已通过 `DataSourceContext.get_data_source()` 完全解耦。在 `runner.py` 中只需 `set_data_source(StorageDataSource(...))` 即可。新增抽象层会增加不必要的复杂度。

`StorageDataSource` 已实现 `AbstractDataSource`（56 个方法），涵盖所有 factors 需要的 14 个方法。保持现状即可。

### 7.2 为什么不修改 daily_job/？

- 避免影响现有运行中的流程和测试
- `factor_compute/` 是新模块，旧模块保留作为参考和回退
- 后续手动删除 daily_job/ 时一并清理

### 7.3 StoreManager 如何解耦 schemas？

`StoreManager` 构造函数接受 `table_registry` 参数：

```python
# data_fetch/fetcher.py
from .schemas import TABLES
store = StoreManager(base_dir, table_registry=TABLES)

# factor_compute/data.py  
from ..data_fetch.schemas import TABLES  # 或只用 minimal registry
store = StoreManager(base_dir, table_registry=TABLES)
```

`store/` 包本身不依赖任何上层模块。

### 7.4 schemas 放在 data_fetch/ 还是 store/？

放在 `data_fetch/schemas/`。原因：
- Schema 定义的是"要下载什么"，属于数据获取的职责
- `store/` 是通用存储层，不绑定具体业务表
- `factor_compute/` 通过 `StoreManager` 使用，不需要了解 schema 语义

### 7.5 format_raw_data() 保留还是删除？

**保留**。原始数据字段（如 `raw_daily_close_lag0`）可以当作因子使用，是因子结果的重要组成部分。

---

## 八、风险与注意事项

| 风险 | 缓解措施 |
|------|---------|
| `store/` 提升后导入路径变化 | `daily_job/store/__init__.py` 添加兼容重导出 |
| 季频表物理迁移后旧路径失效 | 提供迁移脚本，先验证再执行 |
| `factor_compute/` 与 `daily_job/` 并存造成混淆 | 明确标注 `daily_job/` 为 deprecated |
| 测试文件大量引用 `daily_job` | 后续统一更新或在新模块中写新测试 |
| `data/` 目录重命名为 `data_source/` 影响面大 | 暂不改名，后续单独处理 |

---

## 九、依赖关系图

```
                    ┌──────────┐
                    │  core/   │  (基础配置、缓存工具)
                    └────┬─────┘
                         │
          ┌──────────────┼──────────────┐
          │              │              │
    ┌─────┴─────┐  ┌────┴─────┐  ┌─────┴──────────┐
    │  store/   │  │ factors/ │  │  data_source/   │
    │(共享存储层)│  │ (因子实现)│  │ (数据源适配)     │
    └─────┬─────┘  └──────────┘  └─────┬───────────┘
          │                            │
    ┌─────┴────────────────────────────┴─────┐
    │                                         │
┌───┴──────────┐                    ┌────────┴───────┐
│factor_compute/│                   │  data_fetch/   │
│ 离线因子计算   │                   │  离线数据下载    │
│               │                   │                │
│ 依赖:         │                   │ 依赖:           │
│  store/       │                   │  store/         │
│  core/        │                   │  core/          │
│  factors/     │                   │  data_source/   │
│  data_source/ │                   │                │
│               │                   │ factor_compute/ │
│ 不依赖:       │                   │ 和 data_fetch/  │
│  data_fetch/  │                   │  互不依赖        │
└───────────────┘                   └────────────────┘
```

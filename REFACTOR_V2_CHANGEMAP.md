# 因子计算系统 V2 重构 — 代码改动地图

> 对应设计文档：`REFACTOR_V2_DESIGN.md`  
> 对应任务清单：`REFACTOR_V2_TASKS.md`  
> 本文档：**逐文件列出所有需要改动的代码，精确到行**

---

## 目录

```
一、新建文件（18 个）
二、移动 + 修改文件（7 个）
三、原地修改文件（3 个）
四、删除文件/目录（1 个）
五、外部文件兼容（3 个，后续处理）
六、因子计算模块 factor_compute/ 新建（7 个）
七、改动汇总
```

---

## 一、新建文件（18 个）

### 1.1 `analysis_v2/store/__init__.py`

```python
from .manager import StoreManager
from .parquet import PartitionManager, AtomicWriter
from .duckdb import DuckDBEngine
from .validator import SchemaValidator, SchemaValidationError

__all__ = [
    "StoreManager", "PartitionManager", "AtomicWriter",
    "DuckDBEngine", "SchemaValidator", "SchemaValidationError",
]
```

### 1.2 `analysis_v2/data_fetch/__init__.py`

```python
from .fetcher import DataFetcher
from .normalizers import DataNormalizer
from .schemas import TABLES, get_table_schema, list_tables

__all__ = [
    "DataFetcher", "DataNormalizer",
    "TABLES", "get_table_schema", "list_tables",
]
```

### 1.3 `analysis_v2/data_fetch/schemas/__init__.py`

从 `daily_job/store/schemas.py` 提取 `TableRegistry` 类和 `TABLES` 单例。

```python
from .base import CacheTable, TableRegistry

TABLES = TableRegistry()

from . import daily      # noqa: E402, F401
from . import monthly    # noqa: E402, F401
from . import quarterly  # noqa: E402, F401
from . import event      # noqa: E402, F401
from . import meta       # noqa: E402, F401
from . import snapshot   # noqa: E402, F401

def get_table_schema(name: str):
    return TABLES.get_or_none(name)

def list_tables():
    return sorted(TABLES.list_all().keys())
```

### 1.4 ~ 1.10 schemas 子文件

| 文件 | 来源 | 改动 |
|------|------|------|
| `schemas/base.py` | `daily_job/store/schemas.py` 顶部 | 新增 `frequency` 字段到 `CacheTable` |
| `schemas/daily.py` | `daily_job/store/schemas.py` 日频表 | 原样移入，加 `frequency="daily"` |
| `schemas/quarterly.py` | `daily_job/store/schemas.py` 季频表 | **`storage_layer` 从 `"daily"` 改为 `"quarterly"`**，加 `frequency="quarterly"` |
| `schemas/event.py` | `daily_job/store/schemas.py` 事件表 | `storage_layer` 改为 `"event"` |
| `schemas/meta.py` | `daily_job/store/schemas.py` 无分区表 | 原样移入，保持 `storage_layer="meta"` |
| `schemas/monthly.py` | **新建** | 空 placeholder，后续新增 |
| `schemas/snapshot.py` | `daily_job/store/schemas.py` | `INDEX_COMPONENTS`，`storage_layer="snapshot"` |

### 1.11 `analysis_v2/data_fetch/cli.py`

从 `data_fetcher.py` 的 `main()` 函数移出，独立 CLI：

```python
"""数据下载 CLI 入口"""
import argparse, logging, sys, time
from .fetcher import DataFetcher

def main():
    parser = argparse.ArgumentParser(description="离线数据下载")
    parser.add_argument("--date", type=str)
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--table", type=str)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--symbols", type=str, nargs="*")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    # ... 逻辑从 data_fetcher.py 复制
```

---

## 二、移动 + 修改文件（7 个）

### 2.1 `daily_job/store/manager.py` → `analysis_v2/store/manager.py`

| 位置 | 改动 |
|------|------|
| L17 | **删除** `from .schemas import get_table_schema` |
| L19 | `from ...core.cache.memory` → `from ..core.cache.memory` |
| L23 | `def __init__(self, base_dir)` → `def __init__(self, base_dir, table_registry=None)` + `self._table_registry = table_registry` |
| 各处 | 所有 `get_table_schema(table)` → `self._get_table_meta(table)` |
| 新增 | `def _get_table_meta(self, table):` 方法 |

> FileLock 类（L25-105）随文件移过去，不动。

### 2.2 `daily_job/store/parquet.py` → `analysis_v2/store/parquet.py`

| 位置 | 改动 |
|------|------|
| L17 | **删除** `from .schemas import get_table_schema` |
| L188 | 删除 `table_schema = get_table_schema(table)` + fallback 逻辑，改为直接用参数 |

### 2.3 `daily_job/store/duckdb.py` → `analysis_v2/store/duckdb.py`

**无改动**，仅复制。不依赖 schemas。

### 2.4 `daily_job/store/validator.py` → `analysis_v2/store/validator.py`

**无改动**，仅复制。

### 2.5 `daily_job/data_fetcher.py` → `analysis_v2/data_fetch/fetcher.py`

| 原导入 (L33-37) | 新导入 |
|-----------------|--------|
| `from ..data.abstract_data_source import DataSourceContext` | 不变 |
| `from .config import ALL_INDICES_SYMBOLS, INDICES` | → `from ..core.config import INDICES` |
| `from .normalizers import DataNormalizer` | 不变 |
| `from .store import StoreManager` | → `from ..store import StoreManager` |
| `from .store.schemas import TABLES, get_table_schema` | → `from .schemas import TABLES, get_table_schema` |

| 位置 | 改动 |
|------|------|
| L83 | `StoreManager(base_dir)` → `StoreManager(base_dir, table_registry=TABLES)` |
| L36-80 | `_ALL_TABLES = frozenset([...])` → `from .schemas import list_tables; _ALL_TABLES = frozenset(list_tables())` |

其余 900+ 行逻辑不变。

### 2.6 `daily_job/normalizers.py` → `analysis_v2/data_fetch/normalizers.py`

| 原 (L14) | 新 |
|----------|-----|
| `from .store.schemas import get_table_schema` | `from .schemas import get_table_schema` |

其余 76 行不变。

### 2.7 `daily_job/data_reader.py` → `analysis_v2/data_source/storage.py`

| 原 (L27) | 新 |
|----------|-----|
| `from .store import StoreManager` | `from ..store import StoreManager` |

| 位置 | 改动 |
|------|------|
| L50 | `def __init__(self, base_dir)` → `def __init__(self, base_dir, table_registry=None)` |
| L50 | `StoreManager(base_dir)` → `StoreManager(base_dir, table_registry=table_registry)` |

其余 800+ 行不变。

---

## 三、原地修改文件（3 个）

### 3.1 `analysis_v2/daily_job/store/__init__.py`

在原有导出**末尾追加**兼容导入：

```python
# 兼容：支持新路径 analysis_v2/store/
from analysis_v2.store import (  # noqa: E402, F401
    StoreManager as _StoreManager_v2,
    PartitionManager as _PartitionManager_v2,
    AtomicWriter as _AtomicWriter_v2,
    DuckDBEngine as _DuckDBEngine_v2,
    SchemaValidator as _SchemaValidator_v2,
    SchemaValidationError as _SchemaValidationError_v2,
)
```

### 3.2 `analysis_v2/daily_job/__init__.py`

在文件**顶部追加** deprecation 警告：

```python
import warnings
warnings.warn(
    "daily_job is deprecated. Use factor_compute/ for factor computation, "
    "data_fetch/ for data downloading, store/ for storage.",
    DeprecationWarning, stacklevel=2,
)
```

### 3.3 `analysis_v2/core/config.py`

```diff
- RAW_CACHE_DIR = CACHE_DIR / "raw"       # L51，删除

# __all__ 中 L243-244
- "PROJECT_ROOT", "CACHE_DIR", "RAW_CACHE_DIR", "FACTOR_CACHE_DIR",
+ "PROJECT_ROOT", "CACHE_DIR", "FACTOR_CACHE_DIR",
```

---

## 四、删除文件/目录（1 个）

```bash
rm -rf data/raw_lake/
```

原因：用户确认不再使用。

---

## 五、外部文件兼容（后续处理，不在本次范围）

| 文件 | 原导入 | 改为 |
|------|--------|------|
| `scripts/clean_duplicate_parquet_files.py` | `analysis_v2.daily_job.store.parquet` → `PartitionManager` | `analysis_v2.store` → `PartitionManager` |
| `scripts/clean_duplicate_parquet_files.py` | `analysis_v2.daily_job.store.schemas` → `get_table_schema, TABLES` | `analysis_v2.data_fetch.schemas` |
| `run_factors_download.py` | `analysis_v2.daily_job.data_fetcher` → `DataFetcher` | `analysis_v2.data_fetch` → `DataFetcher` |
| 测试文件（~30 个） | 各种 `daily_job.xxx` | `daily_job/__init__.py` 兼容导出 + mock.patch 路径更新 |

---

## 六、factor_compute/ 新建文件（7 个）

| 文件 | 行数(估) | 内容 |
|------|---------|------|
| `factor_compute/__init__.py` | 10 | 模块导出 |
| `factor_compute/runner.py` | ~200 | **核心**：合并入口（自动检测 + 手动） |
| `factor_compute/data.py` | 30 | `init_data_source()` |
| `factor_compute/computer.py` | 370 | 从 `daily_job/factor_computer.py` 复制，只改 config import 路径 |
| `factor_compute/config.py` | 80 | 因子专用配置（FLATTEN_CONFIG, POSTPROCESS, ALL_FACTORS） |
| `factor_compute/raw_formatter.py` | 120 | `format_raw_data()` 从 data_loader.py 提取 |
| `factor_compute/store.py` | 15 | FactorStore 简单封装 |

### 6.1 `factor_compute/computer.py` 改动（仅 1 处）

```diff
# daily_job/factor_computer.py L52
- from .config import ALL_FACTORS, POSTPROCESS

# factor_compute/computer.py
+ from .config import ALL_FACTORS, POSTPROCESS
# 路径实际没变，因为都在 factor_compute/ 下
```

其余 369 行完全不变。

### 6.2 `factor_compute/config.py` — 选择性移入

**移入**（从 `daily_job/config.py`）：

| 内容 | 说明 |
|------|------|
| `ALL_FACTORS` + `_load_all_registered_factors()` | 因子列表懒加载 |
| `POSTPROCESS` | winsorize + standardize 配置 |
| `FLATTEN_CONFIG` | 10 种数据源的 raw_ 字段配置 |
| `DEFAULT_SYMBOLS` | fallback 股票列表 |
| `LOOKBACK_DAYS` | 从 `core/config.py` re-import |

**不移入**（留在 `daily_job/config.py`）：

| 内容 | 原因 |
|------|------|
| `ALL_INDICES_SYMBOLS`, `HS300_SYMBOLS` | 属于数据获取，归 data_fetch/ |
| `_load_all_indices_symbols()` | 同上 |
| `WARM_DATE_CACHES` | DataLoader 相关，不再需要 |

---

## 七、改动汇总

### 按操作类型

| 操作 | 数量 | 文件 |
|------|------|------|
| **新建** | 18 | store/__init__.py, data_fetch/* (3), schemas/* (8), factor_compute/* (7) |
| **移动+改** | 7 | manager.py, parquet.py, duckdb.py, validator.py, fetcher.py, normalizers.py, storage.py |
| **原地改** | 3 | daily_job/store/__init__.py, daily_job/__init__.py, core/config.py |
| **删除** | 1 | data/raw_lake/ |
| **不动** | 全部其余 | factors/, core/cache/, daily_job/其余, data/其余 |

### 核心不变的文件

| 模块 | 原因 |
|------|------|
| `factors/` (全部) | 已通过 DataSourceContext 解耦，不感知底层存储 |
| `core/cache/` (FactorStore, DataCache, FileLock) | 因子结果存储，与 raw data 存储完全独立 |
| `data/abstract_data_source.py` | Router 和数据源适配器，仍被 data_fetch 用于下载 |
| `data/router.py` | 同上 |
| `daily_job/` 其余文件 | 保持兼容，后续手动删除 |

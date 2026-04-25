# 缓存模块整合计划

## 目标
将分散在三处的缓存代码整合到 `core/cache/` 包：
- `data/cache.py` → 内存缓存
- `factors/cache/` → 因子磁盘缓存（多进程+DuckDB）
- `daily_job/cache_store.py` → 因子磁盘缓存（单进程）

---

## 新目录结构

```
core/
├── cache/
│   ├── __init__.py       # 统一导出
│   ├── memory.py         # 内存缓存 (DataCache, cached_fetch, make_cache_key)
│   ├── store.py          # 统一 FactorStore (合并双版本)
│   └── manager.py        # FactorCacheManager
```

---

## 实施步骤

### 1. 创建 `core/cache/memory.py`

**来源**: `data/cache.py` (完整迁移)

```python
"""内存缓存层 - 进程内数据缓存，带 TTL 和容量限制"""
# 内容完全来自 data/cache.py
```

### 2. 创建 `core/cache/store.py`

**来源**: 合并 `factors/cache/store.py` + `daily_job/cache_store.py`

关键合并点：
- 保留 `FileLock` 类（来自 factors 版）
- 保留 `write_temp()` + `merge()` 多进程流程（来自 factors 版）
- 保留简单 `write()` 单进程方法（来自 daily_job 版）
- 统一 `read()` / `read_range()` 方法
- 统一元数据读写

### 3. 创建 `core/cache/manager.py`

**来源**: `factors/cache/manager.py` (修改导入路径)

将 `from .store import FactorStore` 改为 `from .store import FactorStore`

### 4. 创建 `core/cache/__init__.py`

```python
"""统一缓存层"""

from .memory import DataCache, make_cache_key, cached_fetch, get_data_cache
from .store import FactorStore, FileLock
from .manager import FactorCacheManager

__all__ = [
    "DataCache",
    "make_cache_key", 
    "cached_fetch",
    "get_data_cache",
    "FactorStore",
    "FileLock",
    "FactorCacheManager",
]
```

### 5. 更新引用

| 文件 | 旧导入 | 新导入 |
|------|--------|--------|
| `daily_job/runner.py` | `from .cache_store import FactorStore` | `from ..core.cache import FactorStore` |
| `daily_job/__init__.py` | `from .cache_store import FactorStore` | `from ..core.cache import FactorStore` |
| `factors/cache/manager.py` | `from .store import FactorStore` | `from ..core.cache.store import FactorStore` |

### 6. 删除旧文件

- `data/cache.py` 
- `daily_job/cache_store.py`
- `factors/cache/store.py`
- `factors/cache/manager.py`
- `factors/cache/__init__.py` (或保留空包向后兼容)

---

## 验证

1. 运行 `python -c "from analysis_v2.core.cache import FactorStore, DataCache"` 
2. 检查所有导入是否正常工作
3. 运行现有测试用例

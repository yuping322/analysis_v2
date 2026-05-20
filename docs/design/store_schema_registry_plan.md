# Schema 版本管理 — 技术方案

> Status: living

> 对应 alt_data_pipeline `lake/schema_registry.py` → `analysis_v2/store/schema_registry.py`

---

## 1. 为什么需要 Schema 版本管理

当前 `analysis_v2` 的 schema 定义是**静态硬编码**的：

```
daily_job/store/schemas.py  /  data_fetch/schemas/daily.py
  → CacheTable.schema: dict[str, str]   ← 写死在文件里
```

表结构变了就直接改代码，**没有版本追踪**。实际会出这些问题：

| 场景 | 问题 |
|------|------|
| A 股新增交易规则 → `stock_daily` 加字段（如 `pre_close`, `amplitude`） | 旧分区没这列，新分区有，无版本记录 |
| `finance_indicators` 财报字段调整 | 2023年的分区 schema 和 2025年的对不上 |
| 多个开发者同时改 schema | 不知道谁改了啥，什么时候改的 |
| 回测时查历史分区 | `read_parquet()` union_by_name 能容错，但查询变慢 |

**现在已经在用的兜底机制**（`duckdb.py` 的 `union_by_name=true` 重试）只是运行时容错，不是治理。

---

## 2. 设计目标

1. **轻量** — 不需要改现有写入/读取核心路径，只加追踪层
2. **兼容** — 现有的 `union_by_name` 容错保留不动
3. **渐进** — 不要求历史数据迁移，从开始部署之日起记录版本
4. **可见** — CLI 可查版本历史，方便排障

---

## 3. 架构

### 3.1 存储结构

Schema 版本历史存为一个 JSON 文件：

```
data_cache/market_data/_schemas/{table_name}.json
```

格式：

```json
{
  "table": "stock_daily",
  "current_version": 2,
  "versions": [
    {
      "version": 1,
      "columns": ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"],
      "column_types": {
        "symbol": "string",
        "date": "date",
        "open": "float64"
      },
      "created_at": "2025-09-01T00:00:00",
      "checksum": "md5_of_sorted_schema"
    },
    {
      "version": 2,
      "columns": ["symbol", "date", "open", "high", "low", "close", "pre_close", "volume", "amount", "turnover_rate", "adjust"],
      "column_types": {
        "symbol": "string",
        "pre_close": "float64"
      },
      "created_at": "2026-05-01T00:00:00"
    }
  ]
}
```

### 3.2 核心 API

```python
class SchemaRegistry:
    def __init__(self, base_dir: Path):
        # 读 _schemas/ 目录下的所有 JSON，构建内存缓存
        pass

    def register_version(self, table: str, columns: list[str],
                         column_types: dict[str, str]) -> int:
        """注册一个新版本。

        流程:
        1. 计算本次 columns 的 checksum
        2. 与已有版本比对: checksum 相同的 → 跳过，返回已有版本号
        3. checksum 不同 → 创建 vN+1，写入 _schemas/{table}.json
        4. 返回新版本号
        """
        pass

    def get_latest_version(self, table: str) -> int | None:
        """查询最新版本号"""
        pass

    def get_schema(self, table: str, version: int | None = None) -> dict | None:
        """获取指定版本的 schema（列名+类型）"""
        pass

    def get_version_history(self, table: str) -> list[dict]:
        """获取完整变更历史"""
        pass

    def check_compatible(self, table: str, incoming_columns: set[str],
                         incoming_types: dict[str, str] | None = None) -> bool:
        """向前兼容检查。

        规则:
        - 删列 ❌ 不兼容 — 已有查询依赖的列不能消失
        - 改类型 ❌ 不兼容 — 同一列类型不能变（string→float64 等）
        - 增列 ✅ 兼容 — 新增列不影响已有查询

        Returns:
            True = 兼容, False = 不兼容（写入前拦截）
        """
        pass

    def get_columns_for_version(self, table: str, version: int) -> set[str]:
        """获取指定版本包含的所有列名"""
        pass
```

### 3.3 与 `AtomicWriter` 的集成点

在 `parquet.py` 的 `AtomicWriter.write()` 中：

```python
def write(self, table, storage_layer, data, schema=None, ...):
    # [新增] 写入前：检查 schema 兼容性
    incoming_cols = set(data.columns)
    if self._schema_registry.get_latest_version(table) is not None:
        if not self._schema_registry.check_compatible(table, incoming_cols):
            raise SchemaIncompatibleError(
                f"Write to {table} would break schema compatibility"
            )

    # ... 原有写入逻辑（validate_and_cast + 去重 + atomic write）...

    # [新增] 写入后：注册本次 schema 版本
    self._schema_registry.register_version(
        table=table,
        columns=list(data.columns),
        column_types={col: str(data[col].dtype) for col in data.columns}
    )
```

### 3.4 与 `DuckDBEngine` 的集成点

当前已有 `union_by_name=True` 的容错重试。加上版本信息后，可以：

```python
def query(self, table, ...):
    # [新增] 优先使用版本信息做列裁剪
    version = self._schema_registry.get_latest_version(table)
    if version and columns:
        schema_cols = self._schema_registry.get_columns_for_version(table, version)
        requested = [c for c in columns if c in schema_cols]
        # 如果请求了不存在的列，提前返回空或提示
```

### 3.5 CLI 查询接口

```bash
# 查看所有表及其 schema 版本
python -m analysis_v2.store.schema_registry --list

# 输出:
# stock_daily      v2 (2026-05-01)  columns: symbol, date, open, ..., pre_close
# stock_valuation  v1 (2025-09-01)  columns: symbol, date, pe_ratio, ...
# finance_indicators v1 (2025-09-01) columns: symbol, report_date, roe, ...

# 查看某张表的详细版本历史
python -m analysis_v2.store.schema_registry --table stock_daily --history

# 输出:
# Version 1 (2025-09-01): [symbol, date, open, high, low, close, volume, ...]
# Version 2 (2026-05-01): [symbol, date, open, high, low, close, pre_close, ...]  ← +pre_close
```

---

## 4. 涉及修改的文件

| 文件 | 改动 |
|------|------|
| **新建** `analysis_v2/store/schema_registry.py` | ~200 行，包含 `SchemaRegistry` 类 + CLI 入口 |
| **修改** `analysis_v2/store/parquet.py` | `AtomicWriter.__init__` 中初始化 `SchemaRegistry`；`write()` 中加兼容性检查和版本注册 |
| **修改** `analysis_v2/store/__init__.py` | 导出 `SchemaRegistry` |
| **修改** `analysis_v2/data_fetch/schemas/base.py` | 给 `CacheTable` 加 `version: int = 1` 字段 |
| **修改** `analysis_v2/daily_job/store/schemas.py` | 同上，同步 `CacheTable` |
| **不修改** `analysis_v2/store/duckdb.py` | 已有 `union_by_name` 容错继续生效 |

### 文件关系图

```
store/__init__.py
  ├── manager.py        (StoreManager — 不变)
  ├── parquet.py        (AtomicWriter — 新增 schema_registry 集成）
  ├── duckdb.py         (DuckDBEngine — 不变）
  ├── validator.py      (SchemaValidator — 不变）
  └── schema_registry.py [★ 新建]  ← 版本追踪

data_fetch/schemas/base.py
  └── CacheTable.version  [★ 修改]  ← 加 version 字段
```

---

## 5. 与现有 `SchemaValidator` 的关系

```
SchemaValidator（现有）    SchemaRegistry（新增）
─────────────────────     ─────────────────────
按 schema 验证单次写入     追踪 schema 的历史版本
类型兼容性检查             版本间兼容性检查
类型转换（cast）           不负责转换，只做校验
单版本视角                 多版本视角
```

两者互补：`SchemaValidator` 保证本次写入的数据正确；`SchemaRegistry` 保证多次写入之间的 schema 演化可控。

---

## 6. 风险与注意事项

1. **旧数据没有版本号**：从部署之日起开始记录，历史数据无法 backfill 版本号。方案：第一条版本记录标记为 `version=1`，创建时间与实际首次记录时间一致。

2. **并发写入**：多个 `DataFetcher` 线程可能同时写同一张表。方案：JSON 读取 → 修改 → 写入用文件锁（复用 `FileLock`）。

3. **`union_by_name` 代价**：DuckDB 跨不同 schema 的 Parquet 文件读取时性能下降。版本管理不能消除这个代价，但可以预警：当检测到分区间版本不一致时记录 warning。

4. **schema 改类型**：从 `int64` 改 `float64` 在 `is_compatible()` 中是允许的，但 _schemas 不做自动扩缩，只记录事实。

---

## 7. 验收标准

- [ ] 数据库首次写入时自动创建 `_schemas/{table}.json`
- [ ] 连续两次相同 schema 写入不生成新版本号
- [ ] 新增列时兼容性检查通过
- [ ] 删除列时兼容性检查失败（抛出异常）
- [ ] `--list` CLI 正确展示所有表的当前版本
- [ ] 已有测试不因新增代码而失败

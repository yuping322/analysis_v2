# 因子存储分层方案

> 日期：2026-05-15
> 状态：已实现（v2，基于 `FactorStore`）

## 目标

支持同一日期下多个因子文件，按 category 分流写入，按优先级合并读取：
- 不同类别的因子写入不同 parquet 文件，互不干扰
- 读取时自动按优先级合并，高优先级文件的同名列覆盖低优先级文件
- 支持动态配置的 category→filename 映射，无需硬编码

## 核心概念

### 配置驱动分桶

不设固定桶名，通过 `config.py` 中的 `FACTOR_CATEGORY_FILE_MAP` 动态控制：

```python
# analysis_v2/core/config.py
FACTOR_CATEGORY_FILE_MAP: dict[str, str] = {
    "qlib": "qlib",
    "ai_gen": "other",
    "multi_factor": "other",
    "macro": "macro_factors",
    "northbound": "other",
}
# 未匹配的 category 写入默认 FACTOR_WRITE_CATEGORY = "factors"
```

### 优先级规则

```
高优先级（最终生效）
  └── factors.parquet          # 默认桶（最高优先级）
  └── qlib.parquet             # qlib 类别因子
  └── other.parquet            # ai_gen / multi_factor / northbound
  └── macro_factors.parquet    # macro 类别因子（最低优先级）
低优先级（被覆盖）
```

`FACTOR_READ_ORDER` 由 `_update_read_order()` 自动生成：

```python
# 实际值
FACTOR_READ_ORDER = [
    "macro_factors.parquet",   # 1（最低）
    "other.parquet",           # 2
    "qlib.parquet",            # 3
    "factors.parquet",         # 4（最高）
]
```

> 注意：`macro_factors.parquet` 在列表中出现两次（硬编码前缀 + set 去重后仍在），但不影响功能——`read_multi()` 已做列去重。

### 读取逻辑

读取时按优先级**从低到高**遍历，高优先级文件的列先入字典（first-write-wins），低优先级文件的同名列被自动忽略。

```
遍历顺序（reversed）：factors → qlib → other → macro_factors
合并方式：高优先级的列先入字典，后续文件遇到同名列跳过
```

## 目录结构

```
data_cache/factors/
└── {year}/
    └── {date}/
        ├── _meta.json                    # 全局元数据
        ├── factors.parquet              # 默认桶（技术/动量/波动/量价/情绪/自定义等）
        ├── qlib.parquet                 # qlib 类别因子
        ├── other.parquet                # ai_gen / multi_factor / northbound
        ├── macro_factors.parquet        # macro 类别因子
        ├── _write_{category}.lock       # 写锁（每 category 独立）
        └── _merge_{category}.lock       # 多进程合并锁
```

### 文件说明

| 文件 | 优先级 | 来源 category | 说明 |
|------|--------|---------------|------|
| `macro_factors.parquet` | 1（最低） | `macro` | 宏观因子 |
| `other.parquet` | 2 | `ai_gen`, `multi_factor`, `northbound` | 其他因子 |
| `qlib.parquet` | 3 | `qlib` | Qlib 因子 |
| `factors.parquet` | 4（最高） | 全部未映射的 category | 默认桶（技术、动量、波动、量价、情绪、自定义等） |

### 支持的 factor category 完整列表

目前系统中注册了 27 个 category，大部分未配置映射，写入 `factors.parquet`：

| category | 输出文件 | 分类 |
|----------|----------|------|
| `macro` | `macro_factors.parquet` | 宏观 |
| `qlib` | `qlib.parquet` | Qlib |
| `ai_gen` | `other.parquet` | AI 生成 |
| `multi_factor` | `other.parquet` | 多因子 |
| `northbound` | `other.parquet` | 北向资金 |
| `technical`, `momentum`, `volume`, `volatility` | `factors.parquet` | 技术/量价 |
| `sentiment`, `news` | `factors.parquet` | 情绪 |
| `custom`, `champion` | `factors.parquet` | 自定义/冠军 |
| `financial`, `quality`, `growth`, `valuation` | `factors.parquet` | 基本面 |
| `barra`, `alpha101`, `alpha191` | `factors.parquet` | 风格/Alpha |
| `candlestick`, `intraday` | `factors.parquet` | K线/日内 |
| `money_flow`, `events` | `factors.parquet` | 资金流/事件 |
| `industry`, `risk_factors`, `return_derived` | `factors.parquet` | 行业/风险 |
| `compound`, `guosheng`, `price_position` | `factors.parquet` | 复合/其他 |
| `trend_efficiency` | `factors.parquet` | 趋势效率 |

## 写入规则

### 按 category 分流

在 `factor_compute/runner.py:compute_factors()` 中：

```python
if FACTOR_CATEGORY_FILE_MAP:
    # 遍历 factors_df 的每一列，查 FactorRegistry 获取 category
    # 按 category 从 FACTOR_CATEGORY_FILE_MAP 查输出文件名
    # 分组后分别调用 store.merge_and_write(category=_fname)
```

流程：
1. 计算所有因子 → `factors_df`
2. 对每列（跳过 `date`, `symbol`），取 `FactorRegistry.get(col).category`
3. 查 `FACTOR_CATEGORY_FILE_MAP` 确定输出文件名
4. 分组后每组调用 `store.merge_and_write(category=...)`

### 增量写入

1. 每个桶独立写入，原子操作（`.tmp` → `rename`）
2. 失败/缺失的桶不影响已存在的桶
3. `--force` 标志覆盖该桶的已有数据
4. 文件锁 (`_write_{category}.lock`) 防止并发写冲突
5. 损坏文件自动重命名为 `{category}.corrupted.{timestamp}.parquet` 并继续

## 读取 API

### FactorStore.read() — 单文件读取

```python
def read(
    self,
    date: str,
    category: str,
    symbols: list[str] | None = None,
    factors: list[str] | None = None,
    raise_on_error: bool = True,
) -> pd.DataFrame:
```

使用 DuckDB 查询单个 `{category}.parquet`，支持符号和因子列过滤。

### FactorStore.read_multi() — 多文件优先级合并

```python
def read_multi(
    self,
    date: str,
    priority: list[str] | None = None,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
```

默认使用 `FACTOR_READ_ORDER`。从高优先级到低优先级遍历，每列的首次出现即为最终值（高优先级覆盖低优先级）。

### FactorAPI — 统一入口

```python
from analysis_v2.factors import FactorAPI
api = FactorAPI()
result = api.get_factors(
    securities=symbols,
    factors=factor_names,
    start_date=start,
    end_date=end,
)
```

内部调用 `FactorStore.read_multi(date, priority=FACTOR_READ_ORDER)`。

## 合并逻辑

### read_multi() 实现

```python
def read_multi(self, date, priority=None, symbols=None) -> pd.DataFrame:
    priority = priority or FACTOR_READ_ORDER  # 低→高
    all_cols: dict[str, pd.DataFrame] = {}
    base_frames: list[pd.DataFrame] = []
    global_frames: list[pd.DataFrame] = []  # 无 symbol 列的全局文件

    # 从高优先级到低优先级遍历
    for fname in reversed(priority):
        path = date_dir / fname
        if not path.exists():
            continue
        df = compat_after_read(pd.read_parquet(path))

        if "symbol" not in df.columns:
            global_frames.append(df)
            continue

        base_frames.append(df[["date", "symbol"]])
        for col in df.columns:
            if col in ("date", "symbol"):
                continue
            if col not in all_cols:
                all_cols[col] = df[["date", "symbol", col]].copy()

    # 构建 date-symbol 矩阵，合并各列，广播全局因子
    ...
```

关键设计：
- **高优先级先入字典**：`reversed(priority)` 遍历，`if col not in all_cols` 确保首次出现即为最终值
- **全局因子单独处理**：无 `symbol` 列的文件（如宏观数据）暂存，最后广播到所有 symbol
- **结果过滤**：支持 `symbols` 参数过滤

## 向后兼容

### 数据兼容

旧格式（单一 `factors.parquet`）即是当前默认格式，无迁移需要。

`compat_after_read()` 在每次读取后自动处理列类型兼容。

### 损坏文件恢复

```python
# 在 merge_and_write 中读旧文件时
try:
    old_df = compat_after_read(pd.read_parquet(existing_path))
except Exception:
    # 自动重命名损坏文件，用空 DataFrame 继续
    os.replace(existing_path, corrupted_path)
    old_df = pd.DataFrame(columns=preserve_old)
```

## 使用场景

### 场景1：正常计算

```bash
# 计算全部因子，按 category 自动分流写入
analysis-v2 factor compute run --date 2026-01-05

# 或使用因子池（向量化 90+ 因子）
analysis-v2 factor compute pool --date 2026-01-05
```

### 场景2：补算指定类别

```bash
# 只补算指定类别的因子
analysis-v2 factor compute backfill --factor-category financial --force
```

### 场景3：优先级读取

```bash
# 读取时自动按 FACTOR_READ_ORDER 合并
from analysis_v2.factors import FactorAPI
api = FactorAPI()
result = api.get_factors(securities=["000001.SZ"], factors=["ma_5", "pe_ttm"],
                         start_date="2026-01-01", end_date="2026-01-05")
```

### 场景4：调试读取

```bash
# 查看某日期有哪些类别文件
ls data_cache/factors/2026/2026-01-05/*.parquet

# 直接读取某类别
from analysis_v2.core.cache import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR
store = FactorStore(FACTOR_CACHE_DIR)
df = store.read("2026-01-05", "factors", factors=["ma_5", "volume_ratio"])
```

## 优缺点

### 优点

1. **配置驱动**：通过 `FACTOR_CATEGORY_FILE_MAP` 灵活控制分流规则，无需改代码
2. **隔离性**：不同 category 写入不同文件，互不影响
3. **原子写入**：`.tmp` → `rename` 模式，崩溃不损坏数据
4. **文件锁**：防止并发写入冲突
5. **损坏恢复**：自动检测损坏文件，重命名后继续
6. **DuckDB 查询**：支持列级过滤，性能优于全表读取

### 缺点

1. **无 ACID 事务**：不像 Iceberg 那样有事务保证
2. **无时间旅行**：无法查看历史版本
3. **手动配置**：新增 category 需要更新 `FACTOR_CATEGORY_FILE_MAP`
4. **category 覆盖不全**：27 个 category 中只有 5 个配置了映射，22 个全部写入默认桶

## 实现现状

| 模块 | 状态 | 说明 |
|------|------|------|
| `core/cache/store.py` — `FactorStore` | **已完成** | 多进程/单进程写入、原子 merge、文件锁、损坏恢复 |
| `core/config.py` — `FACTOR_CATEGORY_FILE_MAP` | **已完成** | category→filename 映射，自动生成 `FACTOR_READ_ORDER` |
| `factor_compute/runner.py` — 按 category 分流 | **已完成** | compute 时根据 category 写入对应文件 |
| `core/cache/store.py` — `read_multi()` | **已完成** | 优先级合并读取 |
| `core/store/normalize.py` — 兼容性处理 | **已完成** | 读取后类型统一 |
| `factor_compute/backfill.py` — 补算 | **已完成** | 支持 `--factor-category` 过滤 |
| 迁移脚本 | **不需要** | 旧格式 = 当前默认格式 |

## 后续升级点

以下是对比设计草稿和实际代码后，识别出的可改进方向：

### P1 — 优先级调整

当前 `_update_read_order()` 将 `macro_factors.parquet` 硬编码在最前且在集合去重中重复出现，应简化：

```python
def _update_read_order():
    global FACTOR_READ_ORDER
    file_set = {f"{v}.parquet" for v in FACTOR_CATEGORY_FILE_MAP.values()}
    FACTOR_READ_ORDER = sorted(file_set) + [_FACTOR_BASE_FILE]
```

### P2 — 扩展 FACTOR_CATEGORY_FILE_MAP

目前 27 个 category 只有 5 个有映射，其余全部涌入 `factors.parquet`。参考设计草稿的 4 桶分层，可重新组织：

```python
FACTOR_CATEGORY_FILE_MAP: dict[str, str] = {
    # 技术因子 → technicals
    "technical": "technicals",
    "momentum": "technicals",
    "volume": "technicals",
    "volatility": "technicals",
    "candlestick": "technicals",
    "intraday": "technicals",
    "trend_efficiency": "technicals",
    # 基本面因子 → fundamentals
    "financial": "fundamentals",
    "quality": "fundamentals",
    "growth": "fundamentals",
    "valuation": "fundamentals",
    "barra": "fundamentals",
    # ML/AI 因子 → ml
    "ai_gen": "ml",
    "multi_factor": "ml",
    # 自定义/研究 → custom
    "custom": "custom",
    "champion": "custom",
    "expression": "custom",
    # 已有映射保持不变
    "qlib": "qlib",
    "macro": "macro_factors",
    "northbound": "other",
    "sentiment": "sentiment",
    "money_flow": "money_flow",
}
```

需求：更新 `_update_read_order()` 移除硬编码前缀，更新文档，验证 `read_multi()` 在大规模数据下的性能。

### P3 — metadata 改进

当前非默认 category 写入 `_meta_{suffix}.json`，而 `read_meta()` 只读 `_meta.json`。这意味着某些 category 的元数据无法通过标准 API 读取。

建议：
- `read_meta(date, category=None)` 支持传 category 读取对应 `_meta_{category}.json`
- 或改为所有 category 共享统一 `_meta.json`（合并写入）

### P4 — 可观测性

- `FACTOR_READ_ORDER` 重复 `macro_factors.parquet` 的 bug 修复
- `list_categories(date)` 返回所有 `.parquet` 文件（不含 `_` 前缀），已实现
- 增加 `list_files(date)` 方法返回各文件的行数/列数/大小，便于调优

### P5 — CLI 命令

- `analysis-v2 factor storage status` — 显示各日期各 category 文件的存储状态
- `analysis-v2 factor storage merge` — 手动将 custom 中的因子合并到指定桶
- `analysis-v2 factor storage migrate` — 按新的 `FACTOR_CATEGORY_FILE_MAP` 重排已有数据

### P6 — 写入隔离增强

参考设计草稿，支持研究/生产环境隔离：

```bash
# 研究环境因子写入 custom 桶
export ANALYSIS_FACTOR_ENV=research
analysis-v2 factor compute run --date 2026-01-05
```

可通过在 `FactorStore` 中增加 `env` 参数实现，非 `production` 环境写入 `custom.parquet`。

## 开放问题

1. **桶粒度**：是否应像设计草稿那样用 4 个固定桶（technicals/fundamentals/ml/custom）替代当前动态映射？动态更灵活，但固定桶更直观。
2. **category 治理**：27 个 category 中许多语义重叠（如 `technical` vs `momentum`），是否需要统一规范？
3. **读取性能**：`read_multi()` 依次读取多个 parquet 文件并在 Python 中 merge，大日期下是否成为瓶颈？是否应该 DuckDB 内完成合并？
4. **清理策略**：实验因子长期不合并，是否需要自动清理（TTL）机制？

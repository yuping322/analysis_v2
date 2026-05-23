# API 契约与类型安全审计报告

**审计日期**: 2026-05-23 01:08  
**审计分支**: 当前分支 pre-factor-vectorization（相对于 origin/main）  
**审计员**: Agent (自动审计)  
**审计方向**: 数据源契约、因子返回类型一致性、参数校验

---

## 1. 审计范围

本次审计选择了以下 3 个主要方向：

1. **数据源契约** — `AbstractDataSource` 与 `AKShareDataSource` 的方法签名一致性
2. **因子返回类型一致性** — `FactorBase.compute` 与 `compute_factor` 的类型注解
3. **参数校验** — 公开 API 对无效参数的校验

---

## 2. 发现的契约违背

### P1 — 接口不一致

#### 问题 1: `AKShareDataSource.get_stock_hot_rank` 签名不一致

**位置**: `analysis_v2/data/akshare_adapter.py:1874` vs `analysis_v2/data/akshare_adapter.py:4275`

**问题描述**:  
`AKShareDataSource` 中存在两个 `get_stock_hot_rank` 方法定义：
- 第 1874 行：`def get_stock_hot_rank(self) -> pd.DataFrame:` — **缺少 `date` 参数**
- 第 4275 行：`def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame:` — 有参数

但基类 `AbstractDataSource` 定义的签名为：
```python
def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame
```

**影响**: Python 方法覆盖规则使用最后一个定义，因此第 4275 行的有参数版本会覆盖第 1874 行版本。但代码中存在两个定义本身就是一个维护问题，容易造成混淆和未来的回归错误。

**修复建议**: 删除第 1874 行的无参数版本，统一使用有参数版本。

---

#### 问题 2: `get_dividend_plan` 在两个 Mixin 中定义

**位置**: `analysis_v2/data/abstract_data_source.py`

| 行号 | 所属 Mixin | 签名 |
|------|-----------|------|
| 235 | `FinancialMixin` | `def get_dividend_plan(self, symbol: str \| None = None, year: str \| None = None) -> pd.DataFrame: raise NotImplementedError` |
| 2352 | `AuxiliaryMixin` | `def get_dividend_plan(self, symbol: str \| None = None, year: str \| None = None) -> pd.DataFrame` |

**问题描述**:  
`get_dividend_plan` 在两个不同的 Mixin 中定义，造成签名来源不明确的歧义。

**影响**: 实现类可能继承其中一个或两个 Mixin，导致行为不一致。

**修复建议**: 将方法统一到一个 Mixin，删除另一个重复定义。

---

### P2 — 类型注解问题

#### 问题 3: `compute_factor` 返回类型注解不准确

**位置**: `analysis_v2/factors/base.py` (约 line 1285)

**当前声明**:
```python
def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series:
```

**问题描述**:  
- 声明返回 `pd.Series`，但 `FactorBase.compute` 的抽象签名返回 `pd.Series | pd.DataFrame`
- 对于返回多列 DataFrame 的因子（如 MACD、KDJ、BOLL），实际返回值是 DataFrame
- 这会导致类型检查器误报或 IDE 补全不准确

**修复建议**:
```python
def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series | pd.DataFrame:
```

---

#### 问题 4: `_safe_call` 的 `level` 参数类型不明确

**位置**: `analysis_v2/data/abstract_data_source.py:2497`

**当前签名**:
```python
def _safe_call(self, action: str, fn, *args, default_ret=None, level: str = "error", **kwargs)
```

**问题描述**:  
`level` 参数接受字符串，但实际使用时有 `error`/`warning` 两种值，缺乏枚举或类型约束。

**修复建议**: 使用 `Literal["error", "warning"]` 类型约束：
```python
from typing import Literal

def _safe_call(self, ..., level: Literal["error", "warning"] = "error", ...)
```

---

### P3 — 参数校验缺失

#### 问题 5: `DataSourceContext.get_data_source` 懒加载行为

**位置**: `analysis_v2/data/abstract_data_source.py:2595`

**问题描述**:  
`get_data_source` 在未初始化时不会抛出明确错误，而是懒加载 `SessionDataSource` 或回退到 `AutoDataSource`。这可能导致用户在没有明确配置数据源的情况下运行，得到意外的行为。

**当前行为**:
```python
def get_data_source(cls) -> AbstractDataSource:
    ds = getattr(cls._local, "_data_source", None)
    if ds is not None:
        return ds
    # ... 尝试全局默认值 ...
    # ... 尝试懒加载 SessionDataSource ...
    # 最后回退到 AutoDataSource
```

**修复建议**: 添加 `DataSourceContext.is_initialized()` 方法，让调用方可以检查状态：
```python
@classmethod
def is_initialized(cls) -> bool:
    """检查数据源是否已初始化"""
    return cls._global_default is not None or hasattr(cls._local, '_data_source')
```

---

## 3. 类型注解问题汇总

| 文件 | 行号 | 问题 | 严重度 |
|------|------|------|--------|
| `akshare_adapter.py` | 1874 | `get_stock_hot_rank(self)` 缺少 `date` 参数（重复定义第二个） | P1 |
| `abstract_data_source.py` | 235, 2352 | `get_dividend_plan` 在两个 Mixin 中定义 | P1 |
| `factors/base.py` | ~1285 | `compute_factor` 返回类型标注为 `pd.Series` 但实际可能返回 DataFrame | P2 |
| `abstract_data_source.py` | 2497 | `_safe_call` 的 `level` 参数类型为 `str` 而非 `Literal["error", "warning"]` | P2 |
| `abstract_data_source.py` | 2595 | `get_data_source` 无初始化检查方法 | P3 |

---

## 4. 向后兼容性评估

### 关键变更（相对于 origin/main）

| 变更 | 类型 | 兼容性 |
|------|------|--------|
| `FactorBase` 新增元数据字段 (`phase`, `min_history`, `needs_backfill`, `cross_sectional`, `depends_on`) | 扩展 | ✅ 向后兼容 |
| `FactorStore` 缓存引擎重构 | 内部重构 | ✅ 向后兼容 |
| `get_stock_hot_rank` 签名统一 | 修复 | ✅ 修复而非破坏 |
| `_safe_call` 方法签名 | 未变更 | ✅ 兼容 |

**结论**: 当前代码库保持了向后兼容性。新增字段具有默认值，不影响现有代码。

---

## 5. 契约测试用例

已创建测试文件: `tests/test_api_contract_audit_20260523.py`

测试覆盖：
- `test_get_stock_hot_rank_has_date_parameter` — 验证 `AKShareDataSource.get_stock_hot_rank` 签名一致性
- `test_get_dividend_plan_not_duplicated` — 验证方法不重复定义
- `test_compute_factor_return_type_annotation` — 验证 `compute_factor` 返回类型注解
- `test_factor_registry_raises_for_unknown_factor` — 验证未知因子报错
- `test_factor_base_compute_batch_handles_empty_symbols` — 验证空列表处理
- `test_factor_store_interface` — 验证 `FactorStore` 接口完整性
- `test_factor_base_min_data_count_attribute_exists` — 验证新增元数据字段
- `test_factor_base_phase_attribute_exists` — 验证新增元数据字段
- `test_factor_base_error_policy_attribute` — 验证错误策略字段

---

## 6. 修复优先级建议

| 优先级 | 问题 | 建议操作 |
|--------|------|----------|
| **P1** | `AKShareDataSource.get_stock_hot_rank` 重复定义 | 删除第 1874 行无参数版本 |
| **P1** | `get_dividend_plan` 在两个 Mixin 中定义 | 统一到一个 Mixin，删除 FinancialMixin 中的定义 |
| **P2** | `compute_factor` 返回类型标注不准确 | 修改为 `pd.Series \| pd.DataFrame` |
| **P2** | `_safe_call` level 参数类型 | 使用 `Literal["error", "warning"]` 约束 |
| **P3** | `get_data_source` 无初始化检查 | 添加 `is_initialized()` 方法 |

---

## 7. 下一步行动

1. **立即修复 P1 问题** — 删除 `akshare_adapter.py:1874` 的重复方法定义
2. **统一 `get_dividend_plan`** — 将 FinancialMixin 中的定义删除，保留在 AuxiliaryMixin
3. **更新类型注解** — 修正 `compute_factor` 和 `_safe_call` 的类型注解
4. **添加初始化检查 API** — 在 DataSourceContext 中添加 `is_initialized()` 方法
5. **运行契约测试** — 确保修复不破坏现有功能

---

*报告生成时间: 2026-05-23 01:08*
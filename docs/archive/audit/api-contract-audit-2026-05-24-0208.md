# API 契约与类型安全审计报告

**审计日期**: 2026-05-24  
**审计时间**: 02:08  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约、因子注册契约、返回类型一致性、参数校验

---

## 1. 审计方向与范围

本次审计选择了以下 3 个主要方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类是否完全遵循接口 | P1 |
| **因子注册契约** | FactorRegistry 注册/查找的线程安全性和一致性 | P1 |
| **返回类型一致性** | 因子返回类型是否符合文档声明 | P2 |

---

## 2. 发现的契约违背

### 2.1 P0 - 破坏性 API 变更

#### Issue #1: FactorBase.compute_batch() 添加 start_date 参数

```python
# 变更前（origin/main）
def compute_batch(self, symbols, end_date=None, serial=False, **kwargs)

# 变更后（当前分支）
def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, **kwargs)
```

**影响**: 如果调用方通过 `kwargs={'start_date': '2026-01-01'}` 传递 start_date，新代码会先检查 positional 参数再从 kwargs 获取，存在潜在的优先级问题。

**当前代码处理**:
```python
start_date = start_date or kwargs.pop("start_date", None)
```

**建议**: 
- 添加版本检查，在发现 kwargs 中有 start_date 时发出弃用警告
- 文档中明确说明 kwargs 方式已弃用

---

### 2.2 P1 - 重要契约违背

#### Issue #2: BaoStockDataSource.get_index_components() 返回类型违规

```python
# AbstractDataSource 声明
def get_index_components(self, index_symbol: str, date: str) -> list[str]: ...

# BaoStock 实际行为
def get_index_components(self, index_symbol: str, date: str):
    if not self._is_connected:
        return pd.DataFrame()  # 违规！应为 list[str]
```

**影响**: 调用方假设返回 `list[str]`，但实际可能得到 `pd.DataFrame`，导致运行时错误。

**严重程度**: 高 - 已在 `tests/contract/test_datasource_return_types.py` 中有测试验证。

---

#### Issue #3: FactorRegistry.get() 的 ValueError 消息

```python
# 当前实现
raise ValueError(f"Unknown factor: {name}")

# 文档声明
Raises:
    ValueError: 如果因子不存在
```

**问题**: 消息格式不统一，不同场景可能返回不同格式的错误信息。

**建议**: 统一错误消息格式，考虑使用 `FactorNotFoundError` 子类。

---

### 2.3 P2 - 类型注解问题

#### Issue #4: 子类 compute() 返回类型注解不一致

| 文件 | 方法 | 注解类型 | 实际返回 |
|------|------|----------|----------|
| `analyst_forecast_factors.py` | `NetProfitForecastFactor.compute()` | `pd.Series` | `pd.Series` ✅ |
| `financial_ratios.py` | `ROEFactor.compute()` | `pd.Series` | `pd.Series` ✅ |
| `analyst.py` | `AnalystRecommendFactor.compute()` | `pd.Series` | `pd.Series` ✅ |

**结论**: 大部分子类注解准确，与基类声明的 `pd.Series | pd.DataFrame` 兼容。

---

#### Issue #5: FactorBase 缺少返回类型说明

```python
# 当前
@abstractmethod
def compute(self, symbol, end_date, **kwargs) -> pd.Series | pd.DataFrame

# 问题
Raises 注释提到 strict/tolerant 两种模式，但未说明具体行为
```

**建议**: 补充 docstring 说明返回值保证。

---

## 3. 类型注解问题列表

| 模块 | 类/方法 | 问题 | 建议 |
|------|---------|------|------|
| `factors/base.py` | `FactorBase.compute()` | docstring 未说明空数据时的返回值 | 补充文档 |
| `factors/base.py` | `FactorRegistry.get()` | ValueError 类型过于宽泛 | 创建 `FactorNotFoundError` |
| `data/abstract_data_source.py` | `get_index_components()` | 返回类型 `list[str]` 与实现不符 | 修复 BaoStock 实现 |
| `factors/base.py` | `compute_factors_batch()` | 返回类型复杂 (`dict[str, pd.DataFrame]`) | 简化或使用 TypedDict |

---

## 4. 向后兼容性检查

### 4.1 新增属性

| 属性 | 默认值 | 向后兼容 |
|------|--------|----------|
| `min_history: int = 0` | 0 | ✅ |
| `phase: int = 0` | 0 | ✅ |
| `needs_backfill: bool = False` | False | ✅ |
| `cross_sectional: bool = False` | False | ✅ |
| `depends_on: list[str] \| None = None` | None | ✅ |

**结论**: 新增的元数据属性都是可选的，向后兼容。

---

### 4.2 方法签名变更

| 方法 | 变更 | 兼容性影响 |
|------|------|-----------|
| `compute_batch()` | 添加 `start_date` 参数 | ⚠️ 部分影响（已有兼容代码）|
| `__init__(**kwargs)` | 添加显式实现 | ✅ 兼容 |

---

## 5. 线程安全性检查

### FactorRegistry 线程安全分析

```python
__factors: dict[str, FactorBase] = {}
__aliases: dict[str, str] = {}
_lock = threading.RLock()
```

**已验证特性**:
- ✅ 所有写操作都在 `_lock` 内
- ✅ `get()` 方法在锁内查找别名和因子
- ✅ `_register_alias_locked()` 检测别名冲突
- ✅ 惰性加载器 (`_lazy_loader`) 正确集成

**已编写测试**: `tests/contract/test_factor_registry_api_contract.py`

---

## 6. 修复优先级和建议

### P0 - 立即修复

1. **BaoStockDataSource.get_index_components() 返回类型**
   ```python
   # 修复方案
   def get_index_components(self, index_symbol: str, date: str) -> list[str]:
       if not self._is_connected:
           return []  # 返回空列表而非 DataFrame
   ```

### P1 - 短期修复

2. **compute_batch() kwargs 兼容性警告**
   - 在检测到 `kwargs['start_date']` 时发出 `DeprecationWarning`

3. **FactorRegistry ValueError 统一**
   ```python
   class FactorNotFoundError(ValueError):
       """因子未找到异常"""
       pass
   ```

### P2 - 中期改进

4. **补全 FactorBase.compute() 文档**
   - 明确空数据时的返回值约定

5. **添加 TypedDict 声明 compute_factors_batch() 返回类型**

---

## 7. 已有测试覆盖

| 测试文件 | 覆盖内容 |
|----------|----------|
| `tests/contract/test_factor_registry_api_contract.py` | FactorRegistry.get() 契约、线程安全、别名解析 |
| `tests/contract/test_datasource_return_types.py` | get_index_components 返回类型、适配器完整性 |
| `tests/contract/test_api_contract_audit_20260524.py` | 新增属性验证、类型注解准确性、向后兼容 |

---

## 8. 审计结论

**总体评估**: 代码库整体 API 契约一致性良好，但仍存在以下问题需要关注：

1. **破坏性变更**: `compute_batch()` 的 `start_date` 参数变化虽然有向后兼容代码，但应在文档中明确说明
2. **返回类型违规**: BaoStock 适配器的 `get_index_components()` 违反抽象契约，需要立即修复
3. **错误处理**: 考虑引入更具体的异常类型，提高错误可追踪性

**测试覆盖率**: 关键 API 契约已有测试覆盖，建议保持并扩展测试套件。

---

## 附录 A: 审计检查项清单

- [x] AbstractDataSource 抽象方法完整性检查
- [x] 数据源适配器签名一致性检查
- [x] FactorRegistry 线程安全性检查
- [x] FactorBase.compute() 返回类型一致性
- [x] 新增属性的向后兼容性
- [x] compute_batch() 参数变更兼容性
- [x] get_index_components() 返回类型检查

---

## 附录 B: 相关文件

- 测试文件: `tests/contract/test_api_contract_audit_20260524.py`
- 契约测试: `tests/contract/test_factor_registry_api_contract.py`
- 返回类型测试: `tests/contract/test_datasource_return_types.py`
- 历史报告: `docs/numerical-audit-2026-05-24-0208.md`

# API 契约与类型安全审计报告

**审计日期**: 2026-05-22 00:27  
**审计分支**: api-contract-audit-20260522-0027  
**审计员**: Agent (自动审计)

---

## 1. 审计范围与方向

本次审计选择了以下 3 个主要方向：

1. **数据源契约** — `AbstractDataSource` 的方法签名与各实现类的对比
2. **因子返回类型一致性** — `FactorBase.compute` 的返回类型与实际实现
3. **参数校验** — 公开 API 是否对无效参数进行校验

---

## 2. 发现的契约违背

### P0 — 破坏性 API 变更（严重）

#### 问题 1: `AkshareAdapter.get_stock_hot_rank` 签名不一致

**位置**: `analysis_v2/data/akshare_adapter.py:1870`

**问题描述**:  
`AkshareAdapter` 中存在两个 `get_stock_hot_rank` 方法定义：
- 第 1870 行：`def get_stock_hot_rank(self)` — **缺少 `date` 参数**
- 第 4197 行：`def get_stock_hot_rank(self, date: str | None = None)` — 有参数

但基类 `AbstractDataSource` 定义的签名为：
```python
def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame
```

**影响**: 第一个定义（无参数）会导致调用方传入 `date` 参数时被拒绝，或调用时参数不匹配。

**修复建议**: 删除第 1870 行的无参数版本，或将其合并到有参数版本中。

---

### P1 — 接口不一致（中等）

#### 问题 2: `get_dividend_plan` 方法重复定义

**位置**: `analysis_v2/data/abstract_data_source.py`

| 行号 | 所属 Mixin | 签名 |
|------|-----------|------|
| 235 | `FinancialMixin` | `get_dividend_plan(self, symbol: str \| None = None, year: str \| None = None)` |
| 2335 | `AuxiliaryMixin` | `get_dividend_plan(self, symbol: str \| None = None, year: str \| None = None)` |

**问题描述**:  
`get_dividend_plan` 在两个不同的 Mixin 中定义，造成签名来源不明确的歧义。

**影响**: 实现类可能只继承其中一个 Mixin，导致方法定义不同步。

**修复建议**: 将方法统一到一个 Mixin（如 `AuxiliaryMixin`），另一个保留 `raise NotImplementedError` 的默认实现。

---

#### 问题 3: `get_index_weight` 未在 `IndexIndustryMixin` 中实现

**位置**: `analysis_v2/data/abstract_data_source.py:609`

**问题描述**:  
`get_index_weight` 定义在 `IndexIndustryMixin` 中但未标记为 `@abstractmethod`，导致实现类（如 `BaostockAdapter`）可能缺失此方法。

**检查结果**:
```bash
$ grep -n "def get_index_weight" analysis_v2/data/baostock_adapter.py
# (无结果) — Baostock 未实现
```

**影响**: 调用方调用此方法时会触发 `NotImplementedError`。

**修复建议**: 
- 选项 A：将 `get_index_weight` 标记为 `@abstractmethod`，强制所有适配器实现
- 选项 B：保持可选实现，调用前检查方法存在性

---

### P2 — 类型注解问题

#### 问题 4: `FactorBase.compute` 返回类型过于宽泛

**位置**: `analysis_v2/factors/base.py:77`

**当前声明**:
```python
def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series | pd.DataFrame
```

**问题描述**:  
- 声明支持 `pd.Series | pd.DataFrame`，但大多数实现只返回 `pd.Series`
- `pd.DataFrame` 返回仅在 `macd`, `kdj` 等少数因子中出现
- 文档说明不清晰，容易误导调用方

**修复建议**: 在文档字符串中明确说明何时返回 Series，何时返回 DataFrame。

---

#### 问题 5: `AbstractDataSource._safe_call` 异常处理不一致

**位置**: `analysis_v2/data/abstract_data_source.py:693`

**问题描述**:  
`_safe_call` 方法的 `level` 参数接受字符串，但实际使用时有 `error`/`warning` 两种值，缺乏枚举或常量约束。

**修复建议**: 使用 `Literal["error", "warning"]` 类型约束。

---

### P3 — 参数校验缺失

#### 问题 6: `FactorRegistry.compute` 缺少 `symbols` 参数校验

**位置**: `analysis_v2/factors/base.py:750`

**问题描述**:  
当传入空列表 `[]` 作为 `symbols` 时，会尝试批量计算但无结果返回，行为不明确。

**当前行为**:
```python
def compute_factors_batch(..., symbols: list[str], ...):
    computed = {}
    # ...
    for sym in symbols:  # 空列表时直接返回空结果
```

**修复建议**: 在方法入口添加校验：
```python
if not symbols:
    raise ValueError("symbols cannot be empty")
```

---

#### 问题 7: `DataSourceContext.get_data_source` 未检查数据源是否初始化

**位置**: `analysis_v2/data/abstract_data_source.py`

**问题描述**:  
如果用户未调用 `set_data_source` 就调用 `get_data_source`，会返回 `None`，后续调用会抛出 `AttributeError`。

**修复建议**: 添加检查并在未初始化时抛出明确的 `RuntimeError`。

---

## 3. 类型注解问题列表

| 文件 | 行号 | 问题 | 严重度 |
|------|------|------|--------|
| `akshare_adapter.py` | 1870 | `get_stock_hot_rank(self)` 缺少 `date` 参数 | P0 |
| `abstract_data_source.py` | 235, 2335 | `get_dividend_plan` 重复定义 | P1 |
| `abstract_data_source.py` | 609 | `get_index_weight` 未标记为 abstract | P1 |
| `factors/base.py` | 77 | `compute` 返回类型文档不清晰 | P2 |
| `abstract_data_source.py` | 693 | `_safe_call` 的 `level` 参数类型不明确 | P2 |
| `factors/base.py` | 750 | `symbols` 参数校验缺失 | P3 |
| `abstract_data_source.py` | — | `get_data_source` 未检查初始化状态 | P3 |

---

## 4. 契约测试用例

已创建测试文件: `tests/test_api_contract_audit_20260522.py`

测试覆盖：
1. `test_get_stock_hot_rank_has_date_parameter` — 验证方法签名一致性
2. `test_get_dividend_plan_not_duplicated` — 验证方法不重复定义
3. `test_factor_compute_returns_series_or_dataframe` — 验证因子返回类型
4. `test_factor_registry_raises_for_unknown_factor` — 验证未知因子报错
5. `test_factor_base_compute_batch_interface` — 验证批处理接口完整性
6. `test_data_source_context_interface` — 验证上下文接口完整性

---

## 5. 兼容性检查

### 最近 10 次 Commit 涉及的文件

| 文件 | 变更类型 |
|------|---------|
| `factors/base.py` | 扩展了 `_build_shared_panel_ctx` 和 `_standardize_daily` 方法 |
| `factor_batch/pipeline.py` | 重构批处理引擎 |
| `data/abstract_data_source.py` | 保持 134 个抽象方法数量不变 |

### 向后兼容性评估

**结论**: 当前代码库保持了向后兼容性。核心接口（如 `AbstractDataSource` 的抽象方法数量）保持稳定，新增方法以可选实现（`raise NotImplementedError`）为主。

---

## 6. 修复优先级建议

| 优先级 | 问题 | 建议操作 |
|--------|------|---------|
| **P0** | `AkshareAdapter.get_stock_hot_rank` 签名错误 | 删除无参数版本，保留有参数版本 |
| **P1** | `get_dividend_plan` 重复定义 | 统一到一个 Mixin，删除重复 |
| **P1** | `get_index_weight` 可选实现不明确 | 明确标记为 abstract 或文档说明 |
| **P2** | `compute` 返回类型文档不清晰 | 更新文档字符串，说明 Series/DF 场景 |
| **P2** | `_safe_call` level 参数类型 | 使用 `Literal["error", "warning"]` 约束 |
| **P3** | `symbols` 参数校验缺失 | 添加空列表检查 |
| **P3** | `get_data_source` 未检查初始化 | 添加检查并抛出明确错误 |

---

## 7. 下一步行动

1. 修复 P0 问题（`AkshareAdapter.get_stock_hot_rank`）
2. 合并 `get_dividend_plan` 定义（P1）
3. 更新测试文件以覆盖上述边界情况
4. 考虑添加 mypy 检查到 CI 流程

---

*报告生成时间: 2026-05-22 00:27*

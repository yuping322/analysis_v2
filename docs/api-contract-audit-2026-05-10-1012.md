# API 契约与类型安全审计报告

**审计时间**: 2026-05-10 10:12
**审计范围**: analysis_v2 模块间 API 契约一致性
**审计方法**: 代码审查 + 签名对比 + git diff 分析

---

## 1. 审计方向与范围

本次审计覆盖以下 3 个核心 API 契约领域:

| 审计方向 | 涉及模块 | 说明 |
|----------|----------|------|
| **数据源契约** | `data/abstract_data_source.py` + 15 个 adapter | AbstractDataSource 接口一致性 |
| **因子注册契约** | `factors/base.py` (FactorRegistry) | 注册/查找的线程安全和类型一致性 |
| **返回类型一致性** | `factors/base.py` (ExpressionFactor) | 因子返回类型符合文档声明 |

---

## 2. 发现的契约违背

### 2.1 P0 — 破坏性 API 变更

#### Issue #1: `FactorRegistry.get()` 返回类型与文档不符

| 属性 | 值 |
|------|-----|
| 严重等级 | P0 |
| 位置 | `factors/base.py:760` |
| 问题描述 | `FactorRegistry.get()` 的文档声明 `Returns: 因子实例` 且 `Raises: ValueError`，但旧代码在因子不存在时返回 `None`，与新实现的 `raise ValueError(f"Unknown factor: {name}")` 行为不一致 |
| 影响的代码路径 | 调用方使用 `if factor is None:` 进行空值检查会被新的 ValueError 中断 |
| 修复建议 | 确认迁移策略：如果调用方已更新为捕获 ValueError，则当前实现正确；否则需要提供向后兼容的过渡方案 |

```python
# 当前实现 (factors/base.py:760)
@classmethod
def get(cls, name: str) -> FactorBase | None:
    with cls._lock:
        name_lower = name.lower()
        name = cls.__aliases.get(name_lower, name_lower)
        factor = cls.__factors.get(name)
        if factor is None:
            raise ValueError(f"Unknown factor: {name}")
        return factor
```

#### Issue #2: `BaoStockDataSource.get_index_components` 返回类型违规 (新增)

| 属性 | 值 |
|------|-----|
| 严重等级 | P0 |
| 位置 | `baostock_adapter.py:512-515` |
| 问题描述 | 当 Baostock 未连接时，`get_index_components` 返回 `pd.DataFrame()` 而非 `list[str]`，违反了 AbstractDataSource 定义的返回类型契约 |
| 受影响场景 | `if not self._ensure_connected(): return pd.DataFrame()` |
| 修复建议 | 应返回空列表 `[]` 而非空 DataFrame，保持返回类型一致 |

```python
# 当前违规代码 (baostock_adapter.py:512)
def get_index_components(self, index_symbol: str, date: str) -> list[str]:
    try:
        if not self._ensure_connected():
            return pd.DataFrame()  # 违反契约！应该是 list[str]
```

### 2.2 P1 — 类型注解问题

#### Issue #3: `compute_batch` 返回类型声明与实现不符

| 属性 | 值 |
|------|-----|
| 严重等级 | P1 |
| 位置 | `factors/base.py:132-286` |
| 问题描述 | `compute_batch` 返回类型声明为 `pd.DataFrame`，但在 error_policy='tolerant' 模式下，`errors` 列表会通过日志输出而不影响返回值，这是正确的。但 strict 模式下错误会中断计算流程 |
| 修复建议 | 在错误处理分支明确注释说明返回类型始终为 DataFrame（即使计算失败） |

#### Issue #4: `ExpressionFactor._build_context` 列注入顺序依赖

| 属性 | 值 |
|------|-----|
| 严重等级 | P1 |
| 位置 | `factors/base.py:449-517` |
| 问题描述 | `_build_context` 中遍历 `df.columns` 动态注入列，当 DataFrame 列顺序改变时，表达式求值结果可能不同（因 dict 插入顺序在 Python 3.7+ 有序） |
| 当前状态 | 已修复（commit 04448bb），`detail` 属性已添加用于详细文档说明 |
| 修复验证 | 检查 commit `04448bb` 中 `_build_context` 是否正确注入所有 DataFrame 列 |

### 2.3 P2 — 线程安全与一致性

#### Issue #5: `FactorRegistry._register_alias_locked` 自我引用问题

| 属性 | 值 |
|------|-----|
| 严重等级 | P2 |
| 位置 | `factors/base.py:597-609` |
| 问题描述 | `_register_alias_locked` 在检测到别名与因子名完全相同时直接返回（跳过注册），这是一个防护性设计，但如果调用方期望自我引用别名被注册为键，可能导致意外行为 |
| 修复建议 | 添加调试日志记录跳过的自我引用别名数量，便于监控 |

#### Issue #6: `get_index_components(date)` date 参数无默认值但签名不一致

| 属性 | 值 |
|------|-----|
| 严重等级 | P1 |
| 位置 | 多个 adapter 的 `get_index_components` 实现 |
| 问题描述 | AbstractDataSource 中 `date` 参数在 Mixin 定义为 `date: str`（无默认值），但实际 adapter 实现中部分有空值处理逻辑，导致行为不一致 |
| 受影响 adapter | joinquant_adapter, lixinger_adapter, ricequant_adapter, thsquant_adapter, tickflow_adapter |
| 修复建议 | 统一要求 `date` 为必需参数（无默认值），各 adapter 内部做空值校验 |

---

## 3. 类型注解问题列表

| 行号 | 文件 | 问题描述 | 建议 |
|------|------|----------|------|
| 101 | `factors/base.py` | `FactorBase.compute()` 返回类型 `pd.Series \| pd.DataFrame` 但实现类返回类型可能不匹配 | 在子类中强化类型注解 |
| 112 | `factors/base.py` | `compute_batch` 返回 DataFrame 但错误时返回空 Series 字典 | 统一返回 DataFrame |
| 451 | `data/mootdx_adapter.py` | `MootdxClient.ensure()` 返回类型未声明 | 添加返回类型注解 |
| 512-515 | `data/baostock_adapter.py` | `get_index_components` 未连接时返回 `DataFrame` 而非 `list[str]` | **P0 修复：改为返回 `[]`** |
| 560 | `data/joinquant_adapter.py` | `get_index_components` 异常时返回 `[]` 而非 `None`，符合契约 | 确认一致性 |

---

## 4. API 兼容性检查

### 4.1 最近 10 次 Commit 变更分析

| Commit | 变更类型 | API 破坏性 | 说明 |
|--------|----------|------------|------|
| `04448bb` | 因子表达式引擎 + 批处理管道 | 中等 | 添加 `detail` 属性，`_build_context` 注入所有 DataFrame 列 |
| `4f5ff6f` | 因子注册表 | 中等 | `get()` 返回类型从 `Optional[FactorBase]` 改为 `FactorBase \| None` + ValueError |
| `d60048f` | 数据源 adapter | 低 | 仅 adapter 实现变更，不影响抽象接口 |
| `784c33d` | 缓存层 | 低 | FactorStore 多进程模式调整 |
| `430d188` | 评估模块 | 低 | 报告生成格式变更 |

### 4.2 向后兼容性评估

| 变更 | 兼容性影响 | 迁移建议 |
|------|------------|----------|
| `FactorBase.detail` 属性添加 | 向后兼容 | 无需迁移，缺失时返回空字符串 |
| `_build_context` 列注入 | 向后兼容 | 无需迁移，已验证 |
| `FactorRegistry.get()` ValueError | **破坏性** | 捕获 `ValueError` 而非 `if factor is None` |
| `BaoStockDataSource.get_index_components` 返回类型 | **破坏性** | 修复返回空列表 |

---

## 5. 契约测试覆盖

本次审计新增以下契约测试文件:

| 测试文件 | 覆盖的契约 |
|----------|------------|
| `tests/contract/test_datasource_return_types.py` | **新增** get_index_components 返回类型一致性、BaoStock 返回类型违规、date 参数空值校验、ExpressionFactor 表达式验证 |
| `tests/contract/test_factor_registry_api_contract.py` | FactorRegistry.get() ValueError 契约、别名解析线程安全、compute_batch 返回类型 |
| `tests/contract/test_data_source_api_contract.py` | get_index_components date 必填、adapter 方法签名一致性、返回类型注解 |

---

## 6. 修复优先级与建议

### 立即修复 (P0)

1. **BaoStockDataSource.get_index_components 返回类型**: 当 `self._ensure_connected()` 返回 False 时，应返回 `[]` 而非 `pd.DataFrame()`，违反接口返回类型定义

2. **FactorRegistry.get() 行为确认**: 明确 `get()` 在因子不存在时的行为规范（返回 None vs 抛 ValueError），确保调用方代码与实现一致

### 近期修复 (P1)

3. **统一 `get_index_components` date 参数处理**: 所有 adapter 的 date 参数应明确为必填，任何空值处理应在 adapter 内部而非契约层

4. **compute_batch 错误返回类型**: strict 模式下错误应明确类型，建议始终返回 DataFrame（即使包含错误信息列）

### 长期改进 (P2)

5. **添加更多类型注解**: 在关键方法上添加完整的类型注解，使用 mypy 进行静态检查

6. **契约测试持续集成**: 将 `tests/contract/` 下的测试纳入 CI，确保 API 契约不被破坏

---

## 7. 参考文件

- `analysis_v2/data/abstract_data_source.py` — 数据源抽象接口定义
- `analysis_v2/factors/base.py` — 因子基类与注册表
- `analysis_v2/data/baostock_adapter.py` — P0 返回类型违规位置
- `tests/contract/test_data_source_api_contract.py` — 已有的数据源契约测试
- `tests/contract/test_factor_registry_api_contract.py` — 因子注册表契约测试
- `tests/contract/test_datasource_return_types.py` — **新增** 返回类型一致性测试
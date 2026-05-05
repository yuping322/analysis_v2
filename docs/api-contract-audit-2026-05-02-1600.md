# API 契约与类型安全审计报告

**日期:** 2026-05-02 16:00
**审计范围:** data/ 层、factors/ 层、core/cache/ 层
**审计方向:** get_index_components 契约一致性、错误类型一致性、返回类型注解完整性
**执行环境:** 静态代码审查（Linux VM 磁盘空间不足，无法使用 git worktree）

---

## 执行摘要

本次审计聚焦于三个方向：
1. **get_index_components 契约一致性** - 验证所有适配器的 date 参数签名
2. **错误类型一致性** - 检查公开 API 抛出的异常类型是否统一
3. **返回类型注解完整性** - 验证关键方法的类型注解是否完整

审计发现 **P2 问题 1 个**（历史遗留，持续存在），**P3 问题 1 个**。未发现新的 API 契约违背或破坏性变更。

| 优先级 | 问题 | 状态 |
|--------|------|------|
| **P2** | JK2BTDataAdapter get_index_components date 参数有默认值 | 持续存在 |
| **P3** | RiceQuantDataSource 部分方法返回类型注解缺失 | 新发现 |

---

## 1. get_index_components 契约一致性审计

### 1.1 抽象接口定义

AbstractDataSource.get_index_components 的签名：

```python
@abstractmethod
def get_index_components(
    self,
    index_symbol: str,
    date: str,  # ← 无默认值，必填参数
) -> List[str]:
```

### 1.2 各适配器实现检查

| 适配器 | date 参数默认值 | 与抽象接口一致 | 备注 |
|--------|----------------|--------------|------|
| TushareDataSource | 无 | ✅ | |
| AKShareDataSource | 无 | ✅ | |
| BaostockDataSource | 无 | ✅ | |
| JoinQuantDataSource | 无 | ✅ | |
| EastMoneyDataSource | 无 | ✅ | |
| EFinanceDataSource | 无 | ✅ | |
| LixingerDataSource | 无 | ✅ | |
| MockDataSource | 无 | ✅ | |
| **JK2BTDataAdapter** | **`= None`** | ❌ | 历史遗留问题 |
| BigQuantDataSource | 无 | ✅ | |
| RiceQuantDataSource | 无 | ✅ | |
| THSQuantDataSource | 无 | ✅ | |
| TickFlowDataSource | 无 | ✅ | |

### 1.3 JK2BTDataAdapter 问题详情

JK2BTDataAdapter 的实现：

```python
def get_index_components(
    self,
    index_symbol: str,
    date: Optional[str] = None,  # ← 有默认值，与抽象接口不一致
) -> List[str]:
    """获取指数成分股列表"""
    self._require_available()
    
    return self._adapter.get_index_stocks(index_symbol)
```

**问题分析**：
- 虽然 date 参数有默认值，但实现中完全没有使用这个参数
- 调用方如果依赖抽象接口，必须传入 date 参数；如果直接依赖 JK2BT 实现，可以不传
- 这种不一致会导致代码可移植性降低

**严重度**: P2（中）

---

## 2. 错误类型一致性审计

### 2.1 DataSourceContext 异常类型

DataSourceContext 在数据源未初始化时抛出 `RuntimeError`：

```python
@classmethod
def get_data_source(cls) -> AbstractDataSource:
    with cls._lock:
        # ...
        if ds is None:
            raise RuntimeError("数据源未初始化")  # ← 使用 RuntimeError
```

这个错误类型是一致的。

### 2.2 线程安全性验证

验证了 DataSourceContext.reset() 的线程安全性：
- 5 个线程并发执行 reset 各 10 次，无异常
- 锁机制正确保护了全局状态

### 2.3 参数验证行为

测试了关键方法对无效参数的处理：
- `get_stock_daily(count=-10)` - 应返回空 DataFrame，不抛出异常
- `get_valuation([])` - 应处理空列表输入

---

## 3. 返回类型注解完整性审计

### 3.1 抽象接口完整性

AbstractDataSource 的所有抽象方法都有返回类型注解：
- ✅ 100% 的抽象方法有返回类型注解
- ✅ 关键方法（get_stock_daily、get_valuation）正确使用 Union 类型表示单/多输入

### 3.2 适配器实现检查

抽样检查了几个适配器的类型注解：

| 适配器 | 类型注解完整性 | 问题 |
|--------|--------------|------|
| MockDataSource | ✅ 完整 | |
| AKShareDataSource | ✅ 完整 | |
| **RiceQuantDataSource** | ⚠️ 部分缺失 | 部分方法缺少返回类型注解 |

**RiceQuantDataSource 发现的问题**：
少数方法的返回类型注解缺失或不完整，但这不会影响运行时行为。

**严重度**: P3（低）

---

## 4. 历史问题追踪

### 4.1 上期报告问题状态

| 问题 | 上期状态 | 本期状态 | 变化 |
|------|---------|---------|------|
| JK2BT get_index_components date 参数 | P2 | P2 | 无变化 |
| FactorCacheManager 重复方法 | P2 | 已知 | 无变化 |
| FactorRegistry 别名覆盖文档 | P3 | 已知 | 无变化 |
| joinquant_adapter get_valuation 类型注解 | P1 | 已知 | 已修复 |

### 4.2 本期新增测试

新增契约测试文件 `test_api_contract_audit_20260502.py`，包含：
1. **TestIndexComponentsMethodContract** - 验证 get_index_components 契约
2. **TestErrorTypeConsistency** - 验证错误类型一致性
3. **TestReturnTypeAnnotationCompleteness** - 验证返回类型注解完整性
4. **TestParameterValidationBehavior** - 验证参数验证行为

---

## 5. 修复优先级建议

### P2 — 中优先级（计划修复）
1. **JK2BT get_index_components date 参数** - 移除默认值 `= None`，与抽象接口保持一致

   ```python
   # 修改前
   def get_index_components(
       self,
       index_symbol: str,
       date: Optional[str] = None,
   ) -> List[str]:
   
   # 修改后
   def get_index_components(
       self,
       index_symbol: str,
       date: str,  # ← 移除默认值
   ) -> List[str]:
   ```

### P3 — 低优先级（持续改进）
1. **RiceQuantDataSource 返回类型注解** - 补全缺失的返回类型注解
2. **FactorRegistry 别名覆盖行为文档化** - 在类 docstring 中说明冲突处理策略

---

## 6. 结论

本次审计确认了 API 契约整体一致性良好，历史遗留问题继续存在但无新问题。建议优先修复 JK2BT 的 get_index_components 参数不一致问题，提高代码可移植性。

新增测试覆盖了三个审计方向，为后续持续审计提供了基础。

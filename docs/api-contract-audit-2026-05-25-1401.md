# API 契约与类型安全审计报告

**审计日期**: 2026-05-25  
**审计时间**: 14:01  
**审计范围**: data/ 层、factors/ 层  
**审计方向**: 数据源契约一致性、适配器实现完整性

---

## 1. 审计方向与范围

本次审计选择了以下 3 个主要方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类是否完全遵循接口签名 | P1 |
| **适配器实现完整性** | 各数据源适配器实际实现 vs NotImplementedError | P1 |
| **因子 API 契约** | FactorBase.compute() 返回类型注解一致性 | P2 |

---

## 2. 发现的契约违背

### 2.1 P1 - 适配器实现完整性问题

#### Issue #1: MootdxDataSource 仅有 5/66 抽象方法实现

| 适配器 | 真实实现 | NotImplementedError | 备注 |
|--------|----------|----------------------|------|
| AKShare | 66 | 0 | ✅ 完全实现 |
| BaoStock | 30 | 36 | ⚠️ 部分实现（缺少行业、资金流等） |
| EastMoney | 65 | 1 | ✅ 几乎完全实现 |
| Tushare | 66 | 0 | ✅ 完全实现 |
| JoinQuant | 66 | 0 | ✅ 完全实现 |
| Lixinger | 66 | 0 | ✅ 完全实现 |
| Mootdx | 5 | 61 | ❌ 严重不完整 |
| Mock | 66 | 0 | ✅ 完全实现 |

**MootdxDataSource 真实实现的方法**:
- `get_stock_daily`
- `get_stock_minute`
- `get_index_daily`
- `get_trading_calendar`
- `get_stock_info`

**问题描述**:
MootdxDataSource 继承自 AbstractDataSource 并实现了全部 66 个方法签名，但其中 61 个直接 `raise NotImplementedError("mootdx does not support...")`。

**影响**: 
- 调用方无法通过类型检查发现方法未实现
- 运行时才发现 NotImplementedError，增加了调试难度
- Mootdx 的定位是实时行情，但财务、资金流等数据确实不可用

**建议**:
1. 在 MootdxDataSource 类文档中明确标注 "仅支持实时行情数据"
2. 考虑创建 `MootdxMarketDataSource` 子类，只暴露已实现的方法
3. 或将未实现的方法从方法解析中移除，改为覆盖 `__getattr__` 抛出友好错误

---

#### Issue #2: BaoStockDataSource 36/66 抽象方法 NotImplementedError

BaoStock 的已知限制：
- 缺少指数估值 (`get_index_valuation`)
- 缺少市场快照 (`get_market_spot`)
- 缺少行业数据 (`get_industry_daily`, `get_industry_list`)
- 缺少宏观数据
- 缺少资金流数据
- 缺少 ETF、分级基金数据

**问题描述**:
AbstractDataSource 声明这些方法为 `@abstractmethod`，但 BaoStock 用 NotImplementedError "实现" 它们。

**当前代码示例**:
```python
def get_market_spot(self, date: str) -> pd.DataFrame:
    raise NotImplementedError("BaoStock does not support get_market_spot")
```

**影响**: 
- 类型系统无法区分 "完全实现" 和 "NotImplementedError" 
- 静态类型检查器会认为一切正常，但运行时会失败

**建议**:
1. 评估是否应将这些方法从 `@abstractmethod` 改为可选方法（有默认实现）
2. 或为 BaoStock 创建专门的适配器类，继承部分 Mixin
3. 考虑引入 `@optional_method` 装饰器

---

### 2.2 P2 - 方法签名一致性

#### Issue #3: get_stock_daily 签名一致性 ✅ 通过

| 适配器 | 签名匹配 |
|--------|----------|
| AKShare | ✅ |
| BaoStock | ✅ |
| EastMoney | ✅ |
| Tushare | ✅ |
| JoinQuant | ✅ |
| Mootdx | ✅ |

**检查项**:
```python
def get_stock_daily(
    self,
    symbol: str | list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    adjust: AdjustType = "qfq",
) -> pd.DataFrame | dict[str, pd.DataFrame]
```

**结论**: 所有适配器签名一致，符合 AbstractDataSource 契约。

---

#### Issue #4: get_financial 签名一致性 ⚠️ 轻微偏差

| 适配器 | 签名 |
|--------|------|
| BaoStock | `def get_financial(self, symbol, table, period="quarterly", max_quarters=40)` |
| 其他 | `def get_financial(self, symbol, table, period="quarterly")` |

**问题**:
BaoStockDataSource.get_financial 添加了额外参数 `max_quarters=40`。

**影响**: 低 - 这是扩展而非破坏性变更，调用方可以不传此参数。

**建议**: 在文档中记录此扩展参数的存在。

---

### 2.3 P2 - 因子 API 类型注解

#### Issue #5: FactorBase.compute() 返回类型注解 ✅ 正确

```python
# base.py
def compute(self, symbol, end_date=None, **kwargs) -> pd.Series | pd.DataFrame:
```

**检查结果**:
- 所有子类实现均返回 `pd.Series` 或 `pd.DataFrame`
- 与基类声明一致

---

#### Issue #6: FactorRegistry 线程安全性 ✅ 通过

FactorRegistry 使用 `threading.RLock()` 保护所有写操作：
- `register()`
- `_register_direct()`
- `_register_decorator()`
- `_register_alias_locked()`

**检查结果**: 线程安全测试通过。

---

## 3. 类型注解问题列表

| 文件 | 问题 | 严重程度 |
|------|------|----------|
| `baostock_adapter.py` | `get_financial` 添加 `max_quarters` 参数 | P2 |
| `mootdx_adapter.py` | 61 个方法 NotImplementedError | P1 |
| `baostock_adapter.py` | 36 个方法 NotImplementedError | P1 |

---

## 4. 修复优先级与建议

### P0 - 无

本次审计未发现破坏性 API 变更。

### P1 - 高优先级

1. **MootdxDataSource 文档补全**
   - 在类文档中明确标注支持的方法范围
   - 建议创建专门的实时行情适配器

2. **BaoStockDataSource 适配策略**
   - 考虑继承部分 Mixin 而非全部 AbstractDataSource
   - 或创建 BaoStockMarketDataSource + BaoStockFinancialDataSource 分离实现

### P2 - 中优先级

1. **BaoStock get_financial 扩展参数文档化**
   - 在 docstring 中记录 `max_quarters` 参数

2. **添加 @optional_method 装饰器**
   - 区分必选方法和可选方法
   - 提供更好的 IDE 支持和文档

### P3 - 低优先级

1. **NotImplementedError 错误消息标准化**
   - 统一格式: `"[Adapter] does not support [method]"`
   - 提供替代方案建议

---

## 5. 测试覆盖

本次审计新增测试文件：
- `tests/contract/test_api_contract_audit_20260525.py`

**测试内容**:
- `TestDataSourceMethodSignatures`: 方法签名一致性验证
- `TestFactorBaseContract`: 因子基类 API 契约
- `TestAdapterNotImplementedErrorCoverage`: 适配器 NotImplementedError 覆盖率
- `TestDataSourceReturnTypeConsistency`: 返回类型一致性

---

## 6. 总结

| 类别 | 状态 |
|------|------|
| 破坏性 API 变更 | 0 |
| 签名不一致 | 1 (P2) |
| NotImplementedError 覆盖率 | 差异大 (5-100%) |
| 线程安全 | ✅ 通过 |
| 类型注解 | ✅ 通过 |

**整体评估**: 数据源适配器层 API 契约基本一致，主要问题是实现完整性和文档清晰度。

---

*审计完成时间: 2026-05-25 14:30*

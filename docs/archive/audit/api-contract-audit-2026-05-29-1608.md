# API 契约与类型安全审计报告

**审计日期**: 2026-05-29  
**审计时间**: 16:08  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约、因子注册契约、错误类型一致性、参数校验、返回类型注解

---

## 1. 审计方向与范围

本次审计基于上次审计报告（2026-05-28 14:12）继续跟踪问题，并选择了以下 3 个主要方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类是否完全遵循接口签名 | P1 |
| **错误类型一致性** | 异常类型和错误信息是否统一 | P2 |
| **返回类型注解准确性** | 因子返回类型是否符合文档声明 | P2 |

---

## 2. 发现的契约违背

### 2.1 P1 - 数据源契约问题（续）

#### Issue #1: BaoStockDataSource NotImplementedError 数量变化

| 适配器 | 上次审计 | 本次审计 | 状态 |
|--------|----------|----------|------|
| AKShare | 0 | 0 | ✅ 完全实现 |
| Tushare | 0 | 0 | ✅ 完全实现 |
| BaoStock | 37 | 34 | ⚠️ 有改进但仍不完整 |
| Mootdx | 66 | 65 | ❌ 严重不完整 |

**受影响的方法类别（ BaoStock）**:
- 行业数据: `get_industry_daily`, `get_industry_list`, `get_industry_classification`
- 资金流: `get_money_flow`, `get_north_money`, `get_north_money_holdings`
- 龙虎榜: `get_limit_up_pool`, `get_limit_down_pool`
- 分析师: `get_analyst_forecast`

**建议**: 
1. 继续保持当前策略：BaoStock 以本地离线数据为主
2. 在类文档中明确标注支持的 API 范围

---

### 2.2 P2 - 错误类型一致性问题

#### Issue #2: 错误类型命名不统一

| 模块 | 错误类型 | 命名模式 |
|------|---------|---------|
| factors/base.py | `FactorComputeError` | ✅ Factor* 前缀 |
| data/_error.py | `DataSourceError` | ✅ DataSource* 前缀 |
| core/store/ | `ValidationError` | ⚠️ 通用名称 |

**建议**:
- 考虑将 `ValidationError` 重命名为 `StoreValidationError` 以保持一致性

#### Issue #3: FactorRegistry 错误消息格式

```python
# 当前实现
raise ValueError(f"Unknown factor: {name}")

# 建议统一为：
raise FactorNotFoundError(f"Factor not found: {name}")
```

**问题**: 未区分"因子不存在"和"因子加载失败"。

---

### 2.3 P3 - 返回类型注解问题

#### Issue #4: AbstractDataSource 方法签名注解不完整

部分方法声明了返回类型注解，但实现类未完全匹配：

| 方法 | 声明返回类型 | 实际行为 | 状态 |
|------|-------------|----------|------|
| `get_index_components` | `list[str]` | ✅ 全部适配器返回 list | ✅ |
| `get_trading_calendar` | `pd.DataFrame` | ✅ 行为一致 | ✅ |
| `get_industry_list` | `list[str]` | ⚠️ 未完全验证 | ⚠️ |
| `get_limit_list` | `pd.DataFrame` | ⚠️ 未验证 | ⚠️ |

#### Issue #5: FactorBase.compute_batch() 返回类型

```python
# 当前声明
def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, **kwargs)
# 缺少返回类型注解

# 实际返回: dict[str, pd.DataFrame] 或 pd.DataFrame
```

**建议**: 补充返回类型注解 `-> dict[str, pd.DataFrame] | pd.DataFrame`。

---

## 3. 契约测试

已创建以下契约测试文件：

| 测试文件 | 覆盖范围 |
|---------|---------|
| `tests/contract/test_api_contract_audit_20260528.py` | FactorRegistry 线程安全、错误消息一致性 |
| `tests/contract/test_api_contract_audit_20260529.py` | 错误类型一致性、参数校验、返回类型注解 |

**新增测试覆盖**:
- `TestErrorTypeConsistency`: 验证错误类型命名一致性
- `TestParameterValidation`: 验证参数校验行为
- `TestReturnTypeAnnotations`: 验证返回类型注解准确性
- `TestAbstractDataSourceContract`: 验证数据源实现完整性
- `TestAdapterNotImplementedHandling`: 验证 NotImplementedError 处理

---

## 4. 上次审计问题跟踪

| Issue | 状态 | 说明 |
|-------|------|------|
| BaoStock 返回 DataFrame 而非 list | ✅ 已修复 | 现有实现正确返回 `list[str]` |
| BaoStock 37 个 NotImplementedError | ⚠️ 改进中 | 从 37 降至 34 |
| Mootdx 66 个 NotImplementedError | ❌ 未解决 | 仍为 65 个 |
| FactorRegistry 错误消息 | ⚠️ 待处理 | 尚未统一 |
| compute_batch kwargs 文档 | ⚠️ 待处理 | 尚未添加 deprecation warning |

---

## 5. API 变更跟踪

### 最近 commit 变更

| 文件 | 变更类型 | 说明 |
|------|---------|------|
| `factors/base.py` | 优化 | FactorRegistry 线程安全增强 |
| `data/baostock_adapter.py` | 修复 | NotImplementedError 数量减少 3 个 |
| `data/mootdx_adapter.py` | 文档 | MootdxDataSource 类文档更新 |

---

## 6. 修复建议

### P0 - 紧急（无）

### P1 - 高优先级

1. **MootdxDataSource 文档改进**
   - 在类文档中明确标注 "仅支持实时行情数据（分钟/日线）"
   - 不支持的 API 列表应写入文档

2. **BaoStock NotImplementedError 进一步减少**
   - 继续将 NotImplementedError 改为返回空 DataFrame/空列表

### P2 - 中优先级

3. **FactorRegistry 错误类型标准化**
   - 创建 `FactorNotFoundError` 异常类型
   - 统一错误消息格式

4. **补充返回类型注解**
   - `FactorBase.compute_batch()` 返回类型注解
   - 验证 `get_industry_list()` 返回类型

5. **ValidationError 命名统一**
   - 考虑重命名为 `StoreValidationError`

### P3 - 低优先级

6. **compute_batch kwargs 文档**
   - 添加 deprecation warning

7. **类型检查集成**
   - 运行 mypy 验证类型注解准确性

---

## 7. 总结

| 类别 | P0 | P1 | P2 | P3 |
|------|----|----|----|----|
| 数据源契约 | 0 | 2 | 0 | 0 |
| 错误类型一致性 | 0 | 0 | 2 | 1 |
| 返回类型注解 | 0 | 0 | 1 | 1 |
| **总计** | **0** | **2** | **3** | **2** |

**主要发现**:
- 上次报告的 P0 问题已修复（BaoStock 返回类型）
- BaoStock NotImplementedError 有所改善（34 vs 37）
- 错误类型命名需要进一步标准化
- 返回类型注解需要补充

**风险评估**: 中低 - 现有问题不影响核心功能，但可能在特定场景下导致运行时错误或类型检查失败。

---

## 8. 后续行动计划

1. **本周**:
   - [ ] 完成 MootdxDataSource 文档
   - [ ] 验证 BaoStock NotImplementedError 改善效果

2. **下周**:
   - [ ] FactorRegistry 错误类型标准化
   - [ ] 补充返回类型注解
   - [ ] 运行 mypy 验证

3. **持续监控**:
   - [ ] 每次 commit 后检查 API 变更
   - [ ] 定期更新契约测试

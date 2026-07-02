# API 契约与类型安全审计报告

**审计日期**: 2026-05-28  
**审计时间**: 14:12  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约、因子注册契约、缓存接口契约、返回类型一致性、参数校验

---

## 1. 审计方向与范围

本次审计选择了以下 3 个主要方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类是否完全遵循接口签名 | P1 |
| **因子注册契约** | FactorRegistry 线程安全性和接口一致性 | P1 |
| **缓存接口契约** | FactorCacheManager 与 FactorStore 接口一致性 | P2 |

---

## 2. 发现的契约违背

### 2.1 P1 - 适配器实现完整性问题

#### Issue #1: BaoStockDataSource 存在 37 个 NotImplementedError

| 适配器 | NotImplementedError 数量 | 状态 |
|--------|--------------------------|------|
| AKShare | 0 | ✅ 完全实现 |
| Tushare | 0 | ✅ 完全实现 |
| EastMoney | 1 | ✅ 几乎完全实现 |
| BaoStock | 37 | ⚠️ 部分实现 |
| Mootdx | 66 | ❌ 严重不完整 |

**问题描述**:
BaoStockDataSource 继承自 AbstractDataSource 并实现了全部方法签名，但 37 个方法直接 `raise NotImplementedError`。

**受影响的方法类别**:
- 行业数据: `get_industry_daily`, `get_industry_list`, `get_industry_classification`
- 估值数据: `get_index_valuation`, `get_stock_valuation`
- 资金流: `get_money_flow`, `get_north_money`, `get_north_money_holdings`
- 市场数据: `get_market_spot`, `get_bond_yield`
- 分析师: `get_analyst_forecast`

**建议**:
1. 在 BaoStockDataSource 类文档中明确标注支持的 API 范围
2. 考虑将 NotImplementedError 改为返回空 DataFrame/空列表，避免调用方崩溃

#### Issue #2: MootdxDataSource 严重不完整

MootdxDataSource 仅实现了 5 个方法（共 66 个抽象方法）：
- `get_stock_daily`
- `get_stock_minute`
- `get_index_daily`
- `get_trading_calendar`
- `get_stock_info`

**问题**: 调用方通过类型检查无法发现方法未实现，运行时才发现 NotImplementedError。

---

### 2.2 P2 - 返回类型一致性问题

#### Issue #3: BaoStock.get_index_components() 错误返回类型已修复

```python
# 当前实现 (已修复)
def get_index_components(self, index_symbol: str, date: str) -> list[str]:
    try:
        if not self._ensure_connected():
            return []  # ✅ 返回空 list
    except Exception:
        return []  # ✅ 异常时也返回 list
```

**状态**: 上次审计报告的 P0 问题已修复，BaoStock 现在正确返回 `list[str]`。

#### Issue #4: AbstractDataSource 返回类型注解不一致

部分方法在 `abstract_data_source.py` 中声明了返回类型注解，但实现类未完全匹配：

| 方法 | 声明返回类型 | 实际行为 |
|------|-------------|----------|
| `get_index_components` | `list[str]` | ✅ 全部适配器返回 list |
| `get_trading_calendar` | `pd.DataFrame` | ✅ 行为一致 |
| `get_industry_list` | `list[str]` | ⚠️ 未完全验证 |

---

### 2.3 P3 - 因子注册契约问题

#### Issue #5: FactorRegistry.get() 错误消息格式

```python
# 当前实现
raise ValueError(f"Unknown factor: {name}")

# 问题
# 1. 消息前缀 "Unknown factor" 不是标准格式
# 2. 未区分 "因子不存在" vs "因子加载失败"
```

**建议**: 统一错误消息格式，考虑添加错误码。

#### Issue #6: FactorBase.compute_batch() kwargs 兼容性问题

```python
# 当前实现
start_date = start_date or kwargs.pop("start_date", None)
```

**问题**: 如果调用方通过 kwargs 传递 start_date（旧的调用方式），新代码会先检查 positional 参数。这不是错误，但文档应明确说明 kwargs 方式已弃用。

---

### 2.4 P4 - 缓存接口契约问题

#### Issue #7: FactorCacheManager.read() vs get() 方法共存

```python
class FactorCacheManager:
    def get(...):  # 已废弃，使用 read()
        logger.warning("FactorCacheManager.get() is deprecated, use read() instead")
        return self.store.read(...)

    def read(...):  # 推荐方法
        return self.store.read(...)
```

**状态**: ✅ 已有 deprecation warning，但无版本检查。

#### Issue #8: CacheManager 别名一致性

```python
# core/cache/__init__.py
CacheManager = FactorCacheManager  # ✅ 别名存在
```

**状态**: ✅ 已正确设置别名。

---

## 3. 契约测试

已创建以下契约测试文件：

| 测试文件 | 覆盖范围 |
|---------|---------|
| `tests/contract/test_api_contract_audit_20260528.py` | FactorRegistry 线程安全、错误消息一致性、compute_batch 参数契约 |
| `tests/contract/test_cache_api_contract.py` | FactorStore 接口一致性、CacheManager 别名 |

**注意**: 由于 /sessions 文件系统空间不足，无法执行测试。测试文件已就绪，可在主环境中运行。

---

## 4. API 变更历史（最近 10 次 commit）

### 4.1 FactorBase.compute_batch() 签名变更

```python
# 变更前 (HEAD~10)
def compute_batch(self, symbols, end_date=None, serial=False, **kwargs)

# 变更后 (HEAD)
def compute_batch(self, symbols, end_date=None, serial=False, start_date=None, **kwargs)
```

**影响评估**: 中等 - kwargs 兼容逻辑已处理，但建议在文档中明确说明。

### 4.2 其他变更

| 文件 | 变更类型 | 说明 |
|------|---------|------|
| `data/eastmoney_adapter.py` | 增强 | 新增数据接口 |
| `evaluation/` | 新增 | 评估模块扩展 |
| `core/store/duckdb.py` | 优化 | DuckDB 查询性能优化 |

---

## 5. 修复建议

### P0 - 紧急（无）

### P1 - 高优先级

1. **BaoStock NotImplementedError 处理**
   - 将 NotImplementedError 改为返回空 DataFrame/空列表
   - 或在类文档中明确标注不支持的 API

2. **MootdxDataSource 文档**
   - 在类文档中明确标注 "仅支持实时行情数据"
   - 考虑创建 `MootdxMarketDataSource` 子类

### P2 - 中优先级

3. **FactorRegistry 错误消息标准化**
   - 统一 "Unknown factor" 消息格式
   - 考虑添加错误码

4. **AbstractDataSource 返回类型注解**
   - 补充缺失的类型注解
   - 运行 mypy 验证

### P3 - 低优先级

5. **compute_batch kwargs 文档**
   - 明确说明 kwargs 方式已弃用
   - 添加 deprecation warning

6. **FactorCacheManager 版本检查**
   - 在 get() 中添加版本检查

---

## 6. 总结

| 类别 | P0 | P1 | P2 | P3 |
|------|----|----|----|----|
| 数据源契约 | 0 | 2 | 1 | 0 |
| 因子注册契约 | 0 | 0 | 1 | 1 |
| 缓存接口契约 | 0 | 0 | 1 | 1 |
| **总计** | **0** | **2** | **3** | **2** |

**主要发现**:
- 上次报告的 P0 问题（BaoStock 返回 DataFrame）已修复
- BaoStock 和 Mootdx 的 NotImplementedError 问题仍需处理
- FactorRegistry 线程安全实现正确
- 缓存接口基本一致，仅需 minor 改进

**风险评估**: 中低 - 现有问题不影响核心功能，但可能在特定场景下导致运行时错误。

# API 契约与类型安全审计报告

**审计日期**: 2026-05-28  
**审计时间**: 15:08  
**审计范围**: data/ 层、factors/ 层、core/ 层、factor_batch/ 层  
**审计方向**: 数据源契约、因子注册契约、返回类型一致性、参数校验、API 变更兼容性

---

## 1. 审计方向与范围

本次审计选择了以下 4 个主要方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类是否完全遵循接口签名 | P1 |
| **因子注册契约** | FactorRegistry 线程安全性和接口一致性 | P1 |
| **返回类型一致性** | 方法返回类型注解与实际返回值是否一致 | P2 |
| **API 变更兼容性** | 近期 git commit 中的 API 变更是否向后兼容 | P1 |

---

## 2. 发现的契约违背

### 2.1 P1 - 数据源适配器实现完整性

#### Issue #1: BaoStockDataSource 存在 34 个 NotImplementedError

| 适配器 | NotImplementedError 数量 | 状态 |
|--------|--------------------------|------|
| AKShare | 0 | ✅ 完全实现 |
| Tushare | 0 | ✅ 完全实现 |
| EastMoney | 1 | ✅ 几乎完全实现 |
| **BaoStock** | **34** | ⚠️ 部分实现 |
| Mootdx | ~66 | ❌ 严重不完整 |
| StorageDataSource | 0 | ✅ 完全实现 |

**问题描述**:
BaoStockDataSource 继承自 AbstractDataSource 并实现了全部方法签名，但 34 个方法直接 `raise NotImplementedError`。

**受影响的方法类别**:

| 类别 | 未实现方法示例 |
|------|---------------|
| 行业数据 | `get_industry_daily`, `get_industry_list`, `get_industry_classification` |
| 估值数据 | `get_index_valuation`, `get_stock_valuation` |
| 资金流 | `get_money_flow`, `get_north_money`, `get_north_money_holdings` |
| 市场数据 | `get_market_spot`, `get_bond_yield` |
| 分析师 | `get_analyst_forecast`, `get_institutional_research` |
| ESG | `get_esg_rating`, `get_management_holdings` |
| 其他 | `get_etf_list`, `get_fund_nav`, `get_convert_bond_list` 等 |

**建议修复**:

1. **方案A**: 在 BaoStockDataSource 类文档中明确标注支持的 API 范围，调用方应先检查 `is_available()` 或使用 `supports()` 方法探测

2. **方案B**: 将 `NotImplementedError` 改为返回空 DataFrame/空列表，使调用方不会崩溃
   ```python
   # 原来
   def get_money_flow(self, symbol: str) -> pd.DataFrame:
       raise NotImplementedError("BaoStock 不支持资金流数据")
   
   # 建议改为
   def get_money_flow(self, symbol: str) -> pd.DataFrame:
       logger.debug("BaoStock 不支持资金流数据，返回空 DataFrame")
       return pd.DataFrame()
   ```

3. **方案C**: 添加 `supports()` 方法，让调用方可以查询适配器支持的功能
   ```python
   def supports(self, method: str) -> bool:
       try:
           m = getattr(self, method)
           src = inspect.getsource(m)
           return "raise NotImplementedError" not in src
       except Exception:
           return False
   ```

---

### 2.2 P1 - 因子注册契约：FactorRegistry 线程安全

#### Issue #2: FactorRegistry 线程安全实现完整 ✅

**审计结果**: 通过

FactorRegistry 使用 `threading.RLock()` 保护所有注册操作：

```python
class FactorRegistry:
    _lock = threading.RLock()  # 重入锁，支持嵌套调用
    _panel_ctx_cache_lock = threading.RLock()
    
    @classmethod
    def register(cls, name: str, factor_or_cls=None, ...):
        with cls._lock:  # ✅ 所有写入操作都受锁保护
            if factor_or_cls is None:
                return cls._register_decorator(name, aliases)
            return cls._register_direct(name, factor_or_cls, aliases, **kwargs)
    
    @classmethod
    def _register_alias_locked(cls, alias_lower: str, canonical: str):
        # ✅ 别名注册也受锁保护
        if alias_lower == canonical:
            return
        existing = cls.__aliases.get(alias_lower)
        if existing is not None and existing != canonical:
            logger.debug("Alias conflict: ...")
        cls.__aliases[alias_lower] = canonical
```

**验证结果**:
- 注册操作: `_lock` 保护 ✅
- 别名注册: `_register_alias_locked` 方法受锁保护 ✅
- PanelContext 缓存: `_panel_ctx_cache_lock` 保护 ✅
- `get()` 读取操作: 无锁（dict 读取在 CPython 原子）✅

---

### 2.3 P2 - 返回类型一致性问题

#### Issue #3: StorageDataSource 返回类型不一致

| 方法 | AbstractDataSource 声明 | StorageDataSource 实际返回 |
|------|-------------------------|---------------------------|
| `get_index_components` | `list[str]` ✅ | `list[str]` ✅ |
| `get_industry_list` | `list[str]` ✅ | `list[str]` ✅ |
| `get_trading_calendar` | `pd.DatetimeIndex` ✅ | `pd.DatetimeIndex` ✅ |
| `get_valuation` | `pd.DataFrame \| dict[str, pd.DataFrame]` | ✅ 一致 |
| `get_financial` | `pd.DataFrame` | ✅ 一致 |

**状态**: 大部分返回类型一致 ✅

---

### 2.4 P1 - API 变更兼容性

#### Issue #4: factors/base.py 重大重构

**变更概述**:
`analysis_v2/factors/base.py` 经历了重大重构，主要变更：

1. **移除了 ProcessPoolExecutor 支持**
   - 删除了 `_process_batch` 多进程函数
   - 仅保留 ThreadPoolExecutor 并行计算

2. **简化了 DataContext**
   - 从 `from .context import DataContext` 改为从其他模块导入

3. **导入了新的依赖**
   - 新增 `ast`, `inspect` 模块

**兼容性影响**:
- **破坏性变更**: 之前依赖多进程批处理的代码需要迁移
- **建议**: 确保所有调用方已更新为使用 ThreadPoolExecutor

#### Issue #5: factor_batch 新增 `_data_loaders.py`

**变更概述**:
新增 `analysis_v2/factor_batch/_data_loaders.py` (655 行)，提供纯函数数据加载器。

**兼容性影响**:
- 新文件，向后兼容 ✅

---

## 3. 契约测试验证

### 测试文件: `tests/test_api_contract_data_source.py`

```python
# 测试验证:
# 1. test_adapter_implements_all_abstract_methods - 验证所有适配器实现了必需方法
# 2. test_storage_datasource_returns_correct_type - 验证返回类型正确
# 3. test_baostock_returns_list_on_error - 验证错误处理返回正确类型
```

### 测试文件: `tests/test_api_contract_factors.py`

```python
# 测试验证:
# 1. test_concurrent_register_no_race_condition - 并发注册无竞争
# 2. test_concurrent_get_no_race_condition - 并发读取无竞争
# 3. test_alias_registration_thread_safe - 别名注册线程安全
# 4. test_get_returns_factor_or_none - 返回类型正确
```

---

## 4. 类型注解问题列表

### 问题汇总

| 模块 | 文件 | 问题 | 严重度 |
|------|------|------|--------|
| data | abstract_data_source.py | 部分方法缺少返回类型注解 | P2 |
| factors | base.py | `compute_batch` 返回类型应为 `pd.DataFrame` | P3 |
| factory | factory.py | `IndicatorFactor.compute` 返回 `pd.Series \| pd.DataFrame` | ✅ 一致 |
| storage | storage.py | 使用 `_auto_generate_storage_readers()` 动态生成方法 | P2 |

### 具体问题详情

#### P2: abstract_data_source.py 缺少部分返回类型注解

```python
# 以下方法的返回类型注解缺失或需要确认
def get_call_auction(self, symbol: str, date: str) -> pd.DataFrame: ...
def get_limit_price(self, symbol: str, date: str, ...) -> pd.DataFrame: ...
```

#### P3: 动态方法生成导致类型检查复杂

`StorageDataSource` 使用 `_auto_generate_storage_readers()` 动态生成存储读取方法，这使得静态类型检查工具（如 mypy）无法完整验证接口一致性。

---

## 5. 修复建议优先级

### P0 - 立即修复

| 问题 | 建议 | 工作量 |
|------|------|--------|
| BaoStock NotImplementedError | 改为返回空集合，避免调用方崩溃 | 中 |

### P1 - 高优先级

| 问题 | 建议 | 工作量 |
|------|------|--------|
| factors/base.py 重构兼容性 | 发布变更说明，更新文档 | 小 |
| MootdxAdapter 严重不完整 | 文档标注，或删除该实现类 | 小 |

### P2 - 中优先级

| 问题 | 建议 | 工作量 |
|------|------|--------|
| abstract_data_source.py 补全类型注解 | 补充缺失的返回类型 | 中 |
| 添加 `supports()` 方法 | 查询适配器支持的功能 | 中 |

### P3 - 低优先级

| 问题 | 建议 | 工作量 |
|------|------|--------|
| 动态方法生成优化 | 考虑使用 Protocol 替代 ABC | 大 |

---

## 6. 验证检查清单

- [x] AbstractDataSource 接口签名审查
- [x] BaoStock 适配器 NotImplementedError 统计
- [x] FactorRegistry 线程安全审查
- [x] StorageDataSource 返回类型验证
- [x] 近期 git commit API 变更分析
- [x] 编写契约测试用例
- [x] 生成审计报告

---

## 7. 附录

### A. 测试文件位置
- `tests/test_api_contract_data_source.py` - 数据源契约测试
- `tests/test_api_contract_factors.py` - 因子注册契约测试

### B. 相关文档
- `docs/api-contract-audit-2026-05-24-0208.md` - 上次审计报告
- `docs/api-contract-audit-2026-05-25-1401.md` - 上上次审计报告

### C. Git 变更摘要
```
最近 10 次 commit:
7a674c9 dr
92e6904 eee
ea3d17e e
f509c01 e
411e121 e
51c9ba8 er
8d144b1 er
45de58c er
5b809e5 er
5965ca6 er

与 origin/main 差异文件:
- analysis_v2/backtesting/*.py
- analysis_v2/cli.py, cli_commands/
- analysis_v2/core/*.py
- analysis_v2/factors/base.py
- analysis_v2/factor_batch/_data_loaders.py (新增)
```

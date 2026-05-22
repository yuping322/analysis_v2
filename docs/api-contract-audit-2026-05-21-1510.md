# API 契约与类型安全审计报告

**日期**: 2026-05-21  
**审计员**: 自动任务 (api-contract-audit)  
**审计范围**: data/ 层接口、factors/ 层因子注册、factor_batch/ 层 API、session_cache/ 层、最近 API 变更兼容性  

---

## 审计方向

1. **数据源契约一致性** — AbstractDataSource 与各实现类的方法签名一致性检查
2. **因子返回类型一致性** — FactorBase 和相关函数的返回类型注解与实际一致性
3. **最近 API 变更兼容性** — 审查 b93aee9 → 8f496bd 之间的接口变更

---

## 发现摘要

| 等级 | 数量 | 说明 |
|------|------|------|
| P0 | 0 | 本次未发现破坏性接口变更（之前报告的 P0 已修复） |
| P1 | 2 | 接口不一致 / 类型注解不准确 |
| P2 | 3 | 设计建议 |

---

## 之前报告问题的修复情况

### ✅ 已修复: `get_stock_hot_rank` 签名冲突 (原 P0)

**状态**: 已修复

上次审计发现 NewsEventMixin 定义了 `date` 参数，而 AbstractDataSource 主体中删除了该参数。现在两个位置都使用一致的签名：

```python
def get_stock_hot_rank(self, date: str | None = None) -> pd.DataFrame:
```

---

## P1 — 接口不一致 / 类型注解问题

### 1. `compute_factor` 返回类型注解不准确

**文件**: `analysis_v2/factors/base.py` (line 1185-1187)  
**问题**: 函数声明返回 `pd.Series`，但 `FactorBase.compute` 的抽象签名返回 `pd.Series | pd.DataFrame`。对于返回多列 DataFrame 的因子（如 MACD、KDJ、BOLL），实际返回值是 DataFrame。

**当前代码**:
```python
def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series:  # 不准确
```

**建议修复**:
```python
def compute_factor(
    factor_name: str, symbol: str, end_date: str | None = None, **kwargs
) -> pd.Series | pd.DataFrame:
```

**影响**: mypy/pyright 类型检查可能误报，IDE 补全不准确。

---

### 2. StorageDataSource 显式抛出 NotImplementedError 的方法缺少文档

**文件**: `analysis_v2/data/storage.py` (lines 405, 893, 985-1006)  
**问题**: StorageDataSource 明确实现了 7 个方法并通过 `raise NotImplementedError(msg)` 拒绝调用，但这些方法与 AbstractDataSource 中默认 raise NotImplementedError 的行为完全相同，缺乏可发现性。

**具体方法**:
- `get_call_auction` (line 405)
- `get_etf_list` (line 893)
- `get_convert_bond_list` (line 985)
- `get_convert_bond_hist` (line 989)
- `get_fund_portfolio` (line 998)
- `get_lof_list` (line 1002)
- `get_cpi_data` (line 1006)

**建议**: 
- 添加类级别文档说明 StorageDataSource 的设计边界（仅覆盖 Parquet 数据读取）
- 或者添加 `_supported_methods` 属性显式声明支持的方法列表

---

## P2 — 设计建议

### 3. FactorBase 新增元数据字段缺乏文档

**文件**: `analysis_v2/factors/base.py` (lines 66-75)  
**最近变更**: 新增了 4 个管道编排元数据字段：
```python
phase: int = 0                      # 计算相位
needs_backfill: bool = False       # 是否需要跨日期回填
cross_sectional: bool = False       # 是否为截面因子
depends_on: list[str] | None = None # 截面因子依赖的输入列名
```

**建议**: 在 `FactorBase` 类的 docstring 中添加这些字段的说明，解释它们的用途和约定。

---

### 4. BatchConfig 新增 `factor_batch_size` 字段无默认值文档

**文件**: `analysis_v2/factor_batch/types.py` (line 53)  
**最近变更**: 新增 `factor_batch_size: int = DEFAULT_FACTOR_BATCH_SIZE`

**建议**: 在 `BatchConfig` 类 docstring 中添加对该字段的说明。

---

### 5. SessionCache 内存设置变更

**文件**: `analysis_v2/data/session_cache.py`  
**变更内容**:
- `MAX_DAILY_LOOKBACK`: 1000 → 500（减少内存占用）
- `DuckDBEngine` memory_limit: "1GB" → "256MB"
- 财务数据回溯期: 5年 → 3年

**评估**: 这些变更可能导致依赖特定回溯期的因子（如 Vol250、52Week 等）返回结果不完整。需要在文档中说明预期的最小内存需求。

---

## 最近 API 变更兼容性分析 (b93aee9 → 8f496bd)

### 兼容变更 ✅

| 变更 | 兼容性 | 说明 |
|------|--------|------|
| FactorBase 新增元数据字段 | ✅ 兼容 | 新字段有默认值，不影响现有代码 |
| BatchConfig 新增 factor_batch_size | ✅ 兼容 | 新字段有默认值 |
| BatchResult 新增 phase_timings, category_results | ✅ 兼容 | 新字段不影响现有逻辑 |
| SessionDataSource 新增 `_trading_calendar`, `_daily_full_scan_ok` | ✅ 兼容 | 私有字段向后兼容 |

### 潜在风险变更 ⚠️

| 变更 | 风险 | 说明 |
|------|------|------|
| MAX_DAILY_LOOKBACK 1000→500 | 低 | 大窗口因子（250天以上）仍可正常工作 |
| DuckDB memory_limit 1GB→256MB | 中 | 复杂查询可能出现 OOM，建议监控 |
| 财务回溯 5年→3年 | 低 | TTM 相关计算正常，需确认研究周期 |

---

## 测试覆盖

已追加以下测试类到 `tests/test_api_contract.py`：

- `TestSessionCacheAPIChanges` — StorageDataSource 边界测试
- `TestFactorBatchAPIContract` — BatchConfig/BatchResult 新字段测试
- `TestSessionCacheMemorySettings` — 内存设置测试
- `TestFactorMetadataFields` — FactorBase 元数据字段测试
- `TestDataSourceContextThreadSafety` — DataSourceContext 线程安全测试
- `TestFactorRegistryThreadSafety` — FactorRegistry 并发注册测试

---

## 线程安全审计 ✅

### FactorRegistry — 通过

- 所有 `__factors` 和 `__aliases` 的读写都在 `threading.RLock` 保护下
- 别名冲突检测有日志记录
- 自我引用检测正确

### DataSourceContext — 通过

- 使用 `threading.Lock` 保护全局默认值
- 线程本地存储通过 `threading.local()` 隔离

---

## 修复优先级

| 优先级 | 问题 | 预计工作量 | 建议时间 |
|--------|------|-----------|----------|
| P1 | `compute_factor` 返回类型改为 `pd.Series \| pd.DataFrame` | 5分钟 | 立即 |
| P1 | StorageDataSource 添加设计边界文档 | 15分钟 | 本周 |
| P2 | FactorBase 元数据字段添加文档 | 10分钟 | 下个迭代 |
| P2 | BatchConfig 新字段文档 | 5分钟 | 下个迭代 |
| P2 | SessionCache 内存变更说明 | 5分钟 | 下个迭代 |

---

## 附录: 测试文件修改

```
tests/test_api_contract.py
  + TestSessionCacheAPIChanges (2 tests)
  + TestFactorBatchAPIContract (3 tests)
  + TestSessionCacheMemorySettings (2 tests)
  + TestFactorMetadataFields (2 tests)
  + TestDataSourceContextThreadSafety (2 tests)
  + TestFactorRegistryThreadSafety (1 test)
```

---

## 清理步骤

本次审计使用只读源码分析（使用原始仓库路径 `/sessions/lucid-kind-wozniak/mnt/analysis_v2`），未创建 git worktree。未修改任何源代码文件，仅追加测试代码到 `tests/test_api_contract.py`。用户可 review 后自行提交。

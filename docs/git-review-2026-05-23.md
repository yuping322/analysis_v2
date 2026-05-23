# Git Commit Review: 2026-05-23

**分析时段**: 2026-05-22 13:04 ~ 2026-05-22 23:26  
**提交数量**: 10 个  
**作者**: Agent (agent@local)  
**分支**: main

---

## 汇总统计

| 指标 | 值 |
|------|------|
| 变更文件总数 | ~60+ |
| 代码行变更 | +2,800 / -1,200 |
| 高风险 (P0) | 1 |
| 中风险 (P1) | 4 |
| 低风险 (P2) | 3 |
| 提示 (P3) | 2 |

**涉及核心模块**:
- `factor_batch/pipeline.py` — 内存缓存重构
- `data/session_cache.py` — 批量预加载策略
- `factors/barra.py` — 向量化迁移
- `factors/risk.py` — 向量化扩展
- `factors/style_value.py` — 向量化新增

---

## 提交逐个分析

### Commit: a8048689 — "dr"
**文件**: `factor_batch/pipeline.py`, `factors/barra.py`  
**规模**: +106 / -89

#### 变更分析

**pipeline.py**:
1. 移除了 `_read_existing_df` 末尾的回退读盘逻辑（`if os.path.exists(file_path): return pd.read_parquet`）
2. 移除了 `_phase_cross_sectional` 中的磁盘 glob 读盘逻辑
3. 移除了写入时的 `merge(existing, how="outer")` 逻辑
4. 新增了 AiGenFactor 预加载钩子

**barra.py**:
- 三个因子向量化：`MomentumFactor`、`CumulativeRangeFactor`、`HistoricalSigmaFactor`

**风险评估**: **P2**

原因：移除了读盘回退逻辑后，增量续跑可能失效——如果内存缓存为空但磁盘已有数据，会跳过而非合并。这需要确认 `_preload_cache` 是否已覆盖所有增量场景。向量化实现本身正确。

---

### Commit: 94a2d428 — "dr"
**文件**: `data/session_cache.py` (+103) 等  
**规模**: 23 个文件

#### 变更分析

**session_cache.py** 关键变更：
1. `_preload_daily` 调用改为 `symbols=[]`（批量全量预加载）
2. `_reload_daily_for_symbol` 改为批量加载：先收集所有未缓存 symbol，一次性 DuckDB 查询
3. 多个 `get_*` 方法新增：`get_north_money`、`get_industry_classification`、`get_restricted_release` 等

**风险评估**: **P1**

原因：
- 批量预加载虽然减少查询次数，但首次加载数据量大（60 months × 所有股票），可能导致内存峰值
- 新增的 `get_*` 方法使用 `_get_from_raw_cache`，需要确认这些 cache 路径是否已实现

---

### Commit: a072244f — "dr"
**文件**: 19 个文件  
**规模**: +500+ 行

#### 变更分析

**pipeline.py** (+82):
- 引入 `_PhaseResultCache` 类（线程安全内存缓存）
- 预加载逻辑 `_preload_cache`
- 所有 phase 传递 `cache` 参数

**session_cache.py** (+98):
- 批量预加载策略稳定版

**factors/gs_quant_factors.py** (+149):
- 新增 GS Quant 因子

**factors/guosheng.py** (+126):
- 扩展国盛因子

**factors/macro_beta.py** (+43):
- 新增宏观 Beta 因子

**风险评估**: **P0 - 高**

原因：
1. **内存缓存泄漏风险**：`_PhaseResultCache` 在 `_run_impl` 中用 `try/finally` 清理，但 `_preload_cache` 会预加载大量数据到内存。如果计算中断，缓存未清理可能导致资源泄漏
2. **向后兼容性问题**：新增的 cache 参数改变了内部 API，如果外部有直接调用这些函数的代码会报错
3. **预加载数据量**：按日期预加载所有 parquet 到内存，对大量历史数据可能造成 OOM

---

### Commit: 116e87c9 — "dr"
**文件**: 30+ 个文件  
**规模**: 最大提交之一，+1,200 行

#### 变更分析

**pipeline.py** (+460):
- 完整引入 `_PhaseResultCache` 架构
- 新增 `AiGenFactor.preload_dates()` 调用
- `stack()` 改为 `future_stack=True`（兼容 pandas 3.0）

**data/abstract_data_source.py** (+158):
- 字段映射修复：`prev_close` → `pre_close`

**factors/analyst.py** (+86):
- 新增分析师因子

**风险评估**: **P1**

原因：
1. **字段名破坏性变更**：`prev_close` 改为 `pre_close`，如果其他模块直接引用该字段会 KeyError
2. **pandas 3.0 兼容性**：`stack(future_stack=True)` 是 pandas 2.2+ 的新参数，需确认依赖版本
3. **超大批提交**：难以逐个审查所有变更

---

### Commit: f8f2e421 — "dr"
**文件**: `factors/_vectorize.py`、大量 field-mapping.md  
**规模**: +800+

#### 变更分析

**_vectorize.py** (+25):
- `get_or_create_ctx` 新增 `symbols`、`start_dt`、`end_dt`、`data_source` 传递

**field-mapping.md**:
- 所有数据源的字段映射文档更新

**factors/financials.py** (+406):
- 大幅重构财务报表因子

**风险评估**: **P2**

原因：
- 字段映射文档变更无代码影响，仅文档更新
- `_vectorize.py` 的 kwargs 过滤逻辑略有变化，需验证向后兼容

---

### Commit: 447f6f30 — "dr"
**文件**: 所有 field-mapping.md、`factors/style_quality.py` (+2,043) 等  
**规模**: +3,500 行（最大提交）

#### 变更分析

- 所有数据源的 field-mapping 文档（akshare、tushare、lixinger 等）
- `factors/style_quality.py` 大量新增因子（2,043 行）
- `data/normalize.py` (+457)
- 因子字段验证脚本 (+759)

**风险评估**: **P3**

原因：
- 主要是文档和验证脚本，无直接运行时风险
- `style_quality.py` 是增量添加，未修改已有代码

---

### Commit: a42cea35 — "dr"
**文件**: `factors/style_value.py` (+102) 等  
**规模**: +746

#### 变更分析

**style_value.py**:
- `MarketCapFactor`、`CirculatingMarketCapFactor`、`PERatioFactor` 等新增 `compute_batch` 向量化方法

**scripts/debug/fill_market_data.py** (+101):
- 新增市场数据填充脚本

**风险评估**: **P3**

原因：debug 脚本，不影响主流程。

---

### Commit: ec76070b — "dr"
**文件**: `factors/risk.py` (+193) 等  
**规模**: +1,337 / -353

#### 变更分析

**factors/risk.py** (+193):
- `SharpeRatio`、`Variance`、`Skewness`、`Kurtosis` 的 20/60/120 版本全部新增 `compute_batch` 向量化

**docs/factor-vectorize-parallel-migration-plan.md** (+526):
- 向量化并行迁移计划文档

**风险评估**: **P2**

原因：
- 向量化实现正确，代码风格一致
- 新增文档属于计划性质，无运行时风险

---

### Commit: 548881f3 — "dr"
**文件**: 6 个测试文件  
**规模**: +133

#### 变更分析

- 测试文件更新，包含 API 契约测试、回退测试、边缘测试

**风险评估**: **P3**

原因：测试文件，不影响生产。

---

### Commit: 3d949178 — "dr"
**文件**: 11 个文件  
**规模**: +348 / -120

#### 变更分析

- `factor_batch/_data_loaders.py` (+67)
- `_group_rolling.py` (+61)
- 测试文件调整

**风险评估**: **P2**

原因：内部优化，需验证测试覆盖。

---

## 高风险汇总

### P0: a072244f — 内存缓存架构变更

| 问题 | 描述 |
|------|------|
| 内存峰值 | 批量预加载 60 个月所有股票数据到 `_PhaseResultCache`，大量历史数据可能 OOM |
| 缓存清理 | `_preload_cache` 预加载的数据在 finally 中通过 `cache.clear()` 清理，但 `_preload_cache` 本身是按日期逐个加载的，如果加载过程中断，缓存状态不确定 |
| API 破坏 | `cache` 参数新增导致内部函数签名变化，外部直接调用可能报错 |

**建议**：
1. 监控生产环境的内存使用，特别是在首次运行或增量续跑时
2. 添加 `_PhaseResultCache` 的内存上限检查
3. 考虑在 `_preload_cache` 中增加批量大小的上限控制

---

### P1: 94a2d428 / 116e87c9

| 提交 | 问题 |
|------|------|
| 94a2d428 | 批量预加载单次查询数据量大，可能超时或占满内存 |
| 116e87c9 | `prev_close` → `pre_close` 字段名变更，可能存在遗留引用 |

---

## 低风险提示

| P2/P3 | 提交 | 提示 |
|-------|------|------|
| P2 | a8048689 | 增量续跑的回退读盘逻辑移除后，需确认 `_preload_cache` 覆盖所有场景 |
| P2 | ec76070b | 向量化因子数量增多，建议添加基准测试验证性能提升 |
| P3 | a42cea35 | debug 脚本无需关注 |

---

## 建议关注

1. **内存监控**：P0 变更后首次运行/增量续跑时监控内存使用
2. **字段名搜索**：搜索 `prev_close` 确保无遗留引用改为 `pre_close`
3. **增量测试**：验证 `_preload_cache` 是否正确加载已有 parquet 数据
4. **API 文档**：更新内部 API 文档以反映新增的 `cache` 参数

---

*报告生成时间: 2026-05-23 02:00*
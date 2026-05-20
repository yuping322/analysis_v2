# Git 提交分析报告

> Status: frozen

**分析日期**: 2026-05-17  
**分析范围**: 最近 9 个提交（第 10 个提交 5f657a8 对象不可达，已跳过）  
**时间段**: 2026-05-15 14:41 ~ 2026-05-16 22:41  
**作者**: Agent (agent@local)

---

## 提交概览

| # | 提交 Hash | 日期 | 文件数 | +行 | -行 | 摘要 |
|---|-----------|------|--------|-----|-----|------|
| 1 | aa39dbe | 05-16 22:41 | 9 | +321 | -47 | Barra批量计算、SessionCache并发优化 |
| 2 | 0b25e94 | 05-16 22:17 | 8 | +173 | -46 | ETF数据接入、事件因子修复、Schema扩展 |
| 3 | 27d528a | 05-16 21:53 | 2 | +65 | -27 | factor_batch pipeline重构、base.py进度日志 |
| 4 | 25032f8 | 05-16 20:16 | 30 | +580 | -9195 | 移除factor_compute模块、新增CLI因子命令 |
| 5 | 5a96245 | 05-16 20:07 | 19 | +1110 | -127 | compute_all_factors脚本、SessionCache大规模重构 |
| 6 | 2143eb0 | 05-16 10:44 | 27 | +576 | -3674 | batch_engine重构、清理废弃脚本和测试 |
| 7 | 080af37 | 05-15 18:14 | 26 | +1033 | -2157 | pipeline Phase 0a自动检测、CLI工具提取 |
| 8 | d301969 | 05-15 17:10 | 22 | +3627 | -121 | 商业对比模块、因子池评估、审计模块 |
| 9 | 1bf8009 | 05-15 15:10 | 6 | +103 | -49 | 股票池重构、SQL参数化、pool CLI命令 |

> 注：Commit 6 的大量行变更主要来自格式化（分行）和脚本/测试文件删除。  
> 第 10 个提交 (5f657a8) 在 git log 中可见但对象不可达，疑似已被 GC。

---

## 逐提交详细分析

### Commit 1: aa39dbe — Barra 批量计算 & SessionCache 并发优化

**变更文件**: barra.py, session_cache.py, pipeline.py, discovery.py, core/utils.py, base.py, analyst_forecast_factors.py, macro.py, test_factor_batch.py

#### 关键变更

1. **barra.py** — 为 `BetaFactor` 和 `ResidualVolatilityFactor` 新增 `compute_batch` 方法，实现向量化批量计算（替代逐标的 for 循环），一次性获取指数日线和全量个股日线。

2. **session_cache.py** — 实现 double-check locking 模式用于批量加载，新增 `_empty_tables` 集合标记空表避免重复查询。

3. **pipeline.py** — 将 elapsed_seconds 计算移入 `_run_impl` 内部，添加 `SessionDataSource` 单例检测（避免重复创建）。

4. **discovery.py** — 重新组织因子类别映射：vol_/davol_/vstd_/vroc_/tvma_/tvstd_ 从 "risk" 移至 "technical"，移除 `_ratio` 后缀匹配。

5. **core/utils.py** — `calc_ttm()` 添加 `_warned` 类属性防止重复警告。

6. **base.py** — `compute_batch` 添加每 100 个标的的进度日志。

7. **analyst_forecast_factors.py** — 将 per-symbol 警告改为全局单次警告。

8. **macro.py** — `ShiborBetaFactor` 中 `shibor_change` 使用 `_read_col` 替代直接列访问。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | 并发安全问题 | `session_cache.py` 的 `_batch_load_table_on_miss` 在 `elif not load_event.is_set()` 分支中手动 `release()` + `acquire()` 锁。在 `with self._batch_lock:` 上下文管理器内部手动释放锁，虽然技术上可行（Python threading.Lock 非可重入），但 exit 时的二次 release 和 acquire 之间的窗口期存在竞态条件 — 另一个线程可能在窗口期内进入临界区读取不完整的数据。 |
| **P1** | SessionDataSource 重复创建 | `pipeline.py` 的 `_phase3_raw_and_expr` 现在检查 `isinstance(current_ds, SessionDataSource)` 避免重复创建。但如果 `current_ds` 是其他类型的 AbstractDataSource（如 Mock），会被强制覆盖，可能导致测试环境异常。 |
| **P2** | Barra compute_batch 参数处理 | `kwargs.pop("start_date", None)` 在方法签名没有显式声明 start_date 的情况下使用 pop，如果调用方通过位置参数传入会漏处理。同日 `pct_change(fill_method=None)` — fill_method 在 pandas 2.1+ 已弃用。 |
| **P2** | 因子类别重构影响面 | 所有 volume 系列因子的类别从 "volume" → "technical"。这会影响 `BATCH_CATEGORIES` 分类和 `compute_all_factors.py` 的类别过滤。测试 `test_factor_batch.py` 已同步更新，但需确认 `BATCH_CATEGORIES` 中是否移除了 "volume"。 |
| **P2** | Beta 计算数值稳定性 | `covariance.div(market_variance, axis=0)` 中 `market_variance.replace(0, np.nan)` 使用 replace 而非直接使用 `np.where` — pandas replace 对大 DataFrame 效率较低。 |
| **P3** | TTM 警告聚合 | `calc_ttm._warned` 是函数属性，不是线程安全的。虽然警告级别低，多线程下可能重复警告。 |

---

### Commit 2: 0b25e94 — ETF 数据接入 & 事件因子修复

**变更文件**: storage.py, session_cache.py, events.py, event.py, meta.py, base.py, macro.py, macro_beta.py

#### 关键变更

1. **storage.py** — 实现 `get_etf_daily()` 方法，从 Parquet 分区读取 ETF 日线数据，支持 count 参数。

2. **session_cache.py** — 新增 `_batch_load_table_on_miss()` 实现首次 miss → 全表批量加载（线程安全），新增 `_table_info` 元信息映射、`_MAX_LAZY_CACHE_BYTES=50MB` 阈值。

3. **events.py** — 修复多个事件因子：`RestrictedUnlockImpactFactor` 传 symbol 参数、`AuditOpinionScoreFactor` 格式化为多行字典。

4. **schemas** — event.py 和 meta.py 新增 `session_cache_enabled=True` 到 RESTRICTED_RELEASE、PERFORMANCE_FORECAST、AUDIT_OPINION、DIVIDEND 表。

5. **macro_beta.py** — 移除 `GoldBetaFactor` 的注册（5行删除）。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | gold_beta 注册被移除 | 提交在 macro_beta.py 中删除了 `FactorRegistry.register("gold_beta", GoldBetaFactor, ...)` 调用。如果下游代码或 CLI 引用了 gold_beta 因子，会导致因子不可用。该因子类定义仍保留但不再注册。 |
| **P2** | ETF 代码匹配逻辑 | `_etf_code_variants` 直接委托给 `_index_code_variants`，ETF 代码格式虽然与指数相似，但 ETF 可能包含 .OF 等后缀，当前实现仅匹配 .SH/.SZ 变体。 |
| **P2** | get_etf_daily 性能 | 使用 glob + 逐个 Parquet 读取 + concat 方式，对长日期范围效率低。未利用 DuckDB 的 hive_partitioning 读取优化。 |
| **P2** | session_cache_enabled 一致性 | 仅4个事件表启用了 session cache，但 `pledge_ratio`、`repurchase` 等表未启用。如果未来这些表被因子频繁访问，缓存未命中会导致每次都回退到 DuckDB。 |
| **P3** | 懒缓存阈值硬编码 | `_MAX_LAZY_CACHE_BYTES = 50MB` 硬编码，无法针对不同表调整。大 factor 表如 money_flow 可能被误排除。 |

---

### Commit 3: 27d528a — Pipeline 重构 & 进度日志

**变更文件**: factor_batch/pipeline.py, factors/base.py

#### 关键变更

1. **pipeline.py** — 重构 `_resolve_factors` 逻辑，消除 `config.factors` 检查的嵌套。

2. **base.py** — 为串行和并行计算路径添加进度日志（每100个标的），修复 `_comp` 函数的缩进错误（原代码 try 块未正确嵌套在函数体内）。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P0** | _comp 函数缩进已修复 | 修复前 `_comp` 的 `try` 语句与 `def` 同级缩进，导致函数体为空、try 块在模块级别执行。此修复解决了严重的逻辑错误。**这是正向变更**。 |
| **P3** | 进度锁开销 | `_done_lock` 每100个标的加锁一次，在大量标的场景下开销可忽略。实现正确。 |

---

### Commit 4: 25032f8 — 移除 factor_compute 模块

**变更文件**: 30个文件，+580/-9195行

#### 关键变更

1. **删除** `analysis_v2/factor_compute/` 整个模块（含 computer.py 2562行、backfill.py 1087行等），共计约 9000 行。

2. **新增** `cli_commands/factor/` 目录：`_compute_cmds.py`（277行）、`_meta_cmds.py`（245行）、`_eval_cmds.py`（迁移）、`_validate_cmds.py`（迁移）。

3. **更新** `factor_batch/pipeline.py`（13行）、`factors/base.py`（43行）以适配新结构。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | 大规模删除的引用完整性 | 删除 factor_compute 后，剩余代码中是否还有隐式引用？`factor_batch/pipeline.py` 和 `base.py` 已更新，但 `scripts/` 目录下可能有独立脚本仍在 `import analysis_v2.factor_compute`。同时 `factor_compute` 中的 `commercial_compare.py` 和 `pool.py` 功能已迁移到 `evaluation/`（commit 8 加入）。 |
| **P2** | CLI import 路径 | `_compute_cmds.py` 中的 `from analysis_v2.pipeline import submit_callable` — 需确认 `analysis_v2/pipeline/` 子包存在且包含 `submit_callable`。如不存在则运行时 ImportError。 |
| **P2** | 测试覆盖下降 | 删除 factor_compute 的同时删除了其测试。虽然后续 commit 6 也删了大量的 test 文件，但此 commit 本身已降低了测试覆盖。 |
| **P3** | _meta_cmds.py 功能完整 | 新增的 `_meta_cmds.py`（245行）实现了 factor CLI 的 list/info/categories 等功能，代码结构清晰。 |

---

### Commit 5: 5a96245 — compute_all_factors & SessionCache 大规模重构

**变更文件**: 19个文件，+1110/-127行

#### 关键变更

1. **compute_all_factors.py** — 新增根目录脚本，遍历 28 个因子类别依次调用 `analysis-v2 factor-batch`。

2. **session_cache.py** — 大规模重构（+326/-127）：拆分 `get_financial` 为 `_process_financial_cache_hit` + `_batch_load_financial_table`，新增 `_slice_by_date`、`_should_lazy_cache`、`_cache_stats` 字典。

3. **volume.py** — 21 个成交量因子类的 category 从 "volume" 统一改为 "technical"。

4. **candlestick.py**、**money_flow.py**、**price_position.py**、**trend_efficiency.py**、**volume_extended.py** — 小幅修改。

5. **docs/session_cache_fall_to_file_plan.md** — 新增 491 行设计文档。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | SessionCache 重构逻辑复杂 | `get_financial` 方法重构拆分了缓存命中路径和首次加载路径。新逻辑增加了多个分支（`_process_financial_cache_hit` 处理 TTM、列选择；`_batch_load_financial_table` 处理首次加载）。边缘情况：如果 `table_info` 为 None，`load_event.set()` 后返回 None，但调用方 `_process_financial_cache_hit` 期望 DataFrame。 |
| **P2** | flow_cols 从 list 改为 set | `_process_financial_cache_hit` 将 `flow_cols` 从 list 改为 set，改变了迭代顺序。虽然不影响功能（只是 `in` 检查），但 TTM 计算的列处理顺序不再确定。 |
| **P2** | compute_all_factors 错误处理 | 使用 `subprocess.Popen` 调用 CLI，通过 `_stream_output` 读取输出。如果子进程卡死（如 DuckDB 锁等待），父进程无限等待。`subprocess.run` 带 timeout 会更安全。 |
| **P3** | 日志写入 logs/ 目录 | 符合 CLAUDE.md 规范（日志不放入项目根目录）。 |

---

### Commit 6: 2143eb0 — batch_engine 重构 & 代码清理

**变更文件**: 27个文件，大量代码删除

#### 关键变更

1. **batch_engine.py** — 大量格式化变更（分行 imports、函数签名、长行折行），扩展 `_BATCH_GROUPS` 字典内容。

2. **core/fin_cache.py** — 新增 35 行财务缓存模块。

3. **清理** — 删除 20+ 个脚本文件（`scripts/backfill_factors_2020_2024.py`、`scripts/compute_guosheng_factors.py` 等）和 30+ 个 debug/profile 脚本。

4. **测试删除** — `tests/test_factor_compute_full.py`（489行）、`tests/commercial/test_integration.py`（60行）、`scripts/verify_batch_equivalence.py`（155行）。

5. **文档更新** — CLAUDE.md, README.md, 多个 docs/ 文件。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | 测试覆盖大幅下降 | 删除了 489 行的 `test_factor_compute_full.py` 和 60 行的 `test_integration.py`。结合 commit 4 删除 factor_compute 模块，该测试本已失效，但总测试覆盖面积减少了约 700+ 行。已存在的 `tests/test_factor_batch.py`（8行修改）成为主要测试文件。 |
| **P2** | BATCH_GROUPS 因子名拼写风险 | 扩展后的 `_BATCH_GROUPS` 包含数百个因子名。任何拼写错误都会导致因子静默跳过，不会报错。 |
| **P2** | profile/debug 脚本删除 | `scripts/debug/profile_compute.py`、`profile_factor_compute.py` 等性能分析脚本被删除。虽然这些是调试用临时脚本，但未来类似性能问题排查会缺少现成工具。 |
| **P3** | CLAUDE.md 更新 | 更新了项目指令文档，删除了 `factor_compute` 相关引用。一致性良好。 |

---

### Commit 7: 080af37 — Pipeline Phase 0a 自动检测 & CLI 工具提取

**变更文件**: 26个文件，+1033/-2157行

#### 关键变更

1. **pipeline.py** — 新增 Phase 0a：自动检测损坏 Parquet 文件和全 NaN 列，自动重命名损坏文件以触发重算。改进了交易日退避逻辑（start + end 双向退避）。为每个 Phase 添加独立耗时日志。

2. **core/cli_utils.py** — 新增 245 行 CLI 工具模块（`_print_table`、`_to_json`、`_to_human` 等）。

3. **evaluation/__init__.py** — 移除 commercial_compare 和 pool 相关代码（功能已迁移到独立模块）。

4. **factor_compute** — 删除 `commercial_compare.py`（1129行）、`pool.py`（552行）、简化 `cli_utils.py`（-261行）。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | Phase 0a 损坏检测可能误判 | 自动检测损坏 Parquet 的逻辑在 `_get_existing_cols` 中实现。如果 Parquet 文件损坏但 pandas 仍能部分读取（返回不完整数据），可能不会被检测到，导致使用损坏数据。rename 操作改变了文件系统但未写入审计日志。 |
| **P2** | 交易日双向退避可能超出范围 | 原逻辑只在 start_date 非交易日时退避，现在 start 和 end 都退避。如果 start 退避到更早日期，end 退避到更晚日期，实际计算的日期范围可能超出用户预期。 |
| **P2** | cli_utils 东宽字符计算 | `_display_width` 使用 `unicodedata.east_asian_width` 计算字符宽度，正确但仅在 `_print_table` 中使用。如果后续改成其他输出格式，宽度计算可能丢失。 |
| **P3** | 日志改进 | 为每个 Phase 添加了独立耗时和状态日志，可观测性显著提升。 |

---

### Commit 8: d301969 — 商业对比 & 因子池 & 审计模块

**变更文件**: 22个文件，+3627/-121行

#### 关键变更

1. **evaluation/commercial_compare.py** — 新增 805 行商业数据对比模块，含 DuckDB 批量读取、因子计算、与商业 CSV 对比。

2. **evaluation/pool.py** — 新增 552 行因子池评估（`run_factor_pool`）。

3. **evaluation/audit.py** — 新增 421 行审计模块。

4. **factor_batch/_group_rolling.py** — 新增 734 行向量化分组滚动计算（底层性能模块）。

5. **factor_batch/batch_engine.py** — 扩展 248 行（与 commit 6 重叠）。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | SQL 注入风险（中等） | `commercial_compare.py` 的 `_compute_batch_factors_impl` 使用 f-string 拼接 SQL：`f"'{f.replace(chr(39), chr(39) + chr(39))}'"` 转义单引号。虽然 symbols 来自内部数据源（非用户直接输入），但这种手动转义容易遗漏边缘情况。建议改用 DuckDB 参数化查询。 |
| **P2** | 大数据量内存风险 | `commercial_compare.py` 一次性将全市场日线数据读入 DuckDB DataFrame。对于 5000+ 股票 × 250 天 × 8 列的数据，内存使用可能超过 1GB。虽然有 gc.collect()，但未设置内存上限。 |
| **P2** | group_rolling NaN 处理 | 新增的 `_group_rolling.py` 是性能关键模块。向量化分组计算中 NaN 传播行为需要验证 — 如果某个标的在某天的数据缺失，滚动窗口结果是否正确传递 NaN？ |
| **P3** | 模块化良好 | evaluation 功能从 factor_compute 迁移到独立的 evaluation/ 模块，遵循了项目的架构分层（Layer 0→1→2→3 单向依赖）。 |

---

### Commit 9: 1bf8009 — 股票池重构 & SQL 参数化

**变更文件**: 6个文件，+103/-49行

#### 关键变更

1. **core/symbols.py** — 股票池名称从 "small"、"small_25" 改为 "SMALL"、"SMALL_25"（大写化）。`get_stock_pool` 失败时从返回空列表改为 fallback 到 `_read_all_symbols_txt()`。SQL 查询从字符串插值改为参数化查询（`?` 占位符）。

2. **cli_commands/pool.py** — 新增 33 行 pool CLI 命令。

3. **factor_batch/cli.py, pipeline.py** — 小幅适配。

#### 风险评估

| 级别 | 问题 | 详情 |
|------|------|------|
| **P1** | 股票池名称破坏性变更 | STOCK_POOL_CONFIG 中的键从 "small" → "SMALL"、"small_25" → "SMALL_25"。CLI 命令 `pool.py` 中 `args.pool.upper()` 做了容错，但任何直接使用 `get_stock_pool("small")` 的代码会抛出 ValueError。需全局搜索确认没有残留的小写引用。 |
| **P2** | Fallback 改变行为语义 | `get_stock_pool` 在无法找到成分股时从返回 `[]` 改为 fallback 到 `_read_all_symbols_txt()`。这意味着以前显式空池的场景现在会静默返回全量股票列表，可能导致计算范围意外扩大。 |
| **P1** | SQL 参数化改进 | `_filter_by_market_cap` 从 f-string SQL 改为参数化查询。**这是正向安全改进**，消除了潜在的 SQL 注入风险。 |
| **P3** | lru_cache 移除 | 移除了 `from functools import lru_cache`（未使用的导入），代码清理。 |

---

## 汇总统计

### 变更规模

| 指标 | 数值 |
|------|------|
| 分析提交数 | 9 |
| 总变更文件次 | ~169 |
| 总新增行数 | ~7,588 |
| 总删除行数 | ~15,373 |
| 净代码变化 | -7,785 行（净减少） |
| 涉及核心模块 | core, data, factors, factor_batch, evaluation, cli_commands, pipeline |

### 风险分布

| 等级 | 数量 | 说明 |
|------|------|------|
| P0 | 1 | commit 3 修复了 `_comp` 函数的致命缩进错误（正向） |
| P1 | 10 | 高优先级：并发安全、破坏性变更、模块删除引用完整性、SQL 注入 |
| P2 | 16 | 中优先级：性能、类别重构影响面、测试覆盖下降、错误处理 |
| P3 | 8 | 低优先级：代码风格、日志改进、文档更新 |

### 涉及模块热力图

| 模块 | 提交涉及次数 | 风险等级 |
|------|-------------|---------|
| session_cache.py | 3 (commit 1, 2, 5) | P1 — 并发安全 |
| factors/base.py | 5 (commit 1, 2, 3, 4, 7) | P0 — 缩进修复 |
| factor_batch/pipeline.py | 5 (commit 1, 3, 4, 7, 9) | P1 — Phase 0a 检测 |
| factor_batch/batch_engine.py | 2 (commit 6, 8) | P2 — 格式化为主 |
| core/symbols.py | 1 (commit 9) | P1 — 破坏性变更 |
| factors/barra.py | 1 (commit 1) | P2 — 批量计算新功能 |
| evaluation/* | 2 (commit 7, 8) | P2 — 新模块质量 |
| cli_commands/factor/ | 1 (commit 4) | P2 — import 路径 |

---

## 建议关注的高风险提交

### 1. Commit 4 (25032f8) — 移除 factor_compute 模块

**风险**: 删除 9000+ 行代码，模块级重构。建议：
- 全局搜索 `factor_compute` 引用确认无遗漏
- 检查 `scripts/` 下独立脚本是否有死引用
- 运行完整测试套件 `pytest -v` 确认无 import 错误

### 2. Commit 5 (5a96245) — SessionCache 大规模重构

**风险**: 缓存层核心逻辑重写，涉及财务数据加载路径。建议：
- 重点测试 `get_financial` 的 TTM 计算、缓存命中和首次加载路径
- 验证 `_batch_load_financial_table` 在 table_info 为 None 时的行为
- 用真实数据跑一次完整 factor-batch 运行

### 3. Commit 1 (aa39dbe) — 并发安全问题

**风险**: `_batch_load_table_on_miss` 的锁管理模式存在竞态窗口。建议：
- 重构为使用 `threading.Condition` 或 `with lock: if not loaded: load(); event.set()` 的更安全模式
- 或使用 `concurrent.futures` 的 future 模式替代手动事件 + 锁

### 4. Commit 9 (1bf8009) — 股票池名称破坏性变更

**风险**: SMALL/SMALL_25 大小写变更。建议：
- `grep -r "get_stock_pool.*small" analysis_v2/ scripts/ tests/` 确认无小写调用
- `grep -r '"small"' analysis_v2/` 确认配置文件无残留

### 5. Commit 8 (d301969) — commercial_compare SQL 拼接

**风险**: SQL 字符串拼接虽已转义但仍有隐患。建议：
- 将 f-string SQL 改为 DuckDB 参数化查询（参考 commit 9 的做法）
- 添加输入长度/格式校验

---

## 整体评估

本批次 9 个提交呈现明显的**架构演进**特征：

1. **模块重组**: factor_compute 模块退役，功能分散到 evaluation、factor_batch、cli_commands/factor 等更合适的层级。
2. **性能优化**: SessionCache 引入批量首次加载、Barra 因子向量化、group_rolling 底层加速。
3. **代码清理**: 净删除 ~7800 行（包括废弃脚本、死代码、重复逻辑）。
4. **安全改进**: commit 9 的 SQL 参数化是显著的安全提升。

**主要关注点**: SessionCache 的并发模式（commit 1/2/5）、factor_compute 删除的引用完整性（commit 4）、测试覆盖的显著下降（commit 4/6）。

**建议**: 在下次运行 factor-batch 全量计算前，先执行一次完整的 `pytest -v` 测试套件和 `mypy analysis_v2/` 类型检查。

# Edge Case 测试报告：数据缺失 — daily_job 日批处理管道

**日期**: 2026-04-27
**分支**: `edge-case-tests-2026-04-27-2307`
**测试文件**: `tests/test_edge_case_data_missing_20260427.py`

---

## 1. 选择的测试角度及原因

**角度**: 数据缺失（Missing Data）

**选择原因**: 根据 `docs/test_quality_coverage_audit.md` Section 1.2，`daily_job/` 日批处理管道中的 3 个核心模块 **完全没有测试覆盖**：

- `daily_job/runner.py` — 整个系统的核心执行入口（`python -m analysis_v2.daily_job.runner`），负责加载数据、计算因子、写入缓存
- `daily_job/data_loader.py` — 批量数据加载器，持有所有数据源
- `daily_job/factor_computer.py` — 因子计算器，后处理逻辑

这些模块在之前的 8 轮 edge case 测试中从未被触及，是系统中最高风险的未测试区域。

**现实场景**:
- 新指数无成分股（symbols 为空列表）
- 数据源 API 部分超时（日线正常但估值 API 不可用）
- 历史数据列缺失（某些股票只有 OHLC 没有 volume）

---

## 2. 测试用例摘要

### 测试 1：空符号列表（Empty Symbol List）

| 项目 | 内容 |
|------|------|
| 测试什么 | `DataLoader.load_all`、`FactorComputer.compute`、`run_daily` 在 `symbols=[]` 时的行为 |
| 预期行为 | DataLoader 返回空 DataFrame，FactorComputer 返回空结果，runner 应提前中止并返回 error 状态 |
| 实际结果 | **通过** — 3 个测试全部通过，代码正确处理空符号列表 |

**发现的薄弱环节**:
- `runner.py` 中 `loader.has_data` 的检查依赖 `_daily_by_symbol` 字典，当 symbols 为空时 `has_data=False`，runner 正确地返回 error。但 runner 没有显式处理 `symbols=[]` 的边界条件，而是间接依赖 load_all 的结果。
- `FactorComputer.compute` 当 `symbols=[]` 时，`FactorRegistry.compute_factors_batch` 返回空字典，`_merge_results` 返回空 DataFrame，代码路径正确但未添加任何保护性日志。

### 测试 2：部分列缺失（Partial Column Missing）

| 项目 | 内容 |
|------|------|
| 测试什么 | DataLoader 加载的 daily 数据中缺少 `volume` 列时，下游代码的行为 |
| 预期行为 | 加载步骤不应崩溃；因子计算应通过 error 收集机制记录失败，而非传播异常 |
| 实际结果 | **通过** — 3 个测试全部通过 |

**发现的薄弱环节**:
- `data_loader.py` 的 `_load_daily` 直接拼接数据源返回的 DataFrame，不校验必需列的存在性。缺少 volume 列的 DataFrame 会被接受并存储，下游需要 volume 的因子会静默失败（被 error 收集机制捕获）。
- `get_raw_data` 方法通过 `f"raw_{k}"` 前缀重命名所有列，不区分 OHLCV 和非 OHLCV 列，可能导致原始数据中包含非预期字段。
- **Pandas FutureWarning**: `factor_computer.py:336` 使用了已废弃的 `stack()` API，会在 pandas 2.1+ 中移除。

### 测试 3：数据加载部分失败（Partial Data Load Failure）

| 项目 | 内容 |
|------|------|
| 测试什么 | `load_all` 中部分数据源抛异常（如估值 API 超时），部分成功时的行为 |
| 预期行为 | load_all 继续执行，成功的部分返回数据，失败的部分返回空；has_data 在 daily 失败时应为 False |
| 实际结果 | **通过** — 3 个测试全部通过 |

**发现的薄弱环节**:
- `data_loader.py` 的 `_track_load` 方法对非 DataFrame/非 DatetimeIndex 类型的数据统一标记为 "failed"，但 `load_all` 没有在任何阶段检查 `stats["failed"]` 并决定是否中止。即使所有 17 个数据源全部失败，`load_all` 也不会抛出异常。
- `_build_daily_index` 在 `daily` 为空时直接 return，但 `_daily_by_symbol` 已经是空字典，不会有问题。然而如果 `daily` 存在但缺少 `symbol` 列，`_daily_by_symbol` 也会是空的，`has_data` 返回 False，这是正确的。
- **Pandas FutureWarning**: `factor_computer.py:367` 同样使用了已废弃的 `stack()` API。

---

## 3. 测试结果总览

| 测试类 | 测试数量 | 通过 | 失败 |
|--------|----------|------|------|
| TestEmptySymbolList | 3 | 3 | 0 |
| TestPartialColumnMissing | 3 | 3 | 0 |
| TestPartialDataLoadFailure | 3 | 3 | 0 |
| **合计** | **9** | **9** | **0** |

所有 9 个测试全部通过，没有发现导致程序崩溃的 bug。

---

## 4. 发现的薄弱环节（非崩溃性，但值得改进）

1. **缺少输入校验**: `run_daily` 和 `DataLoader.load_all` 没有在入口处校验 `symbols` 列表，空列表会一路传递到数据加载层才被间接处理。建议在入口添加 `if not symbols: return {"status": "error", "reason": "empty_symbols"}`。

2. **无 fail-fast 机制**: `load_all` 中即使所有数据源全部失败，也不会抛出异常或返回错误状态。`_track_load` 收集了失败计数但没有被消费。建议在 `load_all` 末尾添加关键数据源（如 daily）的 fail-fast 检查。

3. **列存在性校验缺失**: `_load_daily` 不校验返回的 DataFrame 是否包含预期的 OHLCV 列。下游因子计算依赖这些列名，缺少校验意味着列名变更会静默导致因子计算失败。

4. **Pandas 2.1+ 兼容性**: `factor_computer.py` 的 `stack()` 调用将在 pandas 2.1+ 中被移除，需要替换为 `stack(future_stack=True)`。

5. **每日 job 管道无集成测试**: 之前的审计报告提到 runner.py 是核心执行入口但没有任何测试。本测试通过 mock 覆盖了部分路径，但缺少端到端的集成测试（使用 MockDataSource）。

---

## 5. 与已有测试的重叠分析

使用 `grep` 确认本测试文件的角度与已有测试无重叠：

- `test_edge_case_divzero_20260426.py` — 覆盖除零、空数据（针对 signals/risk 层），未覆盖 daily_job 管道
- `test_edge_case_extreme_20260426.py` — 覆盖极端数值
- `test_edge_case_index_20260426.py` — 覆盖索引异常
- `test_edge_case_sparsity_memory_suspension_20260427.py` — 覆盖稀疏性和内存，使用 `preprocess.py` 函数，不覆盖 `daily_job/` 模块
- `test_edge_case_cache_concurrency_time_20260426.py` — 覆盖缓存并发
- `test_edge_case_type_cache_crossmarket_20260427.py` — 覆盖类型污染

本测试是唯一针对 `daily_job/` 管道模块（`runner.py`、`data_loader.py`、`factor_computer.py`）的 edge case 测试。

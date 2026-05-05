# Edge Case 测试报告：daily_job 管道端到端病理输入

**日期**: 2026-04-27
**分支**: `edge-case-20260427-1404-v2`
**测试文件**: `tests/test_edge_case_pipeline_20260427.py`
**测试 Runner**: `tests/run_edge_case_pipeline_20260427.py`

---

## 1. 选择的测试角度及原因

**角度**: 日批处理管道 (`daily_job/runner.py` + `data_loader.py` + `factor_computer.py`) 端到端病理输入

**选择原因**: 根据 `docs/test_quality_coverage_audit.md` Section 1.2，`daily_job/` 目录下的 3 个核心模块 **零测试覆盖**：

- `daily_job/runner.py` — 系统的日批执行入口
- `daily_job/data_loader.py` — 批量数据加载器（17 个数据源）
- `daily_job/factor_computer.py` — 因子计算器，后处理逻辑

这些模块在之前的 12 轮 edge case 测试中从未被触及。

**病理输入类别**:
1. **符号列表类型污染** — `symbols = []`, `[None]`, `[123]`, `['']`
2. **管道输入验证缺失** — 空因子列表、重复符号
3. **管道入口日期格式** — `'2025/04/31'`, `'yesterday'`, `'2099-12-31'`

---

## 2. 测试用例摘要

### 测试 1：DataLoader 病理符号列表

| 项目 | 内容 |
|------|------|
| 测试什么 | `DataLoader.load_all(date, symbols)` 接受 `[]`, `[None]`, `[123]`, `['']` |
| 预期行为 | 优雅处理，不崩溃；空列表返回 `has_data=False` |
| 实际结果 | **通过** (4/4) |

**发现的薄弱环节**:
- `load_all` 对 `symbols=[]` 仍遍历 17 个数据源加载函数（不必要的 I/O）
- 对 `[None]` 和 `[123, 456]` **没有输入验证**
- 对 `['']` 同样没有验证

### 测试 2：FactorComputer 病理输入

| 项目 | 内容 |
|------|------|
| 测试什么 | `FactorComputer(factor_names=[])` 空因子列表 + 重复符号 |
| 预期行为 | 空因子列表返回空结果；重复符号去重 |
| 实际结果 | **通过** (2/2) |

**发现的薄弱环节**:
- 空因子列表直接返回空 DataFrame，缺少保护性日志
- 重复符号去重由 FactorRegistry 处理，FactorComputer 本身没有去重逻辑

### 测试 3：run_daily 病理日期格式

| 项目 | 内容 |
|------|------|
| 测试什么 | `run_daily(date, symbols)` 接受 `'2025/04/31'`, `'yesterday'`, `'2099-12-31'` |
| 预期行为 | 应验证日期格式，不合法时返回 error 状态 |
| 实际结果 | **通过** (3/3) — runner 没有崩溃 |

**发现的薄弱环节（重要）**:
- `run_daily` **完全没有日期格式验证**
- 直接将 `date` 字符串传递给缓存 key 和数据加载器
- 不合法日期在 mock 环境下表现为 `has_data=False`，掩盖了验证缺失

---

## 3. 测试结果总览

| 测试类 | 测试数量 | 通过 | 失败 |
|--------|----------|------|------|
| TestDataLoaderPathologicalSymbolLists | 4 | 4 | 0 |
| TestFactorComputerPathologicalInputs | 2 | 2 | 0 |
| TestRunDailyPathologicalDates | 3 | 3 | 0 |
| **合计** | **9** | **9** | **0** |

---

## 4. 发现的 Bug / 薄弱环节

### Bug 1: 无日期格式验证（中等风险）
- **位置**: `daily_job/runner.py:run_daily()`
- **描述**: 不接受任何字符串作为日期，包括 `'2025/04/31'`, `'yesterday'`, `''`
- **影响**: 缓存 key 不一致，数据源 API 可能返回错误
- **建议**: 添加 `datetime.strptime(date, '%Y-%m-%d')` 验证

### Bug 2: 符号列表无类型验证（中等风险）
- **位置**: `daily_job/data_loader.py:load_all()`
- **描述**: 不接受 `[None]`, `[123]`, `['']` 等非字符串列表
- **影响**: 非字符串符号传递给数据源 API，可能导致查询注入
- **建议**: 在入口添加类型验证

### Bug 3: 空列表执行完整数据加载循环（低风险）
- **位置**: `daily_job/data_loader.py:load_all()`
- **描述**: `symbols=[]` 时仍遍历 17 个数据源
- **建议**: 添加 `if not symbols: return {}` 快速路径

### Bug 4: FutureWarning — `stack()` API 已废弃（低风险）
- **位置**: `daily_job/factor_computer.py`
- **描述**: 使用已废弃的 pandas `stack()` API

---

## 5. 结论

`daily_job` 管道在**不崩溃**方面表现良好。但存在多处**输入验证缺失**和**静默失败**问题。最需要修复的是在 `run_daily` 入口添加日期格式验证。

# ADR-0006: api 门面与 qsearch 消费契约

> **状态**: 已实施（Phase 0-2 完成，Phase 3 因子文件契约待做） | **类别**: ADR | **更新**: 2026-07-17

**决策者**: @fengzhi

---

## 背景

analysis_v2 与独立的 qsearch 项目（因子发现实验室：搜索算法、初筛、治理台账）分工：
qsearch 负责海量、临时、允许粗糙的因子搜索代码；analysis_v2 是稳定基础库 + 策略宿主，
向 qsearch 暴露评估/回测/数据能力。

若不设边界，历史已经证明会发生什么——qsearch 曾因 analysis_v2 全量评估太慢，自建了
一整套评估/回测/组合/治理，与 analysis_v2 越长越像，双份维护成本失控（见
`docs/design/foundation_consolidation_plan_20260717.md` 背景）。本次收敛（GA 挖掘/
alpha-lab 管道退役，见同文档 Phase 0-1）把 analysis_v2 内部的重复实现收拢为一份，
Phase 2 在此基础上建一个显式、稳定、够快的门面，防止历史重演。

## 决策

### 1. `analysis_v2.api` 是唯一允许 qsearch 消费的入口

`analysis_v2.api`（`do()` 统一入口 + 直接函数导入两种方式）是 qsearch 唯一允许
`import` 的 analysis_v2 模块。门面之外的一切（`core/`、`evaluation/statistics/`
内部实现、`backtesting/` 内部细节等）都是实现细节，不承诺稳定，可以在不通知的情况下
重构/改名/删除。

analysis_v2 侧的反向规则同样重要且已由 `tests/test_architecture.py::
test_no_qsearch_import` 强制：analysis_v2 永远不 `import qsearch`。两个项目之间没有
除 `analysis_v2.api` 之外的耦合面。

### 2. 七个新增门面任务，两级评估漏斗

在已有的 18 个 `do()` 任务（`load_factors`、`evaluate_factors`、`walkforward` 等，
面向 analysis_v2 自身研究流程）之外，新增七个任务，专为 qsearch 的两级评估漏斗设计：

| 任务 | 委托对象 | 漏斗层级 |
|---|---|---|
| `screen_factors` | `core.fast_ic.fast_ic_eval` | 第一级：快档初筛，批量、秒级 |
| `walk_forward_ic` | `evaluation.statistics.robustness.walk_forward_ic.run_walk_forward_ic` | 第二级：IC 级 walk-forward |
| `fdr_select` | `evaluation.statistics.significance.fdr.FDRController` | 第二级：多重检验校正 |
| `certify_factor` | `evaluation.reporting.oos_certificate.generate_oos_certificate` | 第二级：OOS 发证（权威） |
| `backtest_weights` | `backtesting.strategy_runner.execute_weights`（ADR-0005 执行核） | 回测真值唯一入口 |
| `eval_expression` | `factors.expression.evaluator.evaluate_panel_expression` | 表达式求值 |
| `factor_manifest` | `core.factor_cache.FactorCache.list_available_with_dates` | 因子清单（Phase 3 落盘对应） |

七个任务全部是**薄包装**：pandas/dict 进，dict 出，不隐式读写 `data_cache`，无新数学。
`screen_factors`/`walk_forward_ic`/`certify_factor` 三级对应"初筛→选择→发证"，其中
`screen_factors`（快）与 `certify_factor`（慢、权威）的速度差是刻意设计——这正是
`docs/design/foundation_consolidation_plan_20260717.md` 里"两级评估漏斗"要解决的
历史问题：没有快档，qsearch 就没有理由不自建评估。

### 3. 稳定性契约与 semver

`analysis_v2.api.__api_version__`（当前 `"1.0.0"`）标记门面的稳定版本。签名的**参数
名集合**（哪些必选/可选）被 `tests/api/test_api_contract.py::
test_facade_signature_locked` 锁定；默认值可以自由演进（不算破坏性变更）。移除/改名
参数、改变行为语义属于破坏性变更，必须同一 PR 内 bump `__api_version__` 主版本号。

`tests/api/test_api_contract.py` 同时强制：
- 七个任务全部可通过 `do(<task_name>, ...)` 调用（不只是可以直接 import）
- 七个任务全部在 `cli_commands/api.py::TASK_DESCRIPTIONS`/`TASK_EXAMPLES` 中登记
  （否则 `analysis-v2 api` 命令会静默漏掉）
- 全部对非法输入 `raise ValueError`，不返回哨兵值（空 dict/None）——跨越 api 边界
  的调用方需要显式失败信号

### 4. 表达式求值边界层显式失败

`factors/expression/evaluator.py::evaluate_panel_expression` 内部实现对不安全表达式
返回全 NaN（内部调用方在完整评估管线里，NaN 会自然被下游过滤，这是一个合理的内部
容错）。但 `api.eval_expression` 在门面层改为显式 `raise ValueError`——跨边界调用方
需要知道自己的表达式被拒绝了，而不是拿到一个看起来"合法但没有信号"的空结果。这是门面
层的一处刻意行为差异，不是与内部实现的不一致 bug。

### 5. 快档吞吐基准——历史教训的直接检验

`tests/api/test_api_contract.py::test_screen_factors_throughput_benchmark`
（`@pytest.mark.slow`）：500 因子 × 500 股 × 2 年合成面板，`screen_factors` 必须在
300 秒内完成。这不是一个任意选的性能目标，而是直接对应"qsearch 因为 analysis_v2
评估太慢而自建评估"这段历史——如果这个基准不达标，门面在事实上就没有交付它存在的
理由，无论正确性测试是否通过。

实测中，`core.fast_ic.fast_ic_eval` 的原始实现（逐因子调用
`core.ic_core.cross_sectional_ic`，其内部是逐日期调用 `scipy.stats.spearmanr` 的
Python 循环）在该基准下耗时 391 秒，超出预算。修复：`core/fast_ic.py` 新增
`_vectorized_rank_ic()`——用 `DataFrame.rank(axis=1)` + 向量化的 Pearson-on-ranks
公式一次性计算全部日期的截面 IC，避免逐日 Python 循环。已用带 NaN/常数行/覆盖不足
边界的合成面板验证与 `ic_core.cross_sectional_ic` 数值等价（差异 < 1e-9，含 NaN
位置完全一致）。

**这个向量化版本刻意没有替换 `core/ic_core.py::cross_sectional_ic` 本身**——那是
全仓库唯一的截面 IC 实现（`tests/test_architecture.py::test_no_new_spearmanr_ic`
强制），改动它会影响所有调用方的数值路径，风险/收益比不划算。`_vectorized_rank_ic`
是 `core/fast_ic.py` 内部的性能优化细节，只服务于 `fast_ic_eval`（进而服务于
`screen_factors`），不对外暴露。

### 6. Phase 3 待办：因子文件契约

`factor_manifest` 任务与 `analysis-v2 data manifest` CLI 命令共享同一段扫描逻辑
（`FactorCache.list_available_with_dates`），后者额外把结果落盘为
`data_cache/factors/manifest.json`。因子目录 schema 文档、as-of 纪律声明、PIT 抽验
接入、双边 fixture roundtrip 测试是 Phase 3 的工作，本 ADR 覆盖的门面本身（Phase 2）
已完整交付。

## 验证

- `tests/api/test_api_contract.py`：37 个非 slow 契约测试（签名锁定、do() 注册、
  CLI 登记、错误语义）+ 1 个 slow 吞吐基准，全部通过。
- `tests/evaluation/test_walk_forward_ic.py`：19 个测试，含黄金数值对照
  （与手工按文档算法计算的结果比对，容差 1e-9）。
- `tests/core/test_fast_ic.py`：45 个既有测试全部通过（`_vectorized_rank_ic` 替换
  验证未破坏 `fast_ic_eval` 的既有边界行为覆盖：NaN、inf、非标准索引等）。
- 七个门面函数逐一手工烟测（`screen_factors` → `fdr_select` → `walk_forward_ic`/
  `certify_factor` → `backtest_weights`，`eval_expression` 含不安全表达式拒绝路径）。

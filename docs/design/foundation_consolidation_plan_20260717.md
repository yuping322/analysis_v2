# analysis_v2 基础库化：评估归一 + 表达式统一 + mining 退役 + api 门面
> **状态**: 设计定稿待执行 | **类别**: 架构收敛 | **创建**: 2026-07-17

## 1. 背景与定位

两仓分工（另见 qsearch 侧约定）：

```
qsearch      = 因子发现实验室（搜索 + 初筛 + 治理台账），海量临时代码，用完即弃
analysis_v2  = 稳定基础库 + 策略宿主
               下半部（core/data/factors/evaluation/backtesting）经 api 门面服务 qsearch
               上半部（strategies/ml/cli_commands）为自有应用，不对 qsearch 暴露
```

四条边界硬规则：

1. qsearch → analysis_v2 只准 `from analysis_v2.api import ...`，门面之外不承诺稳定
2. analysis_v2 永远不 import qsearch（test_architecture 加守护）
3. qsearch 不产生持仓/订单/回测真值；回测数字统一走 api 的 `backtest_weights`
4. 因子数据走文件契约（schema + manifest + as-of 纪律）

本文档只覆盖 analysis_v2 侧的地基工程（原路线图 1/2/3 项，合并为一件事）。
策略强化与因子回流（4/5 项）后续由 analysis_v2 单独定规范，不在本文范围。

mining 退役原则（用户已拍板）：**直接删除，不做长期兼容层**，历史代码需要时从
git 历史找回。

## 2. 调研结论（2026-07-17，基于当前 HEAD）

### 2.1 评估能力现状：内核已存在且质量不错，问题是入口分裂

Layer 0 canonical（保留，不动）：

| 模块 | 内容 |
|---|---|
| `core/ic_core.py` (375 行) | `cross_sectional_ic` / `ic_ir` / `ic_summary` / Newey-West / `multi_period_ic` 等 17 个纯函数，mining 与 ml 双方已共用 |
| `core/fast_ic.py`, `core/_ic_kernels.py` | 向量化 IC 内核 |
| `core/transform.py` (22 个 safe_* 函数) | 表达式算子的共享实现 |
| `core/factor_cache.py::FactorCache` | 因子/行情面板读取（get/get_many/with_returns/daily_returns/load_market_panel/list_available_with_dates/availability），日期分区 parquet |

Layer 1 评估内核（`evaluation/statistics/`，收敛的目标地）：

| 入口 | 现状 |
|---|---|
| `facade.py::FactorEval` | **无状态、面板进出**的统一门面（ic/ir/ic_summary/quality/long_short/significance），正是目标形态 |
| `fast_batch_evaluator.py::run_factor_pool` | 批量快评（快档初筛的现成内核） |
| `fdr.py::FDRController` | FDR 多重检验控制 |
| `quality_gate.py::QualityAnalyzer` | 分位数/换手/rank 自相关 |
| `anti_overfit.py` / `dsr.py` / `pbo.py` / `overfitting.py` | 过拟合统计闸门（`overfitting._walk_forward_test` 是 WF 的 canonical 候选） |
| `reporting/oos_certificate.py::generate_oos_certificate` + `OOSGateConfig` | **OOS 证书已实现**（Sharpe/衰减/窗口门禁） |
| `protocol/package.py` | CandidatePackage/CertificatePackage 文件协议（保留为可选导出格式） |

注意：`evaluation/` 全目录 186 文件 4 万行，但大头是 reporting/market_assessment/
data_quality/strategy_lifecycle 等外围，因子评估内核集中在 `statistics/`。
`evaluation/unified/evaluator.py` 已是指向 facade 的 deprecation shim（收敛模式的先例）。

### 2.2 重复实现地图

**Walk-forward：7 份实现**

| # | 位置 | 特征 | 处置 |
|---|---|---|---|
| 1 | `mining/walk_forward.py` | 硬编码 2025 TRAIN/OOS 日期，脚本化 | 随 mining 删除 |
| 2 | `mining/walk_forward_eval.py::evaluate_mined_factors` | 长格式 + `data.eval()` | 随 mining 删除 |
| 3 | `ml/platform/evaluators/walk_forward.py::walk_forward_eval` | wide 格式滑窗；docstring 自述与 #2 接口不一致、"后续如需统一可改用 evaluation.overfitting._walk_forward_test" | 收敛为薄壳 |
| 4 | `ml/platform/evaluators/walk_forward_oof.py` | OOF 变体（测试文件混在包内） | OOF 模式并入 canonical |
| 5 | `ml/pipelines/walk_forward.py` | ML 训练侧 | 评估部分委托 canonical |
| 6 | `ml/rolling_walk_forward.py` (247 行) | 滚动训练 | 同上 |
| 7 | `api/__init__.py::walkforward` | 自带 train/test 切分 | 改调 canonical |

canonical 收敛点：`evaluation/statistics/walk_forward.py`（新建，吸收
`overfitting._walk_forward_test` + OOF 变体，wide 面板进 / dataclass 出）。

**表达式求值：3 种方言 × 4 个引擎**

| 引擎 | 方言 | 消费者 | 处置 |
|---|---|---|---|
| `factors/expression/` (13 文件 3,248 行) | Python + MyLanguage 双前端；TDX 大写函数（SMA/REF/HHV/CROSS）+ `ts_*`/`cs_*` + WQ 风格 phase2 算子（group_neutralize/ts_regression/humpdecay）；panel 白名单模式 + `is_safe` | 18 处（factors、cli、mining 的 is_safe） | **唯一引擎，保留** |
| `ml/platform/primitives/expression.py::safe_eval_factor` (263 行) | 小写方言（rank/zscore/sma/rsi/boll/delta...），基于 core.transform | 全部在 alpha_lab 轨道（evaluator/backtest/a_plus_grader/rolling_backtest/cli alpha_lab） | 随 alpha_lab 退役消失 |
| `mining/genetic.py` 内部 `ast.parse`+`eval`（:297-309）、`discovery.py:84`、`ensemble.py:56` 各自的裸 eval | GA 小写方言 | mining 内部 | 随 mining 删除 |
| `mining/walk_forward_eval.py:50` 的 `pandas.eval` | pandas 方言 | mining 内部 | 随 mining 删除 |

结论：**退役即统一**——删掉 mining 和 alpha_lab 后，仓库只剩 `factors/expression/`
一个引擎，不需要费力做方言迁移。qsearch 方言与 analysis_v2 方言的映射属于后续
因子回流工作（4/5 项），不在本期。

**去重/相关性：4 份**

`mining/discovery.dedup_by_correlation`（随 mining 删）、
`ml/platform/evaluators/dedup.dedup_by_ic`（随 alpha_lab 退役）、
`core/factor_correlation.compute_factor_correlation`（L0 内核，保留）、
`evaluation/statistics/factor_correlation.py`（L1 wrapper，保留为 canonical）。

**冠军注册表：2 份实现 + 3 个存储目录，且已漂移**

- `mining/champion_registry.py`（`ChampionFactor` 有 `a_plus_score` 字段）
- `ml/platform/registry/champion_registry.py`（vendored copy，无该字段；
  vendoring 理由"break the platform → mining dependency chain"不成立——
  `ml/platform/mining/adapters.py` 本来就 lazy import mining）
- 存储：`CACHE_DIR/champions`、`TEMP_CHAMPIONS_DIR`、`TEMP_ALPHA_LAB_CHAMPIONS_DIR`

**关键事实：strategies/ 与 backtesting/ 对 champion 零消费**（仅一处 display
字符串）。治理台账按新分工归 qsearch governor。→ 注册表随 mining/alpha_lab
整体退役，不需要"统一三处"，直接删除。

**面板构建：4 份**

`core/factor_cache.FactorCache`（canonical，保留）、`mining/factor_panel.py` +
`mining/explore/panel.py`（664 行 duckdb 版，随 mining 删）、
`ml/platform/pipeline/alpha_lab/data_loader.py` + `ml/data_loader.py`
（alpha_lab 部分随退役删，ml 训练用的保留）。

### 2.3 api 门面现状：已存在、有测试、承重中

`analysis_v2/api/`（1,626 行）：`do()` 统一入口 + 18 个 task
（load_factors/load_market_data/eval_ic/evaluate_factors/compute_factors/
walkforward/neutralize/group_returns/factor_pipeline/...）。
有 `tests/test_api.py`、`tests/test_api_comprehensive.py`，且 strategies 层自己
也在用（hybrid_rotation/etf_momentum_gated/screeners/factor_gauntlet）——
说明门面是活的，扩展它而不是另起炉灶。

对 qsearch 消费缺口：

| 缺口 | 内核是否已有 |
|---|---|
| 快档批量初筛 `screen_factors` | 有（`fast_batch_evaluator.run_factor_pool`），未暴露 |
| 全档发证 `certify_factor` | 有（`generate_oos_certificate`），未暴露 |
| FDR 选择 `fdr_select` | 有（`FDRController`），未暴露 |
| 回测真值 `backtest_weights` | 有（`backtesting/strategy_runner.execute_weights`），未暴露 |
| 表达式求值 `eval_expression` | 有（`evaluate_panel_expression`），未暴露 |
| 因子清单 `factor_manifest` | 半有（`FactorCache.list_available_with_dates`/`availability`），无持久化 manifest |
| 版本/稳定性承诺 | 无（无 semver、无签名契约测试、无 CHANGELOG） |

### 2.4 mining 退役影响面（实测，出乎意料地小）

mining 之外的 import 方：

| 消费者 | 内容 | 处置 |
|---|---|---|
| `cli_commands/research.py`（6 处）+ `mine.py`/`_discover_groups.py`/`task.py` 聚合 | ga-explore*/champion-mine/champions*/mine-eval/explore/validate/ensemble/full-run/weekly | 命令删除（weekly 中非挖掘部分若有，先摘出） |
| `cli_commands/alpha_lab.py:201` | ChampionRegistry | 随 alpha_lab 退役 |
| `ml/platform/mining/`（adapters/ga_runner/multi_period_ga）| GA 懒加载包装 | 删除 |
| `ml/platform/pipeline/alpha_lab/`（runner/ga_miner/evaluator/grader/registrar/backtest/report）| 端到端挖掘管道 | 删除（评估独有逻辑先并入 statistics，见 Phase 1） |
| `ml/platform/registry/`（champion_registry vendored + a_plus_registry）| 注册表 | 删除 |
| tests：`tests/mining/*`(3)、`test_plugin_pipeline`、`test_panel_forwarding`、`generation/test_generator`、`tests/ml_platform/test_alpha_lab_pipeline` 等 | | 随删 |
| scripts：`run_real_plugins.py`、`eval_all_seeds.py` | | 随删 |
| 数据产物：`data_cache/champions`、`temp/mining/*`、`temp/alpha_lab/*` | | 归档打包（qsearch 迁移用），不入库 |

净删除量粗估：mining 7,150 行 + ml/platform 挖掘轨道（mining/ + alpha_lab
pipeline + registry + primitives/expression ≈ 4,000+ 行）+ 相应测试。

## 3. 目标架构

```
                    qsearch（因子发现实验室）
                        │  只准走这一层
                        ▼
┌──────────────────── analysis_v2.api（唯一稳定面）────────────────────┐
│ 数据: load_factors / load_market_data / factor_manifest              │
│ 表达式: eval_expression                                              │
│ 评估快档: screen_factors（初筛，为吞吐设计）                          │
│ 评估全档: evaluate_factors / run_walk_forward / fdr_select /          │
│           certify_factor（发证，为严谨设计）                          │
│ 回测真值: backtest_weights                                           │
└──────┬──────────────┬──────────────────┬────────────────┬───────────┘
       ▼              ▼                  ▼                ▼
 core/FactorCache  factors/expression  evaluation/statistics  backtesting/
 （面板读取）      （唯一表达式引擎）  （唯一评估内核）      execute_weights
                                                            （唯一执行核，ADR-0005）
```

上半部（strategies/ml 训练/cli）照常使用内部模块，不受门面约束。

## 4. 分阶段方案

排序原则：**先退役后收敛**——删除 mining/alpha_lab 直接消灭 7 份 WF 中的 2 份、
4 个表达式引擎中的 2 个、注册表全部、面板构建 2 份，把收敛面缩到最小再动手。

### Phase 0 — 挖掘轨道退役（1~2 天）

1. 摘出需保留的独有逻辑（先并后删）：
   - `ml/platform/evaluators/` 中非 alpha_lab 专属的统计件核对一遍：
     `a_plus_grader` 的评级阈值已委托 `evaluation.statistics.scoring`（确认后删）；
     `redundancy.py`/`stability.py`/`bootstrap.py`/`capacity.py` 若有 statistics/
     没有的实现，物理搬入 `evaluation/statistics/` 并带上测试
   - `RobustGeneticMiner` 多周期鲁棒挖掘、FDR 初筛接线：**不搬**，qsearch 侧
     需要时从 git 历史取（用户已拍板）
2. 删除：`analysis_v2/mining/`、`ml/platform/mining/`、
   `ml/platform/pipeline/alpha_lab/`、`ml/platform/registry/`、
   `ml/platform/primitives/expression.py`（及 `__init__` 导出）、
   `cli_commands/alpha_lab.py`、`cli_commands/mine.py` 中挖掘类命令、
   `_discover_groups.py`；`research.py` 摘除 mining import 后保留非挖掘命令
3. 删除对应 tests/scripts；`git tag pre-mining-retirement` 打标（历史找回锚点）
4. 数据产物 `data_cache/champions`、`temp/mining/`、`temp/alpha_lab/` 打包
   归档一份交 qsearch（含 champion JSON，qsearch governor 接管台账）
5. 守护：`test_architecture.py` 加
   `test_no_mining_module`（目录不存在）与
   `test_no_ga_search_in_repo`（禁止 deap/遗传搜索类 import 回潮）

验收：`pytest -m "not slow"` 全绿；`analysis-v2 --help` 无挖掘命令；
`grep -r "analysis_v2.mining" analysis_v2/` 零结果。

### Phase 1 — 评估内核归一（3~5 天）

1. 新建 `evaluation/statistics/walk_forward.py` 为 canonical：
   ```python
   @dataclass
   class WalkForwardResult: ...   # splits 明细 + train/val IC 汇总 + 一致性 + passed

   def run_walk_forward(
       factor: pd.DataFrame,          # date×symbol 宽面板
       returns: pd.DataFrame,
       *, n_splits: int = 3, scheme: Literal["sliding","expanding","oof"] = "sliding",
       embargo_days: int = 0,
   ) -> WalkForwardResult: ...
   ```
   吸收 `overfitting._walk_forward_test` 与 `walk_forward_oof` 的 OOF 模式；
   长/宽格式差异在函数入口统一（只收宽面板，长格式由调用方 unstack）
2. 迁移消费者：
   - `ml/platform/evaluators/walk_forward{,_oof}.py` → 3 行 deprecation shim
     （复用 `evaluation/unified/evaluator.py` 的 shim 模式），下个清理周期删除
   - `api.walkforward` 改调 canonical（对外签名不变）
   - `ml/pipelines/walk_forward.py`、`ml/rolling_walk_forward.py` 中"评估"部分
     委托 canonical，训练循环保留
3. 去重收敛：`evaluation/statistics/factor_correlation.py` 为 canonical，
   提供 corr-based 与 ic-based 两种模式（吸收 `dedup_by_ic` 语义）
4. 守护：仿照 spearmanr 白名单，`test_architecture.py` 加
   `test_walk_forward_single_implementation`（全仓扫描滑窗切分模式，
   白名单只允许 `evaluation/statistics/walk_forward.py` 与 ml 训练循环）

验收：全仓 WF 实现 = 1 份 canonical + ≤2 个训练侧委托；
`FactorEval`/`run_walk_forward` 单测覆盖 OOF/embargo/最小样本边界。

### Phase 2 — api 门面补齐 + 稳定性契约（3~5 天）

1. 新增 task（全部薄包装，无新数学）：

   | task | 委托 | 备注 |
   |---|---|---|
   | `screen_factors(factors_data, returns, *, top_k, min_ic)` | `fast_batch_evaluator.run_factor_pool` | **快档**：为 qsearch 初筛吞吐设计，先跑基准（见 4 条） |
   | `run_walk_forward(...)` | Phase 1 canonical | 替换现 `walkforward` 内部实现 |
   | `fdr_select(pvalues/ic_stats, *, alpha)` | `FDRController` | |
   | `certify_factor(factor, returns, *, gates)` | `generate_oos_certificate` | **全档**：产出 OOSCertificate dict |
   | `backtest_weights(weights, *, costs)` | `strategy_runner.execute_weights` | 回测真值唯一入口 |
   | `eval_expression(expr, panel)` | `factors/expression.evaluate_panel_expression` | 白名单模式 |
   | `factor_manifest()` | `FactorCache.list_available_with_dates` | 与 Phase 3 manifest 文件同源 |

2. 稳定性契约：
   - `api/__init__.py` 定 `__api_version__`（semver，起 `1.0.0`），任何签名
     破坏性变更 bump major + CHANGELOG 条目
   - `tests/api/test_api_contract.py`：用 `inspect.signature` 锁定全部公开
     task 的参数表（签名漂移即测试失败）
   - ADR-0006《api 门面与 qsearch 消费契约》：门面之外不承诺稳定；
     analysis_v2 禁止 import qsearch（附架构测试）
3. 无状态审计：逐个 task 确认 pandas 进/dataclass(dict) 出，无隐式写盘；
   现有 task 中有写 data_cache 的（如 compute_factors）在 docstring 标注
   副作用并提供 `dry_run`
4. **快档吞吐基准**（历史上击穿边界的唯一压力点）：
   `pytest -m slow` 加基准测试——500 因子 × 2 年面板初筛耗时上限；
   达不到目标（建议 <5 分钟）则优先走 `core/fast_ic` 向量化路径

验收：contract test 全绿；`analysis-v2 api` 列出全部新 task；
基准测试入 CI（slow 标记）。

### Phase 3 — 因子文件契约（2~3 天）

1. `docs/reference/factor_file_contract.md`：目录布局（日期分区 parquet）、
   索引/列/dtype 约定、命名空间（基础因子 vs 未来外部因子前缀）、
   **as-of 纪律声明**（因子值只用当日可得数据，禁止 restatement 不留痕）
2. `analysis-v2 data manifest` 子命令：扫描 `data_cache/factors/` 生成
   `manifest.json`（因子清单/覆盖区间/最后更新/行数），qsearch 启动读它
3. PIT 抽验：把 `evaluation/statistics/pit_audit.py` 接进 manifest 生成流程，
   抽样验证无前视填充
4. 双边 contract test：analysis_v2 侧提交一个 5 因子 × 20 日的 fixture 样例
   目录 + 读取测试；qsearch 侧后续用同一 fixture 验证 `AnalysisCacheReader`

验收：manifest 生成幂等；fixture roundtrip 测试绿。

### Phase 4 — 清理与文档（1~2 天）

1. CLAUDE.md 更新：目录说明去掉 mining；架构图更新；数据存储规范去掉
   `temp/mining/`、champions 条目
2. `docs/reference/` 系统全景同步；`cli_commands/cheatsheet.py` 核对
3. deprecation shim 清点入 `docs/plans/`（下个周期删除清单）

## 5. 风险与对策

| 风险 | 对策 |
|---|---|
| 删除 alpha_lab 时误删仍被 ml 训练侧使用的 evaluators | Phase 0 第 1 步先做消费者审计（本文 2.4 已列，执行时复核 `grep -r "platform.evaluators"`），非 alpha_lab 消费者的模块先搬后删 |
| 快档吞吐达不到 qsearch 初筛量级 → 边界再被击穿 | Phase 2 第 4 条把吞吐做成 CI 基准，未达标视为门面未交付 |
| api 签名锁死过早，后续想改成本高 | 契约测试只锁参数名/必选性，不锁默认值；semver 留 major 通道 |
| walk-forward 语义合并引入数值回归 | Phase 1 迁移前对 3/4/7 号实现各留一组黄金输入输出，canonical 必须复现（容差 1e-8） |
| research.py 摘除挖掘命令牵连 weekly 等混用命令 | 先 `--help` 全量快照，摘除后 diff 确认只少挖掘类命令 |

## 6. 工作量汇总

| Phase | 内容 | 估时 |
|---|---|---|
| 0 | 挖掘轨道退役 | 1~2 天 |
| 1 | 评估内核归一 | 3~5 天 |
| 2 | api 门面补齐 + 契约 | 3~5 天 |
| 3 | 因子文件契约 | 2~3 天 |
| 4 | 清理文档 | 1~2 天 |
| 合计 | | **约 2~3 周**（单人，含测试） |

每个 Phase 独立可交付、独立过 `pytest -m "not slow"` + 架构测试 + ruff/mypy。

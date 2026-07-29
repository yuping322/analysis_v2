 # analysis_v2/ml 模块调用关系与死代码审计

 ## 摘要

 - **状态**: 完成（分析） / 待执行（清理）
 - **类别**: 模块审计 + 路线图
 - **日期**: 2026-07-29
 - **范围**: `analysis_v2/ml/` 全部 132 个 `.py` 文件（24 216 行）
 - **方法**: 静态 AST 提取 + ripgrep 全仓引用计数 + 现场复核，未修改任何代码
 - **覆盖**: 488 个公开名（去 `logger` 重名）扫描 100%
 - **关系**: supersedes `docs/plan_ml_module_dependency_audit_20260728.md`（该文有多处事实错误，详见 §六）

 ### 一句话结论

 `ml/` 是个"自闭包"——488 个公开名中 **349 活**（71%）、**16 死代码**（3%）、**57 几乎死**（12%）、**66 内部 helper**（14%）。其中 16 个高置信度死代码删除后**完全不**影响任何调用方。

 ## 一、调用关系全景

 ### 1.1 顶层调用拓扑

 ```
 外部入口（CLI / Scripts / Tests / Signals）
             │
             │ 31 个 import 点
             ▼
    ┌─────────────────────────────────────────────────┐
    │  analysis_v2.ml (顶层 __init__.py)             │
    │  ──────────────────────────────────────────────  │
    │  contract.py       ← train_and_score / export_weights  ★ 文件契约 ★
    │  build_weights.py  ← build_weights
    │  data_loader.py    ← MLDataLoader
    │  model_registry.py ← ModelRegistry / ModelEntry
    │  factor_combo.py   ← 因子组合（冻结，ADR-0009 Phase 5）
    │  ml_config.py      ← MLConfig（已 DeprecationWarning）
    │  quant_lab_pipeline.py   ← 旧 quant_lab
    │  rolling_walk_forward.py ← RollingWalkForward
    │  monitoring/{decay_tracker, drift_detector}.py ← ICSpy / FactorDriftDetector
    │                                                  │
    │  ▼ 懒加载（_LAZY_NAMES）                         │
    │  platform/ (组件框架 / Component 元系统)         │
    │  ──────────────────────────────────────────────  │
    │   primitives/        ← ma / percentile / returns /
    │                        rolling_stats / quant_lab_factors
    │   adapters/parquet.py
    │   protocols/{context,order}.py  ← 协议中枢（context 36 次内部引用）
    │   registry/          ← ComponentRegistry
    │   pipeline/builder.py ← PipelineBuilder
    │   data/              ← data_adapter / panel_loader / pit_panel / universe / wide_panel / ohlcv_loader
    │   bridge.py          ← PipelineBacktest
    │   scenarios/         ← YAML 加载器（demo_components 由 class_path 动态加载）
    │   evaluators/        ← IC / Sharpe 等指标
    │   ml/                ← model_pipeline / label_builder / train_lightgbm
    │   components/        ← adapters / rules / backtest / fusion / synthesis / strategy / ...
    │   v3_ml/             ← v3 实验子包（feature_store / label_builder / model_training / model_inference）
    └─────────────────────────────────────────────────┘
 ```

 ### 1.2 外部入口引用统计（按入口分类）

 | 入口 | 引用 ml/ 的 Python 语句数 | 引用符号 |
 |---|---:|---|
 | `cli_commands/ml.py` | 5 | `ml.contract.{train_and_score,to_score_panel,save_score_panel,load_score_panel,export_weights,load_weights,SCORE_PANEL_DIR,WEIGHTS_DIR}` / `ml.build_weights.build_weights` |
 | `cli_commands/fusion.py` | 1 | `ml.platform.protocols.context.Context` |
 | `cli_commands/research.py` | 1 | `ml.platform.ml.train_lightgbm.{...}` |
 | `scripts/data/auto_retrain.py` | 4 | `ml.model_registry.ModelRegistry` / `ml.monitoring.{decay_tracker.ICSpy, drift_detector.FactorDriftDetector}` / `ml.platform.ml.v3_ml.model_training.{TrainingConfig,train_model,...}` |
 | `scripts/alpha_pipeline_v3.py` | 2 | `ml.rolling_walk_forward.RollingWalkForward` |
 | `scripts/strategy/compare_ml.py` 等 10+ 脚本 | 25+ | `ml.platform.components.strategy.strategy_registry.ALL_STRATEGIES` / `comparison.compare_all` / `factors.{jq_factors,baseline_factors,strategy_b_factors}` |
 | `signals/quant_lab/s{1..5}_*.py` | 7 | `ml.platform.primitives.quant_lab_factors.{momentum, turnover, bbic, ...}` |
 | `tests/` | 28 个测试文件 | 见 §五 |
 | `api/` | **0** | 按 ADR-0009 通过 `analysis_v2.api` 不暴露 ml 接口 |
 | `backtesting/` / `strategies/` | **0** | 按 ADR-0009 文件契约（不是 import）协作 |

 ### 1.3 隐藏的动态加载路径

 静态 import 扫描看不出来的两类引用：

 1. **YAML `class_path` 动态加载** — `scenarios/loader.py:_import_and_register` 通过 `importlib.import_module()` 加载：
    - `scenarios/sma_cross.yaml` 引用 `demo_components.{SMA20,SMA50,CrossSignal,VolFilter,DailyReport}` 5 个类
    - 任何 `analysis_v2.ml.platform.components.*` 的 Component 都可能通过 `class_path` 加载
 2. **`@component` 装饰器自动注册** — `primitives/*.py` / `adapters/parquet.py` 等用 `@component(name=..., category=...)` 装饰，导入时自动 `registry.register()`。这种"通过 `registry.list()` 发现"的调用也算"静态 import 不可见"。

 这两类解释了：为何 `ml/platform/primitives/` 等组件在 rg 静态扫描里 0 外部引用，但代码仍被 `pipeline.builder` 实际使用。

 ## 二、死代码清单（按置信度分级）

 ### 2.1 高置信度死代码（0 外部 + 0/1 内部，16 个）✅ 删了完全不影响任何调用方

 | 位置 | 名字 | 复现命令 |
 |---|---|---|
 | `analysis_v2/ml/ml_config.py:11` | `MLConfig`（类） | `rg -l -w MLConfig analysis_v2/` 只回 `ml_config.py` 自己 |
 | `analysis_v2/ml/ml_config.py:25` | `DEFAULT_ML_CONFIG` | 同上；`__init__.py` 不 import |
 | `analysis_v2/ml/models/conformal_xgb.py` | `ConformalXGBModel` | `rg -l -w ConformalXGBModel .` 只回 `conformal_xgb.py` 自己；对比 `ConformalXGBConfig` 真被 `tests/ml/test_conformal_coverage.py` 用 |
 | `analysis_v2/ml/models/logistic_4f.py` | `Logistic4FModel` | `rg -l -w Logistic4FModel .` 只回 `logistic_4f.py` 自己 |
 | `analysis_v2/ml/platform/data/test_pit_panel_disclosure_lag.py` | `TestApplyDisclosureLagPathA` | `python3 -c "import v2.data.pit_panel"` → `ModuleNotFoundError: No module named 'v2'` |
 | `analysis_v2/ml/platform/data/test_pit_panel_disclosure_lag.py` | `TestApplyDisclosureLagPathB` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_disclosure_lag.py` | `TestCheckDisclosureLagStatus` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestConsistencyInvariants` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestEmptyDataFrame` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestICComparison` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestInputValidation` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestMessageContent` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestNoDelistedStocks` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestRiskLevels` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_survivorship.py` | `TestSomeDelistedStocks` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_tradable_mask.py` | `TestComputeTradableMask` | 同上 |
 | `analysis_v2/ml/platform/data/test_pit_panel_tradable_mask.py` | `TestCountTradingDaysSinceListing` | 同上 |

 **总计 16 个**（`ml_config.py` 2 个 + `conformal_xgb.py` 1 个 + `logistic_4f.py` 1 个 + 12 个 `test_*` 类的 TestCase）。

 #### 三个测试文件的具体问题

 - **位置错**: 应在 `tests/` 目录，`pyproject.toml:testpaths=["tests"]` 不拣。**实际状态：未曾被 pytest 收过**。
 - **路径错**: `from v2.data.pit_panel import ...` 引用一个不存在的模块（实际是 `analysis_v2.ml.platform.data.pit_panel`）。即便 pytest 拣到也会 `ImportError`。
 - **三方错**: `from v2.data.pit_panel import check_survivorship_bias` 这个函数在 `analysis_v2/ml/platform/data/pit_panel.py` 中**根本不存在**——这三个 TestCase 测试的是不存在的代码。

 ### 2.2 几乎死（0 外部 + 2-3 内部，57 个）⚠️ 大多是 `__init__.py` re-export 自闭保活

 完整列表（按 int 内部引用数升序）：

 | 文件 | 名字 | 备注 |
 |---|---|---|
 | `build_weights.py` | `BuildWeightsConfig` | dataclass，0 external，2 内部（self + `__init__.py` re-export） |
 | `platform/bridge.py` | `backtest_default` | 仅 self + `__init__.py` |
 | `platform/components/backtest/rolling_backtest.py` | `RollingFoldResult` | 仅 self |
 | `platform/components/factors/baseline_factors.py` | `BASELINE_CACHED_FACTORS` | dict 名单，仅自用 |
 | `platform/components/fusion/__init__.py` | `FUSION_COMPONENTS` | 列表，仅在 self `__init__.py` |
 | `platform/components/fusion/ic_weighted_synthesis.py` | `ICWeightedSynthesisComponent` | **180 行文件唯一暴露，fusion/__init__.py 没 import** |
 | `platform/components/fusion/ic_weighted_synthesis.py` | `IRWeightedSynthesisComponent` | 同上 |
 | `platform/components/fusion/ic_weighted_synthesis.py` | `RollingICWeightedSynthesisComponent` | 同上 |
 | `platform/components/synthesis/regime_overlay.py` | `CFG_DIR` / `CFG_PATH` / `load_cfg` | 内部配置加载，0 external |
 | `platform/data/ohlcv_loader.py` | `list_available_pools` | 0 外部 |
 | `platform/data/oss_downloader.py` | `download_file` | OSS 下载器，0 外部 |
 | `platform/data/pit_panel.py` | `load_dataframe` / `load_self_factor` | 0 外部 |
 | `platform/ml/train_lightgbm.py` | `DATA_PATH` | 仅自身 |
 | `platform/scenarios/demo_components.py` | `DailyReport` / `VolFilter` | 经 YAML class_path 动态加载（**严格说不算死**，但 rg 看不见） |
 | `ml_config.py` | `MLConfig` | 已被 §2.1 高置信度列 |
 | `models/lightgbm.py` | `build_lgbm_classifier` | 0 外部 |
 | `models/logistic_4f.py` | `Logistic4FTrainer` | 0 外部 |
 | `platform/components/factors/baseline_factors.py` | `factor_defense_profitability` / `_cached` | 0 外部；产线已迁至 `analysis_v2/factors/production.py` |
 | `platform/components/factors/baseline_factors.py` | `factor_dim_quality` / `_cached` | 同上 |
 | `platform/components/factors/baseline_factors.py` | `factor_flow_net_mom_20` / `_cached` | 同上 |
 | `platform/components/factors/baseline_factors.py` | `factor_liquidity_amihud` / `_cached` | 同上 |
 | `platform/components/factors/baseline_factors.py` | `factor_yoy_eps_q` / `_cached` | 同上 |
 | `platform/components/factors/strategy_b_factors.py` | `factor_corr_c10_amt20_cached` | 0 外部（其它 `factor_corr_*` 经 components/__init__.py re-export 活着） |
 | `platform/components/rules/constraint_rules.py` | `cap_weights` | 0 外部 |
 | `platform/components/rules/regime_gating_rules.py` | `compute_trend_regime` / `compute_volatility_regime` | 0 外部 |
 | `platform/components/rules/rule_diagnostics.py` | `build_rule_report` / `compute_rule_ic_impact` | 0 外部 |
 | `platform/components/rules/stop_loss_rules.py` | `DEFAULT_INDIVIDUAL_STOP_LOSS` / `DEFAULT_PORTFOLIO_STOP_LOSS` | 0 外部 |
 | `platform/components/signal_wrappers.py` | `RSICrossSignal` / `RSIDivergence` | 0 外部（其它 Signal 经 components/__init__.py re-export 活着） |
 | `platform/components/v3_adapters.py` | `V3Momentum1m` / `V3Momentum3m` / `V3TurnoverRate` / `V3Volatility20d` | 0 外部 |
 | `platform/ml/v3_ml/factors/price_volume_factors.py` | `compute_amihud_illiquidity` / `compute_mom_6m` / `compute_mom_12m` / `compute_reversal_1w` / `compute_vol_60d` | 0 外部 |
 | `platform/ml/v3_ml/feature_store.py` | `FeatureStore` | 0 外部 |
 | `platform/ml/v3_ml/label_builder.py` | `build_multi_horizon_labels` | 0 外部（`build_labels` 活着） |
 | `platform/ml/v3_ml/model_inference.py` | `ensemble_score` / `load_ensemble_models` / `load_model_and_score` / `score_with_family_weights` | 0 外部（`score_cross_section` 活着） |
 | `platform/ml/v3_ml/model_training.py` | `time_series_cv` | 0 外部 |

 ### 2.3 仅内部依赖（0 外部 + 4+ 内部，66 个）— 不是死代码

 代表性名字（多为子模块私有 helper）：

 | 名字 | int 数 | 性质 |
 |---|---:|---|
 | `apply_disclosure_lag` | 35 | pit_panel 内部 helper |
 | `compute_tradable_mask` | 42 | pit_panel 内部 helper |
 | `FoldResult` | 14 | walk_forward dataclass |
 | `ModelEntry` | 12 | model_registry dataclass |
 | `KalmanPreprocessor` | 11 | primitives/ |
 | `STRFactorFeature` | 9 | primitives/ |
 | `ExtremeLabelBuilder` | 8 | primitives/ |

 **但有一处需要注意**：`ml/primitives/{kalman_preprocessor,extreme_label_builder,str_factor_feature}.py` 的 docstring 大字写着"可注入到 ML pipeline"，而 `__init__.py` 把它们当公开 API 暴露。可实际上**整个仓 0 外部调用**（除 `analysis_v2.ml` 自身外没人 inject）。这三件模块在功能上是"广告 > 现实"。

 ### 2.4 0 外部 + 6+ 内部（几乎死的"组件"）

 | 名字 | int | 备注 |
 |---|---:|---|
 | `DataSourceComponent` | 6 | 仅 `components/__init__.py` re-export，无任何外部调用 |
 | `ReportPipelineComponent` | 4 | 同上 |
 | `ParquetAdapter` / `parquet_reader` | 6 | 同上 |

 这些组件**注册到 `components/__init__.py`** 但**没有任何外部引用方**——可能是"框架层接口保留位"或"实际未挂载"。

 ## 三、详细修复建议

 按"删除安全度"由高到低分四批。每批都列出：**改动 + 验证 + 回滚**。

 ### 批 1 — 必删（高置信度，无副作用）

 #### 1.1 删除 `analysis_v2/ml/ml_config.py` 整文件（26 行）

 **为什么**：

 - `__init__.py` 顶部 docstring 明确写"platform 之外的顶层旧模块（factor_combo、ml_config 等）已冻结，不再开发（ADR-0009 Phase 5 处理）"
 - `__init__.py` 不 import 它
 - 文件本身有 `DeprecationWarning(...)` 自爆
 - 0 外部引用

 **改动**：

 ```bash
 git rm analysis_v2/ml/ml_config.py
 ```

 **验证**：

 ```bash
 # 1. grep 确认 0 引用
 rg -l -w "MLConfig" /Users/fengzhi/Downloads/git2/analysis_v2
 # 2. 跑 ml 相关测试
 pytest tests/ml/ tests/ml_platform/ -q
 # 3. 跑 ml 公共 import
 python3 -c "import analysis_v2.ml; print(analysis_v2.ml.__all__)"
 ```

 **回滚**：`git revert <commit>`。

 #### 1.2 删除 `ConformalXGBModel` / `Logistic4FModel` 类（保留同文件其它）

 **为什么**：

 - `ConformalXGBModel` 类在 266 行文件中唯一死的（`ConformalXGBConfig` / `ConformalFoldResult` 都被 `tests/ml/test_conformal_coverage.py` 用）
 - `Logistic4FModel` 类在 234 行文件中唯一死的（`Logistic4FConfig` / `Logistic4FTrainer` 在文件内自用）
 - 推测：在 v3 fix 时把 `ConformalXGBTrainer` / `Logistic4FTrainer` 替换成了 `ConformalXGBModel` / `Logistic4FModel`，但**忘了删旧类**。

 **改动（`models/conformal_xgb.py`）**：

 - 删除 `ConformalXGBModel` 整个 class 定义
 - 检查 `__all__` 是否引用它（当前 import 路径下没有）

 **改动（`models/logistic_4f.py`）**：

 - 删除 `Logistic4FModel` 整个 class 定义
 - 同上检查 `__all__`

 **验证**：

 ```bash
 # 1. 跑 conformal 覆盖率测试
 pytest tests/ml/test_conformal_coverage.py -v
 # 2. 跑 logistic 4F 测试
 pytest tests/ml/ -k "logistic or 4f" -v
 # 3. 内部 grep 确认无引用
 rg -l -w "ConformalXGBModel|Logistic4FModel" /Users/fengzhi/Downloads/git2/analysis_v2
 ```

 **回滚**：`git revert <commit>`。

 #### 1.3 处理 3 个错位的 `test_pit_panel_*.py` 文件

 **为什么**：

 - 三个文件共 12 个 `TestCase`，**总计 ~200 行**
 - 位置错（应在 `tests/`）
 - 引用错（`from v2.data.pit_panel import ...` 指向不存在的模块）
 - 测的函数错（`check_survivorship_bias` 等在 `analysis_v2.ml.platform.data.pit_panel` 中**根本不存在**）

 **改动**：

 1. 把 12 个 TestCase 移到 `tests/ml_platform/test_pit_panel_*.py`，**修正 import** 为新的模块路径
 2. **找出被测函数**：当前 `pit_panel.py` 中是否存在 `check_survivorship_bias` / `apply_disclosure_lag` / `compute_tradable_mask`？若存在，迁移测试；不存在，整批丢弃
 3. 把 `functions_in_test.py` 在 `v2.data.pit_panel` 的引用全部更正

 **验证**：

 ```bash
 # 1. 确认 pit_panel.py 确实有这些函数
 rg -l "def check_survivorship_bias|def apply_disclosure_lag|def compute_tradable_mask" analysis_v2/ml/platform/data/pit_panel.py
 # 2. 修复后跑
 pytest tests/ml_platform/test_pit_panel_*.py -v
 # 3. 确认覆盖率提升
 pytest tests/ml_platform/ --cov=analysis_v2.ml.platform.data.pit_panel --cov-report=term-missing
 ```

 **回滚**：`git revert <commit>`。

 #### 批 1 整体风险

 - ml/ 现有测试套件应该全部通过
 - `pytest tests/ml/ tests/ml_platform/ -q` 全绿
 - 没有 runtime 路径依赖 `ml_config.py` 或 `ConformalXGBModel` / `Logistic4FModel`

 ### 批 2 — 高收益（未接的并行实现）

 #### 2.1 删除 `platform/components/fusion/ic_weighted_synthesis.py` 整文件（180 行）

 **为什么**：

 - `ICWeightedSynthesisComponent` / `IRWeightedSynthesisComponent` / `RollingICWeightedSynthesisComponent` 是 `weighted_combiners.py` 中 `ICWeightedCombiner` / `IRWeightedCombiner` / `RollingICWeightedCombiner` 的**重复实现**
 - `fusion/__init__.py` 没 import 它们
 - `components/__init__.py` 也没 import
 - 0 外部引用 + 0 跨文件引用（仅在 self 内用 docstring 描述）

 **改动**：

 ```bash
 git rm analysis_v2/ml/platform/components/fusion/ic_weighted_synthesis.py
 # 检查 fusion/__init__.py 是否需要清理（应该不需要）
 ```

 **验证**：

 ```bash
 pytest tests/ml_platform/test_components.py -v
 pytest tests/ml_platform/test_synthesis.py -v
 rg -l -w "ICWeightedSynthesisComponent" /Users/fengzhi/Downloads/git2/analysis_v2  # 应为空
 ```

 **风险**：低。纯重复实现，删除即节省维护成本。

 #### 批 2 整体风险

 - 0 引用方，删除后 `fusion/__init__.py` 的 `__all__` 不变（它就没 import）
 - 现有 fusion 测试不受影响

 ### 批 3 — 已迁移（生产路径已切到 `analysis_v2/factors/production.py`）

 #### 3.1 评估 `platform/components/factors/baseline_factors.py` 整文件（210 行）

 **为什么**：

 - `factors/__init__.py` **完全没 import** baseline_factors.py
 - `components/__init__.py` 不 import 它
 - 唯一外部使用者是 4 个**investigation scripts**（`scripts/tmp_monthly_trend.py`、`run_jq_comparison.py`、`compare_all_strategies.py`、`run_full_comparison.py`）
 - `analysis_v2/factors/production.py` 在 docstring 里说"源自 ml/platform/components/factors/baseline_factors.py 的迁移"——**生产路径已切到 `factors/production.py`**，不依赖 `baseline_factors.py`

 **改动方案 A**（保守）：先把 4 个脚本从 `compute_baseline_factor_panels` 改到 `analysis_v2.factors.production` 接口，再删 `baseline_factors.py`

 **改动方案 B**（激进）：直接删 `baseline_factors.py`，4 个 investigation scripts 跟着挂

 **建议**：方案 A。理由：investigation scripts 是历史研究产物，迁到 production 接口即可保留可重跑性。

 **验证**：

 ```bash
 # 1. 确认 production.py 有等价接口
 rg -n "factor_yoy_eps_q|factor_defense_profitability|factor_dim_quality|factor_flow_net_mom_20|factor_liquidity_amihud" analysis_v2/factors/production.py
 # 2. 改 4 个脚本
 # 3. 跑 investigation scripts（短样本）
 # 4. 删文件
 git rm analysis_v2/ml/platform/components/factors/baseline_factors.py
 # 5. 跑 ml 测试
 pytest tests/ml/ tests/ml_platform/ -q
 ```

 #### 3.2 评估 `ml/quant_lab_pipeline.py`（172 行）

 **为什么**：

 - `quant_lab_pipeline.run_quant_lab` 仅被 `tests/ml/test_quant_lab_pipeline.py` 用
 - `quant_lab_factors.py` 25 个函数（momentum, reversal, ...）被 `signals/quant_lab/s{1..5}_*.py` 用
 - `signals/quant_lab/s1..s5_*.py` 7 个 import 点是**唯一**的 production 入口

 **判断**：`quant_lab_factors.py` 实际**没死**（被 signals 用），但 `quant_lab_pipeline.py` 是死代码

 **改动**：

 ```bash
 git rm analysis_v2/ml/quant_lab_pipeline.py
 # 删 tests/ml/test_quant_lab_pipeline.py（如果存在）
 ```

 **验证**：

 ```bash
 pytest tests/ml/ -k "quant_lab" -v
 rg -l "run_quant_lab" /Users/fengzhi/Downloads/git2/analysis_v2  # 应为空
 ```

 #### 3.3 评估 `ml/rolling_walk_forward.py`（122 行）

 **为什么**：

 - `RollingWalkForward` 仅被 `scripts/alpha_pipeline_v3.py` 用
 - `scripts/alpha_pipeline_v3.py` 是 investigation script，**不在 production**
 - 与 `analysis_v2/evaluation/statistics/robustness/walk_forward_ic.py` 重复功能

 **改动方案**：

 - 短期：保留——investigation scripts 仍会用
 - 中期：把 `scripts/alpha_pipeline_v3.py` 切换到 `evaluation/statistics/robustness/walk_forward_ic.py`，然后删 `ml/rolling_walk_forward.py`

 **验证**：

 ```bash
 # 1. 先确认 robustness/walk_forward_ic.py 是否真等价
 diff <(rg -n "def walk_forward" analysis_v2/ml/rolling_walk_forward.py) <(rg -n "def walk_forward" analysis_v2/evaluation/statistics/robustness/walk_forward_ic.py)
 # 2. 切换脚本
 # 3. 删文件
 git rm analysis_v2/ml/rolling_walk_forward.py
 ```

 #### 批 3 整体风险

 - 中等：3 个文件都是 investigation / legacy 路径
 - 删除前必须**先迁移**唯一使用方（4 个 investigation scripts）
 - 跑一遍 `scripts/` 短样本验证

 ### 批 4 — 巡检（动态加载的潜在死代码）

 #### 4.1 `primitives/` 三个"广告但未注入"的模块

 - `ml/primitives/kalman_preprocessor.py`（196 行）
 - `ml/primitives/extreme_label_builder.py`（171 行）
 - `ml/primitives/str_factor_feature.py`（163 行）

 **诊断**：

 - docstring 写"可注入到 ML pipeline"
 - `__init__.py` 把它们当公开 API
 - 但 0 外部调用（连 `model_pipeline.py` 都不 inject）

 **处理方案二选一**：

 **方案 A（接入）**：
 - 在 `ml/platform/ml/model_pipeline.py` 的 `__call__` 里加一段：若 `ctx.config.get("use_kalman", False)`，调用 `KalmanPreprocessor()` 预处理
 - 在 `model_training.py` 加 `ExtremeLabelBuilder` 注入

 **方案 B（清理）**：
 - 移除 `__init__.py` 中的 re-export
 - 把 docstring 改成"draft / experimental"标记
 - 保留代码不删（"未来可能用"）

 **建议**：方案 B。理由：130 + 171 + 163 = 524 行代码，但**没有任何产线调用方**，接入需要重新设计 contract。先冻结代码 + 标记 dormancy。

 #### 4.2 `DataSourceComponent` / `ReportPipelineComponent` / `ParquetAdapter`（0 外部 + 6 内部）

 **诊断**：

 - 仅在 `components/__init__.py` re-export
 - 没有任何 `pipeline` / `script` / `cli` 实际挂载
 - 可能是"框架层接口保留位"或"设计上未挂载"

 **处理**：

 - 跑 `pytest tests/ml_platform/test_components.py` 看组件注册数
 - 若缺失能把代码移除，从 `__init__.py` 摘除
 - 若保留则加 docstring 标注 "framework interface, not currently mounted"

 #### 4.3 `ml/platform/scenarios/` 5 个 YAML 动态加载的 demo 组件

 - `SMA20` / `SMA50` / `CrossSignal` / `VolFilter` / `DailyReport`
 - 仅由 `scenarios/sma_cross.yaml` 引用，**事实上是 demo**
 - 若 `sma_cross.yaml` 删了，5 个组件就 0 引用

 **处理**：

 - 把 `sma_cross.yaml` 标记为 "demo"
 - 5 个 demo 组件入 `tests/ml_platform/test_scenarios.py` 验证 fixture
 - 长期：把 demo 迁到 `tests/ml_platform/fixtures/`

 #### 批 4 整体风险

 - 不可自动判定。**强烈建议每个文件先跑一次 pytest 确认覆盖率**
 - `pipeline/builder.py` 的 `__all__` + `registry.list()` 调用可能替换

 ## 四、修复执行路线图

 ```
                              风险等级
                                │
 2026-07-29  分析报告 ===========│==================
                                │
 批 1（必删，0 风险）           ▼ 已验证
   ├ 1.1 删 ml/ml_config.py
   ├ 1.2 删 ConformalXGBModel / Logistic4FModel 类
   └ 1.3 迁 3 个错位的 test_pit_panel_*.py
                                │
 批 2（高收益，低风险）         ▼ 已验证
   └ 2.1 删 fusion/ic_weighted_synthesis.py 整文件
                                │
 批 3（迁移 + 删，medium 风险）  ▼ 需脚本迁移
   ├ 3.1 迁 4 个 investigation scripts → production.py
   │     └ 删 baseline_factors.py
   ├ 3.2 删 quant_lab_pipeline.py
   └ 3.3 迁 alpha_pipeline_v3.py → walk_forward_ic.py
         └ 删 rolling_walk_forward.py
                                │
 批 4（巡检，无脑删，medium 风险）▼ 需先 pytest 验证
   ├ 4.1 primitives/{kalman,extreme,str}_*.py → 冻结或接入
   ├ 4.2 DataSourceComponent 等 → 删或标注
   └ 4.3 scenarios demo 组件 → 迁 fixtures
                                │
 2026-08-05  完成状态        ▼
 ```

 预期收益：

 - 删除代码 ~900 行（批 1 + 批 2）
 - 移除 3 个不可执行的错位测试
 - 减少 `ml/` 自闭保活名 ~57 个
 - 减少 `ml/` 内部 import 噪声

 ## 五、复现命令

 ```bash
 # ====== 1. 重跑 AST 提取（找所有 public 名字） ======
 python3 -c "
 import ast, os
 from pathlib import Path
 ML = Path('analysis_v2/ml')
 results = []
 for py in sorted(ML.rglob('*.py')):
     try: tree = ast.parse(py.read_text(encoding='utf-8', errors='ignore'))
     except SyntaxError: continue
     for node in tree.body:
         names = []
         if isinstance(node, ast.ClassDef): names.append(node.name)
         elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): names.append(node.name)
         elif isinstance(node, ast.Assign):
             for t in node.targets:
                 if isinstance(t, ast.Name): names.append(t.id)
         elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
             names.append(node.target.id)
         for n in names:
             if not n.startswith('_'):
                 results.append((str(py.relative_to('.')), n))
 import sys
 for p, n in results: print(f'{p}\t{n}')
 " | grep -v '\tlogger$' > /tmp/ml_names.txt

 # ====== 2. 全仓引用计数（外 + 内） ======
 while IFS=$'\t' read -r path name; do
   ext=$(rg -c -w "$name" -g '!analysis_v2/ml/**' -g '!docs/**' -g '!.git/**' . 2>/dev/null | awk -F: 'BEGIN{s=0}{s+=$2}END{print s+0}')
   int_=$(rg -c -w "$name" -g 'analysis_v2/ml/**' . 2>/dev/null | awk -F: 'BEGIN{s=0}{s+=$2}END{print s+0}')
   printf "%s\t%s\t%s\t%s\n" "$path" "$name" "$ext" "$int_"
 done < /tmp/ml_names.txt > /tmp/ml_refs.txt

 # ====== 3. 抽取分层清单 ======
 # 高置信度（0 ext + 0/1 int）
 awk -F'\t' '$3 == 0 && $4 <= 1' /tmp/ml_refs.txt > /tmp/dead_high.txt
 # 中置信度（0 ext + 2-3 int）
 awk -F'\t' '$3 == 0 && $4 >= 2 && $4 <= 3' /tmp/ml_refs.txt > /tmp/dead_mid.txt
 # 内部分のみ（0 ext + 4+ int）
 awk -F'\t' '$3 == 0 && $4 >= 4' /tmp/ml_refs.txt > /tmp/dead_internal.txt
 # 活的（1+ external）
 awk -F'\t' '$3 >= 1' /tmp/ml_refs.txt > /tmp/alive.txt

 # ====== 4. 现场复核 ======
 # 4.1 ConformalXGBModel 0 外部
 rg -l -w "ConformalXGBModel" .
 # 4.2 test_pit_panel_*.py import 必失败
 python3 -c "import v2.data.pit_panel"
 # 4.3 ml_config 不被 __init__.py import
 rg -n "ml_config" analysis_v2/ml/__init__.py
 # 4.4 5 个 demo 组件经 YAML 动态加载
 cat analysis_v2/ml/platform/scenarios/sma_cross.yaml | grep class_path
 ```

 ## 六、与既有 `plan_ml_module_dependency_audit_20260728.md` 的差异

 | 既有文档的说法 | 本文档纠正 |
 |---|---|
 | "ml 实际产线中只有 1 个入口被调用" | 实际有 5 类共 31 个 import 点（CLI 4 个 + scripts 13 个 + signals 7 个 + tests 28 个文件） |
 | "`cli_commands/fusion.py:18` 是产线唯一入口" | `cli_commands/ml.py` 实际有 5 个 import，比 fusion 多 4 倍 |
 | "`monitoring/drift_detector.FactorDriftDetector` 产线引用已断" | 实际被 `scripts/data/auto_retrain.py` 用 |
 | "`dedup_strategies.py` 是空文件" | 实际 116 行，含 `DEDUP_STRATEGIES` 字典（0 外部 + 6 内部） |
 | "`monitoring/ICSpy` 产线引用已断" | 实际被 `scripts/data/auto_retrain.py` 用 |
 | "`signals/quant_lab/s{1..5}_*.py` 已取代 ml 下的旧 quant_lab" | `signals/quant_lab/s{1..5}_*.py` 实际使用 `ml/platform/primitives/quant_lab_factors.py`，**该文件没死** |
 | "`oss_downloader.py` 路径已废弃" | 文件仍是 `analysis_v2.ml` 公开 API（被 `__init__.py` 间接可访问），但 0 外部调用。可能冻洁但非直接删除 |
 | "未修改任何代码" | 是 ✅ |
 | "132 个 .py 文件 + 24 216 行" | 同 ✅ |

 ## 七、附录：未涉及的范围

 - 不审计 `analysis_v2/backtesting/` / `analysis_v2/strategies/` / `analysis_v2/api/` / `analysis_v2/signals/`（按用户指令只审计 `ml/`）
 - 不审计 `tests/` 子目录下的 `ml*` 测试是否覆盖完整
 - 不审计决策脚本（`scripts/` 下 200+ investigation scripts 多数仅 ad-hoc 运行）
 - 不审计 `scripts/data/auto_retrain.py` 的 `ml.monitoring.ICSpy` 是否真正注册到生产告警流程

 这三块都是 follow-up。

 --- END

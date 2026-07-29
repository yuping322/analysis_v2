# analysis_v2/ml 模块依赖与死代码分析报告

**日期**: 2026-07-29  
**范围**: `analysis_v2/ml/` 全部 132 个 `.py` 文件  
**方法**: 静态 import 追踪 + AST 符号提取，未修改任何代码

## 一、调用关系总览

```
外部入口（CLI / Tests / Scripts）
│
▼  analysis_v2.ml (顶层 __init__.py)
├─ contract.py          ← train_and_score / export_weights / load_weights 等唯一文件契约
├─ data_loader.py       ← MLDataLoader
├─ model_registry.py    ← ModelRegistry / ModelEntry
├─ build_weights.py     ← build_weights
├─ factor_combo.py      ← 因子组合
│
└─ platform/ (组件框架 / Component 元系统)
   ├─ protocols/context.py   ← ★ 全 ml 共享的协议层枢纽（被引用 36 次，居首位）
   ├─ registry/              ← ComponentRegistry
   ├─ pipeline/builder.py    ← PipelineBuilder / Step
   ├─ adapters/parquet.py    ← 读写适配器
   │
   ├─ data/                  ← 数据层（panel_loader, pit_panel, universe, wide_panel, ...）
   ├─ primitives/            ← 基础原语（ma, percentile, returns, rolling_stats, quant_lab_factors）
   ├─ bridge.py              ← PipelineBacktest
   │
   ├─ ml/                    ← 模型训练即服务
   │  ├─ label_builder.py    ← 标签构建
   │  ├─ model_pipeline.py   ← MLPipeline / TrainScorePipeline
   │  ├─ train_lightgbm.py   ← LightGBM 训练
   │  ├─ preprocessing/      ← Winsorize / Impute / Standardize / Kalman / Neutralize
   │  └─ v3_ml/              ← ★ v3 实验子包（feature_store / label_builder / model_training / model_inference / factors）
   │
   └─ components/            ← 组件库
      ├─ attribution_adapter, backtest_adapter, data_source, factor_eval,
      │  factor_wrappers, factors_adapter, report, signal_gate_adapter,
      │  signal_wrappers, timing_adapter, v3_adapters, viz_adapter
      │
      ├─ backtest/           ← daily_engine, long_only, rolling_backtest, transaction_cost, corporate_action
      ├─ factors/            ← baseline_factors, strategy_b_factors, jq_factors
      ├─ fusion/             ← extreme_trainer, portfolio_combiners, weighted_combiners, ic_weighted_synthesis, str_adapter
      ├─ optimization/       ← grid_search, overfitting_detection, portfolio_tuning, sensitivity, utils
      ├─ portfolio/          ← optimizer, qp_optimizer
      ├─ rules/              ← breadth_gate_rules, constraint_rules, event_trading_rules,
      │                         regime_gating_rules, risk_guard_rules, rsrs_gate_rules,
      │                         rule_registry, stop_loss_rules, tradability_rules
      ├─ strategy/           ← strategy, ml_scoring, comparison, dedup_strategies
      └─ synthesis/          ← cross_family, horizon_calibration, intra_family, regime_overlay, residual_overlay
```

**关键发现**: 整个 `analysis_v2/ml` 在实际产线中**只有 1 个入口**被调用：

- `analysis_v2/cli_commands/fusion.py:18` → `analysis_v2.ml.platform.protocols.context.Context`

其余 99% 的模块仅被 `tests/` 与 `scripts/` 引用，从 CLI / 主代码路径看不到。

## 二、被引用最多的核心模块（活跃骨干）

| 排名 | 模块 | 被引次数 | 性质 |
|:---:|------|:---:|------|
| 1 | `platform/protocols/context.py` | 36 | 全 ml 协议中枢 |
| 2 | `platform/__init__.py` | 17 | 包懒加载 / `__getattr__` 转发 |
| 3 | `platform/components/optimization/utils.py` | 5 | 优化工具 |
| 4 | `platform/registry/__init__.py` | 4 | 组件注册表 |
| 5 | `platform/components/portfolio/optimizer.py` | 3 | 组合优化 |
| 5 | `platform/ml/model_pipeline.py` | 3 | MLPipeline |
| 5 | `platform/ml/v3_ml/label_builder.py` | 3 | v3 标签构建 |
| 5 | `platform/ml/v3_ml/model_training.py` | 3 | v3 模型训练 |

`platform/protocols/context.py` 是整个 ml 框架的协议中枢，被几乎所有 component 引用。

## 三、潜在死代码清单

按"死得彻底程度"排序。标准：**产线代码（非 tests / 非 scripts）零引用**。

### 🚨 完全孤立（连 ml 内部都没人 import）

| 文件 | 顶层符号 | 备注 |
|------|----------|------|
| `ml/ml_config.py` | `MLConfig` | 顶层配置 dataclass，全仓库无任何 `from analysis_v2.ml.ml_config import` |
| `ml/platform/data/oss_downloader.py` | `_load_oss_credentials`, `download_file` | 阿里云 OSS 下载器，整个仓库用本地 parquet / AutoDataSource，OSS 路径已被废弃 |
| `ml/platform/components/strategy/dedup_strategies.py` | *(空文件)* | 物理存在但内容实质为空 |
| `ml/quant_lab_pipeline.py` | `run_quant_lab`, `_write_outputs` | 早期 quant_lab 实验链，仅被自身和 1 个测试引用；已被 `signals/quant_lab/s1..s5_*.py` 取代 |
| `ml/rolling_walk_forward.py` | `RollingWalkForward`, `WalkForwardFold`, `WalkForwardResult` | 仅在自身和 1 个测试出现，产线无引用 |
| `ml/platform/primitives/quant_lab_factors.py` | 25 个因子函数（momentum, reversal, ma_signal, volatility, turnover, rsi, macd_hist, bbic, ...） | 自成一系，ml 内部已切到 v3_ml 路径，无外部引用 |
| `ml/platform/scenarios/demo_components.py` | `SMA20/SMA50/CrossSignal/VolFilter/DailyReport` | 仅被 `platform/__init__.py` 按需懒加载，实际无人调用 |
| `ml/platform/components/strategy/comparison.py` | `_get_BT_PERIODS`, `__getattr__` | 动态代理模块，底层转发到 `strategy_registry`，但 `_get_BT_PERIODS` 实测仅测试覆盖 |

### ⚠️ 仅被测试调用（产线引用已断）

以下模块在产线代码中 0 引用，仅有 `tests/` 和 `scripts/` 在调。它们是可行的功能，但在当前产线路径上不参与任何运行流程。

| 文件 | 顶层符号 | 备注 |
|------|----------|------|
| `ml/models/conformal_xgb.py` | `ConformalXGBConfig`, `ConformalXGBTrainer`, `ConformalXGBModel`, `ConformalFoldResult` | 共形 XGB |
| `ml/models/logistic_4f.py` | `Logistic4FConfig`, `Logistic4FTrainer`, `Logistic4FModel`, `FoldResult` | 4 因子逻辑回归 |
| `ml/models/{ensemble,lightgbm,linear,sklearn,xgboost}.py` | 各 `build_*_classifier/regressor` 函数 | 模型工厂 |
| `ml/models/__init__.py` | re-export | 空壳 + 重导出 |
| `ml/monitoring/decay_tracker.py` | `ICSpy` | IC 衰减跟踪器 |
| `ml/monitoring/drift_detector.py` | `FactorDriftDetector` | 因子漂移检测 |
| `ml/pipelines/{classification,evaluator,walk_forward}.py` | `LongShortEvaluator`, `WalkForwardConfig`, `ClassificationPipeline` | 旧版 ML pipeline |
| `ml/platform/components/fusion/ic_weighted_synthesis.py` | `ICWeightedSynthesis`, `RollingICWeightedSynthesis`, `IRWeightedSynthesis` | IC/IR 加权融合 |
| `ml/platform/components/synthesis/{cross_family,horizon_calibration,intra_family,regime_overlay,residual_overlay}.py` | 5 个 synthesis 组件 | 实验性组合策略 |
| `ml/platform/components/rules/{constraint_rules,rule_diagnostics}.py` | `cap_weights` 等 | 约束规则 / 规则诊断 |
| `ml/platform/components/optimization/utils.py` | 优化工具函数 | 虽被 5 个文件引用，但这 5 个全是优化子组件自身 |
| `ml/platform/components/backtest/{corporate_action,long_only,transaction_cost}.py` | 回测子组件 | long_only 也是 ml 回测核心，但 ml 平台整体不被产线引用 |
| `ml/platform/data/{panel_loader,pit_panel,universe,wide_panel}.py` | PIT 面板 / universe 工具 | |
| `ml/platform/ml/preprocessing/factor_preprocessor.py` | Winsorize/Impute/Standardize/Kalman/Neutralize 组件 | |
| `ml/platform/ml/v3_ml/{feature_store,label_builder,model_training,model_inference,factors/price_volume_factors}.py` | v3 实验链 | 有测试覆盖，但产线无引用 |
| `ml/platform/protocols/{context,order}.py` | `Context`, `Order` 协议 | 虽然被引用最多（36/2 次），但全在 ml 内部；产线 CLI 只用到 `Context` 的 1 行 |
| `ml/primitives/{kalman_preprocessor,str_factor_feature}.py` | Kalman 预处理 / STR 因子特征 | |
| `ml/platform/primitives/{percentile,returns}.py` | 基础统计原语 | |

### 📦 包内混入的测试文件（建议迁出到 `tests/`）

按 repo 规范，测试应在 `tests/` 目录。以下 3 个 test 文件混在 `ml/platform/data/` 包内：

| 文件 | 测试类 |
|------|--------|
| `ml/platform/data/test_pit_panel_disclosure_lag.py` | `TestCheckDisclosureLagStatus`, `TestApplyDisclosureLagPathA/B` |
| `ml/platform/data/test_pit_panel_survivorship.py` | `TestInputValidation`, `TestEmptyDataFrame`, `TestNoDelistedStocks`, 等 |
| `ml/platform/data/test_pit_panel_tradable_mask.py` | `TestCountTradingDaysSinceListing`, `TestComputeTradableMask` |

它们在 pytest 收集时可能被意外扫到（包内位置），但与同目录生产代码解耦后属于"包内自测"，应迁到 `tests/ml_platform/`。

## 四、可疑发现与备注

1. **`ml/__init__.py` 自述"顶层旧模块已冻结，不再开发（ADR-0009 Phase 5 处理）"** — 与 `ml_config.py` / `quant_lab_pipeline.py` / `rolling_walk_forward.py` / `primitives/` 长期无人调用相符，是冻结退化区。

2. **`ml/platform/components/strategy/dedup_strategies.py` 物理为空文件**，可立即清理。

3. **`ml/platform/components/factors/baseline_factors.py`** 在产线代码中已无引用，仅被 `strategy.py` 内部 `_make_prod_stub` 等 stub 函数封装。实质是 stub 工厂而非生产调用链。

4. **`ml/platform/data/oss_downloader.py`** 是 OSS（阿里云对象存储）下载器，整个仓库都用本地 parquet / AutoDataSource，OSS 路径应该已经被废弃。

5. **`ml/quant_lab_pipeline.py`** 和 **`ml/platform/primitives/quant_lab_factors.py`** 是早期 quant_lab 实验链。当前有一条独立路线 `analysis_v2/signals/quant_lab/s1..s5_*.py` 在用，看起来已取代 ml 下的旧 quant_lab。

6. **`ml/platform/components/strategy/comparison.py`** 顶层符号 `_get_BT_PERIODS` 和 `__getattr__` 表明这是一个动态代理模块（用 `__getattr__` 转发到 `strategy_registry`），不是简单死代码——但若只是转发壳，可考虑直接 re-export。

7. **`__init__.py` 被脚本误判为"无调用者"** 是正常现象——`from analysis_v2.ml import X` 这种语法间接命中，不被静态 `from X import Y` 模式捕获，是分析方法的盲区。

## 五、快速清理优先级建议

如果要做死代码清理，建议按以下优先级：

### 立即清理（零内部引用，无争议）

1. `ml/platform/components/strategy/dedup_strategies.py` — 空文件
2. `ml/platform/data/oss_downloader.py` — OSS 路径废弃
3. `ml/platform/data/test_*.py` — 3 个包内自测，迁到 `tests/`
4. `ml/ml_config.py` — `MLConfig` 全仓库 0 引用

###  probation / 需二次确认（有 ml 内部引用但产线断）

5. `ml/quant_lab_pipeline.py` + `ml/platform/primitives/quant_lab_factors.py` — 被 signals/quant_lab 取代
6. `ml/rolling_walk_forward.py` — 旧 walk-forward，已被 ml.platform 组件取代
7. `ml/monitoring/{decay_tracker,drift_detector}.py` — 监控模块，可接入主流水线或清理
8. `ml/models/{conformal_xgb,logistic_4f}.py` — 实验模型
9. `ml/pipelines/{classification,evaluator,walk_forward}.py` — 旧 pipeline，v3 已取代
10. `ml/platform/components/fusion/ic_weighted_synthesis.py` — 仅 3 个组件，无外部引用
11. `ml/platform/components/synthesis/{5 files}` — 5 个合成组件，被 ml 内部引用但产线断
12. `ml/platform/ml/v3_ml/{5 files}` — v3 实验子包，有测试无产线

### 保留（有实际 ml 内部或产线调用）

- `platform/protocols/context.py` — 36 个调用者，协议中枢
- `platform/components/backtest/long_only.py` — 回测核心
- `platform/components/factors/{jq_factors,strategy_b_factors}` — 因子组件
- `platform/components/strategy/strategy.py` — 策略组件
- `platform/components/optimization/` — 虽仅内部引用，但子组件互相依赖形成功能群
- `contract.py`, `data_loader.py`, `model_registry.py`, `build_weights.py` — 文件契约入口
- `ml/platform/ml/model_pipeline.py` — MLPipeline 核心

---

## 附：分析方法说明

- **import 追踪**: 对整个仓库所有 `.py` 文件做正则匹配 `from analysis_v2.ml...import`，建立调用矩阵
- **符号提取**: 对每个 ml 文件做 AST parse，提取顶层 `class` / `def` 定义
- **死代码判定**: 产线代码（排除 `tests/`、`scripts/`、`analysis_v2/ml/` 自身）对其零引用
- **限制**: `__init__.py` 的 `__getattr__` 懒加载模式无法被静态追踪；`from analysis_v2 import ml` 全量导入模式也无法精确命中具体符号。测试覆盖度高的模块即使产线无引用，仍可能是设计上的对外能力。

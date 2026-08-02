# ML 因子主线重构设计与实施说明

> 状态：主线已落地，旧 `ml/platform` 进入兼容维护期
> 适用范围：`analysis_v2/ml`、`factor_batch`、`evaluation`、`backtesting`、CLI/API  及模型注册

## 1. 目标与边界

ML 的唯一生产主线是：

```text
FactorCache → MLDatasetBuilder → CausalPreprocessor
            → PurgedWalkForward → MLTrainer → OOF/metrics
            → ModelRegistry(candidate) → promotion(champion)
            → MLInference → factor_batch.publisher → backtesting
```

目标不是再增加一个模型集合，而是把“标签、数据、切分、评估、注册、推理”收敛成一条可审计路径：

1. 同一份价格数据只能由一个标签实现解释；
2. 任意训练折的预处理只看训练折；
3. OOF 预测只生成一次，禁止重复覆盖；
4. 评估只能读 OOF 或锁定 holdout，不能读 in-sample 预测；
5. 推理严格依赖已注册 schema，缺特征直接失败；
6. 研究产物和稳定模型分离，均有 `result/report/manifest` 或 `meta/checksum`。

本轮不删除仍被策略平台、Alpha Lab 和历史研究脚本引用的 `ml/platform` 全部代码；这些代码只保留兼容职责，不得成为新功能入口。

## 2. 分层设计

| 层 | 模块 | 责任 | 禁止事项 |
|---|---|---|---|
| L0 | `core`, `data` | 配置、缓存、行情数据 | ML 直接读分区、直接调数据源 |
| L1 | `factors`, `evaluation` | 因子和统一 IC/IR/显著性 | 在 ML 内定义新因子、重复实现 IC |
| L2 | `factor_batch`, `backtesting` | 因子发布、组合回测 | 训练模块私自模拟交易 |
| L3 | `ml`, `cli_commands`, `api` | 数据集、训练、推理、发布编排 | 反向依赖应用脚本或旧训练入口 |

主线模块职责：

- `contracts.py`：Pydantic 配置和结果契约；参数非法在入口失败。
- `labels.py`：按交易日位置构造 `P[t+delay+h]/P[t+delay]-1`，同时返回 `entry_date`、`label_end`。
- `dataset.py`：只通过 `FactorCache` 获取因子和行情，输出一行一个 `(feature_date, symbol)` 的长表。
- `preprocessing.py`：截面 winsor/rank/zscore；训练折中拟合的中位数只作缺失兜底。
- `splitting.py`：expanding/rolling 训练窗口、embargo、label-end purge。
- `trainer.py`：每折独立 fit，汇总 OOF，断言 `(date, symbol)` 唯一，再 fit final model。
- `inference.py`：从 registry 加载 bundle，严格按 schema 取因子并输出 score panel。
- `promotion.py`：以 OOF 天数、覆盖率、均值 IC、ICIR 作为晋升门槛。
- `artifacts.py`：写入人读、机读、审计三类产物。

## 3. 数据与标签契约

### 3.1 训练长表

必须包含：

```text
feature_date, symbol, <features>, label, raw_label,
entry_date, label_end
```

`feature_date` 是信号可见日；`entry_date` 是执行延迟后的价格日；`label_end` 是收益窗口最后一天。切分只允许使用 `label_end < test_start` 的训练行。

### 3.2 标签定义

默认配置：5 个交易日 horizon、1 个交易日 execution delay、close 价格、截面 rank。任何地方禁止使用：

```python
close.pct_change(-horizon)
```

因为它是反向收益。正确实现必须基于观察到的交易日位置，并保留标签结束日期以便 purge。

### 3.3 数据缺失策略

- 缺因子、缺价格、公共股票数低于阈值：抛出 typed ML exception；
- 截面内缺失：由预处理器按明确规则填充；
- 推理 schema 缺字段：抛出 `MLFeatureSchemaError`；
- 不允许静默等权、不允许当前批次均值填充、不允许把失败预测变成全 0。

## 4. 训练与评估流程

每个 fold 的顺序固定为：

```text
split → train-only preprocessor.fit
      → train transform / test transform
      → estimator.fit(train)
      → test prediction (OOF)
```

训练完成后：

1. 检查 OOF `(feature_date, symbol)` 无重复；
2. 用 `FactorEval.ic()` 和 `ic_summary()` 计算 IC、IR、t-stat、p-value；
3. 记录 OOF 日期数、股票覆盖率、fold 边界和 purge 行数；
4. 仅在 OOF 评估结束后，用完整训练数据 fit 最终 bundle；
5. bundle 进入 `candidate`，不得自动成为 `champion`。

评估指标至少包括：`mean_ic`、`std_ic`、`ir`、`icir_annual`、`p_value`、`oof_dates`、`oof_rows`、`coverage`。

## 5. 模型注册与发布

```text
data_cache/ml_models/<name>/<version>/
├── bundle.pkl
├── meta.json
└── checksums.json
```

`meta.json` 必须包含模型类型、因子列表、训练截止日、超参数、指标、数据 fingerprint、代码 SHA、状态和 checksum。保存使用临时目录后 rename；晋升使用临时元数据和 `champion.json` 指针替换，避免半写入状态。

发布 score 使用版本化目录：

```text
data_cache/ml_data/predictions/<name>/<version>/scores.parquet
```

回测必须引用明确版本，不能隐式取最新候选模型。

## 6. CLI/API 约定

```bash
analysis-v2 ml train --config config.json
analysis-v2 ml predict --name <name> --version champion --start ... --end ...
analysis-v2 ml promote --name <name> --version <candidate>
analysis-v2 ml list [--name <name>]
analysis-v2 ml inspect --name <name> --version <version>
```

脚本优先调用：`analysis_v2.api.ml_train()`、`ml_predict()`、`ml_promote()`；只有需要人机交互时使用 CLI。训练运行目录必须包含 `result.json`、`report.md`、`manifest.json`。

## 7. 已处理的高风险问题

| 问题 | 处理 |
|---|---|
| forward return 方向错误 | 统一到 `labels.py` 和 `close.shift(-h)/close-1` |
| 普通时间切分造成标签重叠 | `PurgedWalkForward` 按 `label_end` purge，并支持 embargo |
| 预处理器跨折泄漏 | 每折独立 fit；Kalman 从 `smooth()` 改为 causal `filter()` |
| OOF 重复覆盖 | trainer 对 `(date, symbol)` 做唯一性断言 |
| 推理缺特征静默降级 | schema 严格检查，缺失直接报错 |
| 失败预测静默等权/全 0 | 旧 v3 inference 改为抛出异常 |
| 全期 IC 权重泄漏 | 旧 fusion/strategy combiner 改为信号日前 expanding/trailing 权重 |
| group cumulative return 单位错误 | 修正为 `cumprod(1 + daily_return)` |
| 回测参数未传递 | runner → engine 传入交易成本、T+1、调仓频率 |
| 随机常数因子 | production stub 改为显式 `NotImplementedError` |

## 8. 删除与兼容策略

已删除无生产引用的 `ml_config.py`、`conformal_xgb.py`、`logistic_4f.py`、旧 `train_lightgbm.py`、旧 v3 `feature_store.py`。旧 `ml/platform` 保留以下兼容范围：

- 历史策略和 Alpha Lab 的组件导入；
- 旧数据结构到新标签/推理契约的 adapter；
- 只读历史报告和回放任务。

新代码禁止从旧平台复制训练、标签、IC 或数据加载实现。下一阶段按引用数下降顺序迁移 `platform/ml/v3_ml/model_training.py`、旧 `model_pipeline.py` 和未使用的实验组件。

## 9. 后续技术升级路线

### P0：上线前硬化

1. 增加端到端真实 Parquet fixture，覆盖未来价格缓冲、停牌、缺失截面和跨年交易日。
2. 为 `ModelRegistry` 增加 checksum 损坏、并发保存、半写入恢复测试。
3. 在 CI 增加 `analysis-v2 doctor`，禁止新增直接数据源、直接 parquet、手算 IC/returns。
4. 固定 promotion gate 配置版本，所有晋升记录写入审计目录。

### P1：研究效率与可复现

1. 引入 dataset snapshot/fingerprint，训练时保存因子可用性快照。
2. 增加固定 holdout 和 walk-forward 版本化基准，禁止只看单次 OOF。
3. 增加模型对比报告：不同 horizon、universe、成本假设和 turnover。
4. 将 score publisher 接到标准 backtest/报告链路，形成“训练—发布—回测”单命令编排。

### P2：生产监控

1. 每日监控 feature missing rate、mean shift、score drift、coverage、IC decay。
2. champion 只读；新候选必须通过自动门槛和人工审阅后晋升。
3. 对数据源延迟、因子版本变化、模型 checksum 和代码 SHA 建立告警。
4. 记录推理 `as_of`，确保盘中/盘后重跑结果可复现。

### P3：模型能力

1. 在 Ridge/LightGBM 稳定后再接分类、排序和多 horizon，不允许并行出现多个训练入口。
2. 加入按行业/市值/流动性分层的条件 IC，但必须沿用 `FactorEval` 和 OOF 口径。
3. 仅在数据量和监控成熟后引入 stacking、conformal 或深度模型。

## 10. 验收标准

- 主线单元测试、标签方向、purge、OOF 唯一性、registry checksum 全部通过；
- `analysis-v2 ml --help`、训练配置校验、模型列表/检查/晋升命令可用；
- 新 ML 代码 `ruff --select F,E9` 通过；
- 全量测试若被历史策略注册表或全局静态检查阻塞，必须在发布报告中明确列出，不得将其标记为主线通过。

## 11. 当前已知基线问题

以下问题不阻塞新的 ML 主线，但应在后续专项修复：

1. 策略注册表分组、fusion 权重归一化和 `Strat01_ETF_Premium` 因子键已在本轮统一；对应回归测试分别为 19、7 和 5 项通过。
2. 当前工作区缺少 `data_cache/config/family_map.json` 时，CLI 会输出一次可解释的 warning 并使用空映射；配置属于运行环境资产，后续应补齐配置分发，并由 `doctor` 提供显式诊断项。
3. 全仓库 mypy/ruff 仍有历史平台和策略文件错误；本次新增/修改主线文件已通过 `ruff --select F,E9`，不能据此宣称全仓库静态检查通过。
4. `eval event-study {run,report}` 已统一 CLI 入口和参数面，但事件文件/基准收益的标准输入契约尚未固化；当前建议直接调用 `EventStudyAnalyzer`，下一阶段再接入统一 artifact 输入。

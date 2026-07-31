# Task: ML 因子训练（causal mainline）
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

状态：主线已切换到 `analysis-v2 ml`。旧 `research ml` / `mine ml` 仅保留兼容入口，必须传入新格式配置。

## 训练配置

```json
{
  "name": "lgb_alpha_5d",
  "dataset": {
    "factors": ["pb_ratio", "pe_ratio", "turnover_rate"],
    "start": "2018-01-01",
    "end": "2025-12-31",
    "label": {
      "horizon": 5,
      "execution_delay": 1,
      "price_field": "close",
      "transform": "cross_section_rank"
    },
    "min_feature_coverage": 0.8
  },
  "split": {
    "mode": "expanding",
    "min_train_days": 504,
    "test_days": 63,
    "step_days": 63,
    "min_folds": 4
  },
  "estimator": {
    "kind": "lightgbm",
    "params": {
      "n_estimators": 200,
      "learning_rate": 0.05,
      "max_depth": 4,
      "min_child_samples": 50
    },
    "random_seed": 42
  }
}
```

## 主命令

```bash
analysis-v2 ml train --config configs/ml/lgb_alpha_5d.json
analysis-v2 ml list --name lgb_alpha_5d
analysis-v2 ml predict --name lgb_alpha_5d --version champion --as-of 2026-07-31 --publish
analysis-v2 ml promote --name lgb_alpha_5d --version <candidate_version>
```

既有分数工厂命令继续保留：

```bash
analysis-v2 ml list-scores
analysis-v2 ml build-weights --score <score_name> --out <weights_name>
analysis-v2 ml list-weights
```

训练结果写入：

```text
data_cache/temp/ml/<run_id>/
├── result.json
├── report.md
├── manifest.json
├── config.json
├── folds.json
├── metrics.json
└── oof_predictions.parquet
```

模型稳定产物写入：

```text
data_cache/ml_models/<name>/<version>/
├── bundle.pkl
├── meta.json
└── checksums.json
```

## 关键约束

- 标签为 `P[t+delay+h] / P[t+delay] - 1`，不能使用 `pct_change(-h)`。
- 评估和回测只能使用 OOF 预测或锁定 holdout。
- 预处理器只在每个训练折 fit。
- 禁止 `bfill`、centered rolling 和 `KalmanFilter.smooth()`。
- 禁止 ML 直接遍历 Parquet 或调用行情数据源。
- 缺特征、schema 不一致、模型预测失败必须报错，不能静默等权。
- champion 晋升需要通过 OOF 天数、覆盖率、IC/ICIR 门槛。

## 运行产物检查

```bash
cat data_cache/temp/ml/<run_id>/result.json
cat data_cache/temp/ml/<run_id>/manifest.json
analysis-v2 ml inspect --name <name> --version <version>
```

如果数据不完整，先运行：

```bash
analysis-v2 data meta
analysis-v2 factor list --json
```

不要自动修改 `.env`、`core/config.py` 或删除 `data_cache`。

# Task: ML 因子训练 (ML Factor Training)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## 触发条件

- "训练 ML 因子组合" / "跑一下 ML 训练"
- "用 LightGBM 训练"
- "ML 分数 → 建仓权重"

## 架构前提（ADR-0009，别搞错方向）

`ml/` 是**独立旁挂的分数工厂**，与 `strategies/` **零耦合**：

```
ml 训练 → ScorePanel → ml build-weights → Weights → 落盘 data_cache/ml_data/
                                                        ↓ 手动搬运
                                          backtesting.execute_weights（唯一执行核心）
```

- 策略**不** import ml，`StrategyContext` 里没有 ML 分数字段
- ml **不得**自己实现收益/成本/指标计算，必须委托
  `backtesting/strategy_runner.py::execute_weights`
- 两者之间**没有代码路径**，产物靠文件落盘 + 人工搬运

`tests/test_architecture.py::test_ml_backtest_components_delegate_execution_core` 机械看守这条。

## 前置检查

- [ ] 因子已算并在缓存：`analysis-v2 factor list --cache`
- [ ] 训练样本 ≥3 年日频（<2 年会欠拟合）
- [ ] **没有别的因子计算在跑**（见 `_common.md` §一）

## 主流程

### 场景 A：训练 LightGBM 因子组合

```bash
analysis-v2 mine ml --train-end <YYYY-MM-DD> --test-end <YYYY-MM-DD>
```

调参：

```bash
analysis-v2 mine ml \
    --train-end <YYYY-MM-DD> --test-end <YYYY-MM-DD> \
    --n-estimators 200 --learning-rate 0.05 \
    --max-depth 6 --min-samples-leaf 20
```

训练后直接跑分档回测：

```bash
analysis-v2 mine ml --train-end <起> --test-end <止> --backtest
```

> **旧版手册这里几乎全是错的**。真实参数只有：
> `--train-end` `--test-end` `--n-estimators` `--learning-rate` `--max-depth`
> `--min-samples-leaf` `--backtest` `--background` `--timeout`。
>
> 不存在的参数：`--pool` `--start` `--end` `--horizon` `--label` `--n-factors`
> `--factors` `--calibrate` `--drift-check` `--l1` `--l2`。
> 命令也不是 `research ml`——`research` 域下只有
> `html-report` / `tear-sheet` / `dedup` / `pipeline`。
>
> 特征集与标签在**代码里配置**（`analysis_v2/ml/`），不是 CLI 参数。

### 场景 B：分数 → 权重（建仓）

```bash
analysis-v2 ml list-scores                # 已保存的 ScorePanel
analysis-v2 ml build-weights --help       # ScorePanel → 门控建仓 → Weights
analysis-v2 ml list-weights               # 已保存的 Weights
```

产物落 `data_cache/ml_data/`。要回测这些权重，**手动**把文件交给
`backtesting.execute_weights`——这是设计上的唯一通路（ADR-0009），不是缺陷。

### 场景 C：后台训练

```bash
analysis-v2 mine ml --train-end <起> --test-end <止> --background --timeout 7200
```

查询见 `_common.md` §三（目前只能看日志与产物目录）。

## 预期输出

- 模型与训练产物：`data_cache/ml_models/`（稳定层）
- 实验产物：`data_cache/temp/ml/v2/`、`temp/ml/v3/`
- stdout：特征重要性、训练/验证/OOS 的 IC 对比

`model.pkl` **不要提交到 git**。

## 失败处理

通用错误走 [`error_recovery.md`](error_recovery.md)。ML 特有的：

| 现象 | 处理 |
|---|---|
| 特征全 NaN / 不足 | `analysis-v2 factor list --cache` 看实际可用；`analysis-v2 data backfill --dry-run` 看缺列 |
| OOM | 缩短训练区间；先按池算因子再训练；见 `_common.md` |
| OOS IC < 0.02 | **这是事实不是错误**。诚实告知，不要反复调参硬挤 OOS 表现——那是在过拟合验证集 |

### 已知坑：rank 变换单调性

对横截面 long/short 策略，任何单调变换（rank、zscore、`abs(rank)`）产生**相同**的
回测指标。这是预期行为不是 bug。要比较变换效果得用非 rank-based 策略，
或对比 directional exposure。详见 `analysis_v2/ml/__init__.py`。

### 已知坑：`rolling_ic_series` 路径

`data_cache/temp/ml/v3/rolling_backtest/rolling_ic_series.csv` 是无日期后缀的遗留路径，
实际输出带日期（`rolling_ic_series_20260703.csv`）。读取时先按日期匹配，找不到再 fallback。

## 下一步建议

1. 回测 ML 信号：`analysis-v2 mine ml ... --backtest`，或走 [`backtest.md`](backtest.md)
2. 建仓权重：场景 B
3. 归因：`analysis-v2 attribution report --help`

## 参考

- 训练 CLI：`analysis_v2/cli_commands/mine.py`
- 分数工厂 CLI：`analysis_v2/cli_commands/ml.py`
- ML 框架：`analysis_v2/ml/`
- 架构决策：`docs/adr/0009-ml-score-factory.md`
- 执行核心：`analysis_v2/backtesting/strategy_runner.py`

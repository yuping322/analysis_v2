# Evaluation / Research / Backtest — 概念与边界

## 核心问题

在一套量化研究框架里，"因子评估"（evaluation）、"回测"（backtest）、"研究"（research）经常被混用。这个文档说清楚它们的业务含义、代码边界、以及为什么目前不把 backtest 合并进 evaluation。

---

## 1. 三者的业务含义

```
                    ┌──────────────────────┐
                    │   Factor Research    │   ← 因子研究：发现、生成、筛选
                    │   (寻找候选因子)      │
                    └────────┬─────────────┘
                             │ ↓ 候选因子
                    ┌──────────────────────┐
                    │   Factor Evaluation  │   ← 因子评估：统计检测、IC/IR/FDR
                    │   (筛掉伪因子)        │
                    └────────┬─────────────┘
                             │ ↓ 通过质检的因子
                    ┌──────────────────────┐
                    │   Backtest / Cert    │   ← 策略回测：模拟交易、组合优化
                    │   (验证可交易性)      │
                    └──────────────────────┘
```

### Evaluation（因子评估）— 你先问"这个因子有没有预测能力"

做的事：
- 横截面 IC / 时间序列 IC / ICIR
- FDR 多重假设检验
- DSR 衰减率
- 正交性检测（是否只是已有因子的组合）
- 抗过拟合测试
- 容量分析（会不会被自己的交易量打垮）
- 门控（Gate）：门槛检查，不达标直接淘汰

**评估的对象是因子本身**，不涉及怎么用它做策略。评估的结论是"这个因子有统计显著性"。

### Backtest（策略回测）— 然后问"这个因子能不能赚钱"

做的事：
- 分档回测（long/short 组合）
- 多因子加权回测（信号合成）
- 组合优化（均值方差、风险预算）
- 交易成本/滑点/冲击成本
- 情景分析（牛市/熊市/震荡市表现）
- 样本外验证 / Walk-forward 分析
- OOS 证书（认证报告）

**回测的对象是策略**（信号 → 权重 → 交易 → 绩效）。它回答"这个策略的历史模拟收益如何"。

### Research（因子研究 / 挖掘）— 最后问"还有没有更好的因子"

做的事：
- 遗传算法搜索数学表达式
- 已有因子组合 / 变换（abs, rank, log 等）
- ML 因子注入（LightGBM 产出信号 + 因子 + 回测）
- 因子库管理（library/ 按风格分组）
- 冠军因子追踪

**研究的对象是因子空间**。它回答"在这个搜索空间里，哪些未发现的表达式可能是好因子"。

---

## 2. 为什么 Backtest 不放进 Evaluation

### 2.1 评估链的天然分界

一个好的量化框架里，这两件事应该松耦合：

```
因子评估 (statistics/)   ← 只有 numpy/scipy/pandas →  快，轻，可批量跑
                        ↓ 通过的因子
策略回测 (reporting/)    ← 需要回测引擎 →  慢，重，需要更多配置
```

如果合在一起：
- 每次评估都要带回测引擎 → 慢好几倍
- Gate 检查（简单门槛）和回测（完整模拟）的逻辑层级完全不同
- 评估可以批量跑 1000 个因子，回测不行

### 2.2 当前评价分离度

| 维度 | Evaluation (statistics/) | Backtest (backtesting/ + reporting/) |
|------|--------------------------|--------------------------------------|
| 输入 | 因子面板 + 收益 | 因子面板 + 权重方案 + 交易规则 |
| 输出 | IC/IR/FDR/DSR/稳定性 | 净值曲线、换手率、夏普、最大回撤 |
| 耗时 | 秒级（全市场 x 3年） | 分钟级（每因子每参数组合） |
| 批量化 | 易（内存计算） | 难（需组合优化） |
| 依赖 | core, data, factors | + backtesting, timing_engine |

### 2.3 例外：OOS Gate 和 UnifiedEvaluator

```python
# evaluation/gates/oos_gate.py（唯一例外）
# 这个 Gate 需要回测结果来做样本外验证
# 用 lazy import 避免 statistics/ 依赖 backtesting/
class OOSGate(Gate):
    def evaluate(self, ctx):
        from analysis_v2.backtesting import ...  # lazy import
```

`UnifiedEvaluator`（在 `evaluation/reporting/`）是一个高级编排入口：
```
因子 → GATES（门槛检查）→ STATISTICS（详细统计）→ REPORT（回测 + OOS + 证书）
```
它在 reporting/ 层，所以可以合法 import backtesting。

---

## 3. 三层架构是否过重

### 3.1 当前实际上是 3 层，不是 4 层

AGENTS.md 写的是 4 层，但真正在实际依赖推导中，是 3 层：

```
Layer 2  应用层   cli_commands, mining/ml, visualization, scoring
Layer 1  执行层   evaluation, backtesting, signals, timing_engine, factor_batch
Layer 0  基础层   core, data, data_download, factors, indicators
```

看依赖关系：**factors/ 和 indicators/ 是计算层，不是基础层。** 所以更合理的分层是：

```
L3: 应用层    = CLI, mining, ml, scoring, visualization
L2: 评估层    = evaluation(reporting+), backtesting, signals, timing_engine
L1: 计算层    = evaluation(statistics), factor_batch, factors, indicators, factor_batch
L0: 基础层    = core, data, data_download
```

但这样 L1 和 L2 的区分对于写代码来说过于精细。**简化为 3 层 + 子目录规则更实用：**

```
L2 应用层    cli_commands, mining, ml, scoring, visualization, evaluation.reporting
L1 领域层    evaluation, backtesting, signals, timing_engine, factor_batch
L0 基础设施  core, data, data_download, factors, indicators
```

关键约束就两条：
1. `evaluation/statistics/` 不能 import `backtesting` ✅
2. `evaluation/reporting/` 可以 import `backtesting` ✅

### 3.2 为什么不合并

当前的粒度是合理的——不要为合并而合并。如果哪天发现 `evaluation/` 内部只有 10 个文件，再考虑合并。现在 60+ 文件分 statistics (~40) + reporting (~9) + gates (~10) 刚刚好。

---

## 4. ML + Backtesting 的关系

ML 和 backtesting 的关系是"做完策略需要回测"，不是 ML 直接去调回测。

当前的使用模式：

```python
# ml/ — 训练 ML 因子
from analysis_v2.ml import MLInference, MLService, TrainingSpec

result = MLService().train(TrainingSpec.model_validate(config))
ml_factor_panel = MLInference().predict(result.name, result.candidate_version)

# 然后这个 ML 因子进入正常的回测流程：
# 方式和任何普通因子一样
result = backtest_factor(ml_factor_panel, rules=...)
```

在 CLI 中已经有一条通路：

```
analysis-v2 ml predict --name my_model --version v1 --start 2025-01-01 --end 2025-12-31
analysis-v2 backtest ...          # 将已发布的 score 交给统一回测入口
```

ML 输出的是一列数值（信号），它可以：
- 被当作"因子"进入 evaluation（评估它有没有预测能力）
- 进入 backtesting（做多因子组合）
- 被 mining 模块当作输入特征（GA 挖掘）
- 被 timing_engine 择时决策

所以 ML 模块本身不背回测引擎——它的输出走标准的 evaluation / backtesting 管道。

---

## 5. 总结：什么时候选什么

| 你想做什么 | 执行入口 | 模块 |
|---|---|---|
| 看看因子值是否分布合理 | `analysis-v2 data quality` | `evaluation/statistics/data_quality/` |
| 算因子的 IC/IR | `analysis-v2 factor eval` | `evaluation/statistics/` |
| 看因子在不同市值区间的表现 | `from evaluation.statistics import cap_stratification` | `evaluation/statistics/cap_stratification.py` |
| 对两个因子做去重 | `analysis-v2 factor dedup` | `evaluation/statistics/factor_correlation.py` |
| 做一个完整的因子报告（含回测） | `analysis-v2 factor report` | `evaluation/reporting/` |
| 分档回测 | `analysis-v2 factor quantile` | `backtesting/` |
| 多因子组合回测 | `analysis-v2 backtest multi` | `backtesting/` |
| 用 GA 找新因子 | `analysis-v2 research ga-mine` | `mining/` |
| 训练 ML 因子 | `analysis-v2 ml train --config config.json` | `ml/` 主线 |
| ML 因子 + 回测 | `analysis-v2 ml predict` → `analysis-v2 backtest` | `ml/` → `backtesting/` |

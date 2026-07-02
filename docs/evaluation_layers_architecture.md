# Evaluation 分层架构：业务语义与模块边界

> 回答: Research / Backtest / Evaluation 分别是做什么的，为什么这么分，以及能不能简化。

---

## 1. 三个概念的业务语义

### Evaluation (评估) — "这个因子好不好？"

**回答的问题**: 给定一个因子或信号，用历史数据衡量其预测能力、稳定性和独特性。

**本质**: 一套**通用的测量仪表**。不管因子来自哪里（人工构造、GA 挖掘、ML 训练），
都用同一套标准去量它。

**关键指标**:
- IC / Rank IC / 中性化 IC
- FDR (False Discovery Rate)
- DSR (Deflated Sharpe Ratio)
- 正交性 / 相关性
- 因子质量 (缺失率、极端值、单调性等)

**边界**: Evaluation 不做"交易决策"，不做"组合构建"。它只回答"这个因子表现如何"。

### Backtest (回测) — "这个策略赚不赚钱？"

**回答的问题**: 给定一个信号+交易规则+风控约束，模拟实际交易结果。

**本质**: 一场**模拟交易实验**。需要完整的交易上下文:
- 信号生成 / 因子组合
- 仓位管理 (权重、再平衡)
- 交易执行 (滑点、冲击成本)
- 风险管理 (止损、杠杆、集中度)
- 组合优化

**关键输出**: 收益曲线、夏普比、最大回撤、换手率、容量。

**边界**: Backtest 需要 Evaluation 的结果作为输入信号质量保障，但 Evaluation 不需要 Backtest。

### Research (研究) — "我该用哪个因子？"

**回答的问题**: 综合所有证据，决定哪些因子值得投信任、如何组合。

**本质**: 将 Evaluation 和 Backtest 的结果"翻译"为**可决策的报告**。
Research 的回答是判断性的（grade / pass / fail / watch），而不是描述性的（IC=0.03）。

**关键输出**:
- 因子报告 (Factor Report) — 因子全景评价
- 因子证书 (Factor Certificate) — 多维度综合等级
- 策略对比 (Strategy Comparator) — 多策略同台
- 市场评估 (Market Assessment) — 当前市场适合什么因子
- 战略生命周期 (Strategy Lifecycle) — 因子从孵化到退役

---

## 2. 为什么三层不复杂 — 反而让每层变简单

### 真正的复杂来自"混在一起"

用户担心的"三层复杂"是有道理的——如果每层内部又分很多子层的话。
但这里的逻辑和项目当前的实际问题是对应的：

```
Current problem:  evaluation/ 里既有 pure stats, 又有 reports, 又有 gates
                  statistics/ 和 reporting/ 的边界是模糊的
                  gates/ 里有 backtesting 依赖

Fix:              statistics/ 只管"测"
                  reporting/  只管"报告"
                  gates/      只引用 statistics/, 不引用 reporting/
```

### 反例: 如果把三层合并成一层

```
evaluation/
├── ic.py                  ✓ 纯统计
├── fdr.py                 ✓ 纯统计
├── dsr.py                 ✓ 纯统计
├── scoring.py             ✓ 纯统计
├── factor_report.py       ✗ 依赖 backtesting + 图表
├── unified.py             ✗ 编排层
├── oos_certificate.py     ✗ 依赖 backtesting
├── market_assessment.py   ✗ 依赖图表
```

这样 `evaluation/` 就无法被 `backtesting/` 引用（循环依赖），
evalation 模块本身的 import 图也变成一团糨糊。

**结论**: 三层不是额外复杂度，是把已有的混合体拆成可管理的小块。

---

## 3. 模块图

```
┌─────────────────────────────────────────────────────────────────────┐
│  Layer 2-3: 应用层 — 研究、回测、报告                                │
│                                                                     │
│  backtesting/           mining/           ml/                       │
│  ┌─────────────────┐  ┌──────────────┐  ┌────────────┐             │
│  │ engine           │  │ orchestrator  │  │ training   │             │
│  │ walk_forward     │  │ genetic       │  │ prediction │             │
│  │ multi_factor     │  │ pipeline      │  │ bridge     │             │
│  │ optimization     │  │ champion      │  │            │             │
│  └────────┬─────────┘  └───────┬───────┘  └─────┬──────┘             │
│           │                    │                  │                   │
│           ▼                    ▼                  ▼                   │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │  evaluation/reporting/  (Layer 2-3: 报告与证书)                  │ │
│  │                                                                  │ │
│  │  factor_report     unified       oos_certificate                  │ │
│  │  eight_dimensions  evaluate_defense_alpha_theme                   │ │
│  │  strategy_comparator       strategy_lifecycle                     │ │
│  │  market_assessment/   package_protocol                            │ │
│  └─────────────────────────────┬───────────────────────────────────┘ │
│                                │                                     │
├────────────────────────────────┼─────────────────────────────────────┤
│  Layer 1: 评估基础设施          │                                     │
│                                ▼                                     │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │  evaluation/gates/       (Layer 1 <-> Layer 1)                  │ │
│  │  ┌─────────────────────────────────────────────────────────────┐│ │
│  │  │  FDR Gate · DSR Gate · Calendar Gate · Regime Gate · ...   ││ │
│  │  └──────────────────────────┬──────────────────────────────────┘│ │
│  │                             │                                   │ │
│  │  ┌─────────────────────────────────────────────────────────────┐│ │
│  │  │  evaluation/statistics/  (Layer 1: 纯因子统计)               ││ │
│  │  │                                                             ││ │
│  │  │  IC系:  neutralized_ic · ic_stability · orthogonality       ││ │
│  │  │  FDR系: fdr · dsr · quality_gate · scoring                  ││ │
│  │  │  质量系: factor_quality/ · data_quality/ · data_validation   ││ │
│  │  │  审计系: audit · ledger · pit_audit · trace                  ││ │
│  │  │  比较系: factor_comparison/ · factor_correlation             ││ │
│  │  │  其他:  composite/ · calabration/ · monitoring/              ││ │
│  │  └─────────────────────────────┬───────────────────────────────┘│ │
│  │                                │                                 │ │
│  └────────────────────────────────┼─────────────────────────────────┘ │
│                                   │                                   │
├───────────────────────────────────┼───────────────────────────────────┤
│  Layer 0: 基础层                  │                                   │
│                                   ▼                                   │
│  core/ ─── config · types · ic_core · panel · cache                   │
│  data/ ─── panel_loader · data_sources                                  │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 4. Backtest 为什么没移到 Evaluation — 原因分析

用户问过: "backtesting 有没有必要也移到 evaluation？也算是一种评估？"

从业务语义上看:

| 维度 | Evaluation | Backtest |
|------|-----------|----------|
| 输入 | 因子面板 + 收益面板 | 因子/信号 + 交易规则 |
| 输出 | IC/IR/FDR/DSR 等统计量 | 收益曲线/夏普/回撤 |
| 假设 | 无交易假设 | 有交易假设 (仓位/再平衡/滑点) |
| 依赖 | 基础层 | evaluation + 基础层 |

**Backtest 比 Evaluation "更重"**: 它引入了一套完整的交易模拟栈
(仓位管理、执行模型、风控、组合优化)。把这套栈塞进 evaluation/ 会:

1. 让 evaluation/ 的依赖爆炸 (需要仓位、执行、风控模块)
2. 让 evaluation/ 的测试变慢 (回测是计算密集型)
3. 让 evaluation/ 的模块边界模糊 (import 图退化)

**结论**: Backtest 保持独立模块，指向 evaluation/ 获取因子质量信号，
但不反过来。这与 `backtesting/ → evaluation/statistics/` 的单向依赖一致。

### 什么时候 Backtest 会引用 Evaluation？

当前已经这样:
```
backtesting/engine.py           → evaluation/statistics/monitoring (FactorMonitor)
backtesting/multi_factor.py     → evaluation/statistics/quality_gate (QualityGate)
```

这是合法的：Backtest 需要 Filter/Quality 信息来决定是否执行某个策略。

---

## 5. ML 用 Backtest 的场景

用户问: "ml 有没有可能用到 backtesting，做完策略需要回测。"

**是的**, 而且已经存在这种模式:

```
ml/training.py → backtesting/engine.py
    (ML 训练的因子组合 → 回测验证)
```

当前 `ml/bridge_quality.py` 已经引用了 `evaluation/statistics/quality_gate`，
ML 训练产生的新因子可以走:
1. Training → Factor Export
2. Factor Export → Evaluation (IC/Quality Gate)
3. Evaluation → Backtesting (策略回测)
4. Backtesting → Reporting (报告产出)

**架构上的激励**: ML 产生的因子应该走 Evaluation / Gate 再去 Backtest，
而不是直接跳去 Backtest。Evaluation 作为仲裁层保证了 "所有因子用同一把尺子量"。

---

## 6. 能不能再简化？

如果一定要压缩层数，最可行的合并方案是:

**Layer 0 + 1 合并 → "基础计算层"**
```
core/ + data/ + evaluation/statistics/ + evaluation/gates/
→ 全部放进一个 core/ 或 infra/ 下
```

但代价是:
- `core/` 暴增至 200+ 文件
- 无法对统计模块独立做类型检查 / 测试
- 模块边界重新模糊

**建议保持现状**, 三层不是额外复杂度，是把已有的混合体拆成可管理的小块。

---

## 7. 依赖检查清单

重组完成后用以下命令验证分层合规性:

```bash
# Layer 1 → Layer 2: 禁止
rg "^from analysis_v2\.evaluation\.reporting" analysis_v2/evaluation/statistics/ -g '*.py'
rg "^from analysis_v2\.evaluation\.reporting" analysis_v2/evaluation/gates/ -g '*.py'
rg "^from analysis_v2\.(backtesting|mining|ml)" analysis_v2/evaluation/ -g '*.py'

# Layer 1 → Layer 0: 允许
rg "^from analysis_v2\.(core|data)" analysis_v2/evaluation/statistics/ -g '*.py'
rg "^from analysis_v2\.(core|data)" analysis_v2/evaluation/gates/ -g '*.py'

# Layer 2 → Layer 1: 允许
rg "^from analysis_v2\.evaluation\.(statistics|gates)" analysis_v2/evaluation/reporting/ -g '*.py'

# 0 条 = 通过
```

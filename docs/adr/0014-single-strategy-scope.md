# ADR-0014: 项目定位收敛为「单策略研究平台」

**状态**: 已实施
**日期**: 2026-09-01
**实施记录**: `docs/plans/single_strategy_execution_plan_20260901.md` §9
**决策者**: @fengzhi

---

## 背景

2026-08-20 的《Alpha 后端详细设计》按九家量化管理人的产品线需求，把后端目标定为
"从打分面板到合规权重矩阵的完整能力"，拆成 T0–T10 十一个任务并已全部落地：
约束契约（T3）、组合求解器（T4）、PIT Provider（T5）、风险模型（T6）、
执行成本（T7）、深度学习后端（T8）、融合算子（T9）、归因链（T10）。

零件造好了，但主链一个都没用上——`StrategyMeta.constraints` 是死字段
（`strategies/config.py:176`，全仓无读取点），`PortfolioBuilder`
（`backtesting/portfolio/builder.py:107`）唯一的非测试调用方是 `ml/platform`。

复盘后确认这不是接线遗漏，是**定位过宽**：指数增强产品线所需的组合优化、
多策略配权、模型相关性治理、实盘风控，都不是本项目要回答的问题。本项目要
回答的只有一个问题：**给定一组因子和一组参数，一条策略的收益长什么样。**

## 决策

### 1. 唯一目标

本项目是**单策略研究平台**。产物是两样东西，到此为止：

1. 一张权重表（date × symbol）
2. 一份绩效数字（年化 / 夏普 / 最大回撤 / 换手 / 成本）

对外唯一形态是"**一组参数 → 一行结果**"，参数扫描即多行。

### 2. 范围内（in scope）

| 能力 | 归属 |
|---|---|
| 因子计算 | `factors/` |
| 因子合成（多因子 → 一张分数表），**公式口径** | `factors/combine/`（唯一家，见配套设计文档 §1） |
| 因子合成，**模型口径**（GBDT / 神经网络，滚动训练后输出打分） | `ml/models/` + `ml/rolling_walk_forward.py`（ADR-0009 分数工厂，输出 ScorePanel） |
| 选股与建仓（分数表 → 权重表） | `strategies/` |
| 回测执行（权重表 → 收益） | `backtesting/strategy_runner.py::execute_weights`（ADR-0005 不变） |
| 因子评估（IC / 分层 / FDR） | `evaluation/` |
| 参数扫描与结果输出 | `api/` + `cli_commands/` |

### 3. 范围外（out of scope，明确不做）

| 不做的 | 理由 |
|---|---|
| 组合优化（约束求解、TE 控制、风格/行业偏离） | 属于产品化，不属于单策略研究 |
| 多策略 / 多模型配权、模型相关性与防塌陷 | 同上 |
| 风险模型（B / Σf / Δ）与因子归因 | 只在组合优化与产品尽调场景下才需要 |
| 实盘下单、实盘风控、撮合、交易所合规 | 交给下游项目 |
| ML 执行编排框架 `ml/platform/`（21150 行 / 101 文件） | 它是第二套组件/执行框架（fusion 分叉、portfolio 组件、backtest 组件都出自这里），与 ADR-0005 的唯一执行核心重叠 |

**深度学习不在范围外**（2026-09-01 修订）：`ml/models/`（1481 行，含 `torch_backend/`
598 行）产出的是**打分**，属于 ADR-0009 定义的"分数工厂"，也就是本项目的 alpha 模型的
一种实现，**留在范围内**。范围外的是 `ml/platform/` 那套执行编排框架，不是模型本身。
判据是"它是否自带执行核心"（ADR-0005 / ADR-0009 硬规则 4），不是"它用不用神经网络"。

### 3.1 划分原则：按"谁做决策"切，不按"用哪些因子"切

组合优化用的因子（Barra 十风格：beta / momentum / size / book_to_price ...）
与 alpha 用的因子**本来就大量重合**——它们就注册在同一个 `FactorRegistry` 里
（`factors/barra.py`，注册名 `"beta"` / `"momentum"` / `"size"` ...），
`factors/risk_model/registry.py` 只是引用了这十个**名字**，计算逻辑一行都没重复。
中性化的设计矩阵同理：`core/utils.py:654` 是共享实现，`evaluation/neutralization.py`
与 `factors/risk_model/factor_returns.py` 都调它。

所以切分线不是"哪些因子归谁"，而是：

- **因子计算层（`data/` `factors/` `indicators/` `core/`）是共享地基，不切分、不复制。**
- **搬走的只是"消费因子面板做组合决策"的那部分逻辑**（求解器、协方差估计、归因）。
- **依赖方向单向且允许**：`portfolio_lab` → `analysis_v2`（消费方），
  反向禁止。这与 ADR-0006 里 qsearch 消费 `analysis_v2/api/` 的关系完全同构，
  是仓库已验证过的模式，不是新发明。

实测支持这个切法：`factors/risk_model/` 全部 8 个文件只 import 了
`core.utils` 与 `core.registry` 两个模块；`backtesting/portfolio/` 除自身
子模块外只 import `core.exceptions` / `core.contracts` / `factors.risk_model.model`。
**搬出去不会撕裂任何共用组件。**

### 3.2 处置方式

**不是删除，是搬迁**：上述代码整体移入暂存包 `portfolio_lab/`
（与 `analysis_v2/` 平行、不被 `analysis_v2` 依赖），待后续整体迁出到独立项目。
搬迁清单与步骤见 `docs/design/single_strategy_consolidation_design_20260901.md` §3，
逐文件施工图见 `docs/plans/single_strategy_execution_plan_20260901.md`。

### 4. 三条硬规则

1. **`analysis_v2/` 不得 import `portfolio_lab`**（单向，且方向是"没有依赖"）。
   由 `tests/test_architecture.py` 强制。
2. **因子合成只有一家**：`factors/combine/`。任何新增合成算法只能注册进它的
   registry，不得在 `strategies/` / `backtesting/` / `ml/` 内另起实现。
3. **建仓层与执行层分离**：选股+配权产出权重表，收益/成本/指标一律走
   `execute_weights`（ADR-0005）。等权买前 k 只是**一种建仓实现**，不是唯一实现——
   将来若要接约束求解，只是新增一个建仓实现，不改上层签名。

## 替代方案

| 方案 | 否决理由 |
|---|---|
| 保留组合优化能力，只是先不接线 | 已经试过了——T3/T4 造完半年无人调用，死字段与死模块本身就是维护成本，且会持续误导后来者以为"这条路是通的" |
| 直接删除，靠 git tag 保留（参照 ADR-0006 挖掘退役的做法） | 用户明确要求后续迁移到别的项目，删除后再从 tag 里捞出来重新组织的成本高于先搬到暂存包 |
| 把组合优化留在 `analysis_v2` 但标 deprecated | `deprecated` 标记不阻止新代码依赖它；物理隔离 + 架构测试才阻止 |

## 后果

- ✅ 项目边界一句话说得清：**因子 → 分数 → 权重 → 收益**，四步，不多不少
- ✅ 约 5000 行代码（组合求解 / 风险模型 / 因子归因 / MVO）移出主链，
  `backtesting/` 从 16371 行降到约 12500 行
- ✅ 后续迁出到独立项目 = 移动一个目录 + 改 import 前缀，不需要考古
- ⚠️ `StrategyMeta.constraints` 字段随 `ConstraintSet` 一并移出，
  需要同步删除 `strategies/_runtime/fields.py` 里 T3 阶段的字段注册
- ⚠️ 设计文档 `alpha_backend_detailed_design_20260820.md` 的 §3/§4/§6 部分
  失效，须在文首标注"已按 ADR-0014 移出主链，实现见 portfolio_lab/"
- ⚠️ 九家管理人差距分析文档（`quant_manager_capability_gap_20260820.md` 等）
  描述的是 `portfolio_lab` 的目标，不再是本项目目标，须同步标注

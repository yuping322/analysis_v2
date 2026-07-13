# ADR-0003: 策略层归一与直线分层（ml / strategies / backtesting 重构）

> **状态**: 提议 | **类别**: ADR | **更新**: 2026-07-13

**状态**: 提议（方案已定稿，代码未执行）
**日期**: 2026-07-13
**决策者**: @fengzhi

---

## 背景

`ml/`、`strategies/`、`backtesting/` 三个模块当前不是干净的单向分层，存在三个结构性问题（均有代码证据）：

### 1. strategies ↔ ml.platform 双向依赖

- `ml.platform` 大量包装 `strategies` 的策略（`ml/platform/components/strategy/` 下的 shim 与副本）；
- `strategies` 又反向依赖 `ml.platform`，且是三种不同性质的依赖：
  - 纯数学算子：`strategies/production/c7.py:61`、`strategies/comparison.py:49`、
    `strategies/jq/factor_map.py:288`、`strategies/composite/combined.py:22`
    引用 `ml.platform.primitives.cross_sectional`（rank / 合成，本质是横截面数学，不是 ML）；
  - 组件协议：`strategies/comparison.py:50`、`combined.py:26` 引用
    `ml.platform.protocols.component`（原因是 `StrategyComparisonComponent` 等平台组件被错放进 strategies 包）；
  - 真实 ML 推理：`combined.py:119` 在策略内部实例化 `MLPipeline` 打分
    （带 `ml_model=None` 回退分支和 `_MockContext` hack，属勉强内嵌）。

依赖环靠函数内延迟导入规避了 import-time 崩溃，但逻辑上已非单向分层。

### 2. "策略是什么"分裂成两套

- `backtesting/strategies/`：`BaseStrategy` 基类、`templates.py` 通用模板、
  类版本化 `StrategyRegistry`；
- `strategies/`：具体策略实现（legacy 19 个 + production + composite + jq）、
  `Strategy` Protocol、`ALL_STRATEGIES` 配置注册表。

概念重复、注册表重复。`backtesting/strategies/__init__.py:166/184/202/273` 还在函数内
延迟导入 `strategies.legacy` 和 `strategies.registry` 完成注册，是隐藏的反向依赖。

### 3. 迁移半路夹生的代码重复

- `strategies/strategy_a.py` 与 `ml/platform/components/strategy/strategy_a.py` 逐字相同（diff 为空）；
- `strat_11/12/13` 在 `strategies/legacy/` 与 `ml/platform/components/strategy/legacy/`
  各有一份**不同版本**的完整实现，存在漂移风险；
- 顶层 `ml/strat_*.py` 已是 deprecated shim 但未删除。

### 关键事实（交叉验证结论，决定分层方向）

- 回测引擎内部几乎不消费 `BaseStrategy`：全 `backtesting/` 里仅
  `search_strategy.py`（策略参数搜索工具）与 `__init__.py`（re-export）两处引用；
  `engine.py` / `framework.py` 收的都是普通 DataFrame。
- 反之，策略主动调用引擎：`strategies/strategy_a.py:119` 与
  `strategies/comparison.py:313` 直接调用 `run_factor_strategy_backtest`。

即：**引擎天然不认识策略，是策略在使用引擎**。分层必须顺着这个方向，而不是让引擎依赖策略。

## 决策

四个**已有**的包排成一条直线，不新增任何层级：

```
factors/ + indicators/     纯计算（新增 factors/cross_sectional.py，从 ml.platform 下沉）
        ▲
backtesting/               纯引擎：收面板/权重 → 出净值/指标/风控/归因
                           不再包含 strategies/ 子包，不定义"策略是什么"
        ▲
strategies/                策略的唯一家：base + protocol + registry + templates
                           + legacy/production/composite/jq + search.py
                           允许调用 backtesting 自跑回测
        ▲
ml/platform/               编排层：组件框架、ML 训练推理、GA 挖掘、批量比较组件
                           包装 strategies 和 backtesting，不复制任何策略代码
```

三条硬规则（可用 grep 机械检验）：

1. `analysis_v2/backtesting/` 内出现 `analysis_v2.strategies` 或 `analysis_v2.ml` → 违规
2. `analysis_v2/strategies/` 内出现 `ml.platform` → 违规
3. 全库出现 `backtesting.strategies` → 违规（该目录已删除）

### 关键设计决策：ML 策略用依赖倒置

`combined.py` 的 `score_ml` 不再在策略内部调用 `MLPipeline`，改为接收外部传入的
`ml_score` 面板（视作一种普通因子面板）。模型推理由 `ml/platform` 侧的薄适配器
先行完成，再喂给策略。策略只消费面板，不认识模型。

## 一次性改动清单

| 步骤 | 动作 |
|------|------|
| A 下沉数学 | `ml/platform/primitives/cross_sectional.py` → `factors/cross_sectional.py`；全库改引用（strategies 侧 4 处 + ml.platform 内部），不留 shim |
| B 脚手架归一 | `backtesting/strategies/{base,templates,profiles,registry}.py` → `strategies/`（registry 合并进现有 `strategies/registry.py`，含 quant_lab S1–S5 与 strat_11/12/13 注册逻辑）；`backtesting/search_strategy.py` → `strategies/search.py`；删除 `backtesting/strategies/` 整目录；全库 `backtesting.strategies.base` → `strategies.base`（约 20+ 文件） |
| C 断反向依赖 | `StrategyComparisonComponent` 与 combined 的 Component 壳移入 `ml/platform/components/strategy/`（纯逻辑留 strategies，组件壳归平台）；`score_ml` 改为接收 `ml_score` 面板，删 MLPipeline 导入，平台侧加"先跑模型再喂策略"适配器 |
| D 清理重复 | 删 `ml/platform/components/strategy/strategy_a.py`（逐字重复）；diff 两版 strat_11/12/13 择一保留于 `strategies/legacy/`；删顶层 `ml/strat_*.py` 全部 shim；`ml/platform/components/strategy/legacy/` 引用点改指 `strategies.legacy` 后删除 |
| E 文档 | CLAUDE.md 架构图补上 strategies 层、标明直线依赖 |

### 验收门

- 上述三条 grep 规则零命中
- `pytest -m "not slow"` 全绿
- `ruff check .` + `mypy analysis_v2/` 通过
- `score_ml` 依赖倒置需要针对性测试确认回退分支行为不变

预计触及约 50 个文件；除 `score_ml` 外均为"搬家 + 改 import"，无行为改动。

## 替代方案

| 方案 | 否决理由 |
|------|---------|
| 策略层拆 2a/2b、backtesting 依赖 strategies（初版方案） | 方向与代码现实相反：引擎不消费 BaseStrategy，是策略调用引擎。强行倒置需剥掉策略的 `run_backtest` 便捷方法并搬走 comparison.py，大量无收益改动，且形成菱形依赖 |
| 只下沉 cross_sectional 断环 | 不充分：strategies 对 ml.platform 还有组件协议和 MLPipeline 两类依赖，需分别用"组件壳归位"和"依赖倒置"解决 |
| 保留双向依赖 + 延迟导入现状 | 漂移已实际发生（strat_11/12/13 两版本不同），注册表两套，长期维护成本持续上升 |
| 渐进式迁移（shim 转发过渡） | 可行但战线长；本次决策选择一次性改好，靠 grep 验收门 + 测试兜底 |

## 后果

- 正面：依赖成一条直线；加新策略只碰 `strategies/`，换引擎只碰 `backtesting/`，
  新 ML 实验只碰 `ml/platform/`；重复代码与漂移问题根除
- 负面：一次性触及约 50 个文件，需要一个完整验证周期；
  `score_ml` 的调用方（若有外部脚本直接传 `ml_model`）需要同步适配
- 风险控制：全部改动可用三条 grep 规则 + 现有测试套件机械验收

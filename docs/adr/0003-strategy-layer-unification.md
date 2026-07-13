# ADR-0003: 策略层归一与直线分层（ml / strategies / backtesting 重构）

> **状态**: 已实施 | **类别**: ADR | **更新**: 2026-07-13

**状态**: 已实施（Phase 1-4 全部完成，见文末"实施记录"）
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

---

## 进展审计与修订方案 v2（2026-07-13，main 合并后）

### 已完成（本次合并）

1. **注册中心归一**：`strategies/registry.py` 成为唯一注册中心——吸收了
   `StrategyRegistry` 类（:244）、`_resolve_strategy_class`、`_bridge_all_strategies`（:483）；
   双轨共存：`ALL_STRATEGIES`（143 条元数据）+ `StrategyRegistry`（22 个可执行策略），
   bridge 在元数据带 `strategy_class` 时自动注册（当前 no-op，为扩展路径）。
2. `backtesting/strategies/registry.py` 降级为 re-export shim。
3. `StrategyComparisonComponent` 类实体移入 `strategies/comparison.py:515`，
   `ml/platform/components/strategy/comparison.py` 变 re-export shim
   （注意：**方向与本 ADR 原方案相反**——原方案是组件壳归平台；见下文决策变更）。
4. 测试修复 2 处（shim 指向、`_SOURCE_FILE` 路径）。

### 合并新引入的问题

- **循环依赖从"延迟"升级为"import 时"**：`backtesting/strategies/__init__.py:20`
  现在模块级导入 `strategies.registry`，而 `strategies.registry` → `strategies.legacy.*`
  → `backtesting.strategies.base`，形成真实 import 环。当前能工作仅因
  `from .base import BaseStrategy`（:16）恰好排在 :20 之前——**顺序敏感、
  isort/重排即炸**。`:211` 还跨包调用了私有函数 `_bridge_all_strategies`。

### 未完成（对照三条硬规则）

| 规则 | 状态 | 明细 |
|------|------|------|
| 1. backtesting 不依赖 strategies/ml | ❌ 恶化 | `backtesting/strategies/__init__.py` 模块级反向导入 |
| 2. strategies 不依赖 ml.platform | ❌ 原样 | 9 处：cross_sectional ×4、protocols.component ×2 文件、MLPipeline ×1 |
| 3. 全库无 backtesting.strategies | ❌ 原样 | 目录仍在，约 40 个文件引用；目录里还有 6 个具体策略（curated_combo、etf_×4、fscore_quality、rfscore7、second_board），与其 docstring "scaffolding only" 自相矛盾 |

另：`strategy_a` 现存**三份**——`strategies/strategy_a.py` ≡
`ml/platform/components/strategy/strategy_a.py`（156 行逐字相同），
`backtesting/strategies/strategy_a.py` 是第三份 stub（`STRATEGY_A_CLASSES = {}`，
两个 slow test 报告的注册缺口即源于此）；顶层 `ml/strat_*.py` 9 个 shim 未删；
`ml/platform/components/strategy/legacy/` 14 个文件未清（strat_11/12/13 为漂移的完整实现）。

### 决策变更：组件协议下沉 core，而非组件壳搬回平台

合并已将 `StrategyComparisonComponent`、`CombinedStrategyComponent` 的类实体放进
`strategies/`。与其再搬回平台（推翻已合并的工作），改为：

> **把 `ml/platform/protocols/component.py`（144 行，已验证零内部依赖，
> 纯 enum/dataclass/Protocol）下沉到 `core/component.py`。**

效果：组件协议成为 Layer 0 公共契约，"策略自带组件封装"成为合法模式，
strategies 对 `ComponentBase` 的依赖变为 core 依赖，规则 2 相应放宽为
"strategies 不得依赖 `ml.platform` 的任何模块（协议已在 core）"。
`ml.platform.protocols.component` 保留为 re-export shim（平台内部引用多）。

### 修订后的执行清单 v2（按 Phase 提交，每 Phase 过一遍验收门）

**Phase 1 — 搬空 `backtesting/strategies/`（解规则 1、3，消灭顺序敏感循环）**
- 脚手架：`base.py` → `strategies/base.py`；`templates.py` → `strategies/templates.py`；
  `profiles.py` → `strategies/profiles.py`
- 6 个具体策略 → `strategies/`（ETF 系 4 个建议入 `strategies/etf/`）
- `strategy_a.py` stub：唯一消费方是本目录 `__init__.py:89` 的注册循环；
  将注册逻辑并入 `strategies/registry.py` 并接上 `strategies/strategy_a.py`
  的真实类，顺带消灭 `STRATEGY_A_CLASSES = {}` 缺口，删除 stub
- `backtesting/search_strategy.py` → `strategies/search.py`（消费 BaseStrategy）
- `__init__.py` 中 quant_lab S1–S5 / value-defense 注册逻辑并入 `strategies/registry.py`
  （bridge 私有函数不再被跨包调用）
- 删除 `backtesting/strategies/` 整目录；全库约 40 个引用文件一次性改写
  `backtesting.strategies.X` → `strategies.X`（含 `analysis_v2/__init__.py`、
  `backtesting/__init__.py`、cli_commands ×2、tests ×5）
- 已验证：无 YAML/JSON 场景配置按字符串引用旧路径，改写只需覆盖 .py

**Phase 2 — 断 strategies→ml.platform（解规则 2）**
- 2a `cross_sectional.py`（零内部依赖）→ `factors/cross_sectional.py`，
  全库改引用（strategies 侧 4 处 + ml.platform 内部），原文件删除
- 2b `protocols/component.py` → `core/component.py`（决策变更，见上），
  原路径留 shim；strategies 侧 2 个文件改 import
- 2c `combined.py:119` 依赖倒置：`score_ml` 增加 `ml_score_panel` 参数、
  删除 MLPipeline 导入与 `_MockContext`；平台侧新增薄适配器
  （先跑 MLPipeline 产出面板再调策略）；补回退分支行为不变的针对性测试
- 顺手改 `strategy_a_configs.py:6` docstring 的过时指向

**Phase 3 — 清理 ml 侧重复**
- 删 `ml/platform/components/strategy/strategy_a.py`（逐字重复），引用点改指
  `strategies.strategy_a`
- strat_11/12/13：diff 双版本，以 `strategies/legacy/` 版为准
  （registry 已注册该版），若 ml/platform 版含独有修复先移植再删
- 删 `ml/platform/components/strategy/legacy/` 全部 14 文件、顶层
  `ml/strat_*.py` 9 个 shim（先 grep 全库消费方，含 scripts/ 与 tests/）

**Phase 4 — 文档与验收**
- CLAUDE.md 架构图补 strategies 层，标注直线依赖
  `factors/core → backtesting → strategies → ml.platform`
- 本 ADR 状态改"已采纳/已实施"

### 验收门 v2

1. `grep -r "analysis_v2\.strategies\|analysis_v2\.ml" analysis_v2/backtesting/` → 0 命中
2. `grep -r "ml\.platform" analysis_v2/strategies/` → 0 命中
3. `grep -rn "backtesting\.strategies" analysis_v2/ tests/ scripts/` → 0 命中
4. `python -c "import analysis_v2"` 冷启动无循环导入错误/警告
5. `pytest -m "not slow"` + `ruff check .` + `mypy analysis_v2/` 全绿；
   两个 TestStrategyARegistry slow test 由"正确报告缺口"转为通过

---

## 实施记录（2026-07-13，分支 claude/ml-strategies-backtesting-arch-xh07tm）

四个 Phase 均已完成并独立提交：

| Phase | 提交 | 内容 |
|-------|------|------|
| 1 | `refactor(strategies): 搬空 backtesting/strategies/` | 脚手架 + 8 个具体策略 + search 迁入 strategies/；注册引导并入 registry.py；Strategy A 真实类接入（9 变体注册，缺口消灭）；顺序敏感 import 环消灭 |
| 2 | `refactor(layering): 断开 strategies→ml.platform 依赖` | cross_sectional → `factors/cross_section_ops.py`（原名被因子注册模块占用）；组件协议 → `core/component.py`（原路径留 shim）；combined.py 依赖倒置（`ml_score_panel` 参数，`ml_model` 弃用警告+回退）；模型推理迁至 `ml/platform/components/strategy/ml_scoring.py` |
| 3 | `refactor(ml): 清理 ml 侧全部重复策略代码` | 删 platform legacy/ 14 文件、strategy_a.py 逐字重复、顶层 ml/strat_×9 shim；第三份 CombinedStrategy 近重复改为薄平台包装（保留 ctx.metadata ml_model 契约，模型在平台层执行） |
| 4 | `docs: 架构文档与验收` | CLAUDE.md 架构图新增 Layer 2.5 策略层 + 三条硬规则；本实施记录 |

### 实施中的决策偏差（相对方案 v2）

- **cross_sectional 落点改名**：`factors/cross_sectional.py` 已被"横截面因子注册"
  模块占用，算子模块落为 `factors/cross_section_ops.py`。
- **发现并消灭第三份 CombinedStrategy**：方案 v2 未列入的
  `ml/platform/components/strategy/strategy.py`（~380 行近重复）在 Phase 3 一并去重。
- **顺带修复存量 pandas 3.x 兼容 bug**：combined.py 内 3 处 `stack(dropna=False)`
  在 pandas 3 直接抛错（main 上同样复现），因位于依赖倒置的回退路径上一并修复。

### 验收结果

- 规则 1/2/3 grep：零命中（import 级）
- 冷启动：`analysis_v2.strategies`（32 个可执行策略）与 `analysis_v2.backtesting`
  可独立导入，互不触发
- 行为验证：score_ml 5 项分支冒烟通过；平台 CombinedStrategy 与策略层为同一类对象
- 测试：test_strategy_a_registration（含 2 个 slow）、test_10_fixes、
  test_strategy_migration 套件、test_strategy.py、test_comprehensive_coverage
  全部通过；11 个失败项逐一在 origin/main worktree 复现，确认为存量问题非回归

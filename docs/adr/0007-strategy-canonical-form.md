# ADR-0007: 策略的唯一形态是 `strategies/protocol.Strategy`

**状态**: 已采纳
**日期**: 2026-07-16
**决策者**: @fengzhi

---

## 背景

ADR-0003 把 `factors → backtesting → strategies → ml.platform` 排成直线，
ADR-0004 收敛成本模型，调研档 `strategy_cleanup_audit_20260714.md`
（原误编为 `0005-strategy-cleanup-audit.md`）确认 BaseStrategy 子类从 34 个可
降至 9 个。但这些 ADR 都没正面回答一个问题：**仓库内 "策略" 这个词分裂成了 5 套
形态，新人加策略该走哪条**：

1. `strategies/protocol.Strategy`（duck-type Protocol，`generate() -> weights`）
2. `backtesting/BaseStrategy`（已退役，但 stub 仍在）
3. `core/component.ComponentBase`（ADR-0001 主干组件协议）
4. `ml/v3/rules/event_trading_rules.py`（pass_flag / action，"触发=应执行"）
5. YAML 场景（ADR-0001，配置即策略）

5 个口子并存意味着新人有 5 个错误入口。本 ADR 把 canonical 形态定死。

## 决策

- **策略的 canonical 定义是 `strategies/protocol.Strategy`**（duck-type Protocol，
  `generate() -> weights` DataFrame）。新增策略一律实现 Protocol + 注册到
  `strategies/registry.ALL_STRATEGIES`。
- **`ComponentBase` 不是策略**。它是 `ml/platform` 执行框架的内部协议，
  ADR-0003 Phase 2 已下沉到 `core/component.py` 作为公共契约；组件产出可能
  含策略但**组件声明不等于策略声明**。
- **YAML 场景是策略的配置形态**，编译产物仍须满足 Protocol，不是平行入口。
- **`ml/v3/rules/*` 不是策略**。它们是信号触发器（输出
  `pass_flag / action / rule_id`），供策略消费，本身不产出权重矩阵。
- **`backtesting/BaseStrategy` 已退役**（ADR-0003 Phase 1 已搬空目录）。
  存量代码不应再继承；增量 grep `class \w+\(BaseStrategy\)` 即拦。

## 替代方案

| 方案 | 否决理由 |
|---|---|
| 允许 ComponentBase 子类也算策略 | 与 ADR-0001 "组件是执行框架、策略是产出" 边界冲突，且 `StrategyComparisonComponent` 按 ADR-0003 Phase 2 已下沉，再放任会让组件与策略的边界再次模糊 |
| YAML 场景并行 Protocol | YAML 编译产物应满足 Protocol，否则就是第三套入口，重蹈 BaseStrategy 覆辙 |
| `ml/v3/rules/*` 也算策略 | 输出 schema 是 pass_flag / action 不是权重矩阵，与 `Strategy.generate() -> weights` 语义不兼容；混名将让回测引擎不知该喂什么 |

## 后果

- ✅ 加新策略只一处：`strategies/<name>.py` + `registry.ALL_STRATEGIES`
- ✅ 拦截规则可机械执行：`grep -rn "class \w+(BaseStrategy)" analysis_v2/`
  → 0 命中（存量已迁，增量禁）
- ✅ "策略" 一词在仓库内有唯一指代，文档与代码一致
- ⚠️ `ml/v3/rules/*` 不改名（语义清晰：它是规则层不是策略），但架构图
  与 CONTEXT.md 须明文标注它是信号层
- ⚠️ YAML 场景编译器须保证产物满足 Protocol —— 这是后续工作，
  编译器尚未实现时 `signature()` + loader 是临时契约

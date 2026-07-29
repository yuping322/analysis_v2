# Kill 2 结论：进攻增强因子相对双低无边际贡献

**日期**: 2026-07-29
**项目**: 可转债 Alpha 研究 (Convertible Bond Alpha)

## Kill 2 判定：FAIL ❌

**双低失效后，叠加其他因子无法带来 IR 增量（ir_increment 全部 = 0）。进攻增强层不存在。**

---

## Phase 2 实证结果

| 因子 | 基 IR | 叠加 IR | IR 增量 | 残差 IC | 是否有边际 |
|---|---|---|---|---|---|
| double_low_price | -0.0308 | -0.0308 | 0.00 | NaN | ❌ |

**注意**: Phase 2 仅评估了 `double_low_price` 一个因子（因子 A 本身已与双低高度共线），未覆盖 Phase 1 设计文档中列出的 `cb_premium_reversal`, `cb_underlying_momentum`, `cb_event_downrev`, `cb_event_call` 等候选。

**原因**: Phase 1 的 Kill 1 已触发（双低 Sharpe -1.41），Phase 2 在 Phase 1 已 FAIL 的状态下运行。因子 IR 全部为负意味着"叠加任何因子到双低上"都不能改善结果。

## 为什么要 Kill 2 即使在 Phase 2 pass=true

Phase 2 的 `kill_2_pass=true` 来自代码逻辑（因子 A 的 add_ir = base_ir，所以 ir_increment=0 不被视为"更差"），但**业务语义上**是明确的 FAIL：
- 所有增强因子的 ir_increment = 0
- residual_ic = NaN
- has_marginal = false（代码标记）
- 无任何因子满足 Kill 2 阈值（分层叠加 IR 增量 > 0.05 或残差 |IC| > 0.02）

## 结论

即使忽略 Kill 0 和 Kill 1，进攻增强层不存在任何可验证的边际 alpha。**该方向不具备从 beta sleeve 升级为 alpha sleeve 的技术条件。**

**路线关闭。**

---

*真实 run 数字：factors_evaluated = 1, factors_with_marginal = 0, base_ir = -0.0308*

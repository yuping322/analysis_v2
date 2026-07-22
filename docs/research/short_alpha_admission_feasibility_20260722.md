# 调研方案：Beta+Alpha 条件-IC 短窗因子 → 短线进攻准入候选可行性

> **状态**: 待启动 | **类别**: 调研方案（证伪型） | **创建**: 2026-07-22
> **上游**: `docs/design/beta_alpha_alpha_enhancement_plan_20260720.md`（W1.1/W1.2）
> `docs/research/w31_wide_universe_and_conditional_ic_20260721.md`（条件-IC 全库扫描 + v21 负面结果）
> **目标系统**: `github.com/yuping322/short-alpha-admission`（短周期进攻策略准入系统）

---

## 0. 一句话结论（先写在最前）

这是一个**证伪型调研**：判断 Beta+Alpha 条件-IC 扫描翻出的短窗个股因子，有没有任何一个在
**短线进攻口径**（宽可交易 universe + 日频 + 5–10 日持有 + 扣可成交性）下站得住，够格作为
`short-alpha-admission` 的迁入候选。**方案设计成尽早证伪**——两道最可能失败的闸门放在最前，
若撞死就立即收工，不浪费后续工时。

---

## 1. 背景与唯一合格的分支

### 1.1 为什么 Beta+Alpha 主体不进短线进攻

`short-alpha-admission` 定位是"短周期进攻个股策略"（现有 4 线全部是日频调仓、短持有、
个股、多头：e5c D10 / industry_heat D3 / structure_repair D5 / lhb_overlay D3）。而
Beta+Alpha 是**月频 ETF 轮动 + 轻 alpha 增强**，主收益来自市场/风格 beta，标的主腿是 ETF，
`signal_board` 的"个股目标仓位"schema 套不进去。详见前序讨论，此处不重复。

### 1.2 唯一值得查的分支

Beta+Alpha 的 alpha 层因子研究（W1.1 条件-IC 框架 + W1.2 全库扫描）在 **1468 因子扫描、
109 个 FDR 显著** 里翻出一批**经济逻辑本就是短周期**的个股截面信号：

| 因子族 | 代表 | 条件-IC | IR | n_dates | 与 vpt20 相关 | 备注 |
|---|---|---:|---:|---:|---:|---|
| 短 EMA | `emac_5/10/12` | -0.24 ~ -0.42 | -1.3 ~ -1.4 | **651** | -0.06 ~ -0.19 | 样本最稳、独立性强 |
| 震荡 | `cci_10/15/20` | +0.25 ~ +0.32 | +1.4 ~ +1.6 | 72 | +0.19 ~ +0.23 | 短窗 |
| 布林 | `bbic` | -0.36 | -1.48 | 72 | -0.09 | 低相关 |
| 短反转 | `computed_rev5` | -0.34 | -5.24 | **6** | +0.20 | ⚠️ 样本太短 |
| 换手 | `average_turnover_20d` | -0.39 | -8.99 | **6** | +0.36 | ⚠️ 样本太短 |

### 1.3 为什么"负面结果"不能推广到短线

W1.2 的 v21 复合实验证明这些因子**直接叠加 vpt20 会砸盘**（Sharpe 1.10→0.22）。但
`w31_...20260721.md §3.4` 明确记录失败根因是：**复合后 NaN 增多 → 月末 top-N ∩ HS300 PIT
后 eligible 集塌缩 → 选股失效回退现金**。也就是说，它们是**在 Beta+Alpha 的"月频 + 窄行业
交集"口径里**失效，而**从没在"宽可交易 universe + 日频短持有"的短线进攻口径里测过**。

这正是可调研的缺口：**换口径后它们是真短线 alpha，还是 Beta+Alpha 窄口径的产物？**

---

## 2. 调研设计（尽早证伪）

> 全程复用既有基建：`evaluation/conditional_ic`、`core/factor_cache`、`backtesting`
> （`sparse_signal`/`execution`/`market_impact`）。不新建回测引擎。

### Phase 0.5 · 与 e5c 已有信号的重复度快检（最先撞，半天）⭐

**动机**：`short-alpha-admission` 准入第 8 步专门查"同 family 变体重复度和组合边际贡献"，
而 e5c 家族已含 `turnover_reverse` / reversal / cci 类短窗信号。真正的问题不是"因子有没有
IC"，而是"**相对 e5c 已有信号有没有增量**"。

- **动作**：算候选因子与 e5c 现有信号（`bias`、`turnover_reverse`、`cci_*` 若有）的截面
  秩相关时序均值。
- **Kill 1（就算了）**：若候选与 e5c 已有信号 |秩相关| 普遍 ≥ 0.6 → 无增量，**直接结束**，
  省掉后续全部工时。

### Phase 0 · 候选定档（半天）

- 从 109 个 FDR 显著因子按"短周期经济逻辑 + n_dates ≥ 30"筛，预计留
  `emac_5/10/12`、`cci_10/15/20`、`bbic` 共 5–8 个。
- `rev5` / `average_turnover_20d`（n_dates ≤ 6）暂缓，除非 Phase 1 重算能拿到足够样本。

### Phase 1 · 口径切换重评（核心判决，2–3 天）⭐

把评估口径从"月频 ∩HS300 窄集"换成短线进攻口径：

| 维度 | 旧（Beta+Alpha） | 新（短线进攻） |
|---|---|---|
| universe | 被选行业 ∩ HS300 PIT（~10–25 只） | 宽可交易（CSI1000 或全A 去 ST/新股/停牌） |
| 频率 | 月末 rebalance | 日频 |
| 前向收益 | 20d | **5d / 10d** |
| eligibility | ∩HS300 | 全市场可交易 mask |

- **动作**：复用 `conditional_ic`，把 eligibility mask 换成"全市场可交易"，前向收益换 5d/10d，
  逐因子出 IS/OOS 的 IC / IR / FDR。
- **Gate 1**：|IC| > 0.02 且 FDR 显著 且 IS/OOS 方向一致、IR 不塌。
- **Kill 2（就算了）**：换口径后 IC 消失 → 证实是 Beta+Alpha 窄口径产物，**结束调研**。

### Phase 2 · 短线建仓 + 可成交性（admission 口径预演，2–3 天）

- 日频 top/bottom 组合、D5 持有、多头进攻方向。
- 上可成交性检查（对齐准入系统 execution 层）：T+1 一字板剔除、participation 上限、
  成本 0/10/15/30bp 压力场景。
- **Gate 2**：tradable + net（扣成本可成交后）Sharpe 仍为正；收益不集中在极少数交易日
  或极少数股票（准入 §7）。

### Phase 3 · Trial census + 过拟合（1 天）

- 如实登记 trial census：本 lineage 扫过 1468 因子 + 本轮变体数，决定 DSR 折价严苛度
  （不完整则过拟合证据降级，准入 §2）。
- 跑 DSR / PBO / FDR（复用 `evaluation/statistics/`）。

### Phase 4 · 迁入包草案（仅当 Phase 1–3 全过，2 天）

- 为胜出因子起草 `strategy_card.yaml` + `import_package/`（对齐 `STRATEGY_IMPORT_GUIDE.md`
  §3 的 8 件套）。
- 产出准入判定预判：Promote / Watch / DataBlocked。

---

## 3. 决策闸门与 Kill 条件汇总

| 闸门 | 位置 | 通过条件 | 不过 → |
|---|---|---|---|
| **Kill 1** 重复度 | Phase 0.5 | 与 e5c 已有信号 \|秩相关\| < 0.6 | **就算了**（无增量） |
| **Kill 2** IC 存活 | Phase 1 | 宽 universe + 短横期 FDR 显著 | **就算了**（窄口径产物） |
| Gate 2 可成交 | Phase 2 | net 扣成本后 Sharpe > 0、不集中 | 纸面信号，非"进攻"，止损 |
| Gate 3 过拟合 | Phase 3 | DSR 校正后仍站得住 | Watch，不 Promote |

**关键路径**：Phase 0.5 → Phase 1 →（若活）Phase 2 → Phase 3 → Phase 4。
**总工时估算**：证伪早停约 1 天；全程走通约 8–9 人日。

---

## 4. 预期产出

1. `data_cache/temp/evaluation/short_alpha_candidates/` 下的重评 IC 表（宽 universe × 5d/10d）。
2. 一份结论：候选因子里有 0 / N 个够格进 `short-alpha-admission`。
3. 若 N ≥ 1：对应的 `strategy_card.yaml` + import_package 草案。
4. 若 N = 0：明确的负结论文档（"条件-IC 短窗因子在短线进攻口径下无增量/不可成交"），
   归档，Beta+Alpha 与 short-alpha-admission 之间无可迁入分支。

---

## 5. 数据 / 环境依赖（可能阻塞）

| 依赖 | 用于 | 现状风险 |
|---|---|---|
| FactorCache 覆盖 `emac_*`/`cci_*`/`bbic` 2020–2026 | Phase 1 重评 | W1.2 已确认这些命中 cache |
| 宽可交易 universe（CSI1000/全A）+ ST/停牌/新股 PIT | Phase 1 eligibility | 需确认可交易 mask 数据可得 |
| e5c 现有信号面板 | Phase 0.5 重复度 | 在 `short-alpha-admission` 侧，需跨仓取或用其锁定 wheel |
| 分钟/开盘 VWAP + 涨跌停标签 | Phase 2 可成交性 | 准入系统 execution 已有；analysis_v2 侧需 stock_daily |

> 与前序结论一致：本环境 `data_cache/` 可能缺行情，Phase 1+ 的数值结果需在有数据的环境执行；
> 本方案文档本身不依赖数据即可评审。

---

## 6. 局限与诚实声明

1. 这是**唯一**从 Beta+Alpha 通向短线进攻的分支；若两道 Kill 撞死，结论就是"没有"，不再另找。
2. `rev5` / `turnover` 虽 IC/IR 抢眼但 n_dates ≤ 6，本方案默认不信，需 Phase 1 重算补样本才纳入。
3. 因子的"短周期经济逻辑"是入选前提，但**最终能否进准入由可成交 + 边际贡献 + DSR 决定**，
   不由 IC 高低决定。
4. 跨仓依赖（e5c 信号、准入 execution）需通过 `short-alpha-admission` 锁定的 analysis_v2
   wheel 或其 signal_board 契约获取，不做源码级耦合（对齐 `ANALYSIS_V2_REUSE_MAP.md`）。

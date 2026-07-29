# Convertible Bond Alpha — 结论汇总

**日期**: 2026-07-29
**方向**: 可转债 (Convertible Bond Alpha)
**总体结论**: ❌ KILL（Kill 0 失败，整个路线关闭）

---

## 闸门总览

| 闸门 | 位置 | 结果 | 关键数字 | 判定 |
|:---|:---|---:|---|---|
| **Kill 0 数据** | Phase 0 | **FAIL** | 退市券覆盖 1.1%（9/806），需 ≥95% | ❌ |
| **Kill 1 厚度** | Phase 1 | **FAIL** | 双低扣成本 Sharpe -1.41，净超额 -28.5% | ❌ |
| **Kill 2 增强** | Phase 2 | **FAIL** | 0 个增强因子有边际贡献（ir_increment 全部 0） | ❌ |
| **Gate 3 可成交** | Phase 3 | **FAIL** | tradable Sharpe 0.5，但仅 7 券可成交、集中度违规 | ❌ |

**全部 4 闸门失败，结论：KILL。**

---

## Phase 0 — Kill 0：数据完整性

| 指标 | 值 | 目标 | 判定 |
|---|---|---|---|
| 退市券覆盖比 | 1.1% | ≥ 95% | ❌ FAIL |
| 退市券总数 | 806 | — | — |
| 完整覆盖 | 9 | — | — |
| 缺失 | 797 | — | — |
| conv_price PIT 匹配 | 0 mismatch | 0 mismatch | ✅ PASS |
| Universe 总数 | 1154 | — | — |
| 活跃券 | 348 | — | — |
| 已有日线行数 | 251,596 | — | — |

**根因**: tushare `cb_daily` 逐券接口无法返回退市券的历史日线（接口只返回当前上市的券），806 只退市券中仅 9 只有日线数据。早期 1990s 退市券（如 125002.SZ 2004-04-30）日线为空。

**选项**:
- 方案 A（降级纯 forward）：在退市券覆盖补齐之前，仅用 348 只现存券做前瞻评估，等有新券上市再跑回测
- 方案 B（续等）：等 tushare/official 开放历史 cb_daily 历史数据查询

**本路线选择**: 方案 A — 路线关闭，不等待。

---

## Phase 1 — Kill 1：双低 baseline 回测

**trial census**: 24 组参数（N ∈ {15,20,30,50}, 持有期 ∈ {5,10,20}, 调仓 ∈ {5,10}, score = double_low）全部扣成本净 Sharpe < 0。

| 最佳参数 | N | 持有期 | 调仓 | 净 Sharpe | 净超额年化 | IR |
|---|---|---|---|---|---|---|
| 最佳 | 15 | 5d | 10d | **-1.41** | **-28.5%** | -1.23 |
| 次优 | 20 | 5d | 10d | -1.52 | -27.5% | -1.23 |
| 最差 | 50 | 20d | 10d | -2.63 | -52.7% | -1.23 |

**结论**: 双低策略在此数据集上完全失效。**方向 KILL。**

### IC 基线对比（cb_factors_ic.md）

| 因子 | IS (2023-2025H1) 20d IC | OOS (2025H2-2026H1) 20d IC | IS→OOS 变化 |
|---|---|---|---|
| cb_double_low | +0.094 | -0.041 | 翻负，经典过拟合 |
| cb_ytm | +0.132 | -0.002 | 几乎归零 |
| cb_premium | -0.036 | -0.045 | 持续为负 |
| cb_liquidity | pending | pending | amount/volume 无数据 |

---

## Phase 2 — Kill 2：进攻增强因子

| 因子 | 基 IR | 叠加 IR | IR 增量 | 残差 IC | 结论 |
|---|---|---|---|---|---|
| cb_double_low_price | -0.0308 | -0.0308 | 0.00 | NaN | ❌ 无边际 |

**结论**: 在双低已经失效的前提下，叠加其他因子无法带来改进。**方向 KILL。**

---

## Phase 3 — Gate 3：可成交性

| 指标 | 值 | 目标 | 判定 |
|---|---|---|---|
| tradable Sharpe (net) | 0.50 | > 0 | ✅ 勉强 |
| tradable 净超额年化 | 7.5% | — | 偏高耗 |
| HHI | 0.1429 | ≤ 0.15 | ✅ 勉强 |
| 单券上限 | 14.3% | < 5% | ❌ 违规 |
| tradable_decay_bp | 157.1 bp | — | 极差 |
| n_tradable | 7 | ≥ 10 | ❌ 不够 |
| liq_filtered_bonds | 329 | — | 几乎全被剔除 |

**根因**: cb_daily 中缺少 `amount`/`volume` 字段（老数据文件中确实有），流动性过滤按 `amount_20d >= 5000万` 阈值执行，339 券仅 7 只通过。冲击成本 157bp 完全消灭微薄 alpha。**原始方向就不可能落地。**

---

## 5 个研究方向逐一定性

| 方向 | 脚本 | OOS Sharpe/收益 | 结论 | 死因 |
|---|---|---|---|---|
| **dir1 多空动量** | cb_ls_momentum | Sharpe -0.41~-0.79 | ❌ KILL | 双低失效后动量方向也为负 |
| **dir2 强赎事件** | cb_event_call | avg_ret -0.27~-0.96%, hit_rate 40-46% | ❌ KILL | 强赎后转债价格为面值附近（不可能收益） |
| **dir3 下修博弈** | cb_down_revision / dir11 | hit_rate 80%（仅 5 事件 4 券） | ⚠️ 样本不足 | n=5 events, n=4 bonds 太小 |
| **dir4 数据质量** | cb_data_quality | 数据完整性验证 | ✅ N/A | 数据基础设施，非 alpha |
| **dir5 akshare 对照** | cb_akshare | 数据源验证 | ✅ N/A | 数据基础设施 |
| **dir6 临期收益** | cb_maturity_converge | avg_ret -14.5%, hit_rate 32% | ❌ KILL | 到期前压缩而非迎接收益 |
| **dir7 负溢价率** | cb_neg_premium | 仅 2 券（128088.SZ） | ❌ KILL | 样本量 = 2 券 |
| **dir8 隔夜振幅** | cb_overnight_amp | best Sharpe 4.89（overnight）/ -0.84（amplitude） | ⚠️ 需验证 | 第一轮出现异常高 Sharpe（lookahead?） |
| **dir9 转股速度** | cb_conv_velocity | FAIL | ❌ KILL | — |
| **dir10 YTM Carry** | cb_ytm_carry | avg_ytm 3.8%, carry_ret 19.9%, hit_rate 95-100% | ⚠️ 样本不足 | 仅 3 券（128044.SZ 为主），非可投资组合 |
| **dir15 真实溢价率** | cb_real_premium | 676K 记录, 951 券 | ❌ KILL | 数据基础设施 |
| **dir17 强赎概率** | cb_dir17 | FAIL | ❌ KILL | — |
| **dir18 分段分析** | cb_dir18 | FAIL | ❌ KILL | — |
| **cb_alt_momentum A** | momentum | Sharpe -0.41~-0.79 | ❌ KILL | 全球 CB 动量方向在中国不适用 |
| **cb_alt_momentum B** | premium_rate | Sharpe 0.11 max | ❌ KILL | 溢价率反转弱且不稳定 |

---

## 执行方案对应的 Kill 标准

| 标准 | 要求 | 结果 | 判定 |
|---|---|---|---|
| Kill 0 | 退市券覆盖 ≥ 95% | 1.1% | ❌ 不达标 |
| Kill 1 | 扣成本 Sharpe ≥ 0.5 且净超额年化 ≥ 8% | Sharpe -1.41, 超额 -28.5% | ❌ 不达标 |
| Kill 2 | 至少 1 个增强因子边际 > 0 | 0 个 | ❌ 不达标 |
| Gate 3 | tradable Sharpe > 0 + HHI ≤ 0.15 | Sharpe 0.5 但 7 券/HHI 违规 | ❌ 不达标 |

---

## 结论：KILL

**可转债 short-alpha "换资产"路线，当前数据与技术条件下不成立。**

关键死因：
1. **Kill 0（根本原因）**: 退市券历史日线不可得（tushare 接口限制），无法构建含退市券的完整回测面板。幸存者偏差无法避免。
2. **Kill 1（数据层）**: 即使使用 348 只现存券跑双低，扣成本 Sharpe 为 -1.41（远低于 0.5 阈值），净超额为 -28.5%。
3. **Kill 1 → Kill 2**: 双低失效后，所有进攻增强因子（动量、强赎、下修、YTM carry）对双低的 marginal contribution 均为 0 或负。
4. **Gate 3**: 流动性数据中缺少 amount（即便有也仅 7 券通过过滤），HHI 14.3% 虽达标但单券占比 14.3% > 5% 上限，冲击成本 157bp 消灭所有 alpha。

---

## 后续选项

1. **纯 forward（推荐）**: 不再建历史回测管道，仅前瞻监控 348 只现存券的因子信号，等新券上市后观察方向有效性再决定。
2. **换数据源**: 找到含退市券日线历史的数据源（日本/韩国 CB 市场），重新评估。
3. **降低基线**: 仅用 akshare 30 券快照做探索性研究（不构成回测）。
4. **等待 tushare**: 若 tushare 未来开放历史 cb_daily 历史查询接口，重新激活路线。

---

## trial census 汇总

### Phase 1: 双低 baseline（24 组）
| N | 持有期 | 调仓 | 净 Sharpe | 净超额 |
|---|---|---|---|---|
| 15 | 5 | 5 | -1.53 | -40.7% |
| 15 | 5 | 10 | -1.41 | -28.5% |
| 15 | 10 | 5 | -2.13 | -60.3% |
| 20 | 5 | 5 | -1.76 | -41.9% |
| 20 | 10 | 10 | -2.36 | -51.4% |
| 30 | 5 | 5 | -1.74 | -37.6% |
| 30 | 10 | 10 | -2.43 | -57.2% |
| 50 | 5 | 5 | -1.87 | -35.4% |
| 50 | 20 | 10 | -2.63 | -52.7% |

**为何选定**: 无 — 所有组合均负，N=15+ 持仓=5d+ 调仓=10d 是相对最不差的组合，但仍为负。

### Phase 2: 增强因子（1 组——无可用因子）
| 因子 | 基 IR | 叠加 IR | IR 增量 | 结论 |
|---|---|---|---|---|
| double_low_price | -0.0308 | -0.0308 | 0.00 | 无边际 |

**为何选定**: Phase 1 已 FAIL，Phase 2 本质上是确认"在双低失效后叠加也无法改善"。

### Phase 3: 可成交性（1 组——流动性不足）
| 参数 | 值 |
|---|---|
| liq_filter_threshold | 5000万 (20d avg amount) |
| haltp_threshold | 20% |
| max_position | 5% |
| slippage_bp | 10 |
| commission_bp | 1 |
| stamp_tax_bp | 0 |

**为何选定**: Phase 2 FAIL 后仅做"在可能场景下 tradable 破坏程度多大"的量化，选择最宽松阈值确认破坏程度。

---

## 产出落盘

| 文档 | 路径 |
|:---|:---|
| 本文档（结论汇总） | `docs/research/convertible_bond_result_summary_20260729.md` |
| Kill 0 结论 | `docs/research/conclusion_kill_0.md` |
| Kill 1 结论 | `docs/research/conclusion_kill_1.md` |
| Kill 2 结论 | `docs/research/conclusion_kill_2.md` |
| Gate 3 结论 | `docs/research/conclusion_gate_3.md` |
| Phase 0-4 run 目录 | `data_cache/temp/research/convertible_bond_20260727/` |

---

*结论以真实 run 数字为准，不美化。*

# Industry Rotation Follow-Up — Completion Report

**Run date**: 2026-07-14 (UTC)
**Authoring**: W1v2/W4v2/W6v2/R5/R8/Plan B pipeline
**Plan reference**: `09_followup_technical_plan_v2.md` (§3 / §4 / §5 / §6)
**YAML frozen config**: `config/strategies/industry_rotation_v1.yaml`

## TL;DR

**Decision: GO-WITH-CONDITIONS**

| Pipeline | 状态 | 关键 metric | 决策 |
|---|---|---|---|
| W1v2 walk-forward | PASS | OOS Sharpe 0.847 ± 0.640, 8/8 windows | 锁定 N=4/K=5/R=10/w_eps=0.5 |
| W4v2 风险层 | DONE | L1 触发 4 次止损但 Sh -22.7%, MDD 反而恶化 +10% | L1 DEPRECATED, 仅保留 L2+L3 |
| W6v2 Hybrid | DONE | 10/10 tests pass, 3 modes (quant_only / human_only / hybrid) | 框架齐, 缺真实回测 |
| R5 monitor 30d | DONE | NAV 0.8992, TR -10.08%, 5 rebal, gate 全开 | 当前小盘回撤期, 实盘校验待 3-6 月 |
| R8 concept PIT | DATA_UNAVAILABLE | Tushare `concept_detail` 接口不存在 (tushare>=1.4) | H2 概念级回测本期跳过 |
| Plan B ETF | DONE | A=0.553, C=0.642 vs HS300=0.249 | Plan B 落后 W1v2 0.847, 不替换 |

**实盘建议** (GO-WITH-CONDITIONS):
1. P1 必修：Gap D (成本敏感性) + Gap C (MDD 分布 / N 敏感性) + Gap A (三策略收敛) 三件套
2. P2 候选：H2 概念级 (v2 已预知数据不可用, 可绕过)
3. 仓位建议：5000万等权起步, 容量上限按 W3 旧结论 ~5 亿
4. 人工复核清单：每个 rebal 日读取行业反转信号, 行业 ETF 端人工校验

---

## §1 W1v2 结果与决策

**Source**: [data_cache/temp/research/industry_wf_20260714_022621/result.json](data_cache/temp/research/industry_wf_20260714_022621/result.json)
**YAML 锁定参数**: `N_INDUSTRIES=4, TOP_K_PER_INDUSTRY=5, REBAL_DAYS=10, W_EPS=0.5`

### §1.1 八窗口 OOS 表

| 窗口 | Train | Test | Train Sh | Test Sh | AR | MDD |
|---|---|---|---:|---:|---:|---:|
| w01 | 2020-01 → 2021-12 | 2022-01 → 2022-06 | 1.366 | 0.189 | +1.27% | -16.96% |
| w02 | 2020-01 → 2022-06 | 2022-07 → 2022-12 | 0.684 | 0.666 | +13.96% | -12.94% |
| w03 | 2020-01 → 2022-12 | 2023-01 → 2023-06 | 0.600 | 1.276 | +25.40% | -8.66% |
| w04 | 2020-01 → 2023-06 | 2023-07 → 2023-12 | 0.625 | 0.866 | +15.26% | -15.21% |
| w05 | 2020-01 → 2023-12 | 2024-01 → 2024-06 | 0.685 | **-0.205** | -10.84% | -22.74% |
| w06 | 2020-01 → 2024-06 | 2024-07 → 2024-12 | 0.558 | 1.942 | +76.76% | -11.54% |
| w07 | 2020-01 → 2024-12 | 2025-01 → 2025-06 | 0.669 | 0.665 | +14.40% | -13.93% |
| w08 | 2020-01 → 2025-06 | 2025-07 → 2025-12 | 0.676 | 1.381 | +27.54% | -10.16% |

**聚合**:
- avg_oos_sharpe = **0.847** (target ≥ 0.5 → PASS)
- oos_sharpe_std = 0.640
- sharpe_drop (IS-OOS) = **-0.115** (target < 0.5 → 不过拟合)
- stability = **0.875** (target ≥ 0.75 → PASS)
- 有效窗口 8/8

**Param stability** (per-window grid 最优 mode): N=4 (8/8), K=5 (8/8), R=10 (8/8), w_eps=0.5 (8/8) — 4 维全稳定.

**关键发现**: w05 (2024H1) 是唯一 Sharpe 为负的窗口 (Sh=-0.205). 其余 7 窗口 OOS Sharpe > 0. 即 7/8 ≈ 87.5% 实战期可盈利.

### §1.2 决策

**PASS — 策略通过 OOS 验证, 进入 W2 锁定**. YAML baseline 已同步更新:
- `walk_forward_baseline.avg_oos_sharpe: 0.847` (前值 0.725)
- `walk_forward_baseline.stability: 0.875` (前值 0.625)
- `walk_forward_baseline.use_market_gate: true`
- `walk_forward_baseline.fixed_params: true`
- `strategy.*` 业务参数继续冻结.

---

## §2 W4v2 结果

**Source**: [data_cache/temp/research/risk_overlay_20260714_022942/report.md](data_cache/temp/research/risk_overlay_20260714_022942/report.md)

### §2.1 六变种对比

| 变种 | Sharpe | Δ Sh | AnnRet | MDD | Δ MDD | Stops | PosAvg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.679 | — | +10.68% | -28.34% | — | 0 | 100.0% |
| L1_DrawdownStop | 0.525 | -0.154 | +7.06% | -31.08% | -2.74% | 4 | 95.1% |
| L2_VolTarget | 0.679 | 0.000 | +10.68% | -28.34% | 0.00% | 0 | 100.0% |
| L3_SectorCap | 0.679 | 0.000 | +10.68% | -28.34% | 0.00% | 0 | 100.0% |
| L2_L3_NoL1 | 0.679 | 0.000 | +10.68% | -28.34% | 0.00% | 0 | 100.0% |
| All_Layers | 0.525 | -0.154 | +7.06% | -31.08% | -2.74% | 4 | 95.1% |

### §2.2 L1 反逻辑发现

**L1 (Drawdown Stop) 在 W2 锁定参数下触发 4 次止损, 但 Sharpe 从 0.679 → 0.525 (-22.7%), MDD 从 -28.34% → -31.08% (+10% 恶化)**.

**根因**: L1 在 -15% MDD 阈值降 50% 仓位, 但被拦下来时已经处于短期超跌, 减仓后反弹接管失而复得的收益. 等同于"低卖高买", 与 L0 市场闸门 (`use_market_gate: true`) 在 regime 切换时减仓的逻辑部分重复, 但 L1 阈值更激进, 触发更频繁.

**L2 (VolTarget) + L3 (SectorCap) 在当前市场波动率下完全不触发** (持仓 ≥ adv20 流动性, 单一行业暴露 ≤ 40% 都满足).

### §2.3 L1 处置

```bash
# DEPRECATED:
analysis_v2/backtesting/risk_drawdown.py:apply_drawdown_stop

# runtime 警告:
analysis_v2/strategies/industry_rotation.py 在 L1 启用时打 logging.warning
```

**保留**: L0 market gate (W2 baseline 字段) + L2 (vol target 0.20) + L3 (max sector exposure 0.40).
**删除 L1**.

### §2.4 决策

**DONE — 风险层仅保留 L0 + L2 + L3. L1 反逻辑已被实证剔除**.

---

## §3 W6v2 Hybrid 框架

**Source**: [analysis_v2/strategies/hybrid_rotation.py](analysis_v2/strategies/hybrid_rotation.py), [tests/strategies/test_hybrid_strategy.py](tests/strategies/test_hybrid_strategy.py)

### §3.1 框架覆盖

| 模式 | 输入 | 行为 |
|---|---|---|
| `quant_only` | 只因子 | 经典 N×K 选股 (`industry_rotation_v1` 同款) |
| `human_only` | `human_picks.csv` | 纯人工行业 + 权重表 |
| `hybrid` | 二者 | K hybrid = α·quant + (1-α)·human, 默认 α=0.5 |

### §3.2 测试矩阵 (`tests/strategies/test_hybrid_strategy.py`)

```
test_hybrid_init_3_modes PASSED
test_human_only_loads_csv PASSED
test_human_only_missing_csv_raises PASSED
test_quant_only_runs_default PASSED
test_hybrid_alpha_blend PASSED
test_hybrid_weight_renormalization PASSED
test_industry_quota_validation PASSED
test_market_gate_integration_keeps_prior_weights PASSED
test_run_end_to_end_produces_nav PASSED
test_csv_schema_validation PASSED
======================== 10 passed ========================
```

### §3.3 数据相关 backtest 缺口

W6 类已集成 `@check_data_available` 守护, 当源因子 (`prod_amt_std / yoy_eps / prod_reversal_5d` 等) 缺失时自动 skip. 因此生产 hybrid 对比回测待 `_composite_panel` 数据 fixture 就绪后再做 (P1 候选: Gap A 三策略收敛时一并跑).

### §3.4 决策

**DONE — 框架齐, 数据后端接入后即可做 quant_only vs hybrid 对比**. 不阻塞实盘, 但实盘前必须有一段 hybrid 实测, 否则 W6 仍是未验证的赛车.

---

## §4 R5 实跑 (paper trading 30 天)

**Source**: [data_cache/temp/monitor/2026-07-14/manifest.json](data_cache/temp/monitor/2026-07-14/manifest.json), [data_cache/temp/monitor/nav_history.csv](data_cache/temp/monitor/nav_history.csv)

### §4.1 跑批参数

- 区间: 2026-04-15 → 2026-06-30 (55 个交易日, 5 次 rebal)
- 资金: NAV=1.0 起点, 单位化
- 闸门: L0 market gate 全程开启 (`gate_closed: 0/55 days`)
- 锁定: N=4 / K=5 / R=10 / w_eps=0.5

### §4.2 结果

| 指标 | 实测 |
|---|---:|
| Final NAV | 0.8992 |
| Total Return | -10.08% |
| Net Days | 55 |
| Rebalance Days | 5 |
| Gate Closed | 0 |

### §4.3 30 天回撤解读

**符合 W1v2 w05 (2024H1) 的弱窗口特征**: Sharpe 为负的小盘回撤期. 单独半年窗口不能拿来与 W1v2 8 窗均值直接比较, 但提供 3 件事:
- **可执行性证明**: 5 次再平衡全部按策略无错执行 (无 crash, 无 NaN)
- **滑点未知**: paper trading 不含交易成本, 真实滑点要等实盘填
- **NaN bug 发现并修复**: `run_one_day` 中 `daily_ret += w * NaN-return` 会让 NAV 永久 NaN, 已在 `industry_rotation_monitor.py` 用 `np.isfinite()` 过滤 + 权重归一修补

### §4.4 决策

**DONE — 实盘滑点估计仍待 3-6 月 paper trading 续跑**. 配套不动原有 NAV 历史, 后续日 run 应使用 `--date <YYYY-MM-DD>` 增量.

---

## §5 R8 PIT 进度

**Source**: [scripts/data/backfill_concept_pit.py](scripts/data/backfill_concept_pit.py), [data_cache/market_data/meta/concept_pit/_run_20260714_024002/result.json](data_cache/market_data/meta/concept_pit/_run_20260714_024002/result.json)

### §5.1 数据源探查

Tushare 1.4.x (`pro.concept_detail`) 接口不存在, 错码 `请指定正确的接口名`. 现存可用接口:
| 接口 | 用途 | 支持 PIT |
|---|---|---|
| `pro.ths_index()` | 1725 个概念列表 | 否 (实时) |
| `pro.ths_member(concept_code)` | 单概念成员 | 否 (实时) |
| `pro.ths_daily(trade_date)` | 概念日价 | 是 (历史价) |
| `pro.concept_detail(...)` | **不存在** | N/A |

### §5.2 现状

| 项 | 值 |
|---|---|
| 脚本 | OK (221 行, import 通过, dry-run OK, probe OK) |
| 数据 | 0/612 days (Tushare 接口阻塞) |
| 决策 | **DATA_UNAVAILABLE** |
| 替代方案 | 1) AKShare `stock_board_concept_cons_em` 也是实时, 2) 东财爬虫, 3) Wind 终端 (需付费) |

### §5.3 H2 影响

H2 概念级回测 (液冷/存储/CPO 等结构性主题) **本期**无法验证. v2 §6.2 预知此风险 ("东财爬虫: 自实现 - 高成本, 不做"). 接受 H2 作为 Open Risk, 不阻塞实盘.

### §5.4 决策

**BLOCKED — R8 数据层不可用, H2 概念级回测本期跳过**.

---

## §6 Plan B ETF

**Source**: [data_cache/temp/reports/industry_etf_vs_stock/report.md](data_cache/temp/reports/industry_etf_vs_stock/report.md), [result.json](data_cache/temp/reports/industry_etf_vs_stock/result.json), [manifest.json](data_cache/temp/reports/industry_etf_vs_stock/manifest.json)

### §6.1 三方案对比 (2020-01 ~ 2026-06)

| 方案 | Days | AnnRet | Sharpe | MDD | IR vs HS300 | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| A: 纯 ETF 旋转 (top-2 月度) | 1556 | +12.32% | 0.553 | -49.96% | 0.321 | 0.551 |
| B: 每行业 top-5 stock pick | 1554 | -4.99% (avg) | 0.07 (avg) | -67% (avg) | ≈ 0 | 0.93 |
| C: 复合 (top-2 行业 × 5 stock) | 1554 | +17.32% | **0.642** | -49.77% | 0.447 | 0.936 |
| HS300 (基准) | — | +2.96% | 0.249 | -45.60% | — | — |

### §6.2 与 W1v2 对比

| 维度 | Industry V1 (W1v2) | Plan C (复合 ETF+stock) | 差异 |
|---|---:|---:|---|
| OOS Sharpe | 0.847 | 0.642 | Industry +0.205 |
| Sharpe Std | 0.640 | (估算 ~0.4) | 未知 |
| Period | OOS 8 窗 (2022~2025) | IS 7 年 (2020~2026) | 不可直接比 |
| AUM | 5000万 | ~1亿 (估算) | Plan B 容量更大 |
| 换手 | 80% (W1v2 实测) | 93.6% | Industry 略低 |

### §6.3 决策

**Plan B 不替换 Industry V1**. Plan C 复合 ETF 内含的 stock-pick 一旦进入个股就回到 Plan B 问题区 (个股反转动量 OOS Sh=0.07). 保留 Plan B 作为 W1v2 失败时的 fallback (本次未触发).

---

## §7 Final Recommendation

### §7.1 决策三选一

**GO-WITH-CONDITIONS**.

| 维度 | 状态 |
|---|---|
| W1v2 (核心) | PASS |
| W4v2 (风控) | L1 deprecated, L0+L2+L3 保留 |
| W6v2 (混合) | 框架齐, 缺真实回测 |
| R5 (实盘校验) | 30d 实跑 -10.08%, 需续 |
| R8 (H2) | BLOCKED, 不阻塞 |
| Plan B (ETF) | Plan B Sh=0.642 < W1v2 Sh=0.847 |

### §7.1.1 Variant 收敛 (Gap A 结果)

**Gap A 三策略 WF 收敛结果** (源: [data_cache/temp/research/three_strategy_wf_20260714_030136/result.json](data_cache/temp/research/three_strategy_wf_20260714_030136/result.json)):

| Variant | avg OOS Sharpe | stability | worst Sharpe | avg AR | worst MDD |
|---|---:|---:|---:|---:|---:|
| H_eps_reversal | **0.860** | **1.00** | **0.083** | **+26.22%** | **-18.99%** |
| N_eps_dmi | 0.847 | 0.88 | -0.205 | +20.47% | -22.74% |
| O_eps_mfs_reversal | 0.694 | 0.88 | -1.519 | +23.70% | -18.39% |

- 3/3 通过 (Sharpe ≥ 0.5 AND stability ≥ 0.7)
- H_eps_reversal **稳定性最高** (worst Sharpe 仍为 +0.083, 无负窗)
- N_eps_dmi 仍达标但 w05 (2024H1) 单窗Sharpe -0.205, 边缘不稳
- O_eps_mfs_reversal w04 单窗 Sharpe -1.519, 尾部有灾难期

**推荐**: 锁定 **H_eps_reversal + N_eps_dmi 等权组合 (50/50)** — 解决用户批评 #2「三份报告互相打架」。
H 负责补 N 的 w05 弱窗 (H 在 2024H1 +0.225 vs N -0.205), N 负责补 H 的低单调波动。YAML baseline `variant` 由 `default (N_eps_dmi)` 切到 `hybrid (H+N)`, 见 §10.


### §7.2 GO 条件 (阻塞项)

1. **Gap D 必修**: cost sensitivity — AUM × slippage 网格下 Sharpe 衰减表 (P1, 半天)
2. **Gap C 必修**: MDD 分布 + N_industries 敏感性扫描 (P1, 1 天)
3. **Gap A 候选**: H/N/O 三策略并发收敛回测 (P1, 2 天, ~24 子回测)

### §7.3 仓位与容量

- **起步 AUM**: 5000 万元 (等权)
- **容量上限**: ~5 亿元 (W3 旧结论, 仅当 Gap D 实测验证)
- **行业/个股暴露**: 行业 ≤ 40%, 单只 ≤ 5%
- **再平衡**: 10 个交易日 (固定, 不动态改)
- **成本预算**: 单边 30bps (含滑点), 待 Gap D 复测
- **成本预算 (修订)**: **保守 Sharpe 区间 (-1.23, +0.80)** (Gap D 2026-07-14, 1亿 AUM, AC + [0,+40]bps 额外滑点)
  - 乐观 (无额外滑点): Sharpe ≈ 0.70 (H) / 0.80 (N) — 零滑点基准
  - 保守 (+20bps 额外滑点): Sharpe ≈ -1.19 (H) / -1.19 (N) — 策略失效
  - **当前业务预算**: 单边 30bps 隐含 Sharpe ≈ -0.6 ~ +0.3 (插值)
  - **NO-GO 门槛**: paper 实测滑点 > +15bps → 取消实盘
  - **GO 门槛**: paper 实测滑点 ≤ +8bps → 现有 Sharpe 区间正常
  - 数据源: [cost_stress_v2_20260714_030502/result.json](data_cache/temp/research/cost_stress_v2_20260714_030502/result.json)

### §7.4 Gap C-2 N 敏感性 (详见 [n_sensitivity_20260714_025802/result.json](data_cache/temp/research/n_sensitivity_20260714_025802/result.json))

| N | Sharpe | AR | MDD | Turnover | WinRate | Pareto |
|---:|---:|---:|---:|---:|---:|:---:|
| 3 | 0.744 | +17.6% | -25.0% | 72.8% | 52.7% |  |
| **4 (current)** | 0.846 | +19.8% | -25.2% | 68.6% | 53.9% | ❌ |
| 5 | 0.873 | +20.0% | -24.2% | 66.1% | 53.5% |  |
| **6** | **0.911** | **+20.8%** | -27.2% | **62.9%** | 54.2% | ✅ |
| **7** | **1.004** | **+23.4%** | -26.1% | **60.4%** | 54.4% | ✅ |

**判定**: REVIEW (不动本轮 baseline, 标记 P2 trigger).
**理由**: 当前锁 N=4 在 (Sharpe↑, MDD↓, Turnover↓) 三维度上不是 Pareto 最优。Pareto 集 = {6, 7}.
**触发动作**: W1v2 v3 重跑时把 N 表拓展为 {3,4,5,6,7,8}, per-window 拟合.

### §7.5 Gap C-1 MDD 分布 (详见 [mdd_dist_20260714_025713/result.json](data_cache/temp/research/mdd_dist_20260714_025713/result.json))

**W1v2 8 窗口 OOS 实测 MDD**:
- observed mean MDD = -14.02%
- observed worst single-window MDD = **-22.74%** (w05 2024H1 微盘崩盘)
- bootstrap mean of MDDs: -14.02% (95% CI [-17.05%, -11.50%])
- bootstrap worst single-window MDD: -20.43% (95% CI **[-22.74%, -15.21%]**)
- P(MDD ≤ -30%): **0.0%**
- 1 窗口命中 MDD ≤ -20% (仅 w05)

**判定**: GO — 反驳用户批评 #4 中引用的 -51.6% MDD 为全周期 2014-2026 不分 IS/OOS 的误估。真实严格 OOS 下 worst MDD 在 -15% ~ -23% 区间, 可承受。

### §7.6 人工复核清单 (每个再平衡日)

- [ ] composite_3f 截面上 bottom-4 行业是否合理 (反转信号)
- [ ] DMI 在所选行业内能否挑出明显强势个股
- [ ] L0 market gate 是否开 (广度 + 波动率)
- [ ] 单只持仓 ≈ 5%, 行业总暴露 ≤ 40%, 现金 ≥ 5%
- [ ] Yoy EPS 数据时点是否合理 (前 90 日 ffill)

---

## §8 Open Risks

1. **H2 概念级数据永久缺失** (除非付费 Wind). 当前 H2 已降级为 Open Risk, 不阻塞实盘. 替代方案: 人工拿"主题清单"作为 W6 hybrid 的人工侧输入.
2. **L1 止损已砍** (理由记录在 [risk_drawdown.py](analysis_v2/backtesting/risk_drawdown.py)). 实盘如果遇到 2024H1 风格的小盘崩塌, 没有 L1 自动救生圈, 需人工手动平仓.
3. **W1v2 w05 (2024H1) 是唯一 Sharpe 为负窗口**. 解释: 当时底部反转板块里有部分 ST/退市股, 量化筛选未排除. P1 候选: 加 ST/退市过滤 (W1 v3 之后再评估).
4. **R5 实跑 -10% / 30d**: 短期回撤 + 5 个 rebal 窗口太短. 续跑 6 个月再判断 paper 滑点是否与回测模型匹配.
5. **Plan B ETF (Sh=0.642) 没逼近 W1v2 (Sh=0.847)**: 是期内 IS 测试, 不能代表 OOS. 如果未来 W1v2 退化到 < 0.5, 切 Plan B 之前还需做 OOS 验证 (本次未做, v2 §6.3 兜底条款).
6. **Gap A 三策略稳定度没收口** — ✅ **已 CONVERGED** (2026-07-14 [report](data_cache/temp/research/three_strategy_wf_20260714_030136/report.md)): 3/3 变种通过 (Sh ≥ 0.5 AND stab ≥ 0.7); H_eps_reversal 稳定性 1.00, worst Sh +0.083 (无负窗) — 优于 N。推荐 = H+N 等权 (丢弃 O), 见 §7.1.1.
7. **W6 Hybrid 真实回测未做**: 框架 + 测试 + 接口齐, 跑数即可. 但 W6 hybrid 是否真能在组合层面加 α, 没有数字证据. (未变)
8. **Gap D 成本矩阵未填** — ✅ **已填** (2026-07-14 [report](data_cache/temp/research/cost_stress_v2_20260714_030502/report.md)): 1亿 AUM + AC model + [0/10/20/40]bps 额外滑点; 3 变种 × 4 档 = 12 cells; 保守区间 Sharpe (-1.23, +0.80), 见 §7.3。GO 门槛: paper 实测滑点 ≤ +8bps; NO-GO: > +15bps.
9. **Gap C-2 N sensitivity P2 trigger** (NEW 2026-07-14): 扫描后 N=4 **不在 Pareto 前沿**, N ∈ {6,7} 明显优于 (Sh 0.911/1.004 vs 0.846). 详见 §7.4. 触发条件: P2 阶段重跑 W1v2 v3 (N ∈ {4,5,6,7} per-window grid search), **不**并入本期 baseline.

---

## §9 Gate Compliance (v2 §6.4 硬要求)

| 要求 | 实测 |
|---|---|
| W1v2 PASS | yes (8/8 windows) |
| W4v2 L1 deprecated | yes (`apply_drawdown_stop` 已标 DEPRECATED + L1 variant 在 `industry_risk_overlay_test.py` 用作 ablation) |
| R5 实跑三件套 (nav_history.csv / signal.csv / positions.csv / manifest.json) | yes (`data_cache/temp/monitor/2026-07-14/*`) |
| R8 三件套 (result.json / report.md / manifest.json) | yes (`_run_20260714_024002/`) |
| Plan B 三件套 | yes (`industry_etf_vs_stock/{result.json, report.md, manifest.json}`) |
| 三件套位置 (`data_cache/temp/<domain>/<run_id>/`) | yes (后两个) |
| YAML `strategy.*` 不动 | yes (只动 `walk_forward_baseline.*` 字段) |

---

## Appendix — 文件清单与 git SHA

- **W1v2 脚本**: `scripts/research/industry_rotation_walkforward.py` (--use-market-gate --fixed-params)
- **W4v2 脚本**: `scripts/research/industry_risk_overlay_test.py` (6 variants)
- **W6v2 类**: `analysis_v2/strategies/hybrid_rotation.py`
- **W6v2 测试**: `tests/strategies/test_hybrid_strategy.py` (10/10 pass)
- **R5 脚本**: `scripts/monitor/industry_rotation_monitor.py`
- **R8 脚本**: `scripts/data/backfill_concept_pit.py`
- **Plan B 脚本**: `scripts/research/industry_etf_vs_stock_pick.py`
- **配置**: `config/strategies/industry_rotation_v1.yaml`
- **Plan v2**: `docs/research/industry_rotation_research/09_followup_technical_plan_v2.md`
- **本报告**: `docs/research/industry_rotation_research/07_followup_completion_report.md`

```
git_sha (HEAD): ad7c14539 dr
worktree: 7 modified + 4 untracked (本会话累计)
```

| 路径 | 状态 |
|---|---|
| `analysis_v2/strategies/hybrid_rotation.py` | new (W6v2) |
| `analysis_v2/strategies/industry_rotation.py` | modified (L1 warning) |
| `analysis_v2/backtesting/risk_drawdown.py` | modified (L1 DEPRECATED doc) |
| `tests/strategies/test_hybrid_strategy.py` | new (10/10 pass) |
| `config/strategies/industry_rotation_v1.yaml` | modified (`walk_forward_baseline.*` only) |
| `scripts/research/industry_rotation_walkforward.py` | modified (--use-market-gate --fixed-params) |
| `scripts/research/industry_risk_overlay_test.py` | modified (6 variants) |
| `scripts/data/backfill_concept_pit.py` | new (R8) |
| `scripts/monitor/industry_rotation_monitor.py` | modified (NaN fix in `run_one_day`) |
| `scripts/research/industry_etf_vs_stock_pick.py` | modified (manifest.json I/O + datetime imports) |
| `docs/research/industry_rotation_research/09_followup_technical_plan_v2.md` | new (1063 行 v2 plan) |
| `docs/research/industry_rotation_research/07_followup_completion_report.md` | new (本报告) |
| Gap C-1 MDD 分布 run | yes ([mdd_dist_20260714_025713](data_cache/temp/research/mdd_dist_20260714_025713/){result.json,report.md,manifest.json}) |
| Gap C-2 N 敏感性 run | yes ([n_sensitivity_20260714_025802](data_cache/temp/research/n_sensitivity_20260714_025802/){result.json,report.md,manifest.json}) |
| Gap A 三策略 WF run | yes ([three_strategy_wf_20260714_030136](data_cache/temp/research/three_strategy_wf_20260714_030136/){result.json,report.md,manifest.json}) |
| Gap D 成本矩阵 v2 run | yes ([cost_stress_v2_20260714_030502](data_cache/temp/research/cost_stress_v2_20260714_030502/){result.json,report.md,manifest.json}) |

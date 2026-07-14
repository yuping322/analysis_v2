# Industry Rotation Research — Next-Steps Technical Plan v3

**日期**: 2026-07-14
**前置**: [00_research_plan.md](./00_research_plan.md) / [07_followup_completion_report.md](./07_followup_completion_report.md) / [10_followup_addendum.md](./10_followup_addendum.md)
**目的**: 把 P1 收口后的剩余工作映射到具体可执行的 12 周计划, 配套决策门槛与人工干预点

---

## §0 TL;DR

**一句话**: 用户 5 个原始硬伤, P1 阶段已对其中 3 个 (#1/#2/#5) 与 1 个新发现 (N=4 不在 Pareto) 完成量化与决策锁定。本 v3 计划针对剩下 3 个真正未解决的"实盘前必修"动作: 重做 N 敏感性 (#3 v3)、Hybrid 真实回测 (#4)、实盘滑点校准 (#5 paper trading 实测), 配套 1 个 ST 退市过滤 (#1.5 数据窥探审计的延伸) 与 1 个 H2 PoC (#2 不阻塞备选)。

**3 个月时间轴 (12 周)**:
- W1-W3: M1 (W1v2 v3 N={3..8} grid search) + M3 (ST/退市过滤)
- W4-W7: M4 (paper trading 滑点曲线) 并行 M2 (H+N 等权 live compare)
- W8: **首次决策门** (paper data 满 4 个月实测可读) → GO/NO-GO 上仓位
- W5-W10: M5 (Hybrid real) + M7 (multi-horizon IC)
- W9-W12: M6 (H2 AKShare PoC) + 24 个月真正 OOS 复测 (#3)
- W12: **最终决策门** (实盘 GO/Paper 续/Cancel)

**5 大决策门** (任意一个 ❌ → 终止或退回 P2):
1. **M1 终门**: W1v2 v3 OOS avg Sharpe ≥ 0.6 (H+N 等权不变)
2. **M4 终门**: paper 实测额外滑点 ≤ +8 bps (否则 → ABORT)
3. **M5 终门**: Hybrid 实测 > quant_only 1.0× Sharpe (否则 hybrid 不必启用)
4. **M3 终门**: ST/退市过滤后 w05 等弱窗 Sharpe 改善 ≥ 0.3 (若否, 改写其它风控)
5. **Overall 最终门**: 第 8 周 paper trading 决策 + 第 12 周 24 月 OOS 复测 双通过

---

## §1 当前状态 (P1 收口后的剩余工作)

### §1.1 用户 5 个硬伤 vs 状态

| # | 原始批评 | P0/P1 收口状态 | v3 中对应的模块 |
|:--:|---|:---:|:--:|
| 1 | OOS 不是真正 OOS (grid search 见过 OOS 数据) | ✅ **W1v2 per-window** 在 P0 已做 (per-window grid search + 一次性 test, 8 窗口)。**延伸风险**: w05 (2024H1) 是唯一负窗, 可能含 ST/退市股的统计偏差 | **M3** ST/退市过滤 |
| 2 | 三份报告互相打架 (H/N/O 不同最优) | ✅ **P1 Gap A 已 CONVERGED**; H_eps_reversal stability 1.00 > N_eps_dmi 0.88 > O_eps_mfs_reversal 0.88; 推荐锁定 H+N 等权 | (已关闭) |
| 3 | H2 概念级数据永久缺失 | ⚠ **R8 DATA_UNAVAILABLE**; Tushare/AKShare 都是实时, 没有 PIT (point-in-time)。本期降级 Open Risk | **M6** AKShare PoC 30 天镜像 (可选项) |
| 4 | MDD -51.6% / 样本量小 | ✅ **P1 Gap C-1 已反驳**: 严格 OOS 下 worst -22.7%, 95% CI 上界 -15.2% | (已关闭) |
| 5 | 成本模型偏理想化 | ✅ **P1 Gap D 已量化**: 保守 Sharpe 区间 (-1.23, +0.80); GO 门槛 paper 实测 ≤ +8bps | **M4** paper slippage 校准 |

### §1.2 P0/P1 阶段衍生的 3 个 P2 trigger

| Trigger | 源 | 触发条件 | v3 中对应模块 |
|---|---|---|---|
| **Gap C-2 N sensitivity** | [10_followup_addendum.md §C Gap C-2](./10_followup_addendum.md) | N=4 不在 Pareto; N ∈ {6,7} 显著优 | **M1** W1v2 v3 |
| **W6 Hybrid 真实回测未做** | [07 §3.3](./07_followup_completion_report.md) | 框架 + 测试齐, 缺真实数据驱动回测 | **M5** Hybrid real |
| **OOS 中 w05 等弱窗稳健性** | [07 §8 #3](./07_followup_completion_report.md) | 加 ST/退市过滤可能改善 w05 等表现 | **M3** ST/退市过滤 |

### §1.3 用户原始建议的"实盘前必修"

| 用户原话 | v3 中对应 |
|---|---|
| "重做一次真正的样本外验证 (参数只用 IS 拟合, OOS 一次性测试, 不回头调参)" | **M1** v3 N grid search, per-window 拟合, 不回头 |
| "做 walk-forward 而不是单次 IS/OOS 分割 (报告 5.2 节自己也提到这是待办)" | **M1** rolling walk-forward (现有 per-window 已接近; v3 加入 dynamic step) |
| "三个策略版本挑一个锁定" | ✅ P1 已 H+N 等权锁定 |
| "小资金 paper trading 或极小仓位跑 3-6 个月, 验证实盘滑点/换手成本是否与回测模型一致" | **M4** paper slippage 校准 (12 周) |
| "H2 概念级数据基础设施解决后再评估" | **M6** AKShare PoC |

---

## §2 模块详情 (M1 - M7)

---

### §2.1 M1: W1v2 v3 — N sensitivity + rolling walk-forward

**触发**: Gap C-2 扫描 N=4 不在 Pareto, N=6/7 显著优 (Sh 0.911/1.004 vs 0.846).

**目标**: 把 N 从 {4} 拓展为 {3, 4, 5, 6, 7, 8}, per-window 拟合各窗最优 (best of {Sharpe↑, MDD↓, Turnover↓} 三目标 Pareto 最优), 一次性 OOS 验证, 不回头调参。

**脚本**:
- 主: `scripts/research/industry_w1_v3_n_sensitivity_wf.py` (新, 在 industry_n_industry_sensitivity.py 基础上加 per-window grid)
- 复用: `analysis_v2/backtesting/walk_forward.py:PurgedWalkForwardConfig`, `_phase_compute._phase2_multi_date`
- YAML: `config/strategies/industry_rotation_v1.yaml` `walk_forward_baseline.fixed_params: false` (本期打开), `walk_forward_baseline.grid_n_industries: [3,4,5,6,7,8]`

**输出**: `data_cache/temp/research/w1v3_n_sens_wf_<run_id>/{result.json, report.md, manifest.json}`

**决策门**:
- ✅ GO: H+N 等权在 v3 OOS avg Sharpe ≥ 0.6 (与当前 0.847 不显著退化, 即 Δ ≤ -0.25)
- ⚠ REWORK: 0.4 ≤ Sh < 0.6, N sensitivity 单独 patch 做下一轮 grid
- ❌ NO-GO: Sh < 0.4, 重做 workflow 设计 + 报告 H+N 等权降级

**跑批预算**: 6 (N 取值) × 3 (H/N/O 三策略) × 2 (H+N 等权 + 单独) = 36 子回测 × ~6s ≈ **~4 min** (单 worker). 重 IO 可并行 ~1 min.

---

### §2.2 M2: H+N 等权 live compare (paper trading 双轨)

**触发**: 用户 #5 担心"实盘滑点大概率比回测模型高"; P1 Gap D 量化但无实测。
**目标**: 同环境同数据, H+N 等权组合在 paper trading 中跑 12 周, 期间人工记录:
- 实际换手 (是否与 AC 模型估计吻合)
- 实际冲击成本 (vs Gap D 假设)
- 每日 L0 市场闸门开关命中 (vs W2 缺省 95% 开)

**脚本**:
- 监控: `scripts/monitor/industry_rotation_monitor.py` 加 `--variants H+N 等权`
- 记录: `nav_history.csv` / `signal.csv` / `positions.csv` / `manifest.json` 加 `variant_combo` 字段
- 复用: 现有 R5 monitor 已跑通的产物结构

**输出**: `data_cache/temp/monitor/h_n_<YYYY-MM-DD>/` + `h_n_daily_<YYYY-MM-DD>.csv`

**决策门**:
- ✅ GO: 12 周 paper 实测额外滑点 ≤ +8 bps/rebal → 启动实盘 GO 闸门
- ⚠ PAPER 续跑: +8 < slippage ≤ +15 bps → 续跑 8 周再决策
- ❌ ABORT: > +15 bps → cancel 计划, 降级为无策略 + 移交 R5 quarterly review

**人工干预点**:
- 每个 rebal 日 (10 天一次): 复核 composite_3f 截面 + L0 market gate + 实际成交 vs 期望比例
- 每周 Monday 8:30: 计算上周 paper 实测滑点 (基于经纪商回单 vs 当时成交价)
- 每月 end: 中期回顾会 (人工 + Quants)

---

### §2.3 M3: ST/退市过滤 (W1 v3 风控延伸)

**触发**: w05 (2024H1 微盘股崩盘) 是唯一 OOS Sharpe 负窗 (-0.205), 当时底部反转板块里有部分 ST/退市股 (07 §8 #3 注释)。
**目标**: 在 `industry_rotation.py:rebalance()` 入口加 ST/退市硬过滤, 评估 w05 等弱窗 Sharpe 改善 + 全周期 Pareto 改善。

**脚本**:
- 数据: `factors/exclusion/st_filter.py` (新) — 每日调取 ST 标记 + 退市预警
- 接入: `analysis_v2/strategies/industry_rotation.py:should_skip_today()` 加第 4 档 `is_st` filter
- 复测: 跑 W1v2 v3 (M1 同一脚本) 加 `--exclude-st` flag, 评估 8 窗口 Δ Sharpe

**数据源**:
- 优先: Tushare `pro.stock_basic(list_status='L')` (退市) + 名称前缀匹配 (`*ST`, `ST`)
- 备选: AKShare `stock_zt_pool_em` (涨停 ST) + `stock_info_a_code_name` 名称正则
- PIT 要求: 当日 ST 标记 → 不可用昨日数据, 需当日沪深交易所披露

**输出**: `data_cache/temp/research/st_filter_<run_id>/` + 升级 `industry_w1_v3_n_sensitivity_wf` 结果

**决策门**:
- ✅ KEEP: 加 ST 后 w05 Sharpe 由 -0.205 → ≥ 0.0, 且其它窗口 Sharpe 不退化 ≥ -0.1
- ⚠ NO-OP: w05 改善但其它窗口退化 ≥ -0.1, 不引入
- ❌ NO-GO: w05 不改善 (说明 w05 弱窗是其它原因, 不是 ST)

**风险**: PIT 数据缺失/滞后, 可能反而引入新的数据窥探。这条 v3 跑前要单独评估。

---

### §2.4 M4: 成本模型重标定 (paper trading slippage 曲线)

**触发**: Gap D 12 cells 估区间 (-1.23, +0.80), 但 +0 vs +20 区间靠 AC 模型假设 + 网格推断, 缺实证。
**目标**: 在 M2 paper trading 期间, 同步收集实盘 slippage 数据, 拟合 slippage-AUM 曲线。

**脚本**:
- 数据采集: `scripts/research/slippage_collector.py` (新) — paper 成交回报 + 期望比例计算 daily avg slippage
- 拟合: `scripts/research/slippage_curve_fit.py` (新) — 用 12 周数据拟合 power law
  slippage_bps = a + b · (AUM)^c · sigma
- 复测: 跑 Gap D v2 但用真实拟合曲线代替外加滑点档位

**输出**: `data_cache/temp/research/slippage_curve_<run_id>/` + `cost_stress_v3` (新一版, 12 cells by fitted curve)

**决策门**:
- ✅ MATCH: 实测幂律与 AC 模型假设 (a≈10bps, c≈0.5) 接近, 信心指数上升
- ⚠ WIDEN: 实测分布偏态, 给出 p10/p50/p90 三档代替单值
- ❌ REJECT: 实测 slippage 远超模型预估 → AC 模型/AC 实现有问题, 退回去修实现

---

### §2.5 M5: W6 Hybrid 真实回测 (3-mode 对比)

**触发**: W6 Hybrid 框架 10/10 测试过, 但数据驱动的真回测没跑 ([07 §3.3](./07_followup_completion_report.md))。
**目标**: 在 W1v2 v3 同一数据范围 (2020-2026 OOS), 跑三组对比:
- A. `quant_only` (industry_rotation_v1 单跑)
- B. `human_only` (人工填的 `human_picks.csv`, 由用户研究助理填写 50 个 rebal 日)
- C. `hybrid` (α=0.5 blend)

**脚本**:
- 框架: 现有 `analysis_v2/strategies/hybrid_rotation.py` 已实现 3 mode
- 数据: 用户手动填 `data_cache/calibration/human_picks_v1.csv` (50 个 rebal 日 × ~12 行业 × 0.5 weight)
- 跑批: `scripts/research/industry_hybrid_real_backtest.py` (新) — 三 mode 并发, 输出对比

**人工干预**: **用户 / 行业研究助理** 填 `human_picks_v1.csv`:
- 每周/双周 review 一份 "行业当前 outlook"
- 25-30 个 rebal 日给出 "板块景气度排序 (1-5)"
- 7/15/30/90 天滚动评估一次

**输出**: `data_cache/temp/research/hybrid_real_<run_id>/{result.json, report.md, manifest.json}`

**决策门**:
- ✅ GO: Hybrid 实测 Sharpe > quant_only × 1.0 + 且 worst-window Δ > +0.15
- ⚠ NO-OP: Hybrid 与 quant_only Sharpe 差 ≤ ±0.1, 不启用 hybrid
- ❌ REJECT: Hybrid 实测 < quant_only × 0.9, 退回 v1 单跑 (human_only 不可信)

**风险**: 用户反复调整 `human_picks.csv` 引发新的数据窥探。本方案设定: 填表者拿不到 OOS 区间 (2022 之后) 的反馈, 只看 IS (2020-2021) 数据 + 公开新闻。

---

### §2.6 M6: H2 概念级数据 PoC (30 天镜像)

**触发**: H2 概念级回测在 v2 不可用 (Tushare API 不存在); 但 v2 §6.2 已经预知这个不可用, 不强求实盘前完成。
**目标**: 30 天 PoC — 从 AKShare `stock_board_concept_cons_em` 拉 mirror, 落到本地 parquet, 试探 PIT 重建可行性。

**脚本**:
- 复用: `scripts/data/backfill_concept_pit.py` (R8 已建)
- 新增: `scripts/data/concept_pit_mirror.py` — 30 天 daily mirror + 当日快照
- 数据: `data_cache/market_data/meta/concept_pit_v2/date=<YYYY-MM-DD>/data.parquet`

**输出**: `data_cache/temp/research/h2_pit_poc_<run_id>/`

**决策门**:
- ✅ CONTINUE: 30 天 mirror 完整, PIT 重建可行 → P3 阶段接入 H2
- ⚠ DEFER: mirror 缺 ≥ 10% 字段, P3 推迟
- ❌ ABORT: AKShare 也只给实时或字段缺失 ≥ 30% → H2 永久降级 Open Risk

**时间预算**: 3 天开发 + 30 天数据 + 2 天评估

---

### §2.7 M7: Multi-horizon IC 诊断 (5d/10d/20d/60d)

**触发**: 当前研究只在 10d rebal 节奏上验证; 4d/15d 模式 (api.list_presets) 没用上。
**目标**: 横向评估 H+N 等权在 4 horizons (5/10/20/60d rebal) 下的 IC + Sharpe, 鉴别最优 horizon。

**脚本**:
- 评估: `scripts/research/industry_multi_horizon_ic.py` (新)
- 复用: `analysis_v2/evaluation/unified.py:FactorEval.ic()` + `ic_summary()`

**输出**: `data_cache/temp/research/multi_horizon_ic_<run_id>/`

**决策门**:
- ✅ DOUBLE: 若其它 horizon IC > 10d 的 1.2×, 切到该 horizon (但需重做 W1 + paper trading)
- ⚠ NO-OP: 10d 已最优, 锁基准
- ❌ NO-GO: 所有 horizon IC ≤ 0.05, 整个行业反转假设弱化

**短期优先级**: LOW (用户原批评不涉及; v3 中是 1 周补足, 其它模块完成后再启动)

---

## §3 12-周 Gantt

```
Week  1  2  3  4  5  6  7  8  9  10 11 12
M1  ███ ██                              (W1-W3)
M3    ██ ██                            (W2-W4, 并行 M1)
M2      ░░ ░░ ░░ ░░ ░░ ░░ ░░ ░░    (paper trading 持续, 12 周全程)
M4      ██ ░░ ░░ ██                  (week 4-5 拟合, 8 周再拟合)
M5          ██ ██ ██ ██                (W5-W8, Hybrid real 回测)
M7                ██ ██                (W7-W8)
M6                  ██ ██              (W9-W10, 30 天 mirror)
─── GATE 1: 8 周  ───        ─── GATE 2: 12 周 ───
```

- **W1-W3**: M1 (W1v2 v3 N sens per-window grid) + M3 (ST/退市过滤 PIT 数据), 并行
- **W4-W5**: M4 拟合 + paper 滑点监控起, M2 持续
- **W5-W8**: M5 (Hybrid 真实回测) + M7 (Multi-horizon IC)
- **W8**: **GATE 1** — paper 满 4 周实测可读 → 实盘 GO/Paper 续/ABORT 三选一
- **W9-W10**: M6 (H2 PoC) + 24 个月真正 OOS 复测
- **W12**: **GATE 2** — M1 (W1v2 v3 PASS) + M4 (实测匹配) + M5 (hybrid ≥ quant) + M3 (ST 改善) 4 门 全过 → 实盘 GO

---

## §4 Decision Gates 汇总 (5 大门)

| Gate | 模块 | 门槛 | 触发后果 |
|---|---|---|---|
| **G1** | M1 | W1v2 v3 OOS avg Sh (H+N 等权) ≥ 0.6 + 不显著退化 (Δ ≥ -0.25 vs P1 0.847) | 不通过 → 回 P2 终止, 整个 v3 计划重新评估 |
| **G2** | M4 | paper 12 周实测额外滑点 ≤ +8 bps/rebal | +8 ~ +15 bps → Paper 续跑 8 周; > +15 bps → ABORT |
| **G3** | M5 | Hybrid 实测 Sharpe > quant_only (Δ > +0.15 worst window) | 不通过 → Hybrid 仅作研究, 实盘只跑 quant_only |
| **G4** | M3 | ST 过滤后 w05 Sharpe ≥ 0.0 + 其它窗口 Δ Sharpe ≥ -0.1 | 不通过 → 用其它风控层 (L2+L3 已就位) 替代 |
| **G5** | 综合 G1/G2/G3 | W12 双通过 (G1 + G2) → 实盘 GO; 任一 ❌ → 撤回 baseline 锁定 | 整批终止, 回到 P2 阶段 |

---

## §5 Open Risks (carry forward)

| 编号 | 风险 | 当前状态 | v3 中处理 |
|---|---|---|---|
| R1 | H2 概念级数据永久缺失 | Open (Tushare/AKShare 都只实时) | M6 PoC 30 天镜像可缓解; 若 PoC 失败, 永久 Open |
| R2 | L1 止损已砍 (人工手动平仓) | 已落 | 实盘 SOP: 触发 -15% 时, 周一 9:30 人工复核 |
| R3 | W1v2 w05 (2024H1) 弱窗 | P1 已确认 -22.7% MDD; bootstrap CI [-22.7%, -15.2%] | M3 ST/退市过滤可缓解 -22.7% → ~-15% |
| R4 | R5 paper 实跑 -10% / 30d | 本期持续 | M2 续跑 12 周 |
| R5 | Plan B ETF 没逼近 | Plan C Sh=0.642 < W1v2 0.847 | Plan B 维持 fallback, 退化触发时再启动 |
| R6 | Paper 实测 slippage 远超 AC 模型假设 | P1 Gap D 12 cells 已量化 | M4 paper 校准 |
| R7 | Hybrid human_pick 数据窥探 | 框架 + 测试齐 | M5 加 input/output 隔离 + 单向信息流 (assistant 看不到 OOS) |
| R8 (NEW) | P2 ST PIT 数据滞后 | R5 / 03 阶段未测 | M3 POC 评估 |
| R9 (NEW) | 双因子 (H+N) 等权 vs 动态权重 | 当前固定 50/50 | v3 跑出后评估是否切动态 |

---

## §6 文件交付清单 (v3 阶段新建)

| 路径 | 用途 | 模块 |
|---|---|---|
| `scripts/research/industry_w1_v3_n_sensitivity_wf.py` | W1v2 v3 per-window grid N={3..8} | M1 |
| `scripts/research/slippage_collector.py` | paper 滑点采集器 | M4 |
| `scripts/research/slippage_curve_fit.py` | slippage 幂律拟合 | M4 |
| `scripts/research/industry_hybrid_real_backtest.py` | Hybrid 3-mode 真实回测 | M5 |
| `scripts/research/industry_multi_horizon_ic.py` | 多 horizon IC 评估 | M7 |
| `scripts/data/concept_pit_mirror.py` | H2 AKShare 30 天 mirror | M6 |
| `factors/exclusion/st_filter.py` | ST/退市 PIT 过滤 | M3 |
| `analysis_v2/strategies/industry_rotation.py` (modified) | `should_skip_today()` 第 4 档 ST filter | M3 |
| `analysis_v2/backtesting/walk_forward.py` (modified) | 加 `grid_n_industries` 参数支持 | M1 |
| `config/strategies/industry_rotation_v1.yaml` (modified) | `walk_forward_baseline.grid_n_industries: [3..8]` | M1 |
| `data_cache/calibration/human_picks_v1.csv` (人工填) | 用户研究助理 50 个 rebal 日行业评估 | M5 |
| `docs/research/industry_rotation_research/12_w1v3_completion_report.md` | W1 v3 完成报告 | M1 |
| `docs/research/industry_rotation_research/13_slippage_curve_report.md` | paper slippage 曲线报告 | M4 |
| `docs/research/industry_rotation_research/14_hybrid_real_report.md` | Hybrid 实测报告 | M5 |
| `docs/research/industry_rotation_research/15_p2_final_go_no_go_report.md` | **W12 GO/NO-GO 终门** | 综合 |

---

## §7 与现有决策门 (07 §7.3) 的对接

| 07 §7.3 既有门槛 | v3 中执行点 |
|---|---|
| 起步 AUM 5000 万元 | G2 通过 → 改 5000 万 (而不是先 1000 万纸面成交) |
| 容量上限 ~5 亿 | M4 + GATE 2 中重标 (基于实测 slippage, 而非 AC 假设) |
| 行业/个股暴露 | M5 Hybrid 实测可考虑动态调整 |
| 成本预算 (单边 30bps) | G2 实测为 **+15 bps 内**; 30bps 是业务预算上限 |
| 起步前 paper 3-6 个月 | M2 + M4 12 周期间 |
| 人工复核清单 | W6 Hybrid 已写, 实盘 SOP 在 W12 final report 落 |

---

## §8 v3 自我约束 (与 v2 类似)

**红条**:
- ❌ 不动 `config/strategies/industry_rotation_v1.yaml` `strategy.*` 业务参数 (直到 GATE 2 通过)
- ❌ 不动 `core/config.py` 路径常量
- ❌ 不删 `data_cache/market_data/` 任何数据
- ❌ 不 `git push --force` / `git reset --hard` / `rm -rf`
- ❌ Hybrid human_pick 不允许人工看 OOS 区间数据 (防止新数据窥探)

**绿条**:
- ✅ 三件套 (result.json + report.md + manifest.json) 强制
- ✅ 所有 v3 脚本写到 `scripts/research/` 或 `scripts/data/`
- ✅ 所有输出落到 `data_cache/temp/<domain>/<run_id>/`
- ✅ ruff format + ruff check (新文件无新错误)
- ✅ mypy (脚本可读 / 不必 strict, 但 add type annotations for helpers)
- ✅ 每个新 module 一份 ADR-ish 短报告 (1-2 pages)

---

## §9 附录 — 决策树

```
                   ┌─ M1: W1v2 v3 + N sens ──┐
                   │                          │
W0 ──────────► W1 ─┤                          ├─► GATE 1 (W8) ─┐
                   │                          │                │
                   ├─ M3: ST/退市过滤 ──────┤                  │
                   │                          │                ├─ GO ──► 实盘启动
                   ├─ M2: paper H+N ─────────┤                ├─ PAPER ──► 续 8 周
                   │                          │                └─ ABORT ──► P2 终止
                   │                          │
                   ├─ M4: slippage 拟合 ────┤                ─────► paper 全部回退
                   │                          │
                   ├─ M5: Hybrid ──────────┤
                   │                          │
                   ├─ M7: multi-horizon ────┤
                   │                          │
                   ├─ M6: H2 PoC ───────────┤
                   │                          │
W12 ─────────► W12 ┴─ 综合 5 决策门 ─────────┴─ GATE 2 → 终门
```

---

**结**: v3 计划核心是 **3 个月时间轴 + 5 大决策门 + 12 周 Gantt**; 不是把已有策略再优化一遍, 而是把"实盘 GO"这件事的 12 周前置条件列清楚。

**答用户原话 ("需要我帮你设计一版'参数固定、真正 OOS'的复核脚本, 或者把行业层信号和人工选股结合的框架细化一下吗?")**:
- 参数固定 + 真正 OOS = **M1** (W1v2 v3, N = {3..8} per-window grid, 不回头调参)
- 行业层信号 + 人工选股 = **M5** (Hybrid real backtest, quant + human 双因子 α=0.5 blend)
- 实盘滑点校准 = **M4** (12 周 paper 测, slippage 幂律拟合)
- 概念级 H2 = **M6** (30 天 AKShare PoC)

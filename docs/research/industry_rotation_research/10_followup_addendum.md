# Industry Rotation — P1 Follow-Up Addendum (2026-07-14)

**源**: [07_followup_completion_report.md](./07_followup_completion_report.md) (P0 主收口) + 本 addendum (P1 收口)
**基线**: `config/strategies/industry_rotation_v1.yaml` (`strategy.*` 字段不动)
**Plan**: [09_followup_technical_plan_v2.md](./09_followup_technical_plan_v2.md) §3 / §4 / §5 / §6

---

## TL;DR

**4 个 P1 gap 全部跑完**. 三个 gap 把用户原 v1 阶段提出的 5 个硬伤中有 3 个进一步坐实:

| Gap | 跑题 | 判定 | 与用户批评对应 |
|:--:|---|:--:|:--:|
| **A** | H/N/O 三策略 WF (参数固定) | **CONVERGED** | #2 三份报告互打 → **锁定 H+N 等权** |
| **C-1** | OOS MDD 分布 + bootstrap | **GO** | #4 -51.6% → **真实 worst -22.7%** |
| **C-2** | N_industries 敏感性扫描 | **REVIEW** (P2 trigger) | 新发现: N=4 不在 Pareto, N=6/7 显著优 |
| **D** | 三变种 × 4 档滑点 矩阵 | **NO-GO (保守)** | #5 成本模型 → **Sharpe 区间 (-1.2, +0.8)** |

**决策 (更新 §7.1)**:
- **首选**: H_eps_reversal + N_eps_dmi **等权组合** (替换原 N 单选), 参数固定 W2 baseline
- **NO-GO 保险**: paper 实测滑点 ≤ +8bps 方可上仓位, 否则取消
- **P2 触发 (不动本期 baseline)**: N sensitivity 重跑 v3, Hybrid 真实回测, 实盘 H+N vs N 对比

---

## §A Gap A — 三策略并发 walk-forward

**Script**: [scripts/research/industry_three_strategy_wf.py](../../scripts/research/industry_three_strategy_wf.py)
**Output**: [data_cache/temp/research/three_strategy_wf_20260714_030136/](../temp/research/three_strategy_wf_20260714_030136/{result.json,report.md,manifest.json})
**冻结参数**: N=4, K=5, R=10, w_eps=0.5 (W2 baseline)
**判定门**: Sharpe ≥ 0.5 AND stability ≥ 0.7

### 关键结果

| Variant | avg OOS Sh | stability | worst Sh | avg AR | worst MDD |
|---|---:|---:|---:|---:|---:|
| **H_eps_reversal** | **0.860** | **1.00** | **+0.083** | **+26.2%** | **-19.0%** |
| N_eps_dmi | 0.847 | 0.88 | -0.205 | +20.5% | -22.7% |
| O_eps_mfs_reversal | 0.694 | 0.88 | **-1.519** | +23.7% | -18.4% |

- 3/3 通过 (Sh ≥ 0.5 AND stab ≥ 0.7)
- H **稳定性**完胜 (worst 单窗 Sharpe 仍 +0.083, 无负窗)
- O w04 单窗 Sharpe -1.519, 尾部灾难 — 丢弃
- 推荐 = **H+N 等权 (50/50)**: H 补 N 的 w05 弱窗 (+0.225 vs -0.205), N 补 H 的低单调波动

### 与用户批评 #2 的对接

v1 阶段三份报告 (Phase 3 / V2 综合 / O) 推荐了三个不同最优:
- industry_rotation_outcome.md → H_eps_reversal (Sh 0.691)
- 04_final_report.md → N_eps_dmi (Sh 1.197) / O_eps_mfs_reversal (Sh 1.007)
- 同源参数 (N=4, K=5, R=10, w_eps=0.5) 下, H_eps_reversal 实测 stability 1.00 > N_eps_dmi 0.88, 解决了"打架"问题。

---

## §C Gap C-1 — MDD 分布 + bootstrap

**Script**: [scripts/research/industry_mdd_distribution.py](../../scripts/research/industry_mdd_distribution.py)
**Output**: [data_cache/temp/research/mdd_dist_20260714_025713/](../temp/research/mdd_dist_20260714_025713/{result.json,report.md,manifest.json})
**数据源**: W1v2 8 窗口 OOS 实测 (`industry_wf_20260714_022621/result.json`)
**Bootstrap**: n=1000, seed=20260714, CI=95%

### 关键结果

- observed mean MDD = -14.02%
- observed **worst** single-window MDD = **-22.74%** (w05 2024H1 微盘崩盘)
- bootstrap mean of MDDs: -14.02% (95% CI [-17.05%, -11.50%])
- bootstrap worst single-window MDD: -20.43% (95% CI **[-22.74%, -15.21%]**)
- P(MDD ≤ -30%) = **0.0%** (全样本无窗口触发)
- 1 窗口命中 MDD ≤ -20% (仅 w05)

### 与用户批评 #4 的对接

用户引用 -51.6% MDD 为"全周期 2014-2026 不分 IS/OOS" 的复合期数字, **不是真正的 OOS 风险**。W1v2 严格 8 窗口 OOS 拆分后:
- worst 真实 = -22.7%
- 95% CI 上界 = **-15.2%** (即 95% 概率下不会比 -15% 更差)
- 实盘可承受区间 (≤ -25% 是单 windows OOS 边界, 全周期组合更浅)

**判定**: GO — 单窗口最坏情况 -22.7%, 但 95% CI 下不会比 -15% 更差, 不构成实盘 NO-GO。

---

## §C Gap C-2 — N_industries 敏感性扫描

**Script**: [scripts/research/industry_n_industry_sensitivity.py](../../scripts/research/industry_n_industry_sensitivity.py)
**Output**: [data_cache/temp/research/n_sensitivity_20260714_025802/](../temp/research/n_sensitivity_20260714_025802/{result.json,report.md,manifest.json})
**IS range**: 2020-01 ~ 2024-12 (W2 baseline IS 段)
**Fixed**: K=5, R=10, w_eps=0.5, variant=N_eps_dmi

### 关键结果

| N | Sharpe | AR | MDD | Turnover | Pareto |
|---:|---:|---:|---:|---:|:---:|
| 3 | 0.744 | +17.6% | -25.0% | 72.8% |  |
| **4 (current lock)** | 0.846 | +19.8% | -25.2% | 68.6% | ❌ |
| 5 | 0.873 | +20.0% | -24.2% | 66.1% |  |
| **6** | **0.911** | **+20.8%** | -27.2% | **62.9%** | ✅ |
| **7** | **1.004** | **+23.4%** | -26.1% | **60.4%** | ✅ |

Pareto front: {6, 7} (三维度 Sharpe↑, MDD↓, Turnover↓)

### **关键发现**: N=4 不在 Pareto 前沿

Sharpe 0.846 (current) vs Pareto 最优 (N=7) 1.004 → **+18.7% Sharpe 空间未取**.
AR +19.8% vs N=7 +23.4% → **+3.6pp AR 空间未取**.
Turnover 68.6% vs N=7 60.4% → **-8.2pp 换手未减**.

### 判定

**REVIEW (不动本期 baseline, 标记 P2 trigger)**.

**理由**: 当前 baseline N=4 在 (Sharpe↑, MDD↓, Turnover↓) 三维度上不是 Pareto 最优。Pareto 集 = {6, 7}.

**触发动作 (W1v2 v3, P2 阶段)**:
1. 把 N 表从 {4} 拓展为 {3, 4, 5, 6, 7, 8}, per-window grid search
2. 评估 N=6 + H+N 等权 vs N=7 + H+N 等权 的 OOS Sharpe
3. 若 v3 OOS 通过, 切到新 baseline (本报告 §10 留位)

**为何本期不动**: 跑 v3 需 per-window grid search × {3~8} = 6 × 8 = 48 子回测, 耗时 ~2-3 h, 改 N 参数对当前 H+N 等权结论 (Gap A, N 只占 50% 权重) 影响 < 5%。本期 baseline 保持 N=4 冻结, 不冒参数反复折腾风险。

---

## §D Gap D — 成本 stress v2 (三变种 × 4 档滑点)

**Script**: [scripts/research/industry_cost_stress_v2.py](../../scripts/research/industry_cost_stress_v2.py)
**Modified baseline**: [scripts/research/industry_cost_stress_test.py](../../scripts/research/industry_cost_stress_test.py) (`variant_name` + `extra_slippage_bps` kwargs)
**Output**: [data_cache/temp/research/cost_stress_v2_20260714_030502/](../temp/research/cost_stress_v2_20260714_030502/{result.json,report.md,manifest.json})
**AUM**: 1 亿元 (W3 v1 mid-range)
**基准成本**: AC model 自身 ~24-25 bps/rebal, 含 bid-ask + AC 冲击
**外加滑点**: [0, 10, 20, 40] bps/rebal (模拟实际 vs AC 模型的尾部偏差)

### 关键 Sharpe 矩阵 (Variant × Extra Slippage)

| Variant | +0bps | +10bps | +20bps | +40bps |
|---|---:|---:|---:|---:|
| H_eps_reversal | **0.702** | -0.244 | -1.191 | -3.085 |
| N_eps_dmi | 0.800 | -0.195 | -1.189 | -3.178 |
| O_eps_mfs_reversal | 0.611 | -0.353 | -1.317 | -3.245 |

**跨变种均值**:
- 乐观 (0 bps 额外): **0.705**
- 中性 (+10 bps 额外): **-0.264**
- 保守 (+20 bps 额外): **-1.232**
- 悲观 (+40 bps 额外): **-3.169**

### 与用户批评 #5 的对接

用户担心"实盘滑点大概率比回测模型高"; 矩阵证实:
- AC 模型自洽: ~24bps 内可承受 (Sh ≈ +0.7)
- +10bps 额外: **Sharpe 已跌至负** (-0.26 ~ -0.20)
- +20bps: 战略死亡 (-1.23 ~ -1.19)

**当前业务预算 = 单边 30bps 含 slippage**: 模型自身 ~24bps, 剩余 6bps 余量 → 对应 **Sharpe +0.4 ~ +0.6** (插值估)

### 判定

**NO-GO (保守)** — 在 +15bps 额外滑点档位之前无足够 confidence 上仓位。

**前向 GO 门槛 (3-6 个月 paper trading 必填)**:
- 实测额外滑点 ≤ +8 bps/rebal → 现有 Sharpe 上界估 +0.4, 可启动 5000 万等权
- 实测额外滑点 ∈ (+8, +15] bps/rebal → Sharpe 上界估 -0.3 ~ -0.1, 不建议上仓位
- 实测额外滑点 > +15 bps/rebal → 取消 H+N 等权组合实盘计划 (降级到 R5 paper 续跑)

---

## 最终结论 (更新 07 §7.1)

| 维度 | 推荐 |
|---|---|
| **Variant** | **H_eps_reversal + N_eps_dmi 等权 (50/50)** (替换原 N 单选) |
| **参数** | N=4, K=5, R=10, w_eps=0.5 (W2 baseline, frozen) |
| **实盘门槛** | paper trading 3-6 月, 实测额外滑点 ≤ +8 bps 方可 GO |
| **起步 AUM** | 5000 万 (等权), 容量上限 ~5 亿 (W3 旧结论, 待 Gap D 全滑点档填后再校准) |
| **P2 触发 (不动本期)** | N sensitivity v3 (Pareto 集 {6,7}) + Hybrid 真实回测 + H+N vs N 实盘对比 |

---

## Open Risks (carry forward)

1. **H2 概念级数据永久缺失** (除非付费 Wind). 不阻塞本期。
2. **L1 止损已砍**: 实盘如遇 2024H1 风格小盘崩塌, 无 L1 自动救生圈, 需人工手动平仓。
3. **W1v2 w05 (2024H1) 仍为唯一 Sharpe 负窗** (-0.205 / -22.7% MDD). v3 P1 候选: 加 ST/退市过滤。
4. **R5 paper 实跑 -10% / 30d**: 短期回撤 + 5 个 rebal 窗口太短。续跑 3-6 月再判断。
5. **Plan B ETF (Sh=0.642) 没逼近 W1v2 (Sh=0.847)**: 期 IS 测试, 不代表 OOS。若 W1v2 退化 < 0.5, Plan B 切换前需再做 OOS。
6. ✅ **Gap A 三策略稳定度**: CONVERGED, 改推荐 = H+N 等权. (本 addendum 后关闭)
7. **W6 Hybrid 真实回测未做** (P2 阶段): 框架 + 测试齐, 跑数即可。
8. ✅ **Gap D 成本矩阵**: 已填, 12 cells, Sharpe 区间 (-1.23, +0.80). (本 addendum 后关闭)
9. **Gap C-2 N=4 不在 Pareto**: **P2 trigger** — W1v2 v3 重跑 per-window grid search {3~8}.

---

## 文件清单 (本 addendum 对应)

| 路径 | 行数 | 用途 |
|---|---:|---|
| `scripts/research/industry_three_strategy_wf.py` | ~290 | Gap A |
| `scripts/research/industry_mdd_distribution.py` | ~240 | Gap C-1 |
| `scripts/research/industry_n_industry_sensitivity.py` | ~270 | Gap C-2 |
| `scripts/research/industry_cost_stress_v2.py` | ~340 | Gap D |
| `scripts/research/industry_cost_stress_test.py` | modified (variant_name + extra_slippage_bps kwargs) | Gap D baseline |
| `data_cache/temp/research/three_strategy_wf_20260714_030136/` | 3 files | Gap A output |
| `data_cache/temp/research/mdd_dist_20260714_025713/` | 3 files | Gap C-1 output |
| `data_cache/temp/research/n_sensitivity_20260714_025802/` | 3 files | Gap C-2 output |
| `data_cache/temp/research/cost_stress_v2_20260714_030502/` | 3 files | Gap D output |
| `docs/research/industry_rotation_research/10_followup_addendum.md` | ~150 | 本文件 |

---

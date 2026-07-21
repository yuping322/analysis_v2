# GATE 1 汇总 — 实盘前 7 大门 (2026-07-14)

**来源**: v3 主计划 §4 (5 门) + v3 addendum §2/§3/§4/§5 (扩展为 7 门)
**范围**: M1 / M3 / M6-pre / M7 / M8 / M9 在 v3 阶段的真实 OOS 证据汇总
**判定**: ⚠ **W12 之前的过渡性 GO** — 单点证据强, 组合决策有 2 个 INDETERMINATE, 暂不实盘, 走 paper trading + GATE 2 收口
**生成时间**: 2026-07-14 16:55 (Asia/Shanghai)

---

## §0 TL;DR

| Gate | 模块 | 状态 | 关键数字 | 门槛 | 触发后果 |
|---|---|---|---:|---|---|
| **G1** | M1 (rolling WF) + M8 (locked OOS) | ✅ **GO** | rolling avg Sh=0.770 / exp 0.832 / locked OOS Sh=1.918 | rolling≥0.5 & \|Δ\|<0.2 (M1) / OOS≥0.5 (M8) | 不通过 → 撤回 baseline 锁定 |
| **G2** | M4 paper slippage | ⏳ **PENDING** | paper 12 周未跑, 假设保守 | ≤+8 bps | +8~+15 → 续跑 8 周; >+15 → ABORT |
| **G3** | M5 hybrid real | ⚠ **N/A** | M9 含 hybrid α=0.5 (C) 1.152 < A 1.215 | hybrid > quant +0.15 worst window | 不通过 → hybrid 仅研究, 实盘 quant_only |
| **G4** | M3 ST 过滤 | ⚠ **INDETERMINATE** | PIT 覆盖 2026-05-08 → 2026-07-14 (≈2.5 月), 历史区间无 PIT, 脚本等同未跑 | w05 Sh≥0 + 其它 Δ≥-0.1 | 不通过 → 用其它风控层替代 |
| **G5** | 综合 G1/G2 | ⏳ **PENDING (待 M4)** | G1 ✅, G2 数据缺 | G1+G2 同时通过 → 实盘 GO | 任一 ❌ → 回 P2 |
| **G6** | M9 两层 quant+human | ❌ **REJECT** | D 1.031 < A 1.215 - 0.1, Δ -0.184 (proxy human) | D > A + 0.1 | REJECT → 退回 v3 M5 quant_only |
| **G7** | M6-pre H2 基础设施 | ⏳ **DEFER** | 决策见 `h2_infra_decision_20260714.md` | CONTINUE/DEFER/ABORT | DEFER → 排到 v3 之后, 暂不动 |

**综合判定**: G1 ✅, G7 DEFER (预期内), G6 REJECT (proxy 结论, 真 human 待填), G4 INDETERMINATE (数据基础设施缺)。
**W12 前的处置**: 走 paper trading, 不实盘; G2 (M4 slippage) + G4 (M3 PIT 历史) + G6 (真 human_picks) 收口后到 GATE 2 再定实盘 GO / NO-GO。

---

## §1 G1 详情 — M1 + M8 双轨 OOS 证据

### §1.1 M1 强化 (rolling dynamic step) — addendum §2.3

| 维度 | Expanding | Rolling | 决策门 |
|---|---:|---:|---|
| 窗口数 | 8 | 9 | — |
| avg OOS Sharpe | 0.832 | 0.770 | ≥ 0.5 (PASS) |
| median OOS Sharpe | 0.556 | 0.690 | — |
| min OOS Sharpe | -0.425 | -0.338 | — |
| max OOS Sharpe | 2.278 | 1.863 | — |
| OOS Sharpe std | 0.891 | 0.747 | — |
| avg OOS AR | +17.99% | +16.66% | — |
| avg OOS MDD | -13.46% | -13.95% | — |
| **Δ (rolling - expanding)** | — | **-0.062** | \|Δ\|<0.2 (PASS) |

**判定**: **PASS** — rolling 与 expanding 一致, 真实 OOS 合格
**Run ID**: `w1v3_rolling_20260714_165447` (24 cells/window × 17 windows, 713s)
**Variant**: `N_eps_dmi` (v3 M1 主策略)
**Param grid**: N ∈ {4,5,6,7}, K ∈ {3,5}, R=10, w_eps ∈ {0.3,0.5,0.7}

**重要观察**:
- 全 17 窗中, 3 窗 (w05, r02, r06) Sharpe < 0 (2022H1, 2024H1) — 与 v3 R3 w05 弱窗一致
- 5 窗 Sharpe > 1.5 (w03, w06, w08, r07, r09) — 2023H1, 2024H2, 2025H2 表现突出
- 0.832 超过 v3 G1 门槛 0.6, 但仍低于 P1 baseline 0.847 (Δ=-0.015) — 在不显著退化区间 (Δ ≥ -0.25)

### §1.2 M8 locked OOS — addendum §3

| Metric | IS (locked) | OOS (一次性) | Δ |
|---|---:|---:|---:|
| Sharpe | 1.978 | **1.918** | +0.060 |
| AnnRet | +0.682 | +0.633 | -4.9pp |
| MDD | -0.223 | -0.246 | -2.3pp |
| AvgTurnover | 0.673 | 0.673 | -0.0pp |
| WinRate | — | 0.541 | — |
| N days | 494 | 645 | — |

**判定**: **GO** (OOS Sh=1.918 >> 0.5 门槛, Δ=+0.060 < 0.2 退化阈值)
**Strategy**: H+N 50/50 equal weight (v3 baseline)
**IS 区间**: 2014-01 ~ 2022-12 (9 年)
**OOS 区间**: 2023-01 ~ 2026-06 (3.5 年, 从未见过)
**Locked params**: N=3, K=3, R=5, w_eps=0.3 (比 baseline N=4 K=5 R=10 w=0.5 更保守)

**G1 综合**: M1 + M8 双轨 evidence 一致 → **G1 PASS**

---

## §2 G4 详情 — M3 ST 过滤 (INDETERMINATE)

### §2.1 决策门

| 指标 | 门槛 | 实测 | 判定 |
|---|---:|---:|---|
| ST 过滤后 w05 (2024H1) Sharpe | ≥ 0.0 | — | INDETERMINATE |
| 其它窗口 Δ Sharpe | ≥ -0.1 | — | INDETERMINATE |

### §2.2 原因 (PIT 数据基础设施缺)

| 维度 | 现状 |
|---|---|
| ST PIT snapshot 数量 | **3 个** (2026-05-08 / 11 / 12) |
| ST PIT 时间覆盖 | **2026-05-08 ~ 2026-07-14** (≈ 2.5 月) |
| 历史区间 (2014-2024) PIT | **缺失** — `STFilter.st_set_for_date(date)` 在历史区间返回空集 |
| 现存 ST 数据 | `st_history.parquet` (current snapshot, 211 symbols) |
| 外部源 | 东方财富实时接口, 无 PIT |

**约束**:
- 任何 ST 过滤在 2014-2024 区间只能返回空集 (等同无过滤)
- v3 M3 的 w05 弱窗 (2024H1) 改善目标无法验证
- PIT 历史重建需 daily mirror + 跨日 cross-check, 估 4-6 周工程量

### §2.3 当前可用的部分验证

- **PIT 覆盖区 (2026-05-08 ~ 2026-07-14)**: STFilter 已 work, 211 symbols ST 标记
- **运行期风控**: live 模式下 ST 过滤已可用 (paper trading)
- **回测期风控**: 仅在 2026-05-08 之后可执行, 历史无意义

### §2.4 建议

- 短期: PIT 缺位期间, 默认把"w05 弱窗"作为已知未消解风险, 写进 SOP 强提醒 (人工周一 9:30 复核 -15% 止损)
- 中期: 立项 PIT 历史重建 (3 个月, 估 1-2 周工程) → 重建后重跑 M3 → G4 重判
- 长期: 把 daily ST/退市 mirror 加进 v3 数据计划 (与 fundamentals PIT 同级)

---

## §3 G6 详情 — M9 两层框架 (REJECT)

### §3.1 5 组对照 (full-period)

| 组 | L0 (行业) | L1 (个股) | Sharpe | AnnRet | MDD | n_days |
|:--:|---|---|---:|---:|---:|---:|
| A | quant | quant | **+1.215** | +0.408 | -0.281 | 811 |
| B | quant | human (proxy) | +1.031 | +0.243 | -0.348 | 1332 |
| C | quant | hybrid 0.5 | +1.152 | +0.308 | -0.317 | 1332 |
| **D** | **quant** | **human (proxy, n=4)** | **+1.031** | +0.243 | -0.348 | 1332 |
| E | quant | hybrid + blacklist | +1.152 | +0.308 | -0.317 | 1332 |

**判定**: **REJECT** (D 1.031 < A 1.215 - 0.1, Δ -0.184, human 引入噪声)
**Run ID**: `two_layer_20260714_085207` (77.5s)
**human_picks_v1.csv 行数**: 0 (空 placeholder, B/D/E 用 proxy)

### §3.2 Caveats

1. **A 组 n_days=811 偏短**: A 跑 2014-2026 但内部 backtest 用的不同 config 窗口, 导致可比性瑕疵
2. **B/C/D/E 用 proxy human**: yoy_eps 正向 + prod_amt_std 排序, 不等于真实人工行业研究判断
3. **真实 human_picks 数据缺**: 用户研究助理尚未填 `data_cache/calibration/human_picks_v1.csv`

### §3.3 真实人工层 待办

- 用户研究助理填 25-30 个 rebal 日 (IS 区间 2020-2021) 行业内个股排序
- 限制: 填表者**不允许看 OOS 区间 (2022 后) 表现** (addendum §5.5 红条)
- 重新跑 M9 → 真实 human 数据下 D vs A 边际
- 决策门: D > A + 0.1 (GO) / D < A - 0.1 (REJECT) / 中间 (NO-OP)

### §3.4 当前业务结论

- 行业层 quant 反转信号 (composite_3f) 单独用 (G1 baseline) 比两层叠加更稳健
- 在真实 human_picks 数据缺位 + proxy 显示 human 引入噪声的情况下, **两层框架不实盘**
- 退回到 v3 M5 (quant_only H+N 等权) 作为 W12 前的 baseline

---

## §4 G7 详情 — M6-pre H2 基础设施 (DEFER)

**决策文档**: `h2_infra_decision_20260714.md`

| 维度 | 现状 |
|---|---|
| 概念列表 | 486 (实时) |
| 概念成员 | 131,667 行, **仅 1 个 fetch_date (2026-07-03)** — PIT 缺 |
| 历史 mirror | 4 次尝试全部失败 (仅 manifest, 无 parquet) |
| 之前 H2 Sharpe 1.355 | **PIT 违规** (单日快照当历史真值), 不可信 |

**决策**: **DEFER** (P3 阶段) — 不启动 M6 PoC, 直到 PIT 历史可用
**触发条件 (CONTINUE)**: 基础设施重建 ≤ 4 周 AND H2 alpha ≥ +0.2 Sh AND 不依赖 Wind 付费
**当前状态**: alpha 不确定 (PIT 违规下 1.355 不可信), 重建成本 4-8 周, 暂不投入
**风险**: R1 (H2 概念级数据永久缺失) 标 "永久 Open Risk" 直到 CONTINUE 触发

---

## §5 G2/G3/G5 — PENDING (待 M4 paper slippage)

### §5.1 G2 (M4 paper slippage) — PENDING

| 指标 | 门槛 | 实测 | 状态 |
|---|---:|---:|---|
| paper 12 周实测额外滑点 | ≤ +8 bps/rebal | — | PENDING (paper 还没跑) |
| 保守区间 (P1 Gap D 12 cells) | (-1.23, +0.80) Sharpe 退化 | — | 量化已知 |

**当前可做**: paper trading 同步开 (假设 5000 万 AUM, 行业 + 个股 + ETF 三轨)
**触发 G2 重判**: 12 周 paper 满 → 重测 slippage

### §5.2 G3 (M5 hybrid real) — N/A (G6 REJECT 后退化)

- G6 REJECT 后, M5 hybrid 不再作为 W12 候选
- Hybrid 仅作研究对照, 实盘走 quant_only H+N 等权 (G1 baseline)
- 决策门 Δ>0.15 worst window 不再适用

### §5.3 G5 (综合 G1 + G2) — PENDING (待 M4)

- G1 ✅, G2 PENDING
- GATE 2 时点 (W12) 同时 G1 + G2 通过 → 实盘 GO
- 当前 G1 已过, G2 缺数据, 走 paper trading

---

## §6 综合决策 (W12 前)

### §6.1 业务结论

1. **W12 前不上实盘** — G2 (slippage) / G4 (ST PIT) / G6 (真 human) 三个门 INDETERMINATE/PENDING
2. **G1 已确认** — v3 baseline (H+N 等权, M1 rolling + M8 locked) 真实 OOS 合格, 业务可用
3. **H2 永久 DEFER** — 数据基础设施缺, 排到 P3 阶段
4. **两层框架退回** — v3 M5 quant_only 作为主推, M9 REJECT 后 M5 hybrid 降级为研究对照

### §6.2 上 paper trading 的最小产品

- **Strategy**: H+N 50/50 equal weight (M8 locked params: N=3, K=3, R=5, w_eps=0.3)
- **AUM**: 起步 1000 万 (而不是 G2 通过后改 5000 万)
- **Rebal**: 5d
- **Risk**: 现有 L2+L3 风控 + ST filter (live 模式, 2026-05-08 后有效)
- **Slippage 监控**: 同步 M4 paper 滑点采集, 满 12 周触发 G2
- **SOP**: 触发 -15% 人工周一 9:30 复核 (R2 SOP 已落)

### §6.3 关键待办 (GATE 2 前)

| 编号 | 任务 | 估时 | 触发 |
|---|---|---:|---|
| T1 | M4 paper trading 12 周 | 12 周 | 触发 G2 重判 |
| T2 | M3 PIT 历史重建 (daily mirror) | 4-6 周工程 | 触发 G4 重判 |
| T3 | 真实 human_picks 填 25-30 rebal 日 (IS only) | 1-2 周 | 触发 G6 重判 (真 human 数据) |
| T4 | AGENTS.md 变更历史追加 (本批次) | 0.5h | 本次 |

---

## §7 风险与 Open Items (carry forward)

| 编号 | 风险 | 状态 | 处理 |
|---|---|---|---|
| R1 | H2 概念级数据永久缺失 | Open (DEFER) | 排到 P3, 永久 Open Risk |
| R2 | L1 止损已砍 (人工手动平仓) | 已落 | paper SOP 触发 -15% 时周一 9:30 复核 |
| R3 | W1v2 w05 (2024H1) 弱窗 | P1 已确认 -22.7% MDD | M3 PIT 重建 (T2) 后重测 |
| R4 | R5 paper 实跑 -10% / 30d | 本期持续 | M2 续跑 (T1) |
| R5 | Plan B ETF 没逼近 | Plan C Sh=0.642 < W1v2 0.847 | 维持 fallback |
| R6 | Paper 实测 slippage 远超 AC 模型假设 | P1 Gap D 已量化 | T1 paper 校准 |
| R7 | Hybrid human_pick 数据窥探 | 框架 + 测试齐 | T3 严格 IS-only 隔离 |
| R8 (NEW) | P2 ST PIT 数据滞后 | R5 / 03 阶段未测 | T2 重建后消解 |
| R9 (NEW) | 双因子 (H+N) 等权 vs 动态权重 | 当前固定 50/50 | v3 跑出后评估 (post-GATE 2) |
| R10 (NEW) | M1 quick vs full 数字差异 (0.843 → 0.832) | 0.011, 几乎无影响 | 已用 full 数字 |

---

## §8 文件交付清单 (本批次新增)

| 路径 | 用途 | 模块 | 三件套 |
|---|---|---|---|
| `scripts/research/industry_w1_v3_n_sensitivity_wf.py` | M1 expanding + rolling 双向 walk-forward | M1 | ✅ |
| `scripts/research/industry_multi_horizon_ic.py` | 4 horizon IC 诊断 | M7 | ✅ |
| `scripts/research/industry_two_layer_backtest.py` | 5 组两层框架对照 | M9 | ✅ |
| `scripts/research/industry_st_filter.py` | ST 过滤验证 (PIT 缺位下 INDETERMINATE) | M3 | ⚠ 三件套空目录 (smoke-only) |
| `analysis_v2/factors/exclusion/__init__.py` | STFilter 公开接口 | M3 | — |
| `analysis_v2/factors/exclusion/st_filter.py` | STFilter 实现 | M3 | — |
| `scripts/research/_m8_daemon_launch.py` | M8 PTY 守护启动 | M8 | — |
| `scripts/research/industry_oos_locked_recheck.py` | M8 locked OOS 复核 | M8 | ✅ (上一批, 见 `oos_locked_recheck_20260714_034941/`) |
| `docs/research/industry_rotation_research/11_next_steps_technical_plan_v3.md` | v3 主计划 | 框架 | — |
| `docs/research/industry_rotation_research/12_followup_addendum_v3.md` | v3 addendum | 框架 | — |
| `docs/research/industry_rotation_research/h2_infra_decision_20260714.md` | M6-pre H2 DEFER 决策 | G7 | — |
| `docs/research/industry_rotation_research/15_gate1_decision.md` | **本汇总** | GATE 1 | — |

---

## §9 复现命令

```bash
# G1 / M1 强化 (24 cells, ~12 min)
uv run python3 scripts/research/industry_w1_v3_n_sensitivity_wf.py

# G1 / M8 locked OOS (1 次跑, ~80 min)
uv run python3 scripts/research/industry_oos_locked_recheck.py

# G4 / M3 ST 过滤 (PIT 缺位下 INDETERMINATE)
uv run python3 scripts/research/industry_st_filter.py

# G6 / M7 multi-horizon IC (~17s)
uv run python3 scripts/research/industry_multi_horizon_ic.py

# G6 / M9 两层框架 (~78s)
uv run python3 scripts/research/industry_two_layer_backtest.py
```

---

**Wall time**: 报告生成 5 min (M1 跑 713s 是最大开销)
**Memory peak**: ~4 GB (M1 / M8 加载 v2 pipeline 时)
**磁盘占用**: 3 个 result.json 各 ~10-50 KB, 总计 ~70 KB (已 gitignore)

# Beta+Alpha 后续工作清单（截至 2026-07-22）

> **状态**: 活跃 backlog | **类别**: 执行计划 | **创建**: 2026-07-22
> **上游**: `docs/design/beta_alpha_alpha_enhancement_plan_20260720.md`（总方案）
> `docs/research/w31_wide_universe_and_conditional_ic_20260721.md`（W3.1 + 条件 IC）
> `docs/research/etf_universe_width_robustness_20260722.md`（universe 宽度严谨化，本轮新进展）

---

## 0. 当前状态锚点

在严格 PIT 重建（reverse-survivorship，每月末按 `circulating_market_cap` 取 top-N）下重测后的可信数字：

| 配置 | Full Sharpe | IS (2020-23) | OOS (2024-26) | 判定 |
|---|---:|---:|---:|---|
| hs300 + vpt20（v19 baseline） | 0.833 | 0.381 | 1.513 | 参照基线 |
| hs300_zz500 + vpt20（W3.1 冠军） | 1.058 | 0.446 | 2.067 | 已落地 CLI |
| **hs300_zz500 + pv_comp（新候选）** | **1.238** | — | 1.800 | 待验证后固化 |
| cs_top30 + rev20d/equal | 0.76–0.82 | ≈0 | >2.5 | ❌ 单边行情，不上实盘 |

**本轮确立的两条硬结论**：
1. universe 宽度增益是真的（wide 在严格 PIT 下依然击败 hs300 与所有 cs_top），但**上限来自 `hs300_zz500+pv_comp` 的 1.238，不是 cs_top 的极端 Sharpe**。
2. 任何"latest snapshot 复用到历史"的 universe（concept 板块、金仓系列）都带 lookahead bias，PIT 重建后信号消失——**新 universe 一律先做 reverse-survivorship 重建再评估**。

---

## 1. 直接源于本轮进展的后续（P1，最高优先）

### N1. `pv_comp` 作为 v19 alpha 升级候选的完整验证 🟡

- **动机**：`hs300_zz500+pv_comp` full=1.238 > wide+vpt20 1.058，且 IS/OOS 均为正，是当前唯一"结构上站得住"的 alpha 升级方向。
- **待办**：
  1. 季度 rolling IC / IR 曲线，与 vpt20 逐季对比（不是只看全期均值）。
  2. alpha 衰减曲线（信号半衰期），确认 `pv_comp` 不是靠某一段行情。
  3. 用 W1.1 条件 IC 框架（`analysis-v2 eval conditional-ic --reference vpt20`）算 `pv_comp` 的行业内条件 IC + 与 vpt20 的秩相关，验证增量是否来自正交信息。
  4. 过 DSR：本轮 pv_comp 是**新策略 trial**，须记 `n_trials`（本轮实际 5 alpha × 7 universe 网格）做校正后再谈固化。
- **证伪条件**：条件 IC 不显著 / 季度 IR 不稳 / DSR 校正后 ≤ vpt20 → 保留 vpt20，pv_comp 归档。
- **产出**：pv_comp vs vpt20 对比报告 + DSR 校正 Sharpe。

### N2. `pv_comp` 从 monkey-patch 转成一等 alpha 选项 🟢（N1 通过后）

- **现状**：`eval_jincang_strict.py` 用 monkey-patch 替换 `etf_backtest._compute_vpt20` 注入 alpha，不能上生产。
- **待办**：把 alpha 信号做成 `run_beta_alpha` 的参数（如 `alpha_signal: Literal["vpt20","pv_comp",...]`），或注册成 FactorRegistry 因子；保持 vpt20 默认路径字节级不变（v19 字节锁）。
- **依赖**：N1 给出正信号。

### N3. reverse-survivorship 单元测试 🟢

- **动机**：本轮结论完全依赖 `build_mktcap_pit` 的正确性，但它目前只在一次性脚本里，无测试锁定。
- **待办**：为 `build_mktcap_pit` 写单测——锁住每月 top-N universe 的大小、锁住"避开 partial-backfill 日"的选日逻辑（`n_symbols >= 1000`）、锁住 universe 随月变化（严格逆掉幸存者偏差）。
- **产出**：`tests/` 下一个 reverse-survivorship 回归测试。

### N4. PIT 重建扩展到 cs_top800 / cs_top1000 🟡

- **动机**：验证小盘/微盘风格能否在严格 PIT 下复现 AGENTS.md 原记录的 0.0~0.8 真实数，补全 universe 宽度 vs Sharpe 的完整曲线。
- **待办**：`build_mktcap_pit` 扩 N 档到 800/1000，跑同一 5-alpha × 3-period 矩阵。
- **产出**：universe 宽度全谱（top30 → top1000 → wide → all_a）的 Sharpe 曲线。

---

## 2. 条件 IC 线未收口的后续（P1–P2）

来自 `w31_...20260721.md §7.2`，本轮未推进：

### N5. `emac_*` 信号对 vpt20 残差正交化 🟡

- **背景**：全库扫描里 `emac_5/10/12/20/26/60/120` 共 7 个 FDR 显著负 IC（n_dates=651, p=0），emac_26/60/120 与 vpt20 相关 ≤ -0.37。但 v21 已证明**直接 z-score 等权叠加会砸盘**。
- **待办**：把 emac_26/60/120 对 vpt20（或 pv_comp）回归取残差再叠加，在 wide universe 下测是否提 Sharpe。这是 v21 负面结果之后唯一还没试的复合方式。
- **证伪条件**：残差化后仍不升 → 确认 vpt20/pv_comp 是当前结构天花板，因子复合路线彻底止损。

### N6. wide universe 下重扫 conditional-IC 🟡

- **背景**：现有 1468 因子条件 IC 榜单是在 **hs300 PIT** 上算的；universe 换成 hs300_zz500 后 IC 排名可能变。
- **待办**：`analysis-v2 eval conditional-ic` 在 wide universe 的 eligible 集上重跑，做 W1.2-wide 对照，核验 top 因子排名稳定性。

### N7. alpha 层复合结构升级 🔴（探索性）

- 三个方向：(a) 成分因子间回归正交残差后再加权；(b) IC-IR 加权 + eligibility mask 适配 wide PIT（∩ wide 而非 ∩ hs300）；(c) rolling IC-IR 动态加权。仅在 N5/N6 出正信号时启动。

---

## 3. 总方案里仍未启动的工作包（P2–P3）

来自总方案 §3，标 ⛔ 未做或阻塞，多数需真实数据/基建：

| 包 | 内容 | 阻塞点 |
|---|---|---|
| **W0.2** 成本/容量敏感性 | 参数化 COMM/SLIP/STAMP + 冲击成本，跑 5 档成本 + 容量上限 | 需完整行情面板；模拟盘前必做 |
| **W2.4** 候选组合验证 | 把通过项组合成 v20/v21 候选，每个配置立即过 DSR（组合数 < 20 防过拟合） | 依赖 N1/N5 先出通过因子 |
| **W3.2** 桥接升级（ETF 实际持仓） | 用 ETF 真实成分/PCF 替代 ETF2IND L1 映射 | 已有 `eval_w32_walkforward.py`（top-K∈{3,5,8,12,20} IS/OOS）在探索，**结果尚未写成 doc**——先补一份 W3.2 结论文档 |
| **W2.3** 拥挤度过滤 | baker_wurgler / 换手分位做风险过滤层 A/B | 🔴 regime 依赖强，低优先 |
| **W4.2** 日报 + drift 监控 | cron 日更 + 与冠军配置偏离告警 + ETF 池配置化 | 需真实 cron 环境 |
| **W4.3** 模拟盘 3 月 | 接模拟盘，逐月对比实际 vs 回测 | 需账户，3 月持续过程 |

**近期可动的**：W3.2（脚本已在跑，补 doc）、W0.2（一旦有行情数据）。

---

## 4. 技术债 / 已知 bug

### N8. `511880.SH` CASH_ETF fallback KeyError（v19 latent bug）🟢

- **现象**：`run_beta_alpha` 内 fallback `pos = [(CASH_ETF, 1.0)]`（511880.SH 不在 ETF_CODES），daily P&L 阶段 `stock_close.loc[t,'511880.SH']` 触发 KeyError。alpha 大量回退现金时暴露（v21 复合、wide universe 都踩过）。
- **现状**：脚本侧塞 NaN 列规避，未动 v19 字节锁。
- **永久修复**：解 v19 字节锁时，把 fallback 改为空仓 `pos = []`（NAV 不动），或把 511880.SH 加进 ETF_CODES。**建议与 N2（alpha 参数化）同批解锁一起做**。

---

## 5. 优先级汇总

| 优先级 | 项 | 依赖 | 置信度 |
|:---:|---|---|:---:|
| **P1** | N1 pv_comp 完整验证（rolling IR + 条件 IC + DSR） | — | 🟡 |
| **P1** | N3 reverse-survivorship 单元测试 | — | 🟢 |
| P1 | N2 pv_comp 参数化上生产（+N8 一起解字节锁） | N1 | 🟢 |
| P1 | N5 emac_* 残差正交化 | — | 🟡 |
| P2 | N6 wide universe 重扫 conditional-IC | — | 🟡 |
| P2 | N4 PIT 扩 cs_top800/1000 | — | 🟡 |
| P2 | W3.2 补 walkforward 结论 doc | eval_w32_walkforward 结果 | 🟡 |
| P2 | W0.2 成本/容量敏感性 | 行情数据 | 🟢 |
| P2 | W2.4 候选组合 DSR 验证 | N1/N5 | 🟡 |
| P3 | N7 alpha 层复合结构升级 | N5/N6 | 🔴 |
| P3 | W2.3 拥挤度 / W4.2 监控 / W4.3 模拟盘 | 基建/数据 | 🟢/🔴 |

**关键路径**：N1 → (N2+N8) → W2.4 → 固化 v21；并行 N3、N5/N6。

**不做**：cs_top30+rev20d/equal 直接上实盘（IS≈0, OOS>2.5 不稳健，已证伪）。

---

## 6. 复现入口

```bash
# 本轮严谨化验证（PIT 重建 + IS/OOS + 5 alpha）
uv run python3 scripts/debug/eval_jincang_strict.py

# W3.1 wide universe（已上线 CLI）
analysis-v2 etf backtest --mode beta_alpha --universe hs300_zz500 \
    --start 2020-01-01 --end 2026-06-30 --json

# 条件 IC 全库/子集扫描
analysis-v2 eval conditional-ic --start 2020-01-01 --end 2026-06-30 --reference vpt20

# W3.2 top-K walkforward（结果待写 doc）
uv run python3 research_old_backup/w3/eval_w32_walkforward.py
```

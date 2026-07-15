# 策略层壳化升级 — 改进点总览

> 配套主方案 `strategy_shell_upgrade_tech_spec.md`（v2）。
> 本文档汇总对原方案 v1 的 7 个改进点，每个改进点有独立技术细节文件，便于逐点评审 / 逐点 commit。

## 改进点索引

| 编号 | 标题 | 细节文件 | 优先级 | 影响阶段 |
|---|---|---|:---:|---|
| I1 | 数值等价性验收方案细化（容差基线 + 持仓集合匹配） | `improvements_01_equivalence_audit.md` | P0 | M1 – M5 |
| I2 | `_runtime/weight/compose.py` 与 `ml/platform` fusion 接口契约 | `improvements_02_runtime_fusion_contract.md` | P0 | M0 – M1 |
| I3 | `conditional_factor_sets` 内存模型修正（lazy + sparse dispatch） | `improvements_03_conditional_sets_lazy.md` | P3 | M4 |
| I4 | P4 调研补做提前到 M0.5，M5 承诺推迟 | `improvements_04_p4_research_first.md` | P4 | M0.5 / M5 |
| I5 | FScoreQuality 算法等价审计作为 P0 模板 | `improvements_05_fscore_audit_template.md` | P0 | M1 |
| I6 | Shim register 与守门测试的双向对账机制 | `improvements_06_shim_register_reconcile.md` | P0 | M0 – M5 |
| I7 | `StrategyMeta` 字段扩张治理 + `conditional_factor_sets` 拆分 | `improvements_07_field_governance.md` | P0 – P3 | M0 – M4 |

## 改进点与原方案 v1 章节映射

```
v1 P0 (5字段, 5策略)   →  I1 + I2 + I5 + I6 + I7
v1 P1 (regime)         →  I1
v1 P2 (universe)       →  I1 + I7
v1 P3 (conditional)    →  I3 + I7
v1 P4 (legacy + ETF)   →  I4
v1 验证策略             →  I1
v1 风险与回退           →  I2 + I3
```

## 改进点之间的关系

```
        I4 (调研补做) ──────────────┐
                                    ▼
        I5 (F-Score 模板) ──→ I1 (等价性审计) ──→ I7 (字段治理)
                                    │                   │
                                    ▼                   ▼
        I2 (fusion 契约) ──→  P0 实施  ──→ I6 (shim 对账)
                                                        │
                                                        ▼
                                  I3 (lazy dispatch) ──→ P3
```

- I4 是元工作（产生 P4 输入），与 P0–P3 并行即可启动。
- I5 是 P0 第一个 commit 的"先导试验"，验证 I1 + I2 + I7 的流水线。
- I1 + I6 是横贯每个 P-x 阶段的守门，不绑定到具体阶段。
- I2 + I3 是局部改造（P0 / P3）的实施细节。

## 与既有改造的关系

- I2 与 `alpha_lab_platform_merge.md` 的 fusion 模块化对齐：本方案不重写 fusion，只暴露 fusion 入口供 `_runtime` 调用。
- I1 与 `evaluation_consolidation_tech_spec.md` 的 IC 评估路径一致：等价性审计用 `FactorEval` 做评估，不自造 IC 计算。
- I6 的 shim register 借鉴 `evaluation_shim_register.md` 的双向对账思路，但增加"CI 解析 markdown" 一层自动化。
- I7 字段治理的硬上限思路与 `evaluation_consolidation_tech_spec.md` 中 evaluation 接口冻结的实践一致。

## 决策摘要

| 改进点 | 主要变动 | 是否阻塞 P0 |
|---|---|---|
| I1 | 容差基线从单一 Sharpe 差改为「容差矩阵 + 持仓集合 Jaccard」 | 不阻塞，但 P0 第一个策略必须先跑通 |
| I2 | 新增 `_runtime/weight/compose.py` 接口契约章节 | 阻塞 P0 |
| I3 | `conditional_factor_sets` 内存模型从「4 份并发 panel」改为「按日 dispatch + 单 panel 转换权重」 | 不阻塞 P0/P1/P2 |
| I4 | M0.5 强制调研补做；M5 行数预算推迟到 P4 调研完成后再立 | 阻塞 P4 启动 |
| I5 | P0 第一个 commit 之前先做 FScoreQuality 算法等价审计 | 阻塞 P0 |
| I6 | 守门测试新增 markdown 解析规则 + 双向对账 | 不阻塞 P0，但 P0 commit 起就要登记 |
| I7 | 字段总数硬上限 35；`conditional_factor_sets` 拆成独立 dataclass | 不阻塞 P0，P3 启动前必须落地 |

## P0 commit 分配表（v2 定版）

> I2 / I5 / I7 各自声明的 P0 commit 编号不一致（合起来需要 9 个 slot 但 P0 仅 5 个）。
> 本表为 v2 的最终分配，**所有改进点文档以本表为准**。

| Commit | 内容 | 涉及改进点 | 验证点 |
|---|---|---|---|
| M0-c1 | `tests/strategies/_shim_register_parser.py` + 规则 5-8 + whitelist 骨架 | I6 | `pytest tests/strategies/test_strategy_shell_rules.py -v` 全绿；当前 107 个 StrategyMeta 实例无新增（仅元数据） |
| M0-c2 | `_runtime/fields.py` 骨架 + `WeightComposeSpec.parse` 单测（无生产代码） | I7 | `pytest tests/strategies/test_weight_compose_spec.py -v` 全绿 |
| P0-c1 | `WeightedCompositeStrategy._generate_via_compose` 路由 + `equal` 算子 + FScoreQuality 壳化声明 + 8 字段（`directional_weights` / `negate_factors` / `cross_section_weighting` / `standardize` / `weight_compose` / `top_k` / `rebalance_days` / `min_factors_required`）+ `lock_strategy_baseline.py` + `audit_strategy_equivalence.py`（脚本放 `scripts/`，不放 `scripts/debug/`） + 算法等价审计报告 | I1+I2+I5+I7 | 容差矩阵 `structural_iso`（IC diff < 1e-6 / Sharpe diff < 0.005 / Jaccard ≥ 0.95）通过；baseline.parquet 落 `data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet` |
| P0-c2 | `ic_weighted` 算子 + 对照 fusion IC 算法核心（独立公式实现，**非 import fusion**） | I1+I2 | 对照 fusion `ICWeightedCombiner` 单元测试 IC ≤ 1e-6 |
| P0-c3 | `ir_weighted` 算子 + 对照 fusion IR 公式 | I1+I2 | 同上 |
| P0-c4 | `rolling_ic:Nd` 算子 + `_ParamWrapper` 解析 | I1+I2 | N ∈ {20, 60, 120} 单测 |
| P0-c5 | `risk_parity` / `inverse_vol` 两个算子（无 returns 依赖） | I1+I2 | 不变性测试：单测 vol 缩放时权重反比缩放 |
| P0-c6 | CuratedCombo + F1-F4 壳化（4 个） + 每个算法的等价审计报告 | I1+I5 | `test_strategy_shell_equivalence.py` 4 项全绿 |

> **关键规则**：P0-c1 同时落地 I1 + I2 + I5 + I7 的"最小可跑"组合。后续 commit 只能加 op、加 shell、加字段，不能回头改 P0-c1 的字段集。
> P0-c1 锁定后，**禁止在 P1 之前新增 StrategyMeta 字段**（I7 字段冻结门）。

## 评审顺序建议

1. **先评 I4**（最大改动是 M5 推迟；如果反对"先调研后承诺"，本方案要重写）。
2. **再评 I2 + I5**（决定 P0 能否干净落地）。
3. **再评 I1**（容差基线的方法论问题，影响所有阶段验收）。
4. **最后评 I3 + I6 + I7**（局部实施细节，不阻塞主路径）。

---

## 文件清单

- `improvements_01_equivalence_audit.md`
- `improvements_02_runtime_fusion_contract.md`
- `improvements_03_conditional_sets_lazy.md`
- `improvements_04_p4_research_first.md`
- `improvements_05_fscore_audit_template.md`
- `improvements_06_shim_register_reconcile.md`
- `improvements_07_field_governance.md`
- `strategy_shell_upgrade_tech_spec.md` (v2，主方案)

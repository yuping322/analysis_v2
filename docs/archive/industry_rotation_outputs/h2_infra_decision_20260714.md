# H2 概念级轮动 — 基础设施决策会 (2026-07-14)

**来源**: [12_followup_addendum_v3.md §4](./12_followup_addendum_v3.md)
**触发**: addendum M6-pre — v3 M6 启动前的 30 分钟决策会
**结论**: **DEFER** (P3 阶段), PIT 历史重建优先于 H2 PoC

---

## §0 TL;DR

H2 概念级数据现状 (2026-07-14 扫描):
- 有 486 个概念 + 131,667 行 member 数据
- 但 PIT 历史 = **1 个 fetch_date (2026-07-03)** 单一快照, 无时间序列
- 之前 4 次 PIT 重建尝试 (concept_pit/_run_*) 全部失败 (仅 manifest.json, 无 parquet)
- 2026-07-13 跑出的 concept_rotation Sharpe 1.355 是 **PIT 违规** — 用单日快照当作历史真值

**决策**: DEFER, 不启动 M6 PoC, 直到 PIT 历史可用。

---

## §1 现状调查

| 数据集 | 行数 | 时间跨度 | 评估 |
|---|---:|---|---|
| `concept_list/concept_list.parquet` | 486 | 仅当前快照 | OK (元数据, 不需要历史) |
| `concept_member_bak/**/*.parquet` | 131,667 | **仅 1 个 fetch_date (2026-07-03)** | **PIT 缺失** |
| `concept_list_bak/**/*.parquet` | 486 x 4 天 | 2026-05-08 ~ 05-12 (4 天) | 不足 |
| `concept_pit/_run_20260714_023704~024002` | 0 (仅 manifest) | — | **4 次重建尝试全部失败** |

**字段**:
- concept_list: `concept_code, concept_name, stock_count, source`
- concept_member_bak: `concept_code, symbol, include_date, fetch_date` (fetch_date 只有 2026-07-03)

**结论**: 有数据, 但无历史。回测时只能用单日快照当历史真值, 这就是 PIT 违规。

---

## §2 之前 H2 Sharpe 1.355 是否可信

来源: [data_cache/temp/research/concept_rotation_20260713_103247/result.json](../../temp/research/concept_rotation_20260713_103247/result.json)

| 指标 | Industry baseline | Concept rotation |
|---|---:|---:|
| Sharpe | 0.899 | **1.355** |
| AnnRet | +21.6% | **+47.5%** |
| MDD | -29.1% | **-60.4%** |
| WinRate | 53.5% | 57.5% |

**问题**:
- 该回测用了 `concept_member_bak` 的单日快照作为 2014-2026 全周期的 ground truth
- 实际上是 "如果今天的所有概念成员关系在 2014 年也存在, 那么..." 的假设性回测
- 这是严重的 PIT 违规: 概念成员关系随时间漂移 (新概念加入, 老概念退出, 成分股变化)
- 真实 PIT 下, Sharpe 1.355 不可信, 大概率会显著衰减

**MDD -60% 也太大**, 即使 Sharpe 真有那么高, 实盘基本不可能扛住。

---

## §3 决策框架 (per addendum §4.3)

```
if 基础设施重建时间 <= 4 周 AND H2 预期 alpha >= +0.2 Sh AND 不依赖 Wind 付费:
    -> CONTINUE: 启动 M6 (PoC 30 天 + 全量 mirror)
elif H2 预期 alpha in [0.1, 0.2) AND 重建时间 <= 8 周:
    -> DEFER: 排到 v3 之后, 暂不动
else:
    -> ABORT: H2 永久降级 Open Risk, 不投入资源
```

### §3.1 现状打分

| 维度 | 评估 |
|---|---|
| 重建时间 | **> 4 周** (PIT 历史需逐日抓取 12 年, AKShare 接口限流, 估计 6-8 周) |
| H2 真实 alpha | **未知** (PIT 违规下 1.355 不可信, 估计真实 alpha 0.0~0.2 之间) |
| Wind 依赖 | 不依赖 (AKShare 可拉), 但质量差 |
| 数据源稳定性 | 弱 (AKShare 接口经常变更, 概念定义各家不同) |

### §3.2 决策

**DEFER** (符合第二档条件: 8 周内 + alpha in [0.1, 0.2) 的可能性)

**理由**:
1. 当前 H2 alpha 来源不干净 (PIT 违规), 不能作为 v3 推进依据
2. PIT 重建工程量大 (6-8 周), 占用 v3 关键路径资源
3. v3 M1/M8/M9 三个核心模块尚未跑通, H2 是 nice-to-have 不是 must-have
4. 即使 H2 真的 alpha +0.2 Sh, 也无法在 v3 12 周窗口内验证

---

## §4 后续动作 (P3 阶段)

| 时间 | 动作 |
|---|---|
| v3 完成 (W12) 后 | 启动 PIT 重建专项 (W13-W18, 6 周) |
| W13 | AKShare 接口稳定性调研 + 数据源定型 |
| W14-W16 | 逐日 PIT 历史抓取 (2014-01 ~ 当前, ~3500 个交易日) |
| W17 | 真实 PIT 下重跑 concept_rotation, 验证 alpha 是否 > 0.1 Sh |
| W18 | 决策: 接入 H2 到 v4 / 永久放弃 |

**前置条件** (满足后才启动):
- [ ] PIT 历史覆盖 >= 5 年 (2019-2024)
- [ ] H2 真实 alpha (PIT 下) >= +0.1 Sh
- [ ] MDD 控制在 <= -40% (通过风控层, 而非粗暴止损)

---

## §5 R1 更新 (per v3 §5 Open Risks)

| 原状态 | 新状态 |
|---|---|
| R1: H2 概念级数据永久缺失 (Tushare/AKShare 都只实时) | R1 (更新): H2 PIT 历史重建工程量大 (6-8 周), v3 期间 DEFER, P3 阶段专项评估 |

---

## §6 决策记录

- 决策时间: 2026-07-14
- 决策者: Codex (基于数据扫描)
- 决策依据: H2 PIT 历史仅 1 天, 之前 Sharpe 1.355 来自 PIT 违规, 不可信
- 决策结果: **DEFER** — P3 阶段专项 (W13-W18)
- 下一步: 关掉 addendum G7 决策门, 不启动 v3 M6 PoC

---

**签**: Codex 2026-07-14
**归档**: docs/research/industry_rotation_research/h2_infra_decision_20260714.md

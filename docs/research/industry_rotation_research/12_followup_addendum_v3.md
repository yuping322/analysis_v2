# Industry Rotation — v3 增量 Addendum (2026-07-14)

**源**: [11_next_steps_technical_plan_v3.md](./11_next_steps_technical_plan_v3.md) (v3 计划)
**触发**: 用户 2026-07-14 反馈"研究扎实, 但离实盘有差距" — 5 个原始硬伤里 4 个 v3 已收口, 剩 1 个 (#1 真 OOS) 与 2 个衍生需求需增量补强
**目的**: 不重写 v3, 在 v3 基础上追加 3 个新模块 (M8 / M9 / M6-pre) + 1 个强化项 (M1 加 rolling step), 让 v3 真正对齐"实盘前必修"清单

---

## §0 TL;DR — v3 增量补丁 vs v3 现状

| # | v3 现状 | 增量补丁 | 触发 |
|---|---|---|---|
| **A** | M1: per-window grid search (每窗独立 grid + 一次性 test) | **M1 强化**: 加 rolling dynamic step (e.g. 6m train / 1m test, 滚动步长 1m) | 用户 #1 "做 walk-forward 而不是单次 IS/OOS" v3 落实不到位 |
| **B** | M1: 参数范围 {3..8} 在 v3 阶段才 grid | **M8 新增**: 真正 OOS 复核 — 参数完全冻结 (IS 一次性 grid 选好) + never-seen 24m OOS 一次性 test | 用户 #1 "真正的 OOS 验证应该是'只用 IS 数据选参数, 再拿从未见过的 OOS 数据测一次'" |
| **C** | M5: 行业内部 hybrid (quant/human/α=0.5) | **M9 新增**: 两层框架 — 行业层 quant 反转信号 + 个股层 human 行业研究判断 | 用户 #5 "用行业层反转信号做行业配置辅助 + 个股层叠加人工行业研究判断" |
| **D** | M6: 30 天 AKShare PoC (直接跳到 PoC) | **M6-pre 新增**: H2 基础设施评估 (30 分钟决策 — "值得花 3 个月重建吗") | 用户 #3 "H2 数据基础设施是缺的 (BK vs .TI 零交集、无 PIT 快照)" |

**对 v3 Gantt 的影响** (W1-W12 时间轴):
- M1 强化: W1 任务量从 1 周 → 1.5 周 (加 rolling step 实现)
- **M8** (新): W3-W4 (2 周, 24m 真 OOS 一次跑, 不回头)
- **M9** (新): W5-W7 (3 周, 行业层 + 个股层 两层框架)
- **M6-pre** (新): W9 第 1-2 天 (30 分钟决策会)

---

## §1 差距诊断 (用户反馈 vs v3 现状)

### §1.1 用户反馈原文索引

| 用户原话 | 编号 | v3 处理 | 差距 |
|---|:--:|---|---|
| "最关键问题: OOS 不是真正的 OOS, 存在数据窥探" | #1 | M1 per-window grid | **有** — 见 §3 |
| "三份报告互相打架" | #2 | §1.1 已关闭 (H+N 等权锁定) | **无** (P1 已收口) |
| "H2 完全没验证, 数据基础设施是缺的" | #3 | M6 30 天 PoC | **有** — 见 §4 |
| "回撤和样本量问题 (MDD -51.6%, 31 行业 bottom-4)" | #4 | M3 ST 过滤 + Gap C-1 已反驳 | **无** (已关闭) |
| "成本模型偏理想化" | #5 | M4 paper slippage 12 周 | **无** (Gap D 量化 + M4 实测) |
| "做 walk-forward 而不是单次 IS/OOS 分割" | #1.5 | §1.3 说"现有 per-window 已接近" | **有** — 见 §2 |
| "行业层反转信号做行业配置辅助 + 个股层叠加人工行业研究判断" | #6 (新) | M5 行业内部 hybrid | **有** — 见 §5 |

---

## §2 M1 强化 — 加 rolling dynamic step

### §2.1 现状
v3 M1 描述: "把 N 从 {4} 拓展为 {3, 4, 5, 6, 7, 8}, per-window 拟合各窗最优, 一次性 OOS 验证, 不回头调参"
实质: **expanding window + 每窗独立 grid** (train 起点固定, 每窗独立选参数 + 一次性 test)

### §2.2 用户诉求
"做 walk-forward 而不是单次 IS/OOS 分割" — 现有 per-window 是 expanding window (起点固定), 不是 rolling dynamic step

### §2.3 增量补丁
在 M1 主脚本 `industry_w1_v3_n_sensitivity_wf.py` 加 **rolling step = 6m** 参数:

```
现有: expanding window
  train 起点固定 2020-01, 每窗独立 grid + 一次性 test

增量: rolling window (固定 train 长度 18m, step 6m)
  window 1: train [2018-07, 2019-12] -> test [2020-01, 2020-06]
  window 2: train [2019-01, 2020-06] -> test [2020-07, 2020-12]
  ...
  window N: train [2024-01, 2025-06] -> test [2025-07, 2026-06]
```

**输出对比**:
- `result.json` 加 `expanding_oos_sharpe` + `rolling_oos_sharpe` 两个字段
- 报告 §7.4 加 rolling vs expanding 对比表

**决策门** (新增子门):
- PASS: rolling OOS avg Sharpe >= 0.5 + 与 expanding 偏差 < +-0.2
- REVIEW: rolling 与 expanding 偏差 in [+-0.2, +-0.5]
- FAIL: rolling OOS avg Sharpe < 0.4 或偏差 > +-0.5

**时间预算**: +0.5 周 (W1 后半段)

---

## §3 M8 (新增) — 24 个月真正 OOS 复核

### §3.1 触发
用户 #1: "真正的 OOS 验证应该是'只用 IS 数据选参数, 再拿从未见过的 OOS 数据测一次'"
与 v3 M1 区别: v3 M1 是 "per-window grid search" (每窗选最优参数), 仍有窥探嫌疑; **M8 是 "全 IS 一次性 grid -> 整 OOS 一次性 test"**, 最严格级

### §3.2 方案设计
```
数据切分 (一次性, 不可调整):
  IS:  2014-01 ~ 2022-12 (9 年) — 用于 grid search
  OOS: 2023-01 ~ 2026-06 (3.5 年) — 用于一次性 test, 期间不回头

Step 1 (IS): 在 IS 区间对 (N, K, R, w_eps) 做 4 维 grid search:
  N in {3, 4, 5, 6, 7, 8}
  K in {3, 5, 7}
  R in {5, 10, 15}
  w_eps in {0.3, 0.5, 0.7}
  共 6 x 3 x 3 x 3 = 162 cell

Step 2 (锁定): 取 IS 上 Pareto 最优 (Sharpe+, MDD-, Turnover-) 单一组参数 (best IS params), 锁定。

Step 3 (OOS 一次性): 用 locked params 跑 2023-01 ~ 2026-06 一次性 backtest, 报告:
  - OOS Sharpe, AR, MDD, Turnover
  - Worst single-window (quarterly / half-year split)
  - 换手分布
  - 与 IS Sharpe 偏差

Step 4 (vs v3 M1 对照):
  - v3 M1 OOS avg (rolling step) vs M8 OOS (一次性 locked) — 看 locked 的退化程度
  - 若 locked OOS Sh >= 0.5: PASS
  - 若 locked OOS Sh in [0.3, 0.5): REVIEW — 需要评估 v3 M1 per-window 是否过度拟合
  - 若 locked OOS Sh < 0.3: FAIL — H+N 等权真实 OOS 弱, 重新设计策略
```

### §3.3 实施
**脚本**: `scripts/research/industry_oos_locked_recheck.py` (新, 独立脚本, 不复用 v3 M1)

**与 v3 M1 的隔离**:
- 独立 run_id, 独立三件套输出 (`data_cache/temp/research/oos_locked_recheck_<run_id>/`)
- **不允许在跑 OOS 时调参数** (脚本层面 hard-code best IS params, 不读 YAML)
- 结果与 v3 M1 并列展示, 不混合

**数据准备**:
- 复用 01 / 03 现成数据, 不需要新数据源
- IS cutoff = 2022-12-31 (硬切, 不允许跨切)

**输出** (result.json 结构):
```json
{
  "is_period": "2014-01 ~ 2022-12",
  "oos_period": "2023-01 ~ 2026-06",
  "best_is_params": {"N": 7, "K": 5, "R": 10, "w_eps": 0.5},
  "best_is_sharpe": 1.10,
  "oos_locked_sharpe": 0.65,
  "oos_locked_ar": 0.18,
  "oos_locked_mdd": -0.20,
  "oos_locked_turnover": 0.62,
  "is_to_oos_drop": -0.45,
  "decision": "GO"
}
```

### §3.4 决策门
| 门槛 | 判定 | 后果 |
|---|---|---|
| OOS locked Sharpe >= 0.5 | GO | v3 计划继续推进 |
| OOS locked Sharpe in [0.3, 0.5) | REVIEW | 评估 v3 M1 per-window 是否过度拟合; 若偏差 < 0.2 仍可推进, 否则回 P2 |
| OOS locked Sharpe < 0.3 | FAIL | 整个 v3 计划重做 (H+N 等权 OOS 真实弱) |

### §3.5 时间预算
- IS grid (162 cells): ~30 min (并行)
- OOS locked (1 cell): ~5 min
- 报告: 1 天
- **总计: W3-W4 (2 周)**, 排在 M1 之后

### §3.6 红条
- OOS locked 跑出来 Sharpe 偏低时, **不允许回头补 IS 数据或调参数范围**
- 不允许把 M8 OOS 结果写回 v3 M1 报告 (防新一轮窥探)
- M8 报告与 v3 M1 报告独立存档

---

## §4 M6-pre (新增) — H2 基础设施评估

### §4.1 触发
用户 #3: "H2 概念级轮动完全没验证, 数据基础设施 是缺的 (概念代码 BK vs .TI 零交集、无 PIT 快照)"
v3 M6 现状: 直接 30 天 AKShare PoC, **没有先评估"基础设施是否值得建"**

### §4.2 方案设计
30 分钟决策会, 在 M6 PoC 启动前必跑:

| 维度 | 现状 | 重建成本 (估) | 决策 |
|---|---|---|---|
| **数据源** | AKShare `stock_board_concept_cons_em` (实时, 无 PIT) | Wind 概念级 PIT ~10 万/年 OR 自建 daily mirror + Tushare `concept` 接口 | ? |
| **代码体系** | 东方财富 BK vs 同花顺 .TI 零交集 | 数据清洗 + 跨源对齐 ~2 周 | ? |
| **PIT 快照** | 完全缺失 (只有当日) | 历史 mirror + 当日 PIT 重建 ~4 周 | ? |
| **策略预期 alpha** | H2 捕捉"液冷/存储/CPO 这类细分主题" | 估 +0.2~0.4 Sharpe/年 (类比 L1 反转) | ? |
| **替代方案** | 已有 L1 行业反转 + L3 个股反转 | L1 已 +0.847 Sh, L3 个股 H+N 已 +0.847 Sh | ? |

### §4.3 决策框架
```
if 基础设施重建时间 <= 4 周 AND H2 预期 alpha >= +0.2 Sh AND 不依赖 Wind 付费:
    -> CONTINUE: 启动 M6 (PoC 30 天 + 全量 mirror)
elif H2 预期 alpha in [0.1, 0.2) AND 重建时间 <= 8 周:
    -> DEFER: 排到 v3 之后, 暂不动
else:
    -> ABORT: H2 永久降级 Open Risk, 不投入资源
```

### §4.4 时间预算
- 30 分钟决策会 (W9 第 1-2 天)
- 决策记录 -> `docs/research/industry_rotation_research/h2_infra_decision_<date>.md`
- 若 CONTINUE: 沿用 v3 M6 30 天 PoC
- 若 ABORT: 关闭 R1, 标 "永久 Open Risk"

### §4.5 收益
避免在基础设施不可行的情况下投入 4-8 周做 PoC; 也避免因 H2 不可做而漏掉其它更优方向 (如 ETF 主题轮动)。

---

## §5 M9 (新增) — 两层框架 (行业层 quant + 个股层 human)

### §5.1 触发
用户 #6 (新): "用行业层反转信号做行业配置辅助 + 个股层叠加人工行业研究判断"
与 v3 M5 区别:
- v3 M5 = **同一层 (个股层) 内的混合**: quant_only / human_only / hybrid alpha=0.5
- M9 = **跨层叠加 (两层架构)**: 行业层 quant 反转 -> 行业配置 + 个股层 human 行业研究 -> 个股筛选

### §5.2 方案设计
```
+-----------------------------------------+
| L0: Industry Layer (quant-only)        |
|   输入: composite_3f 行业反转信号       |
|   输出: top-4 行业 / bottom-4 行业      |
|   决策: 纯量化, 不允许人工调整          |
+-----------------------------------------+
                | 行业配权
                v
+-----------------------------------------+
| L1: Stock Layer (quant + human)         |
|   输入: 行业内个股 (quant rank)          |
|         + 人工行业研究判断 (human rank)  |
|   输出: 行业内 top-N 个股                |
|   决策: 50/50 混合 OR 行业特异性权重    |
+-----------------------------------------+
                | 个股权重
                v
+-----------------------------------------+
| L2: Risk / Execution (现有 W6 Hybrid)   |
+-----------------------------------------+
```

### §5.3 实施
**脚本**: `scripts/research/industry_two_layer_backtest.py` (新)

**数据**:
- L0: 复用 W1v2 baseline (`composite_3f` + `industry_rotation_v1.yaml`)
- L1: 用户研究助理填 `data_cache/calibration/human_picks_v1.csv` (v3 M5 已有), 但**只填 L1 部分** (行业内个股排序), 不填 L0

**对照设计** (5 组):
| 组 | L0 (行业) | L1 (个股) | 备注 |
|---|---|---|---|
| A | quant_only | quant_only | v3 M5 baseline |
| B | quant_only | human_only (人工填) | 验证人工相对 quant 的边际 |
| C | quant_only | hybrid (alpha=0.5) | v3 M5 hybrid |
| **D (新)** | **quant_only (top-4 行业)** | **human_only (行业内人工)** | 两层框架 — 行业 quant + 个股 human |
| E | quant_only | quant + human + 行业黑名单 (e.g. 政策打压行业) | 行业研究助理的二级输入 |

### §5.4 决策门
| 门槛 | 判定 | 后果 |
|---|---|---|
| D 组 OOS Sharpe > A 组 +0.1 | GO | 两层框架作为主推方案 |
| D 组 Sharpe in [A - 0.1, A + 0.1] | NO-OP | 两层框架作为研究, 不上实盘 |
| D 组 Sharpe < A 组 - 0.1 | REJECT | human 引入噪声, 退回 v3 M5 quant_only |

### §5.5 风险与缓解
| 风险 | 缓解 |
|---|---|
| human_pick 数据窥探 (人工看过 OOS 表现) | **human 填表者只拿 IS 区间 (2020-2021) 数据 + 公开新闻, 不允许看 2022 后表现** |
| human_pick 一致性差 (不同人不同选择) | 同一组人持续填 25-30 个 rebal 日, 双周 review 一致性 |
| human_pick 时滞 (研究助理跟不上 rebal 节奏) | 评估月频 vs rebal 频 (10d) 的匹配度, 若不匹配则降频到月频 |

### §5.6 时间预算
3 周 (W5-W7), 与 v3 M5 (1 周) 并行:
- W5: 框架搭建 + 5 组 baseline 跑通
- W6: D 组 (human_only L1) 人工填表期 (用户研究助理填 25-30 个 rebal 日)
- W7: 对照 + 决策门

---

## §6 v3 增量后的 Gantt (W1-W12)

```
Week     1   2   3   4   5   6   7   8   9   10  11  12
M1 强化  XX  XX                              (per-window + rolling step)
M3         XX  XX                            (ST/退市 PIT, 并行)
M2           --  --  --  --  --  --  --  --  (paper trading 持续)
M4              XX  --  --  XX              (slippage 拟合)
M8 (新)         XX  XX                       (24m 真 OOS 一次性, 不回头)
M5                  XX  XX                    (Hybrid 3-mode, v3 原 M5)
M9 (新)             XX  XX  XX                (两层框架 5 组对比)
M7                       XX  XX               (multi-horizon IC)
M6-pre (新)                  ::              (H2 决策会, W9 第 1-2 天)
M6 (v3)                      XX  XX           (H2 PoC, 若 CONTINUE)
--- GATE 1: W8  ---          --- GATE 2: W12 ---
```

**关键路径**: M1 强化 -> M8 (W4 完成) -> M9 (W7 完成) -> GATE 1 (W8) -> M6-pre 决策 (W9) -> GATE 2 (W12)

---

## §7 v3 + 增量决策门汇总 (8 大门)

| Gate | 模块 | 新/旧 | 门槛 | 触发后果 |
|---|---|:--:|---|---|
| **G1** | M1 强化 (rolling step) | 强化 | rolling OOS Sh >= 0.5 + 与 expanding 偏差 < +-0.2 | 不通过 -> M8 真 OOS 复核必要性上升 |
| **G2** | M8 真 OOS 复核 | **新** | locked OOS Sh >= 0.5 | < 0.3 -> 整个 v3 重做; [0.3, 0.5) -> 回 P2 评估 |
| **G3** | M4 slippage | v3 | paper 实测 <= +8 bps | +8~+15 -> 续 8 周; > +15 -> ABORT |
| **G4** | M5 Hybrid | v3 | Hybrid 实测 > quant_only x 1.0+ | 不通过 -> Hybrid 仅研究 |
| **G5** | M9 两层框架 | **新** | D 组 Sharpe > A 组 +0.1 | 不通过 -> 退回 v3 M5 quant_only |
| **G6** | M3 ST 过滤 | v3 | ST 后 w05 Sh >= 0.0 + 其它窗 delta >= -0.1 | 不通过 -> 用其它风控 |
| **G7** | M6-pre H2 决策 | **新** | 决策 CONTINUE/DEFER/ABORT | ABORT -> R1 永久关闭 |
| **G8** | 综合 G1-G7 | 综合 | W12 全过 -> 实盘 GO | 任一 FAIL -> 撤回 baseline |

---

## §8 红条 (与 v3 §8 互补)

继承 v3 §8 红条, 增量补:
- **M8 OOS 跑完前不允许调整参数范围 / 数据范围 / 决策门门槛**
- **M9 human 填表者不允许看 OOS 区间 (2022 后) 任何 backtest 结果**
- **M6-pre 决策会前不允许启动 M6 PoC** (防止"先斩后奏")
- **M1 强化必须输出 rolling vs expanding 双视图** (不允许只报 expanding)
- **M8 三件套必须独立 run_id, 不与 M1 混合**

---

## §9 文件交付清单 (增量)

| 路径 | 用途 | 模块 |
|---|---|---|
| `scripts/research/industry_w1_v3_n_sensitivity_wf.py` (modified) | 加 rolling step 参数 | M1 强化 |
| `scripts/research/industry_oos_locked_recheck.py` (新) | 24m 真 OOS 一次性复核 | M8 |
| `scripts/research/industry_two_layer_backtest.py` (新) | 两层框架 5 组对比 | M9 |
| `docs/research/industry_rotation_research/h2_infra_decision_<date>.md` (新, 决策后) | M6-pre 决策记录 | M6-pre |
| `data_cache/temp/research/oos_locked_recheck_<run_id>/` | M8 三件套 | M8 |
| `data_cache/temp/research/two_layer_<run_id>/` | M9 三件套 | M9 |
| `docs/research/industry_rotation_research/16_oos_locked_report.md` (新) | M8 报告 | M8 |
| `docs/research/industry_rotation_research/17_two_layer_report.md` (新) | M9 报告 | M9 |

---

## §10 总结 — v3 + 增量 = "实盘前必修" 全清单

**v3 已覆盖**: M1 (基础) / M2 (paper) / M3 (ST) / M4 (slippage) / M5 (hybrid) / M6 (H2 PoC) / M7 (multi-horizon)

**本 addendum 增量**: M1 强化 (rolling step) + M8 (真 OOS) + M9 (两层框架) + M6-pre (H2 决策会)

**实盘前必修 8 大门** (新增后):
1. M1 强化 rolling step -> G1
2. M8 真 OOS 一次性 -> G2
3. M4 paper slippage -> G3
4. M5 hybrid 3-mode -> G4
5. M9 两层框架 -> G5
6. M3 ST 过滤 -> G6
7. M6-pre H2 决策 -> G7
8. 综合 GATE 2 -> G8

**W12 双通过 (G1 + G2 + G3 + G5 + G7)** -> 实盘 GO (5000 万等权起步)。

**任意一个 FAIL** -> 撤回 baseline 锁定, 回到 P2 阶段重做。

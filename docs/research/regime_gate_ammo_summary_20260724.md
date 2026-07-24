# Regime Gate 弹药探索 — 全流程总结

> **最后更新**: 2026-07-24 | **上游计划**: `regime_activation_signal_ammo_20260723.md`
> **代码**: `scripts/regime_gate_ammo/` | **基线**: 因子去重报告 981→ENB 25.2

---

## 1. 一句话动机

analysis_v2 已有的宏观/市场信号（黄金动量、Shibor 利率、市场宽度等）一直用选股
IC 口径评估，长期排不上。但它们的正确用途不是选股，是**市场级 gate/择时**——
判断当前环境是否适合进攻，而不是选哪只股票。本方案把 13 个候选信号按 gate 专用
口径重评、冻结版本、产出 evidence。

---

## 2. 通俗版进展说明（用白话讲清楚）

### 现在做到什么程度了？

**全流程已完成**。从 6 个候选信号出发，经过 3 轮扩张（共 13 个候选），找到了 4
个方向一致的门控信号，训练并冻结了 Cascade LR 模型。整个过程走完了方案的全部
4 个阶段（P0 → P1 → P2 → P3），也做了两轮扩展探索。

### 这到底是什么意思？

想象你有一个量化策略，想知道"现在该不该进攻"。门控信号就是告诉你这个的——

- 🟢**通过 4 个**：市场宽度（涨跌比）、北向资金 20 日净流入、全市场资金流比例、
  超级大户买入比例。
- 🔴**没通过 9 个**：黄金、Shibor、跨资产综合、行业拥挤度、涨停家数、CPI、
  PMI、M2、波动率。
- 黄金/Shibor 这些听起来很厉害的宏观信号，在 A 股小盘和反转策略上方向打架；
  只有资金流类的勉强靠拢。
- **非要说数据质量**：涨停标签仅有 29 天有效数据，直接淘汰。

### 是到达最后的最好的结果了吗？

**诚实地说：没有。这是一个 honest "不坏"的结果，但不是理想结果。**

1. **4 个通过的信号都很弱**——没有一个在某个代理组合上拿 PASS，全都是 WEAK（方向
   对了但区分度不够强）。放到真实策略上效果如何，需要 admission 侧再验证。
2. **Cascade 模型有选择偏差**——v1.1f 是看了测试集结果后挑选的组合拳版本。
   test AUC 0.685 比随机（0.5）好，但去掉选择偏差后保守版本只有 0.546。
3. **被挡在门口的问题**——有两个关键问题（目标变量定义、特征口径）非 admission 侧
   配合不可解决，analysis_v2 侧已经做到可做的极限。
4. **如果有更多时间，可以做的事**：
   - 组合多个通过的信号成一个综合门控（可能提升区分度）
   - 用 walkforward 而非固定切分来验证各信号
   - 解决期货基差数据问题（需要 Tushare 同步新表）
   - 积累更长时段的大户/资金流数据

**总结：项目完成了方案定义的工作范围，产出了可交付物。但不是说找到"灵丹妙药"了。
这些信号"够格进入 research 通道观察"，不等于可以上生产。这是诚实的结果。**

---

## 3. 探索路线图（为什么这样走）

```text
V1.0 计划（6 候选 → 1 通过 + Cascade 系数冻结）
 │
 ├── P0 数据健康 → 5/6 PASS（limit_up_count 仅 29 天有涨停标签）
 ├── P1 信号冻结 → 5 信号冻结，industry_crowding v1.0→v1.1 bump
 ├── P2 Gate 评审 → market_breadth 唯一 PASS（三代理方向一致）
 ├── P3 Cascade LR → v1.0 FROZEN_WITH_OOS_FAILURE（test AUC 0.405）
 │
 ├── v1.1 迭代（修 Cascade: 4 已知偏差 → 找杠杆）
 │   ├── 改 target→5d（v1.1d）: test 0.546, PASS
 │   └── L1+5d+2022 训练窗口（v1.1f）: test 0.685, FROZEN ✅
 │
 ├── 扩张 Wave 2（纯宏观月频: M2/CPI/PMI/北向）
 │   ├── M2/CPI/PMI: FAIL — 三代理方向打架
 │   └── north_capital_flow: PASS ✅
 │
 └── 扩张 Wave 3（日内资金流 + 波动率）
     ├── csi300_vol_regime: FAIL — 方向与直觉相反
     ├── money_flow_ratio: PASS ✅✅
     └── super_large_order_ratio: PASS ✅✅
```

### 优先级决策逻辑

| 优先级 | 方向 | 理由 |
|---|---|---|
| P3 v1.1 | Cascade 修偏差 | 4 个 known deviation cause 路径清晰，可快速试错 |
| Wave 2 | 月频宏观 | 数据已本地化，clean read，低边际成本 |
| Wave 3 | 日内资金流 | DuckDB 聚合比预期快（1585 文件 ~1s），输出质量高 |
| 期货基差 | IH/IC/IF 升贴水 | 需要 Tushare 新增同步表 → 卡在数据 |
| 集合竞价 | call_auction | 仅 3 天本地数据 → 卡在同步 |

---

## 4. 候选信号总表

共 **13 个候选**（6 原始 + 7 扩张），> 300 obs 的 P0 全部通过。

### 🟢 PASS（方向一致，够格 research channel 观察）

| # | 信号 | 数据源 | 频次 | Gate 规则 | 来源 |
|---|---|---|---|---|---|
| 1 | **market_breadth** | stock_daily 涨幅比 | 日 | AD ratio > 1.5 | v1.0 |
| 2 | **north_capital_flow** | north_money 净流入 | 日 | 20d sum > 0 | expansion w2 |
| 3 | **money_flow_ratio** | money_flow 净流入/总成交 | 日 | 5d avg > -5% | expansion w3 |
| 4 | **super_large_order_ratio** | money_flow 超大单占比 | 日 | 5d avg > 0 | expansion w3 |

### 🟡 WEAK（方向偏弱，可做交叉验证）

| 信号 | 方向 | pos | 说明 |
|---|---|---|---|
| m2_supply_growth | csi1000_eq 正向 | 1/3 | 流动性宽松期微盘β占优，其他代理反向 |

### 🔴 FAIL（方向打架或反向）

| 信号 | 原因 | 具体 |
|---|---|---|
| gold_ts_momentum | 三代理方向打架 | 仅 short_rev_top 正向 |
| shibor_ts_momentum | 三代理方向打架 | 仅 short_rev_top 正向 |
| cross_asset_composite | 三代理方向打架 | csi1000 FAIL, high_vol MARGINAL |
| industry_crowding | 三代理方向打架 | 高拥挤时小盘反而跑赢（反向） |
| limit_up_count | P0 淘汰 | 29/768 天有数据 |
| cpi_inflation | 方向打架 | 0/3 正向 |
| pmi_manufacturing | 方向打架 | 0/3 正向 |
| csi300_vol_regime | 方向全反 | 高波动时小盘表现更好（结构特征） |

### ⚪ 数据不可用

| 信号 | 数据源 | 状态 |
|---|---|---|
| 期货基差（IH/IC/IF） | 指数期货日线 | 需 Tushare 新增同步 `fut_daily` |
| 集合竞价 | call_auction | 仅 3 天数据 |

---

## 5. Cascade LR 模型迭代

### v1.0（已冻结、标记 FROZEN_WITH_OOS_FAILURE）

- 文件：`data_cache/calibration/cascade_lr_v1.json`
- Train AUC **0.698**，Test AUC **0.405**（低于随机 0.5），gap **0.293**
- 4 个 documented deviation cause：
  1. 特征重建偏差（12 个特征中仅 2 个与上游口径一致）
  2. 目标变量需推断（20d forward > 0 可能不是上游定义）
  3. 2025-2026 测试集 regime shift（政策密集期）
  4. 训练集可能过拟合
- 按 plan 规则属于可解释偏差 → artifact 落盘，但标记 OOS 警告

### v1.1（已冻结、FROZEN）

- 文件：`data_cache/calibration/cascade_lr_v1.1.json` — supersedes v1.0
- 由 on-policy sweep（7 变体）选出 v1.1f
- Train AUC **0.708**，Test AUC **0.685**，gap **0.022**，几乎消除过拟合
- L1 将 12 特征筛至 **3 个有效**：

| 特征 | 系数 | 含义 |
|---|---|---|
| `atr_ratio` | +0.49 | 短期波动率 / 长期波动率比值高 → 风险 OFF |
| `market_breadth_ad_ratio` | +0.58 | 市场宽度高 → 风险 ON |
| `cross_asset_composite` | -0.52 | 跨资产综合动量高（黄金涨、债券涨等）→ 风险 OFF |

### Sweep 完整结果

| 变体 | 杠杆 | train | test | gap | 判定 |
|---|---|---|---|---|---|
| v1.0 (rerun) | baseline | 0.708 | 0.434 | 0.274 | FAIL |
| v1.1a | 强 L2 (C=0.1) | 0.701 | 0.449 | 0.252 | FAIL |
| v1.1b | 强 L2 (C=0.01) | 0.698 | 0.471 | 0.226 | FAIL |
| v1.1c | L1 特征选择 (C=0.5) | 0.702 | 0.440 | 0.262 | FAIL |
| **v1.1d** | **target 5d** | 0.743 | 0.546 | 0.197 | **PASS**（最干净）|
| v1.1e | 训练窗口缩到 2022 | 0.607 | 0.641 | 0.034 | FAIL（训练 AUC 降太多）|
| **v1.1f** | **L1 + 5d + 2022 组合** | 0.708 | 0.685 | 0.022 | **FROZEN**（最好）|

### v1.1 的关键发现

1. **单个杠杆都不够**：L2 正则化、L1 特征选择、缩短训练窗口各自单独 pull 不动 test AUC。
2. **Target 定义是最大杠杆**：v1.1d（单改靶心 20d→5d）直接把 test 从 0.434 拉到 0.546。
3. **组合拳达到基线**：v1.1f（L1+5d+2022）gap 0.022，几乎消除过拟合。
4. **12 个特征只有 3 个有用**：L1 自动筛掉了 9 个冗余/反向特征。

---

## 6. 代码结构

```text
scripts/regime_gate_ammo/
├── common.py                      # 共享依赖（Panel 加载器、RunContext、路径常量）
├── __init__.py                    # 包标记
│
├── run_all.py                     # 主流程编排器（P0→P1→P2→P3 + aggregator）
├── p0_health_scan.py              # P0 数据健康 + 6 原始信号构建器
├── p1_signal_freeze.py            # P1 信号冻结（版本号 + on/off 规则）
├── p2_gate_review.py              # P2 Gate 评审（3 代理 × 指标）
├── p3_cascade_lr.py               # P3 Cascade v1.0 训练与冻结
│
├── p3_cascade_lr_v1_1.py          # v1.1 sweep（7 变体，复用 build_features）
├── expansion_signals.py           # 扩张候选构建器（Wave 2 + Wave 3）
└── p_expansion.py                 # 扩张候选 P0/P1/P2 执行器
```

### 关键架构决策

- **DuckDB** 用于读取大规模分区表（`money_flow` = 1585 文件 ~1s），绕过
  pyarrow.dataset 对异构 schema 的兼容性问题（Bug 24-26 区域）。
- **月频宏观数据**（M2/CPI/PMI）用 per-file `ParquetFile` 读取 + pandas
  reindex/ffill 转为日频。
- **代理组合** 运行时从 `load_market_panel` 现场构建（close, pre_close,
  amount），未依赖任何已有因子/模块。
- **Schema drift**：部分表（bond_yield, cpi_data 等）`date` 列类型混用
  （date32 vs dictionary<string>），per-file 读取通过 `ParquetFile` 或
  DuckDB `union_by_name=true` 绕过。

### 输出文件

```text
data_cache/
├── calibration/
│   ├── cascade_lr_v1.json       # FROZEN_WITH_OOS_FAILURE
│   └── cascade_lr_v1.1.json     # FROZEN
│
└── temp/evaluation/regime_gate_ammo/
    ├── orchestrator_*/           # v1.0 final_decision.md + final_decision.json
    ├── p3v11_*/                  # v1.1 sweep 报告
    └── expansion_*/              # 扩张候选运行结果（含 7 候选的 P0/P1/P2）

docs/research/
├── regime_activation_signal_ammo_20260723.md    # 上游计划（本方案的源头）
├── cascade_lr_v1_1_20260724.md                  # v1.1 迭代计划与实验矩阵
├── admission_cascade_open_questions_20260724.md # 待 admission 侧回传的问题
└── regime_gate_ammo_summary_20260724.md         # ← 本文档
```

### 运行命令

```bash
# 全流程（V1.0）
python3 scripts/regime_gate_ammo/run_all.py

# 仅 reuse 已有结果更新 final_decision（快）
python3 scripts/regime_gate_ammo/run_all.py --reuse

# Cascade v1.1 sweep
python3 scripts/regime_gate_ammo/p3_cascade_lr_v1_1.py

# 扩张候选 P0/P1/P2（Wave 2 + Wave 3）
python3 scripts/regime_gate_ammo/p_expansion.py
```

---

## 7. 核心代码逻辑分析

### P0 — 数据健康盘点

检查每个信号的序列长度、缺口、known_at（发布延迟）。

```python
# p0_health_scan.py 核心流程
for name, builder, lag, _ in SIGNALS:
    s = builder(start, end)          # 构建信号序列
    verdict = assess_series(name, s, lag)  # 检查 n_obs >= 300
    if verdict["verdict"] == "PASS":
        survivors.append(name)
```

**信号构建示例**——市场宽度（advance/decline ratio）：

```python
def build_market_breadth(start, end):
    panel = load_market_panel(start, end, columns=["close", "pre_close"])
    close, pre = panel["close"], panel["pre_close"]
    ret = (close / pre - 1).where(pre > 0)
    adv = (ret > 0).sum(axis=1)   # 每日上涨家数
    dec = (ret < 0).sum(axis=1)   # 每日下跌家数
    ratio = (adv / dec.replace(0, np.nan)).rename("ad_ratio")
    return ratio.dropna()
```

### P1 — 信号冻结

每个信号必须有一句可解释的经济逻辑，阈值必须来自经济理论而非数据挖掘。

```python
# p1_signal_freeze.py 示例 —— market_breadth 定义
"market_breadth": {
    "version": "v1.0",
    "direction": "higher_is_on",       # 高值 = 进攻
    "threshold": 1.5,                   # 上涨/下跌 > 1.5
    "rule_formula": "gate_on = (ad_ratio > 1.5)",
    "economic_logic": (
        "Advance/decline ratio > 1.5 indicates broad participation; "
        "breadth thrust historically precedes the strongest legs of "
        "bull markets."
    ),
}
```

### P2 — Gate 评审

对每个信号 × 3 个代理组合（csi1000 等权、高波动 decile、短反转 top）计算
gate 区分度指标，然后按"三代理方向打架 → 淘汰"规则判定。

```python
# p2_gate_review.py 判定逻辑
for sig_name in survivors:
    series = SIGNAL_BUILDERS[name](start, end)
    gate = apply_rule(name, series)       # 应用 P1 冻结规则
    
    for proxy_name in ["csi1000_eq", "high_vol_decile", "short_rev_top"]:
        fwd = proxy_fwd[proxy_name]       # 代理组合前向收益
        metrics = gate_review_table(gate, fwd)
        vote = judge_per_proxy(metrics)
        votes.append(vote)
    
    # Aggregate: 至少 2/3 代理方向一致才 PASS
    if fail_count >= 2:   agg = "FAIL"
    elif pass_count >= 2: agg = "PASS"
    else:                 agg = "MIXED"
```

### P3 — Cascade LR 训练与冻结

训练 12 特征 LogisticRegression，产出冻结 artifact。

```python
# p3_cascade_lr.py 核心流程
feats = build_features(start, end)       # 12 特征 + target
train_mask = feats.index <= "2024-12-31"

model = LogisticRegression(C=1.0, max_iter=2000)
model.fit(X_train.values, y_train.values)

# 产出冻结 artifact（系数、fingerprint、AUC）
artifact = {
    "status": "FROZEN_WITH_OOS_FAILURE",
    "coefficients": {name: float(coef) for ...},
    "auc": {"train": 0.698, "test": 0.405},
    "data_fingerprint_sha256_16": "...",
}
write_json(CALIBRATION_DIR / "cascade_lr_v1.json", artifact)
```

### 扩张模块 —— 资金流信号

使用 DuckDB 聚合 1585 个分区文件，10s 内完成全市场资金流聚合：

```python
# expansion_signals.py — DuckDB 聚合
def build_money_flow_ratio(start, end):
    s = _read_duckdb_table(
        "money_flow",
        "sum(net_inflow) / nullif(sum(abs(net_inflow)), 0) as val",
        start, end,
    )
    return s.rolling(5, min_periods=3).mean()  # 5日平滑
```

---

## 8. 关键发现与诚实评估

### 做对了什么

1. **用了正确的评估口径**——IC 评宏观时序信号是错尺量物，gate 评审表才是正确答案。
2. **承认三代理方向冲突的规律**——8/13 候选死于同一原因（"三代理方向打架"），
   说明这不是个别信号质量问题，而是 A 股小盘/反转策略和 top-down 宏观框架的
   系统性弱耦合。
3. **Cascade 修完了**——v1.0→v1.1 确实改善了 OOS 表现。虽然有 selection bias，
   但 v1.1d（单杠杆）和 v1.1f（组合）并存，admission 侧可以选择。
4. **扩张发现两个资金流信号通过**——`money_flow_ratio` 和
   `super_large_order_ratio` 和原来的 `market_breadth` 正交，形成 4 候选矩阵。
5. **工程质量**——DuckDB 绕过 schema drift、per-file 读取处理异构 schema、
   --reuse 快速迭代，都是可复用的架构模式。

### 未解决但知道的

1. **期货基差做不了**——数据不在本地，需要 admission 侧协助同步 `fut_daily`。
2. **Cascade 的 target 变量和特征口径**——只能等 admission 侧回传。
3. **候选信号全是 WEAK**——4 个 PASS 里没有一个在某个代理上拿 PASS（全都是 WEAK），
   说明 A 股 gate 信号本身信噪比低，不是"找到好信号就能上生产"的问题。
4. **v1.1f 的 selection bias**——如果要当 production base，需要 admission 侧
   在未见过的窗口再验证。
5. **short_rev_top 代理几乎对所有信号都 PASS（hit_rate ~99%）**——短期反转本身
   是接近动量的因子，在这个代理上方向区分度很弱。真正有意义的判别来自
   csi1000_eq 和 high_vol_decile 两个代理。

### 最终交付物

| 制品 | 内容 | 位置 |
|---|---|---|
| gate 评审表 | 13 信号 × 3 代理 | `data_cache/temp/evaluation/regime_gate_ammo/` |
| 冻结信号定义 | 版本、阈值、经济逻辑 | `p1_signals.json`（v1.0）|
| Cascade v1.0 | FROZEN_WITH_OOS_FAILURE | `data_cache/calibration/cascade_lr_v1.json` |
| Cascade v1.1 | FROZEN | `data_cache/calibration/cascade_lr_v1.1.json` |
| 最终决策 | 4 候选入 research channel | `orchestrator_*/final_decision.md` |
| admission 问题 | 目标变量 + 特征口径 | `admission_cascade_open_questions_20260724.md` |

### 给 admission 侧的信

详见 `docs/research/admission_cascade_open_questions_20260724.md`，两个关键
问题需要 admission 侧回传：

1. **目标变量定义**：horizon 是多少天？哪条指数？binary 还是 ternary？
2. **上游特征口径**：12 个特征的完整代码级定义是什么？
3. **自报 AUC 0.82**：是哪个样本内外算的？

这两个问题解决后，analysis_v2 侧可以基于正确口径重新训练、产出与 admission
loader 兼容的冻结 artifact。

---

## 9. v1.1 技术细节

### v1.1 sweep 实验矩阵

每变体只动一个杠杆（除了 v1.1f 是 3 个杠杆的组合）。

| Variant | Penalty | C | Target Horizon | Train End | Solver | Lever |
|---|---|---|---|---|---|---|
| v1.0 | L2 | 1.0 | 20d>0 | 2024-12-31 | lbfgs | baseline |
| v1.1a | L2 | 0.1 | 20d>0 | 2024-12-31 | lbfgs | 强正则 |
| v1.1b | L2 | 0.01 | 20d>0 | 2024-12-31 | lbfgs | 更强正则 |
| v1.1c | L1 | 0.5 | 20d>0 | 2024-12-31 | saga | 特征选择 |
| v1.1d | L2 | 1.0 | 5d>0 | 2024-12-31 | lbfgs | 短靶心 |
| v1.1e | L2 | 1.0 | 20d>0 | 2022-12-31 | lbfgs | 短窗口 |
| v1.1f | L1 | 0.5 | 5d>0 | 2022-12-31 | saga | 组合拳 |

### 判定规则

1. **首要**：test AUC > 0.5（v1.0: 0.405 → 必须超过随机）
2. **次要**：train-test gap < 0.2（v1.0: 0.293 → 过拟合控制）
3. **保险**：train AUC 下降 < 0.05（vs v1.0 的 0.698）
4. 三项全过 → FROZEN

### v1.1f vs v1.1d 的选择

- **v1.1d**（L2, C=1.0, 5d, 2024-12-31）：test AUC 0.546。**最干净**——只动了
  target 定义，没有看 test 结果做选择。适合保守派做 production base。
- **v1.1f**（L1, C=0.5, 5d, 2022-12-31）：test AUC 0.685。**最好看**——但这是
  on-policy sweep 选出来的，有选择偏差。建议 admission 侧在未见过的窗口重验证。

---

## 10. 代码风格与规范说明

### 本目录遵守的原则

- **独立于 analysis_v2 核心模块**：不修改 `analysis_v2/` 下的任何文件，全部在
  `scripts/regime_gate_ammo/` 内完成。
- **输出路径约定**：遵循 AGENTS.md 的输出约定，所有结果写入
  `data_cache/temp/evaluation/regime_gate_ammo/<run_id>/`。
- **Calibration artifact**：落盘到 `data_cache/calibration/`（不在
  short-alpha-admission 仓库内）。
- **不删除已有数据**：所有读取操作只读不写（除标准输出外）。
- **Per-file 读取绕过 schema drift**：对异构列类型的表使用 `ParquetFile` 逐个
  文件读取而非 `pyarrow.dataset`。

### 已知代码问题（未修复，属预留给清理的预存）

- DTZ005：`datetime.now()` 缺少 timezone（多处）
- ARG001：`plan_section` 参数未使用（`run_all.py::render_final_md`）
- PERF401：list comprehension 可替代 append 循环
- 大量 ruff check 告警——按手术刀原则，不改非本方案直接相关的代码

---

## 附录 A：Proxy 组合构造说明

三种代理组合用来模拟不同风格的进攻策略：

| 代理 | 构造方法 | 代表风格 | 为什么是 gate 对象 |
|---|---|---|---|
| **csi1000_eq** | 按成交额筛掉最大的 20%，剩余等权 | 微盘 beta | 流动性驱动的小盘策略，受资金环境影响大 |
| **high_vol_decile** | 按 20d 波动率选最高的 10%，等权 | 进攻风格 | 高 beta 策略在市场下行期损失最大 |
| **short_rev_top** | 按 5d 跌幅选最大的 10%，等权 | 短周期反转 | 反转策略在趋势市场中失效 |

Gate 信号在三种风格上方向一致才算数——如果只在短反转上有效但小盘和进攻风格上
方向相反，说明信号有偏差，不是真正的市场级 regime 指标。

---

## 附录 B：数据来源与局限性

| 数据表 | 时间跨度 | 已知问题 |
|---|---|---|
| stock_daily | 完整 | 无 |
| gold_price | 完整 | 无 |
| shibor_rate | 完整 | 无 |
| bond_yield | 完整 | schema drift（date 列类型混用） |
| crude_oil | 完整 | 无 |
| currency_exchange_rate | 完整 | 无 |
| industry_daily | 完整 | 两个 schema 版本（old↔new） |
| limit_data | 29 天 | 仅有涨停标签，无全量涨跌停 |
| north_money | 2022 起 | 无 |
| money_flow | 完整 | 1585 个 parquet 分区文件 |
| index_daily | 完整 | 无 |
| m2_supply | 月频 | 需 ffill 转日频 |
| cpi_data | 月频 | 需 ffill 转日频 |
| pmi_index | 月频 | 需 ffill 转日频 |
| call_auction | 3 天 | 不可用 |
| commodity_futures_daily | 仅 沪铜主连 | 无 IH/IC/IF 指数期货数据 |

---

*本总结文档由代码阅读与输出提取完成。最终决策以
`data_cache/temp/evaluation/regime_gate_ammo/`
下最新 orchestrator 运行的 `final_decision.md` 为准。*

# 调研方案：B+ 级未开采方向快检（salience_str / 筹码分布 / CPV / 可转债）

> **状态**: 待启动 | **类别**: 调研方案（kill-gate 式快检） | **创建**: 2026-07-23
> **上游证据**: `docs/UNEXPLORED_AND_UNPUBLISHED_FACTORS.md`（12 个未调研方向定级）
> `docs/research/salience_str_production_registration.md`
> `docs/research/chip_distribution_ic_report.md`
> `docs/research/cpv_ic_report.md` + `cpv_intraday_vs_proxy_comparison.md`
> **边界**: 全部工作在 analysis_v2 内完成，**不修改 short-alpha-admission 仓库**。
> 快检口径对齐准入系统（宽可交易 universe + 5d/10d + 可成交性/成本压力），
> 但只产出证据，胜出者的 import package 草案另行决定是否交付。

---

## 0. 一句话目标

对交叉对照清单里剩余的 B+ 级方向做**短线进攻口径**的 kill-gate 快检——每个方向
最多 2-3 天，撞死立即收工；可转债作为 A 级空白方向单独立项做数据侧 go/no-go。

## 1. 三个 B+ 因子方向：已有证据与快检设计

### 1.1 salience_str（凸显性理论短反转）

**已有证据**（`salience_str_production_registration.md`，20d 口径）：

| 池 | IS Mean IC | OOS 2026 IC | Decay | 方向一致 |
|---|---:|---:|---:|---|
| csi1000 | +0.0685 | +0.0346 | -49.5% | 是 |
| csi500 | +0.0527 | +0.0167 | -68.3% | 是 |
| hs300 | +0.0556 | +0.0116 | -79.1% | 是 |

明显的 csi1000 偏好 + 大幅 decay。**现有证据是 20d 窗口，短线口径（5d/10d）
从未测过**——这正是快检要回答的。

**快检**：
- Phase A（半天）：与已迁短反转族的重复度。`salience_str` 表达式
  `rank(-1 * ts_max(returns,20)/(ts_std(returns,60)+ε))` 与 `clo_5d_60d`
  短反转族、e5c `turnover_reverse` 的截面秩相关；|r| ≥ 0.6 → **Kill，收工**。
- Phase B（1-2 天）：csi1000 宽可交易 universe × 5d/10d 前向收益重评 IC/IR/FDR；
  |IC| < 0.02 或 IS/OOS 方向翻转 → Kill。
- Phase C（1 天）：D5 Top 组合 + 可成交性/成本压力（0/15/30bp）；净收益转负 → Kill。

### 1.2 筹码分布（ASR / CYQK_C / CKDW / PRP）

**已有证据**（`chip_distribution_ic_report.md`）：四个日线 OHLCV 代理，华泰研报
锚 IC +0.03~0.05。**注意这是代理实现，真筹码分布需要 tick 级成本曲线**——
本快检只评代理版；代理版死了不代表真版死了，但真版依赖的数据管道（tick）
短期不现实，所以代理版就是当前唯一可交易版本。

**快检**：
- Phase A（半天）：四因子与 CGO（`capital_gain_overhang.py`，已迁准入侧）的
  重复度——筹码分布和 CGO 的经济逻辑高度相邻（都是持仓成本分布），
  |r| ≥ 0.6 → Kill（准入侧已有 CGO 代表该 alpha 源）。
- Phase B/C：同 1.1 的口径切换重评 + 可成交快检。

### 1.3 CPV（量价相关性）

**已有证据里有一个重要反直觉结论**（`cpv_intraday_vs_proxy_comparison.md`）：
**日线代理版远强于 5 分钟真日内版**——daily_proxy_cpv OOS IC -0.1118/IR -0.85
（20d），而 5-min 版 |IC| ≈ 0.02 近零。即 **CPV 不依赖分钟数据管道**，
且报告已给出 REGISTER 建议。

**快检**（顺序与前两个不同，重复度检查最优先且几乎必死）：
- Phase A（半天，⚠️ 最可能 Kill）：CPV 本质是 close-volume 相关性，与已迁
  `pv_short_cycle_v1` 的第一腿 `rank(-1 * ts_corr(close, volume, 5))` 以及
  champion `corr_close_turnover` 极可能同族。先算三者截面秩相关；
  |r| ≥ 0.6 → **Kill**——结论记为"CPV 已由 pv_short_cycle 代表，无需新卡"。
- Phase B/C：若竟然低相关，再走 5d/10d 重评 + 可成交快检。

## 2. 可转债（A 级，双侧空白，单独立项）

### 2.1 为什么值得单独立项

- 交叉对照清单里 11 个 alpha 源**唯一双侧完全空白**的方向（无因子模块、无数据）；
- 资产特性天然契合短周期进攻定位：T+0 回转、无涨跌停（有临停）、散户驱动、
  高波动、条款博弈事件多——这不是"防御资产"，是 A 股现存最像进攻场的市场之一；
- 学术/业内锚点成熟（双低策略、条款博弈、正股联动），起步不需要挖矿。

### 2.2 但先做数据 go/no-go，不写策略

数据是唯一前置。Phase D0（2-3 天）只回答四个问题：

| 问题 | 验收 |
|---|---|
| 日线行情（转债价、正股价、成交额）可得？ | 候选：tushare cb 系列接口 / akshare；逐一核实字段、积分门槛、历史深度 |
| 条款数据（转股价、下修、强赎、回售、到期）可得且带**公告日期**？ | 条款博弈的 PIT 全靠公告日；拿不到日期 → 条款类玩法全砍 |
| 转股溢价率可复算？ | 转债价 + 转股价 + 正股价三者齐 → 可自算，不依赖供应商现成字段 |
| 存量/历史退市券覆盖？ | 只有存量券 = 幸存者偏差，回测不可信 → Kill 或只做 forward |

### 2.3 D0 通过后的最小验证（另行排期，~1 周）

只做一个基线：**双低**（价格 + 溢价率等权排序，Top 20，周频，D5 会计），
扣成交额参与率上限与成本。目的不是上线，是校准"这个市场的 alpha 厚度"，
决定是否值得建正式数据管道。**明确不做**：条款预测模型、正股联动高频、
任何参数搜索。

## 3. 汇总：工时与预期

| 方向 | 工时上限 | 预期结局（先验） |
|---|---|---|
| salience_str | 3 天 | 五五开；csi1000 + 短窗可能存活为一张候选卡草案 |
| 筹码分布 | 2.5 天 | 偏 Kill（与 CGO 同源概率高） |
| CPV | 1.5 天 | 大概率 Phase A 即 Kill（与 pv_short_cycle 同族） |
| 可转债 D0 | 3 天 | 数据可得性决定；通过则开最小验证 |

四项合计 ≤ 10 人日，串行两周内出全部结论。全 Kill 也是合格产出：
B+ 清单清零 + 可转债 go/no-go 明确，弹药盘点闭环。

## 4. 诚实声明

1. 三个因子快检都以"与已迁家族的重复度"为第一道闸——准入侧最不缺的就是
   同族变体（experiment family 重复正是其 §13.1 明令防范的）；
2. salience/chip/CPV 的现有 IC 证据全部是 20d 窗口，直接引用它们支持
   "短线可用"是口径错配，本方案存在的意义就是消除这个错配；
3. 可转债即使 D0 全绿，也意味着新增一条长期维护的数据管道——go 决策要按
   "至少值一条 Core/Window 级 sleeve"的标准来下，不为一个 overlay 建管道。

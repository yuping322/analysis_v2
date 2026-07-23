# ETF 择时策略研究方案 (v1)

> 立项日期：2026-07-22
> 范围：A股 / 跨境 ETF 池（含宽基、行业、主题、商品、债券、QDII）
> 目标：在 `analysis_v2` 框架内，**系统性调研并实现**多维度 ETF 择时策略族，输出可回测、可上线的研究产物。
> 决策门槛：GATE 1（IS/OOS Sharpe 通过）→ GATE 2（paper trading 通过）→ 上线。

---

## 0. 现状摸底（做完才能研制）

### 0.1 已有设施盘点

| 设施 | 位置 | 已覆盖维度 | 缺口 |
|---|---|---|---|
| `ETFMomentumGatedStrategy` | `strategies/etf_momentum_gated.py` | 动量 + 北向/RSRS 门控 + 止盈止损 | 单维度硬编码 |
| `etf_momentum_gated.rsrs` 等 | `strategies/registry.py` | 注册为正式策略 | 仅 1 个 gate_type 可选 |
| `check_market_gate` | `strategies/_market_gate.py` | breadth + vol-spike 二维恐慌门 | 仅"恐慌开关"，无 Trend/Panic 多状态 |
| `IndustryRotationV1` | `strategies/industry_rotation.py` | 行业轮动 + market gate | 非直接面向 ETF |
| `timing_engine.TimingEngine` | `timing_engine/` | 实时多信号共振投票 | 个股 tick 级，不直接面向 ETF 日频 |
| `signals/rsrs.py` | `signals/` | RSRS 阻力支撑 | 仅 RSRS 一个维度 |
| `signals/market_breadth.py`、`volatility_signals.py`、`regime.py` | `signals/` | breadth、波动、regime | 已实现因子，未接入 ETF 择时 |
| `factors/etf_beta_score.py` | `factors/` | vol+trend composite（截面ETF 评分） | 仅截面，无时序择时 |
| `data event`（11 张事件表） | `cli_commands/data.py` | 龙虎榜/涨停/大宗/竞价 | 数据已就位，未做 ETF 择时聚合 |

### 0.2 数据可用性（先行核查）

| 数据 | 路径 | 状态 |
|---|---|---|
| ETF 日线 | `market_data/daily/etf_hist/` | 已就位（27 ETF 池已验证） |
| ETF 申赎/份额 | tushare `fund_share` | 需新增 adapter |
| ETF IOPV/折溢价 | tushare `fund_daily` 字段 | 需 backfill |
| 北向资金 | `north_money` 表 | 已就位 |
| 融资融券 | `margin_detail` 表 | 已就位 |
| 指数估值（PE/PB/股息率） | `index_valuation` 表 | 已就位 |
| 行业 PE/PB | `stock_valuation` 聚合 | 已就位 |
| 十债收益率 | `cb_daily` / `bond_yield` | 需补全 |
| 龙虎榜/涨停池 | `event` 实时拉 | 已就位 |
| 资金流 | `moneyflow` 表 | 已就位 |

**前置任务 T0**：写脚本扫描上表，输出 `availability_matrix.csv`，作为后续因子可行性依据。

---

## 1. 研究框架

### 1.1 择时维度（10 大类）

以"维度 → 因子 → 策略"三层组织。每维度的产出物统一为：①因子实现（在 `factors/etf_timing/`）→ ②IC/分组评估 → ③信号门控实现。

| # | 维度 | 子因子（候选清单） | 数据源 | 本仓库已有 |
|---|---|---|---|---|
| **D1** | **市场趋势 / 技术面** | MA(20/60/120) 偏离、MACD 金叉死叉、ADX、海龟法则、Donchian 通道突破、价格 R² | ETF 日线 | 部分（ETFBetaScore） |
| **D2** | **市场波动 / 风险开关** | RSRS（阻力支撑强度）、VIX 等价物（已实现波动率 60d）、波动率期限结构（近远月隐含波动率差）、Vol Targeting（目标波动率→仓位） | ETF 日线 + 期权（如有） | RSRS 已有 |
| **D3** | **市场广度 / Breadth** | 上涨股票占比、新高新低差、累计涨跌家数（AD Line）、Mansfield 广度比率、行业涨幅扩散度 | 全 A 日线 | 部分（`_market_gate.check_market_gate` 仅 5d advance ratio） |
| **D4** | **资金面** | 北向资金 3d/10d 净流入、ETF 自身净申赎、新发基金规模、融资余额变化率、大宗交易折价 | 北向、ETF 份额、margin、新基金 | 北向门控已有 |
| **D5** | **行业 / 风格轮动** | 行业 Mansfield RS、行业动量（截面 12M-1M）、行业拥挤度、五行轮动(成长/价值/质量规模)、大小盘轮动 | 行业指数日线 | 行业轮动已有（`industry_rotation.py`） |
| **D6** | **情绪 / Sentiment** | 龙虎榜活跃数、涨停跌停比、连板高度、市场换手率、封闭情绪温度计、舆情情绪指数、消费者信心指数 | 龙虎榜/涨停池事件表 + 舆情 | 数据齐，未做 ETF 择时聚合 |
| **D7** | **基本面 / 估值** | ETF 跟踪指数 PE 分位、PB 分位、股息率分位、Phase-of-Earnings（财报季前/后效应）、ROE 拐点 | `index_valuation` + 财报 | 估值因子已有，未做时序择时 |
| **D8** | **宏观 / 跨资产** | 十债收益率水平 + 期限利差、股债收益差（EYBY = 1/PE − 10Y）、美元指数、商品（CRB/铜金比）、M2/社融同比、PMI | `cb_daily`/`bond_yield`/`macro` | 需补全 |
| **D9** | **事件 / 日历** | 财报季窗口规避、节假日效应、解禁压力、政策日历、FOMC/中国央行会议 | `eco_calendar` 事件表 | 数据齐，未做策略 |
| **D10** | **微观结构 / ETF 特有** | ETF 折溢价率(IOPV)、ETF 资金流（净申赎×收益）、ETF 跨市场套利信号、A/H 折溢价、同指数多 ETF 价差 | `fund_daily`、`fund_share` | **完全空白，需新建** |

### 1.2 单维度策略 vs 合成策略

```
单因子择时 → IC 评估 → 入选多因子
                          ↓
              合成 weighter (等权 / IR 加权 / 模型)
                          ↓
              仓位 vector → 回测 → GATE 1
                          ↓
              paper trading → GATE 2 → 上线
```

### 1.3 评估口径（避免"换评估方法比换因子更管用"陷阱）

参考 v3 行业轮转的 GATE 1 七大门协议：
- G1：IS Sharpe / OOS Sharpe 锁参数一次性 test → 验泛化
- G2：5 个子区间 Sharpe 一致性
- G3：交易成本敏感度（0.1% / 0.3% / 0.5% 三档）
- G4：与 v19 baseline 对比（不显著差才入选）
- G5：与已上线策略相关性 < 0.7
- G6：放下可靠度检验（最小回撤年份、最长 phục 玉 pivot 周期）
- G7：条件 IC 横截面区分度（避免 rank-based 单调性陷阱）

---

## 2. 详细研究清单

### D1 市场趋势 / 技术面
- **R-Q1.1** MA20/60/120 多头排列：收盘价 ≥ MA20 ≥ MA60 ≥ MA120 → 1，否则 0
- **R-Q1.2** ADX > 25 + DI+ > DI- → 趋势开启
- **R-Q1.3** Donchian 20 通道突破（含手续费 0.3%）海龟法则
- **R-Q1.4** 价格 60d 线性回归 R² ≥ 0.6 + 斜率正 → 强趋势
- **R-Q1.5** MACD 金叉后 5d 持仓信号

### D2 波动 / 风险开关
- **R-Q2.1** RSRS 钝化（z-score > 1），钝化窗口 18 日（已有，整合进来）
- **R-Q2.2** 60d 已实现波动率分位（>80% → 减仓 50%，>95% → 清仓）
- **R-Q2.3** Vol Targeting：目标年化波动 15%，仓位 = min(1, 15% / realized_vol)
- **R-Q2.4** 期权隐含波动率期限结构（如有 50ETF 期权数据）

### D3 广度
- **R-Q3.1** 5d 上涨股票占比均值 < 0.25 → 恐慌（已有）
- **R-Q3.2** AD Line 累计diff 趋势下行 + 价格上行 → 顶背离信号
- **R-Q3.3** 新高新低差 20d 均值跌破 0 → 风险关闭
- **R-Q3.4** 行业涨幅扩散度（行业涨幅 > 阈值的行业数占比）

### D4 资金面
- **R-Q4.1** 北向 10d 净流入 / HS300 自由流通市值比 > 0.5% → 强资金
- **R-Q4.2** ETF 自身累计 20d 净申赎 / 总规模 > 5% → 资金流入信号
- **R-Q4.3** 融资余额 5d 变化率 > 3% 且 < 8%（避免峰值过热）
- **R-Q4.4** 新发基金规模 30d 累计 > 历史分位 80% → 机构建仓

### D5 行业轮动
- **R-Q5.1** 行业 Mansfield RS（240d 相对强度，1+ 比率突破前 80% 排名）
- **R-Q5.2** 行业 12M-1M 动量（除最近一月）
- **R-Q5.3** 申万 28 行业拥挤度（短期超额交易量+持仓集中度）
- **R-Q5.4** 大小盘轮动（HS300 vs CSI1000 比值趋势）

### D6 情绪
- **R-Q6.1** 龙虎榜活跃数 5d MA > 60d MA → 机构活跃
- **R-Q6.2** 涨停跌停比 < 1（连板高度 < 2）→ 投机转弱，减仓
- **R-Q6.3** 市场换手率 20d 趋势 vs 60d 趋势对比
- **R-Q6.4** 舆情情绪指数（概念表 sentiment 7d 动量）

### D7 基本面 / 估值
- **R-Q7.1** 跟踪指数 PE 历史分位 < 30%（5 / 10 年）→ 低估加仓
- **R-Q7.2** 股息率 - 10Y 国债 > 历史均值 +1σ → 价值低估
- **R-Q7.3** 财报季前 20d 降低仓位 50%（季节性回避）
- **R-Q7.4** 业绩快报同比转正拐点 + 估值低位 → 基本面择时

### D8 宏观 / 跨资产
- **R-Q8.1** EYBY = 1/PE_HS300 − 10Y_Yield，分位 > 70% → 股债配置偏股
- **R-Q8.2** 10Y 收益率上行 + 期限利差倒挂 → 减仓
- **R-Q8.3** 美元指数 60d 上行 +5% → 减仓 QDII / 风险资产
- **R-Q8.4** M2 同比 - 社融同比趋势差 → 流动性扩张信号
- **R-Q8.5** PMI 50 跨越 + 趋势上行 3 个月 → 加仓

### D9 事件 / 日历
- **R-Q9.1** 节假日前 5d 持仓 +1 个标的（季节效应）
- **R-Q9.2** 财报披露密集期（4/8/10 月）前 10d 降仓 30%
- **R-Q9.3** 解禁市值 > 自由流通市值 5% 当周规避该标的
- **R-Q9.4** FOMC 议息前 3d 降低仓位 30%

### D10 ETF 特有
- **R-Q10.1** ETF 折价率 < -0.5% 且 ETF 份额减少 → 套利机会加仓
- **R-Q10.2** ETF 溢价率 > 1% 且同行 ETF 折价 → 跨产品套利
- **R-Q10.3** ETF 资金流（净申赎×收益）分子分母跟踪 → smart money 信号
- **R-Q10.4** A/H 折溢价（HS300 vs H 股 ETF）极端值信号

---

## 3. 落地路线图

> 根据用户决策 §8，采用 **Batch S → M → L** 三批推进，每批末设 gate 检查。

### Phase 0：数据补齐（按 Batch 分阶段）
| 任务 | Batch | 入口 | 产出 |
|---|---|---|---|
| T0.1 ETF 份额/IOPV adapter | Batch L | `data/tushare_adapter.py::get_fund_share/get_fund_daily` | `market_data/daily/fund_share` `fund_daily_ext` |
| T0.2 十债收益率 / 期限利差 | Batch L | `data sync bulk --re-download cb_daily` | `cb_daily` 表完整 |
| T0.3 期权 IV 数据 | Batch L | `data/tushare_adapter.py::get_option_daily` | `market_data/daily/option_*` |
| T0.4 资金 / 拥挤度聚合 | Batch M | 现有数据的 ETF 维度聚合 | `factors/etf_timing/aggregates/` |
| T0.5 全 A ETF 列表抓取 | Batch M | `data/tushare_adapter.py::get_fund_list` + 过滤 ETF | `market_data/snapshot/etf_universe/` |

### Phase 1：单维度因子实现 + IC 评估（按 Batch 分阶段）

| 子阶段 | Batch | 维度 | 产出 |
|---|---|---|---|
| P1.1 | **S** | D1+D2+D4（趋势 / 波动 / 资金） | 9+ 因子 + IC 报告 |
| P1.2 | **M** | D3+D5+D7（breadth / 行业 / 估值） | 12+ 因子 + IC 报告 |
| P1.3 | **L** | D6+D8+D9+D10（情绪 / 宏观 / 事件 / ETF特有） | 15+ 因子 + IC 报告 |

实现路径（强约束）：
1. 因子定义放在 `factors/etf_timing/<dimension>/<factor_name>.py`，符合 ADR："factors 是因子唯一实现位置"
2. 每个因子必须可由 `factor_batch.run()` 调度
3. 评估使用 `analysis_v2.evaluation.unified.FactorEval`，禁用脚本内 spearmanr
4. 数据读取全部通过 `core.FactorCache`，不直接 pd.read_parquet

### Phase 2：单维度策略原型

| 子阶段 | Batch | 频次 | 池 | 产出 |
|---|---|---|---|---|
| P2.1 | **S** | 仅周频 | 27 ETF | IC 显著因子 → 单维度门控策略 |
| P2.2 | **M** | + 月频 | + HS300+ZZ500 wide | 频次敏感度对比 |
| P2.3 | **L** | + 日频 | + 全 A ETF | 频次 × 池全交叉 |

每个策略继承 `BaseStrategy`，注册到 `strategies/registry.py` 的 `etf_timing` group，按 GATE 1 七大门分批检验：
- Batch S 末：仅检验 G1 + G4 + G7
- Batch M 末：+ G2 + G3 + G5
- Batch L 末：7 大门全跑

### Phase 3：多维度合成

| 子阶段 | Batch | 合成方法 | 频次 | 产出 |
|---|---|---|---|---|
| P3.1 | **S** | 等权 | 周频 | baseline 合成策略 |
| P3.2 | **M** | + IR 加权 + IC-IR 加权 | + 月频 | 加权方法对比 |
| P3.3 | **L** | + LightGBM stacking | + 日频 | 全方法对比 |

约束：
- 仓位映射：信号强度 → 仓位档位（0/0.25/0.5/0.75/1.0）
- 风险预算：单维度贡献波动上限 30%
- 与 v19 baseline / wide HS300+ZZ500 baseline 对比

### Phase 4：quant+human 对照 + Paper Trading（Batch L）

- P4.1 纯量化版本上线 paper trading
- P4.2 加 human_picks 对照层（参考 v3 R9 教训），对比是否有提升
- P4.3 GATE 2 → 入 `strategies/production/ETF_TimingComposite`

---

## 4. 实施约束（强约束）

| # | 规则 | 理由 |
|---|---|---|
| 1 | 因子定义**只能**放 `factors/etf_timing/` | ADR-0004，禁止在 ml/ 或 strategies/ 下定义因子 |
| 2 | 评估**必须**走 `FactorEval.ic/ir/long_short` | 反模式禁止 (`AGENTS.md` §第六条) |
| 3 | 数据**必须**从 `FactorCache` / `AutoDataSource` 入 | 禁止 import tushare/akshare |
| 4 | CLI 优先：能 `analysis-v2 etf backtest` 跑的不要写独立脚本 | 反模式 1、3 |
| 5 | 任何新脚本前置跑 `analysis-v2 doctor` | AGENTS.md 第零条 |
| 6 | 退出码：`0` 成功，`1` 失败，`2` 部分失败 | AGENTS.md 输出约定 |
| 7 | 不创建分支 | AGENTS.md 第九条 |
| 8 | 在 main 上工作、提交、推送 | 同上 |

---

## 5. 输出物清单

每个 Phase 结束必须有：
1. `docs/research/etf_timing/{phase}/report.md` — 阶段总结
2. `data_cache/temp/research/etf_timing_{phase}_{timestamp}/` — 实验产出
3. `result.json` / `report.md` / `manifest.json` 三件套（AGENTS.md 输出约定）
4. `tests/test_etf_timing_factors.py` — 回归测试

最终上线产物：
- `analysis_v2/strategies/production/etf_timing_composite.py` — 上线策略
- `analysis_v2/factors/etf_timing/` — 全部因子
- `docs/research/etf_timing/final_report.md` — 总报告

---

## 6. 风险与待决策项

| # | 项 | 状态 | 对策 |
|---|---|---|---|
| R1 | ETF 申赎数据 tushare 不全 | 待验证 | 先 P1.3 用 mock 跑通管道 |
| R2 | 期权 IV 数据可能受限 | 待验证 | D2-R-Q2.4 标 optional |
| R3 | 单调 rank 变换陷阱（Bug 27） | 已知 | 评估时使用非 rank-based 策略验证 |
| R4 | 凝视数据拟合风险 | 高 | GATE 1 多窗 + locked params 一次性 |
| R5 | 多维度合成 vs 单维度 | 待定 | Phase 3 选最有把握的 3-5 个维度 |
| R6 | ETF 池选择 | 默认 27 池 | 也跑 HS300+ZZ500 wide 池 |
| R7 | 交易成本假设 | 0.3% / 边 | G3 三档敏感度测试 |

---

## 7. 资源估计

> 按 Batch S → M → L 重新估算，避免一次性负载过重。

| Batch | 工作量 | 数据下载 | 跑测时间 | 输出 |
|---|---|---|---|---|
| **Batch S**（小批先行） | 15 工日 | 0（用现有数据） | ~20 CPU·h | baseline + 3 维度验证 |
| **Batch M**（中批扩展） | 20 工日 | ~5 GB | ~80 CPU·h | 6 维度 × 2 频次 × 2 池 |
| **Batch L**（大批 + paper） | 30 工日 | ~10 GB | ~120 CPU·h + paper 2-4 周 | 全维度 × 全频次 × 全池 |
| **合计** | **65 工日** | **15 GB** | **~220 CPU·h** | — |

### 7.1 Batch S 时间线（3 周）

| 周 | 任务 | 退出条件 |
|---|---|---|
| W1 | D1+D2+D4 因子实现（9 个）+ IC 评估 | 9 个 IC 报告生成 |
| W2 | 单维度策略原型 + 等权合成 | ≥ 1 单维度策略 IS Sharpe ≥ 0.8 |
| W3 | GATE 0 检查 + 报告 + 决策大批是否启动 | GATE 0 全过 → 进 Batch M |

### 7.2 Batch M 时间线（4 周）

| 周 | 任务 |
|---|---|
| W4-W5 | D3+D5+D7 因子实现 + IC 评估 |
| W6 | 扩展到 HS300+ZZ500 wide 池 + 月频对比 |
| W7 | IR 加权 + IC-IR 加权 + GATE 1 中门 (G2/G3/G5) |

### 7.3 Batch L 时间线（6-8 周）

| 周 | 任务 |
|---|---|
| W8 | Phase 0 数据补全：T0.1/T0.2/T0.3/T0.5 |
| W9-W10 | D6+D8+D9+D10 因子实现 + IC 评估 |
| W11 | 全 A ETF 列表 + 日频 |
| W12 | LightGBM stacking + 全 GATE 1 |
| W13-W14 | human_picks 对照层 |
| W15-W16 | Paper trading + GATE 2 → 上线 |

---

## 8. 用户决策（2026-07-22 已确认）

| # | 项 | 决策 |
|---|---|---|
| 1 | ETF 标的池 | **C — 全 A ETF 列表** |
| 2 | 调仓频次 | **A+B+C 全部跑**（周、月、日频对比） |
| 3 | D10 ETF 特有维度 | **A 做**（补 ETF 份额/IOPV，工作量 +1 周） |
| 4 | D8 宏观/跨资产 | **A 做**（补十债数据，工作量 +3 天） |
| 5 | 量化+人选用 | **都要看**（先纯量化跑，再加 human_picks 对比验证 R9 教训） |
| 6 | 优先维度 | **全要**（D1-D10 全做） |
| 7 | GATE 1 阈值 | **复用 v3 行业轮转的 7 大门协议** |

### 8.1 分批执行策略

考虑到全维度 × 全频次 × 全池子 × 全合成方法的工作量爆炸，采用**小批先行 → 大批跟进**模式：

#### Batch S（小批）— 先跑通管道 + 验证假设

| 项 | 范围 |
|---|---|
| **标的池** | 现有 27 ETF 池（不切换到全 A，避免数据缺失噪音） |
| **维度** | D1 + D2 + D4（已有设施最齐，无需补数据） |
| **频次** | 仅周频 |
| **合成方法** | 仅等权 |
| **时间窗** | IS 2020-2024 / OOS 2025-2026 |
| **GATE 1** | 仅 G1 + G4 + G7（快速筛选） |

**目标**：3 周内跑通"因子实现 → IC 评估 → 策略原型 → 合成 → GATE 1"全链路，验证管道无误并产出 baseline 对照。

#### Batch M（中批）— 维度扩展

| 项 | 范围 |
|---|---|
| **标的池** | 27 ETF → HS300+ZZ500 wide 池 → 全 A ETF 列表（分三档） |
| **维度** | + D3 + D5 + D7（无需补数据） |
| **频次** | + 月频（与周频对比） |
| **合成方法** | + IR 加权 + IC-IR 加权 |
| **GATE 1** | + G2 + G3 + G5 |

#### Batch L（大批）— 全量 + Paper Trading

| 项 | 范围 |
|---|---|
| **标的池** | 全 A ETF 列表 |
| **维度** | + D6 + D8 + D9 + D10（含数据补全） |
| **频次** | + 日频 |
| **合成方法** | + LightGBM stacking |
| **量化+manual** | 加 human_picks 对照层（参考 v3 R9） |
| **GATE 1** | 7 大门全跑 |
| **GATE 2** | paper trading 2-4 周 |

### 8.2 Batch 边界与 gating

```
Batch S (3 周) → GATE 0 (管道+baseline 通过) → 大批继续
                                              ↓
                                       未通过 → 回滚修正
```

GATE 0 检查清单（小批结束必须通过才能进入中批）：
- [ ] D1+D2+D4 ≥ 9 个因子已实现 + IC 报告已生成
- [ ] 至少 5 个因子 IC 显著（p < 0.05）且 |mean_ic| > 0.03
- [ ] 单维度策略 IS Sharpe 有 1 个 ≥ 0.8
- [ ] 合成策略 IS Sharpe ≥ 1.0
- [ ] 退出码全 0，无 traceback
- [ ] `analysis-v2 doctor` 全部新脚本通过

GATE 0 通过后启动中批，依此推进 GATE 1（中批末）→ GATE 2（大批末）。

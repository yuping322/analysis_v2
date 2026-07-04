# 时效性提升研究方案

> 日期: 2026-07-03 | 状态: 研究方案 | 作者: Codex

---

## 一、为什么这个问题值得认真做

先看现状：目前系统内最好的结果是 **Cascade Fold3 OOS Sharpe=2.66**（PRC v2 LogReg + 涨跌停比 override），但走前验证（walkforward）均值只有 **Sharpe=1.41**，说明：

1.  回撤控制好（-11.9%）但收益不稳定
2.  **10 天一次调仓** 频率太低，跟不上市场变化
3.  涨跌停比信号 91% 天数为正，几乎不做过滤

用户的核心诉求提炼出来是三件事：

-   **"较高时效"** → 从 10 天降为 1-3 天
-   **"要预测"** → 不是跟踪数据，而是用模式推理
-   **"不亏 + 提升 Sharpe"** → 风控与收益并重

下面给出分层研究方案，每层回答一个问题，层间可以独立推进。

---

## 二、当前坐标系（已知什么）

### 已有资源

| 资产 | 时间跨度 | 关键字段 | 行数/规模 |
|---|---|---|---|
| Stock Daily | 3275 天 (2013-2026) | **open**, close, volume, amount | 全 A 股日频 |
| Dragon Tiger | 895 天 (2021-2026) | buy_amount, sell_amount, net_amount | ~80 只/天 |
| qlib alpha158 | 已预计算 | 158 个因子 | 全量 |
| DT Alpha 信号 | 13 维因子 | Defense, Alpha, Theme, SMB... | 日度面板 |
| 情绪周期 | 3000+ 天 | 溢价率, regime 标签 | 日度 |
| 因子面板 | — | 150+ 因子 × 全 A 股 | 年量级 |
| PRC v2 择时 | — | LogReg 10 天 rebalance | Sharpe=1.61 |

### 已证伪路线

| 假设 | 证据 |
|---|---|
| 溢价率可以择时 | r=0.03 vs CSI300，3 次实验独立证伪 |
| 资金流信号选股 | IC≈-0.03 |
| 纯时间序列预测 | R²<0 |
| 二进制 LR overlay | 91% positive，过滤无效 |
| LightGBM 替代 LogReg | 所有 LGB 方案 Sharpe 都低于 LogReg |
| 涨跌停比二进制择时 | OOS > Sharpe=0 但 walkforward 不稳定 |

### 最关键的一个发现（上一个 agent 的贡献）

**龙虎榜数据本身是一个强信号**：同日截面 RankIC=0.20 (IR=1.55)。

问题是：龙虎榜在 **T 日 16:30-17:00** 发布。当 T 收盘时你不可能知道信号。
之前用 T+1 收盘买入 / T+2 收盘卖出（lagged 1d），Sharpe=1.06 但回撤 -84%。

**但 `open` 列在 stock_daily 里存在**（刚刚确认过）。
这意味着可以回测真正的可交易版本：

```
T 收盘 → 17:00 收到 DT 数据 → T+1 开盘买入 → T+1 收盘卖出
```

这才是我们真正需要的测试。

---

## 三、研究计划

分 4 个 Phase，每个 Phase 产出独立可验证的结果。

```
Phase 0 ───────────────── DT Open→Close 可交易性验证
          │
Phase 1 ───────────────── 3 天 Regime 预测（提高频率）
          │
Phase 2 ───────────────── ML 截面日频预测（真正的预测）
          │
Phase 3 ───────────────── 多层集成（数据+因子+策略）
```

---

### Phase 0: DT Open→Close 可交易性验证（1 个脚本）

**核心问题**：DT 信号的可交易部分到底有多大？

#### 为什么重要

之前两个边界测试：

| 测试 | Sharpe | 问题 |
|---|---|---|
| concurrent (T→T+1 收盘) | 11.36 | 含隔夜跳空，不可交易 |
| lagged 1d (T+1→T+2) | 1.06 | 错过跳空，回撤 -84% |

真实情况在这两者之间：

```
T 收盘
  │
  ├── 隔夜跳空 ──┐ （DT 顶尖股 T+1 高开）
  │              │
  │              │
T+1 开盘 ────── T+1 收盘 （日内持续 OR 回落？）
  │
  └── 我们要测的是这一段
```

数据确认 stock_daily 有 open 列，3275 天全量可用。这意味着可以精确计算：T+1 开盘价买入，T+1 收盘价卖出，收益率是多少。

#### 待回答问题

1.  **基准收益**：DT top N 的 T+1 open→close 收益是多少？Sharpe 是多少？
2.  **衰减曲线**：最优持仓是 1 天、2 天、还是 3 天？
3.  **限购问题**：有多少 DT 股票 T+1 开盘即涨停（买不进去）？
4.  **信号稳定性**：net_ratio（净买入占比）vs net_amount（绝对净额）vs buy_amount（买入强度），哪个信号更好？
5.  **市场状态依赖**：在 24 年熊市 vs 25 年牛市中表现一致吗？
6.  **行业集中度**：DT top 股票是否集中在少数行业？（如果是，风险更高）

#### 技术方案

```
输入：
  - dragon_tiger/*/data.parquet（895 天）
  - stock_daily/*/data.parquet（open, close）

流程：
  对每个 DT 日期 T：
    1. 读取 T 日 DT 数据，计算每只股票的 net_ratio
       net_ratio = net_amount / (buy_amount + sell_amount)
    2. 读取 T+1 日 stock_daily（open, close）
    3. 排序 → 选出 net_ratio top N
    4. 计算：ret = close_T+1 / open_T+1 - 1
    5. 扣除交易成本（0.15% 双边）
    6. 记录：每笔收益、限购情况、行业分布

输出：
  - Sharpe, CAGR, MaxDD, WinRate, Turnover
  - 每日持仓的行业集中度
  - 限购比例（开盘即涨停占比）
  - 子区间稳定性
```

#### 预期结果区间

| 场景 | Open→Close Sharpe | 可部署? |
|---|---|---|
| 乐观（日内持续 α > 0.3%） | > 2.0 | 立即可以 |
| 中性（日内 α ≈ 0.1-0.3%） | 1.0 - 2.0 | 需要风控 |
| 悲观（日内 α ≈ 0-0.1%） | < 1.0 | 转 Phase 2 |

#### 预期耗时

~ 3-5 分钟（pyarrow 逐文件读取，895 个 DT 分区 + 匹配 T+1 stock_daily）

---

### Phase 1: 3 天 Regime 预测（1-2 个脚本）

**核心问题**：能不能把 regime timing 从 10 天加速到 3 天？

#### 为什么需要

PRC v2 的 10 天 rebalance 拿到了 Sharpe=1.61。这已经是一个不错的基准。
问题出在 10 天调一次仓太慢：

-   高波动期：3 天可能大盘已经跌了 5%，策略还在 100% exposure
-   低波动期：信号过期后才调仓

如果能推到 3 天，调仓频率提高 3 倍，对市场变化的响应速度也提高 3 倍。

#### 待回答问题

1.  **3 天预测力还在吗？** 10 天 regime 有记忆，3 天会不会变成噪音？
2.  **特征要换吗？** 10 天用 ret_10d/vol_10d，3 天要用 ret_3d/vol_3d
3.  **LogReg 还是最优选？** 高频下 LGB 会不会比 LogReg 好？
4.  **连续概率 vs 二元分类？** 输出 0-100% 的市场置信度，而不是干/湿二元

#### 技术方案

```
特征工程（3 天版本）：
  - ret_3d, ret_5d（替换 ret_10d, ret_20d）
  - vol_3d, vol_5d（替换 vol_10d, vol_20d）
  - skew_3d, kurt_3d
  - 波动率比值：vol_3d / vol_20d（市场状态变化检测）
  - 涨跌停比（LR，换成 3 天滚动）
  - DT activity count（3 天累计）
  - 溢价率 quintile（已有）

标签：CSI300 未来 3 天收益 > 0

模型：
  - LogReg（已验证为最优校准）
  - 输出 P(up) = 连续概率

验证：
  - Walkforward: 3 折，每折 2 年训练 / 6 个月测试
  - 对比 3d vs 5d vs 10d 的 OOS Sharpe

回测：
  - 每日计算 P(up)
  - 风险预算 = P(up) x 100%
  - 用 0.5 x (DT open→close 收益) x 风险预算 做组合
```

#### 关键风险

1.  3 天转译 — 如果 Y 标签噪声太大（3 天随机性 > 10 天），LogReg 训练不稳定
2.  交易成本翻倍：3 天调仓比 10 天更频繁，摩擦成本更高

#### 预期结果

| 结果 | 含义 | 下一步 |
|---|---|---|
| 3d Sharpe > 10d Sharpe | 频率提升有效 | Phase 1→3 |
| 3d ≈ 10d | 频率不敏感 | 用更简单的 10d |
| 3d < 10d < 0.8 | regime 信号本身不强 | 跳过择时，走纯 ML 选股 |

#### 预期耗时

~ 30-60 秒（已有数据基础，主要是模型训练和回测）

---

### Phase 2: ML 截面日频预测（2-3 个脚本）

**核心问题**：能不能用 ML 做日频截面选股，不靠 DT 也不靠 regime 择时？

#### 为什么需要

目前的 DT 策略本质上还是事件驱动—龙虎榜上了才有交易机会。
但全 A 股有 5000 只股票，每天只有 ~80 只上龙虎榜。
这意味着 DT 策略大部分时间只覆盖 1.6% 的股票池。

ML 预测可以解决这个问题：

-   对全 A 股做日频截面排序
-   预测 T+1 收益率
-   买入排名最高的 N 只

#### 待回答问题

1.  **特征应该包括什么？**
    -   qlib alpha158 因子（已经算好）
    -   DT 信号（如果当天有 DT 数据）
    -   技术指标（MA, RSI, MACD 等）
    -   基本面（PE, PB, ROE, 市值）
    -   市场状态（涨跌停比、波动率 regime）

2.  **目标变量选什么？**
    -   T+1 日收益率（传统）
    -   T+1 open→close 收益率（考虑交易可行性）
    -   T+1/T+2/T+3 累计收益率（更长期预测）

3.  **什么模型结构最优？**
    -   LightGBM Lambdarank（截面排序）
    -   XGBoost Ranker
    -   简单线性模型（极端情况下）

4.  **怎么处理幸存者偏差？** 跑 ML 时用的是现在还在表的股票。

#### 技术方案

```
特征矩阵构建：
  - 每天 → 全 A 股 x 特征列（200+ features）
  - 时间对齐：T 日的所有信息，预测 T+1 收益

目标：
  - Y = (close_T+1 - close_T) / close_T（可选 open→close）
  - Z-score 截面标准化（消除截面量纲差异）

模型：
  - LightGBM Lambdarank
  - Group = 每个交易日
  - metric = NDCG@20

验证：
  - Rolling walkforward: 2yr train → 60d test，滚动步长 60d
  - 报告每折 OOS IC 和 RankIC

回测：
  - Daily rebalance
  - Buy top 10% predicted return
  - 等权或波动率平价
  - 单票上限 5%
```

#### 关键复杂度

1.  **200+ 特征** + 全 A 股 x 3000 天 = 30 亿+ 数据点 → 需要仔细管理内存
2.  **截面标准化**：每天要 cross-sectional z-score，不能全局标准化
3.  **时间对齐**：T 日的 DT 数据（17:00 发布）能不能用于预测 T+1 的收益（可以）vs T 日的（不行）

#### 预期结果

| 结果 | 含义 |
|---|---|
| OOS RankIC > 0.05 | ML 有选股能力 |
| OOS RankIC > 0.10 | 很强，可以和 DT 媲美 |
| Walkforward Sharpe > 1.5 | 可以独立运行 |

#### 预期耗时

~ 5-15 分钟（特征工程 + 多折训练 + 回测）

---

### Phase 3: 多层集成（1 个脚本）

**核心问题**：所有的信号和数据怎么组合在一起产生最高的 Sharpe 和最低的回撤？

#### 架构设计

```
  Layer 3: 风控层（每日运行）
    VolTarget: 目标波动率 15-20%（缩放到统一风险水平）
    StopLoss: 单只 -3% 强制平仓（日内回撤保护）
    MaxPos: 单只 <=5%，Top3 <=25%（集中度限制）
    RegimeFilter: 市场极差时 → 强制减仓 50%

  Layer 2: 择时层（3 天 rebalance）
    LogReg P(up) → 风险预算 = P(up) x 100%
    高确信 (>0.6) → 全仓
    中确信 (0.4-0.6) → 60% 仓位
    低确信 (<0.4) → 20% 仓位
    极低确信 (<0.2) → 0%（现金或对冲）

  Layer 1: 选股层（日频 rebalance）
    信号 A: DT net_ratio top 20（龙虎榜信号）
    信号 B: ML 预测 top 10%（AI 选股）
    组合: Combined = alpha x rank(A) + beta x rank(B)
    alpha,beta 通过 ILS（IC 衰减加权）或简单等权确定
```

#### 两个互补的信号源

| 维度 | DT net_ratio | ML 预测 |
|---|---|---|
| 股票覆盖 | ~80 只/天（仅龙虎榜） | 全 A 股 5000 只 |
| 信号时效 | T 日收盘后 | T 日盘中已有因子 |
| IC | 0.20（但需去掉跳空） | 待测 |
| 换手率 | 高（每天全换） | 中等（部分持有） |
| 风险 | 集中在少数异动股 | 分散在全市场 |

**组合的关键假设**：当两者都选同只股票时 → 置信度加倍，加仓。

#### 验证方案

```
基准策略（比较对象）：
  1. DT open→close only
  2. ML prediction only
  3. PRC v2 (10d regime + factor rotation)
  4. CSI300 buy-hold

集成策略（A/B 测试）：
  A. DT + 简单风控（vol targeting + stop loss）
  B. DT + 3d regime timing
  C. DT + ML combined score
  D. 全栈（DT + ML + regime + 风控）
```

---

### Phase 4: 补充 Alpha 源（可选，已有初步发现）

从现有研究中已经发现几个补充信号，可以逐步集成：

#### 4.1 Regime-Conditional 市值因子

| Regime | 市值 RankIC | 小→大收益差 | 策略 |
|---|---|---|---|
| 冰点 (<=2 涨停) | -0.144* | +3.94% 小盘赢 | Long 小盘 |
| 常态 | -0.034 | +1.63% | Neutral |
| 高潮 (>=30 涨停) | +0.167** | -1.74% 大盘赢 | Long 大盘 |

为什么重要：同样的因子在不同 regime 下 IC 方向完全相反。
这说明无条件截面因子（市值、beta 等）的 IC 被 regime 抵消了——利用 regime 做因子方向切换是一个被忽视的 alpha 源。

#### 4.2 封板质量（S2）— 数据不足但方向已验证

| 单变量维度 | Q0 vs Q4 spread | 方向 |
|---|---|---|
| 封板时间（早 → 好） | +191bps 单调* | 早封板 → 次日 alpha 高 |
| 炸板次数（零 → 好） | +150bps 单调 | 不炸板 → alpha 高 |
| 封单/流通市值 | +93bps 非单调 | 辅助参考 |

为什么还没用：只有 14 天 enriched 数据。需要 >=6 个月（约 120 个交易日）做统计检验。
如果确认有效，可以作为 DT 信号的补充。

#### 4.3 DT Alpha 维度信号

13 个 alpha 维度因子（Defense_20d, Alpha_20d, SMB_20d, Theme_20d 等），暂实验内 IC=0.13。
需要验证：在控制 net_ratio 后，这些维度是否能贡献边际预测力。

---

## 四、路线图与优先级

### 执行顺序

```
Week 1              Week 2              Week 3
Phase 0             Phase 1             Phase 3
DT→OC               3d Regime           集成
1 天                1 天                2 天
  |                   |
Phase 2             Phase 4
ML Daily            补充α源
2 天                按需
```

**P0（DT open→close）必须最先做**。它回答最基础的问题：
"龙虎榜信号在考虑了交易可行性后，到底还有没有用？"

如果 P0 结果为真（Sharpe>1.0），DT 信号就值得写到策略里。
如果 P0 结果为假，后面只在 P2（ML）和 P4 上投入。

### 决策树

```
Phase 0 结果
├── Sharpe > 1.5 → 立即部署 DT 裸信号 + 风控
│   └── Phase 1 (3d regime) 作为增益层
│
├── 1.0 < Sharpe < 1.5 → 需要风控增强
│   ├── Phase 1 3d regime timing（风险预算）
│   └── Phase 4 vol targeting + stop loss
│
├── 0.5 < Sharpe < 1.0 → DT 可用但不足
│   ├── Phase 2 ML daily prediction
│   └── Phase 3 集成 = DT + ML + regime
│
└── Sharpe < 0.5 → DT 信号不实用
    └── Phase 2 ML prediction 作为主策略
```

---

## 五、风险管理（"不亏"的部分）

### 5.1 波动率目标（最有效的防御）

```
target_vol = 15% (年化)
actual_vol = 最近 20 天滚动波动率
position_scale = target_vol / actual_vol
```

效果：在 2015 和 2024 年高波动期自动缩仓，低波动期加仓。
PRC v2 的 MaxDD=-11.9% 已经部分受益于此。

### 5.2 硬止损

-   单只股票 T+1 日内跌幅 >= 3% → 盘中强制卖出（如有数据支持）
-   无法盘中执行 → 下一个交易日开盘卖出
-   总组合单日亏损 >= 2% → 次日减半仓

### 5.3 集中度限制

-   单只 <= 5%
-   前 3 大 <= 25%
-   单行业 <= 30%（防止行业黑天鹅）

### 5.4 Regime 条件风控

| Regime | 最大暴露 |
|---|---|
| 高确信 (>0.6) | 100% |
| 中确信 (0.4-0.6) | 60% |
| 低确信 (<0.2) | 20% |
| 极低确信 (<0.1) | 0%（全现金） |

---

## 六、数据源检查

### 可用（不用额外下载）

| 数据 | 天数 | 路径 |
|---|---|---|
| stock_daily | 3275 | data_cache/market_data/daily/stock_daily/ |
| dragon_tiger | 895 | data_cache/market_data/daily/dragon_tiger/ |
| qlib factors | 已算 | data_cache/factors/ |
| DT Alpha | 已算 | rolling_dim_alpha.parquet |
| Regime labels | 已算 | phase0_q3/csi300_with_transitions.csv |
| Premium rate | 已算 | s1_final_results.csv |

### 需要下载

| 数据 | 原因 | 优先级 |
|---|---|---|
| stock_daily 更新至当日 | 已有最新数据 | P0 |
| enriched（封板质量）>=6 个月 | 现有仅 14 天，不够统计检验 | P4 |

---

## 七、验证标准（每个结果要达到的门槛）

### 硬门槛（必须通过）

1.  **OOS Sharpe > 1.0**（0.5 是运气，1.0 是信号）
2.  **Walkforward 所有 fold Sharpe > 0**（不能有负数）
3.  **IC t-test p < 0.05**（统计显著）
4.  **MaxDD < 30%**（不算爆仓）
5.  **交易次数 > 50**（样本量够）

### 加分项

1.  Calmar Ratio > 1.5
2.  WinRate > 50%
3.  牛市/熊市都是正收益
4.  换手率可控（日均单边 < 50%）

---

## 八、三个关键假设

1.  **DT 信号的日内 alpha 为正**。隔夜跳空是注意力驱动的（散户追涨），但机构会在开盘后继续买入。如果这个假设成立，open→close 的 alpha 足够构建策略。

2.  **3 天 regime 预测比 10 天更灵敏但不损失信噪比**。这需要验证。如果 SNR 下降，就用 10 天作为上层。

3.  **ML 能学到 qlib 因子之外的截面信息**。这取决于 DT 信号和 qlib 因子的正交性。如果 qlib 已经包含了 DT 信号的信息，那么 ML 没有额外 alpha。

---

## 九、总结

这个方案回答了用户的三个核心关切：

| 关切 | 方案 |
|---|---|
| 时效性 | DT 日频调仓 + 3 天 regime 预测 |
| 预测性 | ML 截面预测 + LogReg regime 建模 |
| 不亏 + 提 Sharpe | 波动率目标 + 止损 + regime 条件风控 + 多层集成 |

**P0（DT open→close）是最优先的验证**，它只需要 1 个脚本 + pyarrow 逐文件读取，3-5 分钟出结果。

如果 P0 给出 Sharpe>1.0，那么 DT + 风控 + regime timing 就有望做到 Sharpe 1.5-2.0，MaxDD < -15%，回撤可控的同时保持较高的时效性。

如果 P0 显示日内 alpha 为零，ML（Phase 2）是唯一可行的路径，同样值得投入。

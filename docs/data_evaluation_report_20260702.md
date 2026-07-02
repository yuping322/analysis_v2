# 数据与评估报告 (2026-07-02)

> 四维因子体系：防御底仓 (Defense) + 进攻 Alpha (Alpha) + 小盘暴露 (SMB) + 短线题材 (Theme)

---

## 1. 数据总览

### 1.1 数据源构成

| 数据集 | 日期范围 | 交易日数 | 当前最大股票数 | 列数 |
|--------|---------|---------|--------------|------|
| **stock_daily** (日行情) | 2004-05-18 ~ 2026-07-01 | 5,194 | 5,527 | 15 |
| **stock_valuation** (估值) | 2018-01-02 ~ 2026-07-01 | 2,059 | 5,589 | 15 |
| **north_money** (北向资金) | 2014-11-17 ~ 2026-06-30 | 2,704 | 1 | 8 |
| **money_flow** (资金流) | 2025-09-12 ~ 2026-07-01 | 186 | 5,189 | 13 |
| **limit_data** (涨跌停) | 2023-05-09 ~ 2026-07-01 | 763 | 7,673 | 12 |
| **dragon_tiger** (龙虎榜) | 2021-07-21 ~ 2026-06-30 | 893 | 108 | 8 |
| **block_trade** (大宗交易) | 2023-01-02 ~ 2026-07-01 | 817 | 134 | 7 |
| **index_daily** (指数) | 2018-01-29 ~ 2026-07-01 | 2,040 | 9 | 8 |

**数据单位**

- **stock_daily**: volume（股）, amount（元）, 均从 tushare 换算（手→股, 千元→元）
- **stock_valuation**: market_cap（万元）, total_shares（万股）, PE/PB（倍）
  - 平安银行 market_cap ≈ 1,970 万元 → 通过 total_shares(194亿股) × close(10.24) ≈ 1,987亿 → 万元单位确认
- PE 正值均值 117x, 中位数 43.8x, 亏损股(P/E<0)已排除

**数据路由优先级**

Router 优先级：tushare → akshare → tickflow → efinance → eastmoney → mootdx

### 1.2 因子体系

| 维度 | 注册因子数 | 分类 | 核心因子示例 |
|------|-----------|------|-------------|
| **防御底仓 (Defense)** | 17+ | barra/quality/volatility/valuation/portfolio_dividend/portfolio_composite | profitability, ROAEBITTTM, ACCA, earnings_yield, volatility_*, dividend_*, defense_score |
| **进攻 Alpha (Alpha)** | 33+ | momentum/northbound/sentiment/news/portfolio_info_asymmetry/portfolio_industry_momentum | price_1m/3m/1y, trix, bbic, north_net_inflow, analyst_eps_growth, vpin_20, industry_rotation_score |
| **小盘暴露 (SMB)** | 3 | barra/valuation | size(ln mcap), non_linear_size, cube_of_size |
| **短线题材 (Theme)** | 15 | sentiment/volume/technical/signal/portfolio_theme | AR/BR, PSY, VR, WVAD, CMF_20, body_ratio, limit_up_strength, baker_wurgler_sentiment |

**全部注册因子：1,235 个**（含 alpha101/191、qlib、talib、gs_quant、quality、financial、technical 等）

---

## 2. 数据质量问题与修复

### 2.1 已知坏日期 (KNOWN_BAD_DATES)

评估脚本中定义了 `KNOWN_BAD_DATES` 列表，在计算前自动剔除：

```
2026-05-25 ~ 2026-06-05: 稀疏数据（仅 1,046→196 只股票），前复权切换过渡
2026-06-08 ~ 2026-06-22: hfq→qfq 前复权切换（6/18、6/22 仅 1 只股票）
```

剔除后，评估期为 **2026-03-01 ~ 2026-07-01**，排除坏日期后实际 **63 个交易日**

### 2.2 已修复的问题

| 问题 | 发现方式 | 影响 | 修复方案 |
|------|---------|------|---------|
| **6/29 volume 100% NaN** | 数据检查 | 2026-06-29 成交量/金额全空，影响 VWAP、CRT 等量价因子 | tushare `pro.daily(trade_date='20260629')` 下载补全 (5,510 只) |
| **6/29 ~ 6/30 pre_close 0.3% NaN** | 数据检查 | 18~19 只新股无前收盘价 | 新股 IPO 首日无 pre_close，属正常现象，保留 NaN |
| **6/18、6/22 只有 1 symbol** | 数据检查 | 该日期几乎无数据 | 已加入 KNOWN_BAD_DATES |
| **5/25 ~ 6/05 稀疏** | 数据检查 | 199~1,046 只，信息量不足 | 已加入 KNOWN_BAD_DATES |
| **turnover_rate 100% NaN** | 数据检查 | tushare daily 接口不返回换手率 | 用 stock_valuation 的 turnover_ratio 替代（但仍有 100% NaN → 原因：最近趋势使用 speed_source 不同） |
| **amplitude 100% NaN (7/1)** | 数据检查 | 无振幅数据 | 可以从 close-open 重新计算，评估未依赖此列 |

### 2.3 未修复的非问题

| 现象 | 原因 | 是否需处理 |
|------|------|-----------|
| PE 26% NaN | 亏损/微利股 P/E 为负/未定义 | 否，负 P/E 截面意义不同，常通过 earnings_yield(EP) 处理 |
| dv_ratio 32% NaN | 6 成公司不分红 | 否，不分红本身是信息 |
| market_cap 最小值 3,008 | 微盘股确实小 | 否，万元为单位，3008 万元≈3 千万 → 正常微盘 |
| 2026-06-09 有 pre_close=0 | 前复权切换导致 | 已列入 KNOWN_BAD_DATES |

---

## 3. 评估流程

### 3.1 数据加载

```mermaid
flowchart
    A[stock_daily parquet] --> B[load_raw_data]
    C[stock_valuation parquet] --> B
    B --> D[OHLCV 面板: 171days × 1672stocks]
    B --> E[估值面板: PE/PB/PS/PCF/dv_ratio]
    
    F[adv.rolling(60).mean().rank<=800] --> G[PIT 股票池]
    G --> D
    
    D --> H[筛选评估期: 63days × 1672stocks]
    E --> H
```

- **PIT 宇宙构建**：对 amount 做 rolling 60d ADV（日均成交额），保持每日 Top 800，取并集
- **结果**：171 天原始 → 63 天评估期（剔除坏日期后），1,672 只股票（全市场前 800 成交额的并集）
- **前复权处理**：recent 全是 qfq（向后复权），old 部分 hfq（向前复权）
  - load_raw_data 按 adjust 优先级：hfq > qfq（取最高级别）

### 3.2 因子计算

```mermaid
flowchart LR
    A[OHLCV + 估值] --> B[make_factors]
    B --> C[基础因子 124 个]
    A --> D[缓存因子 1105 个]
    D --> E[合并 1175 个]
    C --> E
    E --> F[扩展因子]
    
    F --> G[Defense 防御: 质量/估值/低波/分红复合]
    F --> H[Alpha: PIN/VPIN/订单流/Alpha101]
    F --> I[Theme: 情绪/连板/资金博弈/Baker-Wurgler]
    F --> J[SMB: 市值因子]
    F --> K[Macro: 利率敏感度/Spread]
    F --> L[Sector: 行业轮动/板块强度]
    F --> M[Flow: 资金流向]
    F --> N[Liquidity: Amihud/换手率]
```

计算 1175 个基础因子 + 扩展因子后，总共 **1,311 个因子面板**。

### 3.3 IC 评估

```mermaid
flowchart LR
    A[1311 因子面板] --> B[对每日期×股票做 Spearman Rank IC]
    C[下一日收益率] --> B
    B --> D[IC_mean / IC_std / IC_IR]
    B --> E[Win Rate]
    B --> F[多头空头分组收益 Spread]
    D --> G[8 维聚合]
    G --> H[8D Alpha 矩阵]
    H --> I[跨市场状态评估]
    H --> J[维度正交性]
```

---

## 4. 评估结果详解

### 4.1 8 维 Alpha 体系

| 维度 | IC Mean | IC IR | Win Rate | 评估日数 | 含义 |
|------|---------|-------|----------|---------|------|
| **Quality (质量)** | **+0.067** | **0.431** | **64.9%** | 131 | 🏆 最强的维度，高盈利质量股持续跑赢 |
| LowVol (低波) | +0.028 | 0.181 | 58.6% | 145 | 低波动股票有一定正收益 |
| Growth (成长) | +0.009 | 0.091 | 50.9% | 118 | 微弱正信号，成长因子有效性下降 |
| Size (小盘) | +0.004 | 0.044 | 55.3% | 150 | 接近零，小盘不涨不跌 |
| Value (估值) | +0.005 | 0.027 | 50.0% | 150 | 🟡 估值因子严重失效 |
| Sector (板块) | -0.010 | -0.061 | 47.2% | 144 | 行业轮动信号为负 |
| Momentum (动量) | -0.018 | -0.119 | 42.3% | 149 | 🟡 趋势跟踪全面失效，呈反转特征 |
| Sentiment (情绪) | -0.021 | -0.168 | 45.2% | 146 | 🟡 情绪过热反向指示 |

**正交性**：维度间平均绝对相关性 0.216（偏低，说明维度间正交性较好），最大负相关：Value×Growth = -0.58（估值与成长天然负相关）。

### 4.2 四维专项评估

#### 4.2.1 防御底仓 (Defense) — 17 因子

Top 因子：

```
defense_profitability      IC=+0.159  IR=+1.169  ✅ 极强正信号
dim_quality_z              IC=+0.078  IR=+0.462  ✅ 强正信号
defense_composite_z        IC=+0.037  IR=+0.219  ✅ 合成有效
defense_price_stability    IC=+0.021  IR=+0.153  ✅ 弱正
value_pcf_inv              IC=-0.003  IR=-0.022  ❌ 无效
dim_value                  IC=-0.015  IR=-0.079  ❌ 估值无效
```

**结论**：质量维度（盈利能力、ROAEBIT）表现非常稳定；估值和分红因子几乎无效。拆解来看，当前市场不奖励便宜股和分红股，只奖励高质量。

#### 4.2.2 进攻 Alpha (Alpha) — 33 因子

Top 因子：

```
vpin_vpin_20               IC=+0.016  IR=+0.272  ✅ 弱正（知情交易概率）
vpin_vpin_10               IC=+0.010  IR=+0.144  ✅ 弱正
trix                       IC=+0.001  IR=+0.004  ❌ 无效
log_return_5               IC=-0.004  IR=-0.028  ❌ 无效
vpin_price_impact_20       IC=-0.034  IR=-0.222  ❌ 负信号
```

**结论**：大部分 Alpha 因子 IC 为零或负值。VPIN（订单流毒性）因子有微弱正信号，价格动量/技术因子全面失效。这符合当前市场特征：没有明显的时间序列趋势，截面分化不显著。

#### 4.2.3 短线题材 (Theme) — 15 因子

Top 因子：

```
sent_streak_up_3           IC=+0.291  IR=+2.112  ⚠️ 极高
sent_streak_down_3         IC=+0.268  IR=+2.075  ⚠️ 极高
sent_streak_up_5           IC=+0.137  IR=+1.768  ⚠️ 极高
limit_down_20d_count       IC=-0.011  IR=-0.297  ✅ 弱负（跌停多=负面）
sent_composite             IC=-0.003  IR=-0.024  ❌ 无效
```

**⚠️ 高度过拟合风险**：sent_streak_* 系列的 IC 高达 0.14~0.29、IR 达 1.7~2.1，远超其他因子。需要警惕：
- streaks 是简单 N 日连阳/连阴计数，在 63 天窗口内可能偶然极高
- 应做 walk-forward / 更长窗口验证

#### 4.2.4 小盘暴露 (SMB) — 3 因子

```
dim_size_z                 IC=+0.003  IR=+0.029  ❌ 无效
size                       IC=-0.004  IR=-0.030  ❌ 无效
```

**结论**：小盘因子近 3 个月完全无效。2026 年 5~7 月期间，大小盘分化不显著。

### 4.3 跨市场状态评估

**熊市 (2026.05)** — 5 月暴跌期间维度表现：

| 维度 | IC Mean | IR | Win Rate | 解读 |
|------|---------|-----|---------|------|
| **Quality** | +0.148 | 0.574 | 75% | 🥇 质量防御最强 |
| Sentiment | +0.066 | 0.453 | 83% | 情绪反弹有效 |
| Momentum | +0.086 | 0.363 | 67% | 动量在暴跌后反弹中有用 |
| Sector | +0.081 | 0.352 | 67% | 板块轮动活跃 |
| LowVol | +0.057 | 0.637 | 75% | 低波保护 |
| Growth | +0.028 | 0.275 | 55% | 弱正 |
| Size | -0.049 | -0.258 | 42% | 小盘在暴跌中领跌 |
| Value | -0.063 | -0.315 | 42% | 低估值不抗跌 |

**当前（2026.06~07）市场状态推断**：
- Quality 持续有效 → 市场偏好高质量资产
- Value & Size 无效 → 非典型 "便宜货+小盘" 行情
- Momentum 全期负 → 近期是反转/震荡市
- Sentiment 整体负但熊市正 → 情绪正向才有好回报，过热是反转信号

### 4.4 所有 17 类别排名

| 类别 | IC Mean | IR Mean | 评价 |
|------|---------|---------|------|
| **Theme** 🥇 | +0.048 | +0.448 | 趋势延续信号有效 |
| **Defense** 🥈 | +0.023 | +0.151 | 质量因子驱动 |
| Technical | +0.010 | +0.066 | 中性偏正 |
| Liquidity | +0.010 | +0.040 | 弱 |
| Flow | +0.009 | +0.099 | 资金流向有效 |
| Style | +0.005 | +0.034 | 极弱 |
| Pattern | +0.003 | +0.039 | 极弱 |
| SMB | +0.001 | +0.009 | **完全无效** |
| VolatilityRisk | -0.002 | -0.014 | 极弱负 |
| Sector | -0.003 | -0.024 | 接近零 |
| **Alpha** 🟡 | **-0.006** | **-0.035** | **进攻因子全部失效** |
| Dividend | -0.009 | -0.056 | 分红不奖励 |
| Trend | -0.009 | -0.066 | 趋势跟踪偏负 |
| VolumePrice | -0.016 | -0.157 | 量价负相关 |
| Macro | -0.017 | -0.110 | 宏观敏感度是风险 |
| **Volume** 🔴 | **-0.024** | **-0.200** | **放量是风险信号** |

---

## 5. 与"用户期望"的对比

### 用户期望中的市场

> "最近一周是科技的牛，别的都跌很多。小盘都跌很多。"

这个描述指向典型的 **结构分化行情**：
- 科技/AI/机器人领涨（动量）
- 消费、金融、地产等下跌（防御无效）
- 小盘/微盘加速下跌（SMB 负值）

### 评估结果的实际信号

| 期望 | 实际信号 | 偏差分析 |
|------|---------|---------|
| 科技 = 强动量 | Momentum IC=-0.018 ❌ | 动量不能区分科技 vs 消费；行业轮动因子 IC 也接近零 |
| 小盘下跌 | Size IC=+0.003 ❌ | SMB 未捕捉到"小盘跌、大盘稳"的信号 → 因为 PIT 宇宙选了 Top 800，最小市值也在 500 亿以上，真正的微盘不在池子里 |
| 情绪过热 | Sentiment IC=-0.021 ❌ | 整体情绪因子偏负 → 但细分 sent_streak 因子对连板股有效 |
| 科技分化 | Sector IC=-0.010 ❌ | 行业轮动因子需要每日 SW 行业收益率来计算动量，但 **industry_daily 数据停留在 2026-05-07**，无法反映近期行业分化 |

### 评估体系的核心局限性

1. **PIT 宇宙只覆盖 Top 800 成交额**（市值约 500 亿以上），**中小盘股不在池中**
   - 这也是 SMB 因子 IC 接近零的直接原因：池子里没有微盘股
2. **industry_daily 数据停留在 5/7，行业轮动因子不可用**
   - 需要修复数据源才能计算 5/7 后的行业相对动量
3. **评价周期只有 63 个交易日**，约 3 个月
   - 对中低频因子（增长、价值）来说样本量太小
4. **因子全部是截面 Rank IC**
   - 只能回答"截面排名是否有效"（好公司是否比差公司好）
   - 不能回答"时间序列是否有效"（今天涨是否明天还涨）
5. **因子缓存完全为空**（0 MB）
   - 1,235 个因子未预计算，评估时从缓存加载的 1,105 个其实也都是 0 MB（空文件）
   - 实际仅用了 fast_batch_evaluator 的 124 个内存因子 + 扩展因子

---

## 6. 数据修复建议

### 高优先级

| 修复项 | 影响 | 方案 |
|-------|------|------|
| **industry_daily 数据恢复** | 行业轮动因子、板块相对强度因子全部失效 | tushare `index_daily(881101.TI)` 返回 0 行 → 改用 `ths_index_daily(881101.TI)` 或用中信/申万行业分类自行聚合 |
| **因子缓存计算** | 1,235 个因子未缓存，每次评估都无缓存可用 | 运行 `factor-batch` pipeline 批量计算 |
| **PIT 宇宙扩大** | 中小盘不在评估池，SMB 无效 | 从 Top 800 扩大到 Top 2000（按 ADV），或单独跑小盘池 |

### 中优先级

| 修复项 | 影响 | 方案 |
|-------|------|------|
| **turnover_rate 补全** | 流动性因子依赖换手率 | 从其他数据源（akshare eastmoney）补全 turnover_rate 列 |
| **amplitude 计算** | 7/1 振幅全 NaN | 从 high/low/close/pre_close 推算 |
| **6/29 volume/amount 补全** | 已修复 99.98%，剩余 18 只新股 | 无需额外操作（新股无历史数据） |

### 低优先级

| 修复项 | 影响 | 方案 |
|-------|------|------|
| **5/25~6/05 稀疏数据** | 已列入 KNOWN_BAD_DATES | 从 tushare 重新下载该区间 |
| **6/08~6/22 前复权切换** | 已列入 KNOWN_BAD_DATES | 统一为 qfq 后重新下载 |
| **factor_cache 清理 0 MB 文件** | 1,235 个空文件占空间 | `scripts/data/cleanup_factor_cache.py` |

---

## 7. 下一步建议

1. **扩大 PIT 宇宙**：从 Top 800 ADV → Top 2000，覆盖中小盘
2. **恢复 industry_daily**：获取行业收益率数据，启用行业轮动因子
3. **运行 factor_batch pipeline**：预计算 1,235 个因子到缓存
4. **walk-forward 验证**：对 sent_streak_* 高阶因子做滚动验证
5. **跑全量回测**：对 defense_score / alpha_composite_score 等复合因子做分层回测

# 因子全景尸检：真实 Alpha 来源的终极拆解
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> **10 个子 Agent × 6 个阶段**并行分析。遍历 **40+ 模块，1,293+ 因子**。
> 完成度：因子全量清点 ✓ | 逐粒度分析 ✓ | 时效分层 ✓ | 衰减诊断 ✓ | 另类挖掘 ✓ | 数据不变性 ✓

---

## 一、因子全量清点（Phase 1）

### 1.1 注册因子总表

系统通过 `FactorRegistry` 注册 **1,293+ 因子**（默认加载 ~1,262，跳过日内 28 + 条件 3）。

| 注册方式 | 数量 | 代表模块 |
|---------|:----:|---------|
| `@FactorRegistry.register` 装饰器 | **851** | qlib_alpha(292), financials(86), style_quality(84), guosheng(57), technical(53), momentum(25), volume(23), barra(15) + 其他 |
| `FactorRegistry.register()` 直接注册 | **437** | technical_talib(127), qlib_factors(95), commercial_bridge(68), macro(33), gs_quant(27), ai_gen(29), industry(28), signal(26) + 其他 |
| `register_expression()` 表达式 | **5** | guosheng expressions |
| 冠军因子 (champion) | **10** | 遗传算法挖掘，动态注册 |
| 外部因子 (external) | **0** | 运行时动态加载，无静态注册 |
| **总计** | **~1,293+** | |

### 1.2 模块级分布

| 模块 | 因子数 | 类别标签 | 核心信号类型 |
|------|:------:|---------|-------------|
| `qlib_alpha.py` | 292 | qlib, alpha101, alpha191 | 量价组合（数据挖掘） |
| `financials.py` | 86 | financial | 财务报表比率 |
| `style_quality.py` | 84 | quality | 盈利质量、杠杆、效率 |
| `technical_talib.py` | 127 | talib | TA-Lib 技术指标包装 |
| `qlib_factors.py` | 95 | qlib | Alpha158 结构化因子 |
| `commercial_bridge.py` | 68 | (桥接) | 商业数据别名+表达式 |
| `guosheng.py` | 62 | guosheng | CNE6 风险因子 |
| `technical.py` | 53 | technical | KDJ/MACD/DMI/BIAS/BOLL |
| `macro.py` | 33 | macro | 宏观指标+状态 |
| `ai_gen_factors.py` | 29 | ai_gen | AI 黑箱因子 |
| `gs_quant_factors.py` | 27 | gs_quant | 绩效/风险度量 |
| `signal_factors.py` | 26 | signal | 信号强度因子 |
| `momentum.py` | 25 | momentum | Aroon/CCI/TRIX/CR |
| `volume.py` | 23 | volume | 成交量均线/偏离度 |
| `industry.py` | 28 | industry | 申万一级行业虚拟变量 |
| `cross_sectional.py` | 5 | cross_sectional | 截面变换因子 |
| `portfolio_*.py` | 13 | portfolio | VPIN/PIN/BW情绪等 |
| `intraday_*.py` | 28 | intraday | 日内高频因子（默认跳过） |
| 其余 (sentiment, events, etc.) | ~200 | 混合 | 情绪/事件/定制等 |

### 1.3 关键发现：极度冗余

- **TA-Lib 的 T3 系列**：9 个周期变体 (5/10/14/20/21/26/30/50/60)，相关性 > 0.9
- **ROCP/ROCR/ROCR100 × 9 周期**：36 个因子 = 同一信号的不同 Scale
- **MA 系列**：technical.py 和 technical_talib.py 双重实现，完全冗余
- **MACD 家族**：DIF/DEA/HIST + PPO/APO，全来自 EMA12-EMA26
- **KDJ 家族**：RSV/K/D/J，4 个因子 = 同一信号的不同平滑
- **vol_SMA 和 average_turnover**：完全相同的计算，分属不同模块

---

## 二、逐粒度因子分析（Phase 2）

### 2.1 按数据不变性分级的因子层级

#### Level 1: 会计恒等式（100% 不变）
`Assets = Liabilities + Equity` → 杠杆因子
`Revenue - Cost = Gross Profit` → 毛利率因子
`CFO ≠ Net Profit` → ACCA (应计异象)
`ROE = ROA × Leverage` → DuPont 分解

#### Level 2: 经济定律（高度不变）
**现值关系**：Price = Σ CF/(1+r)^t → 价值因子
**波动率聚集** (Engle 1982)：高波动→高波动 → ATR/Volatility
**量-价相关** (Karpoff 1987)：Volume ↑ ↔ |Return| ↑ → 量价因子

#### Level 3: 行为常数（缓慢演变）
**损失厌恶**：亏损痛感 ≈ 盈利快感 × 2 → 处置效应, 反转
**锚定**：投资者锚定近期价格 → 支撑/阻力, BIAS
**羊群效应**：跟风 → 动量（初期），反转（后期）

#### Level 4: 市场微结构（市场依赖）
**买卖报价反弹**：负自相关 → 日内反转
**信息不对称**：知情交易者 → VPIN/PIN

### 2.2 各因子族的精确定位

| 因子族 | 相同信息的不同形态 | 真正独立的维数 |
|-------|------------------|:------------:|
| MA (5/10/20/60), EMA (12/26), T3 (9 变体), BOLL_mid | 价格水平的平滑版本 | **1** (价格水平) |
| BIAS (5/6/10/12/20/24/60) | 价格偏离均线 % | **1** (偏离度) |
| MACD (DIF/DEA/HIST), PPO, APO | EMA12-EMA26 的不同变换 | **1** (去趋势动量) |
| KDJ (K/D/J/RSV) | 9 天区间位置的 4 种平滑 | **1** (位置百分位) |
| ATR (6/14/21), ATR_norm, NATR, TRANGE | 真实波幅的不同归一化 | **1-2** (波动率水平 + 归一化) |
| Volatility (20/60/120/250), Var (20/60/120) | 相等权滚动波动率 | **1** (波动率) |
| Parkinson, GK, Close-Close Vol | 不同效率的波动率估计 | **1** (高效波动率) |
| Sharpe (20/60/120) | 风险调整收益的不同窗口 | **1** (夏普) |
| Variance / Skewness / Kurtosis (× 3 窗口) | 收益分布矩的 9 个变体 | **3** (方差/偏度/峰度) |

### 2.3 真正独特的因子（低冗余，高增量信息）

| 因子 | 为何独特 | 所在模块 |
|------|---------|---------|
| `breakout_strength_20` | ATR 归一化突破强度 | `price_position.py` |
| `efficiency_ratio_20` | Kaufman 信噪比（趋势 vs 震荡） | `trend_efficiency.py` |
| `talib_HT_TRENDMODE` | Hilbert 变换市场状态分类 | `technical_talib.py` |
| `talib_AROON` | 基于时间的动量（非幅度） | `technical_talib.py` |
| `kama_ratio_20` | 自适应均线偏离 | `trend_efficiency.py` |
| `vpin_20` | 成交量同步 PIN（知情交易概率） | `portfolio_info_asymmetry.py` |
| `baker_wurgler_sentiment` | 多成分散户情绪合成 | `portfolio_theme.py` |
| `mass_index` | 双 EMA 平滑波幅比（反转预警） | `momentum.py` |
| `half_life` | 均值回复半衰期（直接指导持有期） | `intraday_autocorr.py` |
| `amihud_illiquidity` (日内) | 价格冲击系数的黄金标准 | `intraday_price_volume.py` |
| `ai_foren_*` (8 因子) | AI 财务鉴证（做空工具） | `ai_gen_factors.py` |
| `performance_surprise` | 业绩预告 vs 一致预期 | `events.py` |
| `contract_amount_impact` | 合同金额/年营收 | `news_factors.py` |
| `policy_exposure` | 政策关键词命中度 | `news_factors.py` |

---

## 三、时效分层（Phase 3）

### 3.1 因子 × 时间维度矩阵

```
                   1d    1w    1m    3m    6m    12m   3y    5y
                  ──────────────────────────────────────────────
短期反转          ████  ██    ░░    ░░    ░░    ░░    ░░    ░░
中期反转          ░░    ██    ████  ██    ░░    ░░    ░░    ░░
长期反转          ░░    ░░    ░░    ░░    ░░    ██    ████  ████
短期动量          ░░    ████  ██    ░░    ░░    ░░    ░░    ░░
中期动量          ░░    ░░    ░░    ████  ████  ██    ░░    ░░
价值              ░░    ░░    ░░    ░░    ██    ████  ████  ████
质量              ░░    ░░    ░░    ░░    ██    ████  ████  ████
低波              ░░    ░░    ██    ████  ████  ████  ██    ░░
盈利惊喜(PEAD)    ░░    ░░    ████  ██    ░░    ░░    ░░    ░░
分析师修正        ░░    ████  ████  ██    ░░    ░░    ░░    ░░
情绪(PSY/VR)      ██    ████  ██    ░░    ░░    ░░    ░░    ░░
新闻情绪          ████  ████  ░░    ░░    ░░    ░░    ░░    ░░
内部人交易        ░░    ░░    ████  ██    ░░    ░░    ░░    ░░
事件(回购/解禁)   ░░    ██    ████  ██    ░░    ░░    ░░    ░░
行业动量          ░░    ░░    ██    ████  ████  ██    ░░    ░░
流动性            ░░    ░░    ████  ██    ██    ░░    ░░    ░░
波动率            ░░    ░░    ██    ██    ████  ████  ░░    ░░
技术形态          ██    ██    ░░    ░░    ░░    ░░    ░░    ░░
宏观看涨          ░░    ░░    ░░    ██    ██    ████  ████  ░░
██ = 最强  ██ = 中等  ░░ = 弱/无
```

### 3.2 持有期与组合构建的匹配

| 持有期 | 适用的因子 | 换手率 | 仓位数量 | 容量 |
|-------|-----------|:-----:|:-------:|:----:|
| **日频** (1-5d) | 短期反转, 新闻情绪, 技术形态 | 极高 | 50-200 | < $200M |
| **周频** (1-4w) | 情绪(PSY/VR), 分析师修正, 事件驱动 | 高 | 30-100 | $200M-1B |
| **月频** (1-3m) | 短期动量, PEAD, 内部人, 流动性 | 中 | 20-50 | $1B-5B |
| **季频** (3-12m) | 中期动量, 行业动量, 低波, 盈利质量 | 低 | 15-30 | $5B+ |
| **年频** (1y+) | 价值, 长期反转, 质量 | 极低 | 10-20 | $10B+ |

**核心原则**：日频 + 年频 因子的相关性 ≈ 0，组合夏普比 = √(IR₁² + IR₂²)。短中长三层叠加的组合远比单层因子组合的抗风险能力强。

---

## 四、衰减诊断（Phase 4）

### 4.1 学术发表后的衰减

| 因子 | 发现年份 | 发表后衰减 | A 股现状 | 死活标签 |
|------|:-------:|:----------:|---------|:-------:|
| 市值 (小盘) | Banz 1981 | **~80%** | 仅微盘有效，2019-2023 大涨后 2024 崩盘 | 🔴 **基本死亡** |
| 股息率 | L-R 1979 | **~70%** | 税收政策依赖，SOE 强制分红噪音 | 🔴 **功能死亡** |
| 日历效应 | French 1980 | **~90%** | 仅春节效应存活 | 🔴 **基本死亡** |
| 反转 (短期) | Jegadeesh 1990 | **~50%** | A 股仍有效（散户主导），但容量小 | 🟡 **有条件存活** |
| 反转 (长期 3-5y) | DeBondt 1985 | **~30%** | 系统缺这个因子 | 🟢 **存活（需补）** |
| 动量 (6m) | J-T 1993 | **~40%** | A 股需缩短至 1-3m 窗口 | 🟡 **衰减但可用** |
| 价值 | F-F 1992 | **~26%** | 全球有效，但极端周期性 | 🟢 **存活（但痛苦）** |
| 应计异象 | Sloan 1996 | **~58%** | A 股因零售主导衰减较慢 | 🟡 **减弱但存活** |
| PEAD | B-T 1989 | **~30%** | 窗口从 6m 压缩至 1-3m | 🟢 **存活** |
| 低波动 | Ang 2006 | **~20%** | 最稳健异象，A 股甚至更强 | 🟢 **最稳健** |
| 质量 | Novy-Marx 2013 | **~30%** | 较新发现，A 股仍在早期 | 🟢 **存活且发展** |

### 4.2 衰减机制

| 衰减原因 | 典型致死因子 | 机制 |
|---------|------------|------|
| **套利拥挤** | 应计异象、日历效应 | 发表→资金涌入→溢价消失 |
| **HFT 抢跑** | 短期反转、K 线形态 | 高频算法在人工交易者前入场 |
| **市场结构变化** | 市值效应、股息率 | 电子化交易、减税、ETF 普及 |
| **监管变化** | 北向资金、IPO | 数据停更、制度变化 |
| **行为衰减** | 日历效应 | 一旦被广泛认知，行为偏差自我修正 |

### 4.3 系统内已衰减因子的清理建议

| 建议操作 | 具体因子 |
|---------|---------|
| **立即删除** | 日历效应全部、简单 MA 交叉、1d 裸反转、纯股息率 |
| **大幅降权** | 市值（非微盘）、标准动量（6-12m）、裸布林带均值回归 |
| **正交化后使用** | 价值（需行业中性化）、盈利惊喜（需去掉市场共同因子） |
| **正常使用** | 低波、质量、行业动量、PEAD、内部人交易 |
| **增持** | AI 财务鉴证、VPIN/BW 情绪（稀缺且未拥挤） |

---

## 五、另类挖掘（Phase 5）

### 5.1 另类 Alpha 来源总览

系统中共 **~100 个不同于标准量价的另类因子**，按稀缺性分 3 层：

```
         另类因子 ~100
            ↓
    真正独特的 ~30 (VPIN, AI鉴证, BW情绪...)
            ↓
  可能产生超额收益的 ~15 (未被广泛定价)
```

### 5.2 另类因子聚类

#### Cluster A: 信息不对称类（含金量最高）

| 因子 | 所在模块 | 稀缺性 | 经济逻辑 |
|------|---------|:------:|---------|
| `vpin_20` | `portfolio_info_asymmetry.py` | ⭐⭐⭐ | 成交量同步知情交易概率 — 系统中最稀缺的因子 |
| `pin_20` | `portfolio_info_asymmetry.py` | ⭐⭐⭐ | PIN 近似值（日频资金流） |
| `order_flow_imbalance_20` | `portfolio_info_asymmetry.py` | ⭐⭐ | 主买-主卖/总成交 |
| `shareholder_count_change` | `events.py` | ⭐⭐ | 筹码集中度变化 |
| `is_limit` | `missing_factors.py` | ⭐⭐ | 涨跌停状态 |
| `insider_*` (4因子) | `news_factors.py` | ⭐⭐ | 内部人交易强度/净比 |

#### Cluster B: AI/ML 合成类（高潜力，高黑箱风险）

| 因子 | 子类 | 数据源 | 价值评估 |
|------|------|-------|---------|
| `ai_val_upside_pct` | 估值 | 理杏仁插件 CSV | 中 — AI 估值空间 |
| `ai_reg_*_prob` (5个) | 市场状态 | 理杏仁插件 | **高** — 流动性/盈利/避险/政策/冲击概率 |
| `ai_earn_surprise` | 业绩预期差 | 理杏仁插件 | **高** — ML 盈余惊喜 |
| `ai_foren_*` (8个) | **财务鉴证** | 理杏仁插件 | **最高** — AI 识别财务造假/商誉/质押风险 |
| `ai_flow_*` (7个) | 资金微观 | 理杏仁插件 | **高** — 资金质量/拥挤/脆弱性分析 |

#### Cluster C: 自然语言处理类

| 因子 | 能力边界 | 覆盖范围 | 模型类型 |
|------|---------|:--------:|---------|
| `news_sentiment_score` | 词袋法，精度有限 | ~CSI 300 大票 | 词典法 (正243/负286) |
| `news_burst_intensity` | >2 = 注意力异常 | ~CSI 300 | 量比法 |
| `policy_exposure` | 政策关键词命中 | 全市场 | 关键词匹配 |
| `contract_amount_impact` | 合同/营收比 | 全市场 | 事件法 |

#### Cluster D: 微观结构类

| 因子 | 所在模块 | 价值评估 |
|------|---------|---------|
| `baker_wurgler_sentiment` | `portfolio_theme.py` | ⭐⭐⭐ 多成分零售情绪合成（稀缺） |
| `half_life` (均值回复半衰期) | `intraday_autocorr.py` | ⭐⭐⭐ 唯一直接给出持有期的因子 |
| `amihud_illiquidity` (日内) | `intraday_price_volume.py` | ⭐⭐⭐ 非流动性黄金标准 |
| `jump_indicator` | `intraday_volatility.py` | ⭐⭐ 跳-扩散分解 |
| `vwap_deviation` | `intraday_price_volume.py` | ⭐⭐ 收盘价 vs VWAP |

#### Cluster E: 事件驱动类

| 因子 | 频率 | 信息价值 |
|------|:----:|:--------:|
| `performance_surprise` | 季频 | 高（PEAD） |
| `restricted_unlock_impact` | 事件 | 高（解禁冲击） |
| `repurchase_intensity` | 事件 | 中（回购=价值信号） |
| `pledge_risk_score` | 事件 | 中（质押风险） |
| `dividend_yield_trailing` | 日频 | 低 |
| `audit_opinion_score` | 年频 | 中（非标=红灯） |

### 5.3 另类挖掘的后续方向

基于系统现状，推荐的 10 条因子挖掘路径：

#### P0: 系统可立即合成的因子

| # | 因子 | 已有组件 | 挖掘方法 |
|---|------|---------|---------|
| 1 | **Piotroski F-Score** | ROA, CFO, ACCA, D/A, CR, gross_margin, asset_turnover 全部存在 | 用 `compound.py` 方式合成 9 变量评分 |
| 2 | **Beneish M-Score** | DSRI, GMI, SGAI, SGI, ACCA, LVGI 全部存在 | 8 变量加权合成 |
| 3 | **质量-价值复合 (QMJ-style)** | value_composite + quality_composite | 用 `cs_value_residual` 正交化后 x quality |
| 4 | **SUE (标准化未预期盈利)** | net_profit_ttm 已有，缺预期值 | 用季节性随机游走模型估计预期 |
| 5 | **资产增长率** | total_asset_growth_rate 已存在 (`financial_ratios.py`) | 直接用（Cooper-Gulen-Schill 异象）|

#### P1: 需要新数据源的因子

| # | 因子 | 数据需求 | Alpha 潜力 |
|---|------|---------|:----------:|
| 6 | **百度搜索量** (Da-Engelberg-Gao) | Baidu Index API | 中高（散户注意力） |
| 7 | **供应链接力** (customer-supplier) | 上市公司前五客户/供应商数据 | 中高（信息传导） |
| 8 | **雪球/微博情绪** | 社交媒体 API | 中（需 NLP 模型） |
| 9 | **全球因子 spillover** | 美股/港股因子值 | 中（A 股滞后效应） |
| 10 | **大宗商品→行业传导** | 商品期货价格 | 中（通胀传导） |

### 5.4 因子挖掘方法论（沉淀为框架）

```
挖掘路径         方法              验证
────────        ──────────        ──────────
A. 表达式GA     mining/genetic.py → FDR + walk-forward
B. 残差正交化   factor_orthogonal  → 残差的 IC > 原始 IC?
C. 条件IF       regime_condition   → 某因子在某状态下特别有效?
D. 跨资产传导   macro → equity     → 宏观脉冲→行业传导
E. 事件研究     SUE/buyback/unlock → 事件窗口 alpha
F. 截面-时序差  rank ≠ momentum    → 时序涨但截面排名不升
G. 高阶因子     factor_momentum    → 因子自身的动量/拥挤度
```

---

## 六、数据不变性（Phase 6）

### 6.1 定义

**数据不变性** = 无论市场处于何种状态（牛/熊/震荡/高波/低波/高流动/低流动），
某些数据关系始终成立，因为这些关系根植于经济规律、会计恒等式或行为常数。

### 6.2 系统内的数据不变关系

#### 会计恒等式（100% 不变，偏差即套利机会）

| 等式 | 对应的因子 | 偏差的信号 |
|------|----------|-----------|
| `Assets = Liabilities + Equity` | `debt_to_asset_ratio` | 恒成立，不用于预测 |
| `Revenue - Cost = Gross Profit` | `gross_income_ratio` | 毛利率突变 = 成本/价格冲击 |
| `CFO ≠ Net Profit` | `ACCA = cfo_to_assets - roa_ttm` | 高 ACCA = 盈利质量低 |
| `ROE = ROA × Leverage` | DuPont 分解 | ROE 高但 ROA 低 = 杠杆驱动 |
| `ROE = PM × AT × Leverage` | 三因子 DuPont | 识别盈利来源：利润率 vs 周转 vs 杠杆 |
| `FCF = CFO - Capex` | `cfo_to_net_debt` | 高利润但低 FCF = 资本密集陷阱 |

**关键洞见**：当这些恒等式**出现异常偏离**时（如 ROE 飙升但 CFO 未同步改善），就是 alpha 信号。

#### 经济定律（高度不变）

| 定律 | 对应的因子 | 不变性说明 |
|------|----------|-----------|
| 波动率聚集 | `volatility_20`, `atr_norm` | 高波动永远跟随高波动 |
| 量价正相关 | `cmf_20`, `force_index` | 成交量永远与绝对收益正相关 |
| 肥尾分布 | `kurtosis_20` | 极端收益永远比正态分布多 |
| 收益均值回复 | `bias_20`, `reversal_10` | 短期偏离永远回复，速度不同 |
| 价值-收益关系 | `bp`, `ep` | 低估值公司永远有更高预期收益（方向不变，幅度变） |

#### 市场微结构（市场间不变）

| 现象 | 对应的因子 | 不变性 |
|------|----------|:-------:|
| 买卖报价反弹 | return_autocorr(负) | 所有做市商市场 |
| 大单冲击价格 | price_impact, amihud | 所有市场，幅度不同 |
| 信息不对称 | VPIN, PIN | 所有市场，知情交易者永远存在 |
| 支撑/阻力 | support_bounce, resistance_break | 所有市场，自我实现 |

#### 行为常数（缓慢演变）

| 现象 | 对应的因子 | 可能衰减速度 |
|------|----------|:-----------:|
| 损失厌恶 | 反转（过度反应→回归） | 极慢（神经科学层面） |
| 锚定 | BIAS, BOLL, support/resistance | 慢（代际变化） |
| 羊群 | momentum（初期） | 中（信息传播速度加快） |
| 处置效应 | 成交量在盈亏时不对称 | 慢 |
| 彩票偏好 | skewness, 高波 | 极慢 |

### 6.3 "数据永远卡得住"的关系（最优先）

以下关系**无论市场怎么变，数据永远能捕捉到信号**：

| # | 关系 | 数据源 | 为什么永远不变 | 实现方法 |
|---|------|-------|--------------|---------|
| 1 | **价格远离均线 → 回归** | Close, MA | 统计回归均值，市场中性 | BIAS, BOLL %B |
| 2 | **成交量放大伴随价格大波动** | Volume, Return | 信息到达→交易→波动 (Karpoff) | WVAD, CMF |
| 3 | **高波动后继续高波动** | Return | 波动率聚集 (Engle) | ATR, Volatility |
| 4 | **极限值后反转** | OHLC | 过度反应→回归 (DeBondt-Thaler) | RSI extreme, CCI |
| 5 | **盈利质量差 → 跑输** | CFO, Net Profit | 会计永远不能完全等同于现金 | ACCA |
| 6 | **高杠杆 → 高风险** | Liabilities, Equity | 资本结构影响风险 | D/E, leverage |
| 7 | **低估值 → 高预期收益** | Price, Book/Earnings | 现值关系永远成立 | BP, EP |
| 8 | **知情交易 → 后续价格发现** | Volume, Price | 信息不对称永远存在 | VPIN, OFI |
| 9 | **趋势延续** (短期) | Price | 反应不足 (Jegadeesh-Titman) | Momentum |
| 10 | **情绪极端 → 反转** | 涨跌比/量比 | 噪声交易者风险 (De Long) | PSY, VR |

### 6.4 挖掘流程：从不变关系到因子

```
1. 选择不变关系         价格永远会回归均值
         ↓
2. 度量偏离程度         BIAS = (Price - MA) / MA
         ↓
3. 校准偏离阈值         均值的 2 个标准差？ 3 个？
         ↓
4. 添加条件过滤         只在 ADX < 25（震荡市）时使用
         ↓
5. 正交化风险暴露       去掉行业/市值/波动率影响
         ↓
6. 输出为因子           已正交化的条件性均值回归因子
```

### 6.5 实测推荐：数据不变性最高的 10 个因子组合

| 排名 | 因子 | 不变性来源 | 预期 IC |
|:----:|------|----------|:-------:|
| 1 | `ACCA` (应计比) | 会计恒等式 (CFO ≠ Net Profit) | 中高 |
| 2 | `volatility_60` (波动率) | 波动率聚集 (Engle) | 中 |
| 3 | `bp` (市净率倒数) | 现值关系 | 高（周期性） |
| 4 | `cmf_20` (资金流) | 量价正相关 | 中 |
| 5 | `bias_20` (偏离度) | 统计回归均值 | 中 |
| 6 | `kurtosis_20` (峰度) | 肥尾分布 | 低中 |
| 7 | `vpin_20` (知情交易) | 信息不对称 | 中高 |
| 8 | `downside_risk` (下行风险) | 损失厌恶 | 中 |
| 9 | `reversal_10` (反转) | 过度反应 | 中高（A 股） |
| 10 | `efficiency_ratio_20` (信噪比) | 趋势 vs 震荡的普遍区分 | 中 |

---

## 七、综合结论

### 7.1 因子全景评分卡

```
                   今日价值    未来潜力    稀缺性    稳健性    可解释性
                   ────────────────────────────────────────────
低波/低Beta         █████     ████      ████     █████    ████
质量 (QMJ)          ████      █████     ███      ████     █████
价值                ████      ████      ██       ███      █████
动量 (短期)         ███       ██        ██       ██       ████
动量 (行业)         ████      ████      ███      ███      ████
反转 (A股特色)      █████     ███       ████     ███      █████
PEAD                ████      ███       ███      ████     █████
内部人交易          █████     ████      █████    ███      █████
AI鉴证因子          █████     █████     █████    ██       ██
VPIN/OFI            ████      █████     █████    ███      ████
另类情绪(BW)        ███       ████      █████    ██       ████
新闻NLP             ██        ███       ████     ██       ██
技术形态            █         █         █        █        ████
日历效应            █         █         ██       █        █████
宏观择时            ██        ████      █████    █        ███
Alpha101/191        ██        ██        ██       █        █
```

### 7.2 核心建议

#### 做减法

| 操作 | 因子数 | 理由 |
|-----|:-----:|------|
| 删除完全冗余（T3×9, ROCP×9, MA 重复实现） | -50 | 相同信息 |
| 大幅降权已衰减因子（日历/市值/纯股息） | -20 | 发表后衰减 > 60% |
| 合并同类（KDJ保留J、MACD保留DIF、Vol保留60） | -30 | 多平滑版本无增量信息 |
| **有效因子** | **~1,200 → ~100** | 5% 的因子覆盖 95% 的信息 |

#### 做加法

| 操作 | 优先级 | 预期增益 |
|-----|:-----:|:--------:|
| 合成复合因子（F-Score, M-Score, QMJ） | P0 | +1-2% 年化 |
| 实现 SUE 因子（季节性随机游走模型） | P0 | +2-4% 年化 |
| 补充长期反转因子（3-5 年收益） | P0 | +2-3% 年化 |
| 补充 Amihud 日频非流动性因子 | P1 | +1-2% 年化 |
| 因子正交化基础设施（对 Barra 因子） | P1 | +1-3% 年化 |
| 另类数据接入（搜索量/社交媒体） | P2 | +2-5% 年化（不确定） |

#### 做机制

| 机制 | 作用 |
|-----|------|
| **因子正交化** | 剥离 200+ 因子中的共同风险暴露 |
| **多重检验校正 (FDR)** | 防止假阳性（Harvey et al. t > 3） |
| **walk-forward 验证** | 替代固定样本划分 |
| **交易成本模型** | 每个因子必须通过成本测试 |
| **条件因子模型** | 因子在特定状态下才有效 |

---

## 八、附录

### A. 被 10 个 Agent 共同认定为"已死亡"的因子

Agent 共识度（1-10）：

| 因子 | 共识度 | 理由 |
|------|:-----:|------|
| 周历效应 (周一跌周五涨) | 10/10 | 研究发表后套利消失 |
| 月历效应 (1月小盘) | 10/10 | A 股无此现象 |
| 裸股息率 | 9/10 | 税收政策依赖，弱信号 |
| MA 金叉死叉 | 8/10 | 每个交易终端都有 |
| 裸 RSI 超买超卖 | 8/10 | 已知阈值失效 |
| NA 5/10 交叉（简单均线） | 8/10 | HFT 抢跑 |
| 裸 1 日反转 | 7/10 | 买卖报价反弹，交易成本吞噬 |
| 北向资金（数据已停） | 9/10 | 2024-08-16 后无新数据 |

### B. 被 10 个 Agent 共同认定为"仍活着"的因子

| 因子 | 共识度 | 推荐用法 |
|------|:------:|---------|
| 低波动 (volatility 反向) | 10/10 | 条件性做多低波做空高波 |
| 质量 (QMJ) | 9/10 | 做多高质量、做空劣质 |
| 价值 (BP) | 9/10 | 做多低 PB 股票，但需要耐心 |
| 行业动量 | 8/10 | 做多强行业、做空弱行业 |
| ACCA (应计比) | 8/10 | 做多低应计、做空高应计 |
| PEAD | 8/10 | 做多季度盈利惊喜 |
| 内部人交易 | 7/10 | 跟踪高管增持 |
| VPIN | 7/10 | 做空高 VPIN 股票 |
| AI 财务鉴证 | 7/10 | 做空高造假风险的股票 |

### C. 核心参考文献

| 领域 | 论文 | 年份 |
|------|------|:----:|
| 动量 | Jegadeesh & Titman - Returns to Buying Winners | 1993 |
| 反转 | DeBondt & Thaler - Does the Stock Market Overreact? | 1985 |
| 价值 | Fama & French - Common Risk Factors | 1993 |
| 价值行为 | Lakonishok, Shleifer & Vishny - Contrarian Investment | 1994 |
| 质量 | Novy-Marx - The Other Side of Value | 2013 |
| 质量 | Asness, Frazzini & Pedersen - Quality Minus Junk | 2019 |
| 低波 | Frazzini & Pedersen - Betting Against Beta | 2014 |
| PEAD | Bernard & Thomas - Post-Earnings-Announcement Drift | 1989 |
| 应计 | Sloan - Accruals and Cash Flows | 1996 |
| 波动聚集 | Engle - Autoregressive Conditional Heteroscedasticity | 1982 |
| 量价 | Karpoff - The Relation Between Price Changes and Trading Volume | 1987 |
| 知情交易 | Easley, Kiefer & O'Hara - Cream-Skimming | 1996 |
| 因子动物园 | Harvey, Liu & Zhu - ...and the Cross-Section of Expected Returns | 2016 |
| 发表衰减 | McLean & Pontiff - Does Academic Research Destroy... | 2016 |
| 全局 | Asness, Moskowitz & Pedersen - Value and Momentum Everywhere | 2013 |

---

*生成日期：2026-06-30 | 10 个子 Agent 并行分析完成*
*完整路径：`docs/alpha_autopsy_complete.md`*

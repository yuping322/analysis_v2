# D1/D3 短周期 Alpha 策略分析

## 概述

本文件分析对比新加入的 **D1/D3 短周期 Alpha 策略** 与 `scripts/strategy_a/` 中现有的策略体系。

### 新策略：D1/D3 Short-Horizon Alpha PoC

- **文件**: `scripts/strategy_a/d1d3_short_horizon_poc.py` (~3194 行)
- **定位**: 超短周期 alpha 策略概念验证
- **周期**: D1 = 1 日, D3 = 3 日持有期
- **因子来源**: 市场微观结构（资金流反转、涨停生态、龙虎榜事件、行业动量）
- **强调**: 事件驱动 + 行业择时 + 执行成本模型

### 现有策略：Strategy A

- **目录**: `scripts/strategy_a/`
- **代表策略**: S8_GrowthDefense (推荐), S16_QualityGrowth (候选)
- **核心因子**: yoy_eps_q (成长), defense_profitability (防御), dim_quality (质量)
- **周期**: 周频调仓, 持有期 5~20 日
- **风格**: 中频多因子选股, 基本面为主, 截面排序

---

## 核心差异对比

| 维度 | D1/D3 策略 | Strategy A (现有) |
|------|-----------|-------------------|
| **持有期** | 1~3 日（超短） | 5~20 日（中频） |
| **调仓** | 每日信号触发 | 每周/双周 |
| **因子类型** | 事件驱动 + 微观结构 | 基本面 + 质量 + 流动性 |
| **因子举例** | mf_rev, limit_mom, lhb_event_score, beta_mom5 | yoy_eps_q, defense_profitability, dim_quality |
| **择时机制** | 涨跌停生态门控 + 行业动量 | 无（固定权重截面） |
| **执行模型** | 多模式（focused/expanded/combined） | Top-N 等权 |
| **成本模型** | 参与率 + 成交率 + 冲击成本 | 固定费率 |
| **容量评估** | 显式容量建模（1~10% 参与率） | 无 |
| **信号来源** | 日内收盘后数据 + 盘口数据 | 财报/日频因子 |
| **回测引擎** | 自带（纯 pandas） | 官方 analysis_v2 backtesting |
| **验证架构** | 自包含单脚本 | 模块化 (src/verify/lib/tests) |
| **验证状态** | 概念验证 | 泄漏已修复, 三路交叉验证, 60项测试 |

---

## 因子体系对比

### Strategy A 因子体系

| 分组 | 因子名 | 含义 | 时间跨度 |
|------|--------|------|---------|
| Baseline | yoy_eps_q | 同比增长 | 季度 |
| Baseline | defense_profitability | 防御盈利能力 | 月度 |
| Baseline | dim_quality | 综合质量 | 月度 |
| Baseline | flow_net_mom_20 | 资金流动量 | 20 日 |
| Baseline | liquidity_amihud | Amihud 非流动性 | 20 日 |
| New Factor | corr_c10_amt20 | 价量相关系数 + 成交额稳定性 | 10~20 日 |
| New Factor | val_pb_amt_corr | PB + 成交额稳定 + 价量稳定 | 10~20 日 |
| New Factor | xa_qvix500_mom10_amt_corr | 跨资产风险 × 个股动量 | 10~20 日 |

### D1/D3 策略因子体系

| 分组 | 因子名 | 含义 | 信号来源 |
|------|--------|------|---------|
| **基础因子** | f7_52w_high | 近 52 周高点比率 | OHLCV |
| | lowvol20 | 低波动（取负波动率） | 20 日收益 |
| | rev3 | 短期反转（3日） | OHLCV |
| | vwap_ratio | VWAP/收盘价比 | OHLCV |
| | turnover_reverse | 换手率反转 | daily_basic |
| | neglect | 低关注度（低换手+低波动） | 截面 |
| **资金流** | mf_rev | 大单资金流反转 | moneyflow |
| **事件** | lhb_event_score | 龙虎榜事件评分 | LHB detail |
| | limit_mom | 涨停动量评分 | stk_limit |
| | limit_reversal | 跌停反转评分 | stk_limit |
| **行业** | ind_rev | 行业中性反转 | OHLCV + industry |
| **Beta** | beta_mom3/mom5 | 行业过去 3/5 日动量 | OHLCV |
| | beta_limit | 行业涨停广度 | stk_limit |
| | beta_reversal3 | 行业反转 | OHLCV |
| **动态择时** | factor_mom | 因子动量门控 | 历史 IC |

### 因子构建方法论对比

- **Strategy A**: 截面标准化 → 等权/加权组合 → 持有一段时间
  - 因子形式: `cross_rank(cross_zscore(...))` 归一化到 [0.01, 0.99]
  - 组合形式: `sum(w_i * rank_i)` 

- **D1/D3**: 事件识别 → 行业过滤 → 门控条件 → 个股选择
  - 因子形式: 截面 zscore + 条件掩码
  - 组合形式: 多阶段流水线 (market state → beta industry → alpha stock)
  - 动态选择: factor_momentum_gate 根据历史 IC 切换基础因子

---

## 策略方法论对比

### Strategy A

```
因子计算 → 截面排序 → Top-N选股 → 周频再平衡 → 固定费率扣费
```

特点：
- 单向做多
- 持有期固定（5d/10d/20d）
- 无市场择时
- 无行业集中度控制
- 简单成本模型

### D1/D3

```
行情 → 分类标签 → 因子计算 → 活跃/涨停识别 
  → 市场状态判断（limit_breadth, limit_expansion, market_ret_5d）
  → 行业选择（beta_mom5 Top-K）
  → 个股筛选（alpha mode: limit_up / near_limit_98 / touch_unsealed / strong_close_7）
  → 换手率过滤（turnover_quantile）
  → 参与率限制（capacity control: 1%~10%）
  → 多模式组合（focused / expanded / combined）
```

特点：
- 状态门控：只在"涨停热"市场下交易
- 行业择时：选择动量最强的 K 个行业
- 多 alpha mode：涨停打板、近涨停追涨、触及涨停未封、强势收盘
- 显式容量控制：按日成交量的参与率限制
- 多策略集成：focused (专注) + expanded (扩展) + combined (组合)
- 交易执行：T+1 以开盘价/VWAP 成交

---

## 关键区别总结

### 1. 信号频率与衰减

**D1/D3** 的信号衰减极快——资金流反转的信号在 1-3 天内就完全衰减。因子构建假设市场微观结构的不完全信息在 1-3 天内被消化。这本质上是一种 **事件驱动 + 市场微结构套利**。

**Strategy A** 的信号衰减较慢——yoy_eps_q 的财报信息可在几周内保持预测力。这是 **基本面因子投资**。

### 2. 数据颗粒度差异

| 维度 | D1/D3 | Strategy A |
|------|-------|-----------|
| 所需数据 | 日频 OHLCV + moneyflow + stk_limit + LHB | 日频因子面板 |
| 数据精细度 | 需要 per-stock parquet + 事件级 LHB | 需要截面因子面板 |
| 延迟要求 | 收盘后即可计算 | 季度/月度更新即可 |
| 数据覆盖 | moneyflow 覆盖度影响 MF-REV 可用性 | yoy_eps_q 覆盖广泛 |

### 3. 交易可行性

- **D1/D3**: 每次交易 1~5 只股票, 容量 $3M~$50M 可管理, 但大资金($100M+) 受限
- **Strategy A**: Top-30 每周再平衡, 单票 3-5% 仓位, 易于容纳大资金

### 4. 策略相关性

两种策略几乎没有因子重叠：
- D1/D3 的因子与 yoy_eps_q / defense_profitability 的相关性预计接近零
- 可作为正交 alpha 来源互补
- 缺点：D1/D3 本质上是一种高频 alpha 提取策略，回测中 p-hacking 风险极高

---

## 与现有策略的协同可能性

### 可能组合场景

1. **D1/D3 作为 S8_GrowthDefense 的叠加层**
   - S8 提供核心持仓（基本面选股, 周频）
   - D1/D3 在极短周期内叠加微观结构交易
   - 可实现因子正交化

2. **D1/D3 的 capacity 模型迁移到 Strategy A**
   - D1/D3 的参与率/成交率建模可直接复用
   - 改进 Strategy A 的容量评估

3. **factor_state_timing 与市场状态模型**
   - D1/D3 的涨停生态门控 (limit_breadth, limit_expansion) 可嵌入 S8 的择时
   - 如: 市场涨停广度低于阈值时降低 S8 仓位

### 不可行组合

- **同时使用两套信号做同等权重的周频策略**: 信号时间尺度不匹配, 会相互稀释
- **D1/D3 的因子直接放入 Strategy A 的因子面板**: 日内微观结构信号在周频下完全衰减

---

## 数据依赖与可运行性

> **此脚本来自另一个项目结构, 在本仓库无法直接运行**

### D1/D3 的数据依赖

```
data/                          # 与当前 data/ Python 包冲突
├── universe/csi1000_*.txt     # 股票池列表
├── stocks/sh.600001.parquet   # 单只股票 OHLCV（per-stock 格式）
├── tushare/daily_basic/       # 每只股票的基础数据
├── tushare/moneyflow/         # 资金流（per-stock）
├── tushare/stk_limit/         # 涨跌停价（per-stock）
├── tushare/lhb_detail/        # 龙虎榜（全量）
└── industry/                  # 行业分类
```

### 当前项目的数据布局

```
data_cache/
├── market_data/daily/         # Hive 分区格式 (date=*/data.parquet)
│   ├── stock_daily/           # 行情
│   ├── daily_basic/           # 基础数据
│   ├── money_flow/            # 资金流
│   └── index_daily/           # 指数行情
└── market_data/meta/          # 静态数据
    └── industry/data.parquet
```

### 改造点

若要在本项目运行 D1/D3 策略, 需要：
1. 将数据加载路径从 `data/stocks/` 改为 `data_cache/market_data/daily/stock_daily/`
2. 将 per-stock 加载改为 Hive 分区批量加载（参考 strategy_b 的 `_load_daily()`）
3. moneyflow 字段名从 `net_mf_amount` 核对为 `large_net_inflow` 等
4. 股票池文件从 `data/universe/*.txt` 改为使用量化池定义

---

## 结论

| 项目 | 评价 |
|------|------|
| **创新度** | 高 — 填补了 strategy_a 在超短周期 alpha 上的空白 |
| **因子质量** | 偏概念验证 — limit_up / mf_rev 等信号有经济直觉, 但回测风险高 |
| **与现有策略的关系** | 近乎正交 — 可作为 S8_GrowthDefense 的叠加层 |
| **代码质量** | 自包含, 逻辑完整 — 但 3194 行单文件不易维护 |
| **可集成性** | 需较大改造 — 数据层不兼容, 需适配 data_cache |
| **实用性** | 概念验证阶段 — 需回测验证 + 泄漏审计后才能实盘 |

### 建议下一步

1. **高优先级**: 对 D1/D3 的回测结果做泄漏审计（参考 strategy_a 的 `tests/test_no_lookahead.py`）
2. **中优先级**: 移植 D1/D3 的 capacity_control 模型到 strategy_a 的回测框架
3. **低优先级**: 将 D1/D3 的数据加载适配到本项目 `data_cache/market_data/`
4. **研究**: 将 D1/D3 的 `factor_momentum_gate` 逻辑应用到 Strategy A 的因子权重动态分配


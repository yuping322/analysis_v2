# 数据获取与因子开发方案
> 面向四维度因子系统（防御/进攻/题材/小盘）的数据补齐

## 一、现状调研结果

### 1.1 已有数据（可直接使用）

| 类别 | 表名 | 关键字段 | 覆盖情况 |
|------|------|---------|----------|
| 行情 | stock_daily | OHLCV, volume, amount, turnover_rate | ✅ 2020~今 |
| 估值 | stock_valuation | PE/PB/PS/PCF/PEG, mv, dv_ratio, dv_ttm | ✅ 全量，PCF 73% NaN |
| 资金流 | money_flow | net_inflow, super_large, large, small | ✅ 2026~今 |
| 龙虎榜 | dragon_tiger | buy/sell/net_amount | ✅ 2026~今 |
| 大宗交易 | block_trade | premium_rate, volume, amount | ✅ 2026~今 |
| 涨跌停 | limit_up/down_pool | limit_times, turnover_rate | ✅ 2026~今 |
| 行业分类 | industry(meta) | L1/L2/L3 行业映射 | ✅ 实时快照 |
| 行业日线 | industry_daily | 行业指数 OHLCV | ✅ 2020~今 |
| 分红事件 | dividend(meta) | cash_dividend, stock_dividend | ✅ 1990~今 |
| 财务指标 | finance_indicators | roe, roa, eps, eps_yoy, revenue | ✅ 1996~今季频 |
| 现金流量 | financial_cashflow | operating_cf, free_cash_flow, capex | ✅ 2001~今季频 |
| 分析师 | analyst_forecast | eps_mean, num_analysts | ✅ 2018~今 |
| 概念板块 | concept_list(meta) | 概念代码、名称 | ✅ 实时快照 |
| ETF/基金 | fund_nav, etf_hist | 净值、持仓 | ✅ 2018~今 |
| 宏观 | bond_yield, shibor, cpi, m2, ... | 宏观时间序列 | ✅ 2000~今 |

### 1.2 数据缺口

| 缺失数据 | 影响因子 | 根因分析 |
|---------|---------|---------|
| fina_indicator 未下载 | PCF 73% NaN | free_cash_flow 等字段 schema 已定义但磁盘无数据 |
| concept_member 未下载 | 题材板块轮动 | 概念成分股映射未下载 |
| IPO 新股数据 | Baker-Wurgler 情绪 | 无此数据源 |
| 封闭基金折价率 | Baker-Wurgler 情绪 | 基金列表中未标记封闭式 |
| 1年动量不完整 | mom_1y=100% NaN | 需要2024-07之前的价格 |

### 1.3 已有但实现有问题的因子

| 因子 | 问题 | 修复 |
|------|------|------|
| defense_composite | 90.8% NaN — sum/len 非 nanmean | 用 np.nanmean 替代标准除法 |
| sent_adv_ratio 尾日 | 最后一天 rets=NaN 导致 0 | 仅展示问题，评估正常 |
| dt_buy_sell_ratio | 非事件日 0/0=NaN | 事件天然稀疏 |

## 二、数据获取方案

### Phase 1: 补下载已有 Schema 但无数据的表（P0）

#### 1.1 fina_indicator
- **源**: Tushare `fina_indicator` API
- **关键字段**: `free_cash_flow`, `ocf_to_or`, `or_yoy`, `op_yoy`, `netprofit_yoy`, `equity_yoy`
- **用途**: 
  - `free_cash_flow` → PCF ratio（73% NaN ⇒ ~15%）
  - `ocf_to_or` → 盈利质量
  - `or_yoy` → 增长因子
- **操作**: `uv run analysis-v2 data sync bulk --tables fina_indicator`

#### 1.2 concept_member
- **源**: Tushare/AkShare 概念板块成分股
- **关键字段**: concept_code, symbol, include_date
- **用途**: 概念板块等权收益率 → 题材动量轮动
- **操作**: 触发 concept_member 下载

### Phase 2: 新增数据源（P0-P1）

#### 2.1 IPO 新股数据（P0）
- **源**: Tushare `new_share`
- **用途**: 月度IPO数量 → Baker-Wurgler 情绪分量
- **实现**: 新建 `download_ipo.py`，按月汇总

#### 2.2 概念板块行情（P0）
- **方案**: 利用 concept_member + stock_daily 成分股等权合成
- **用途**: 题材动量强度、板块联动

### Phase 3: 数据质量修复（P1）

#### 3.1 PCF ratio 补齐
- **方案**: `free_cash_flow_ttm / total_shares` → pcf
- **输入**: `financial_cashflow.free_cash_flow` + `stock_valuation.total_shares`

#### 3.2 财务数据展期到日频
- **方案**: finance_indicators forward-fill 到日频使 eps_yoy, roe 参与因子计算

## 三、因子开发路线图

### Phase 1: 修复已有因子

| 因子 | 修复 | 效果 |
|------|------|------|
| defense_composite | np.nanmean ⇒ 90.8%⇒<10% NaN | 防御底仓可用 |
| value_pcf_inv | free_cash_flow ⇒ 73%⇒~15% NaN | 估值维度完整 |
| mom_1y | 补价格窗口 ⇒ 100%⇒~15% NaN | 长周期动量可用 |

### Phase 2: 复合因子

| 维度 | 复合因子 | 成分 | 方式 |
|------|---------|------|------|
| 防御底仓 | defense_composite | Quality+Value+LowVol+Dividend | 四子维 nanmean |
| 进攻 Alpha | alpha_composite | Momentum+VPIN+Block+DT | 四子维 nanmean |
| 题材情绪 | sent_composite | Sentiment+LimitUp+Streak | 已实现 |
| 小盘暴露 | size | ln(market_cap) | 已实现 |

### Phase 3: 高级因子

| 因子 | 维度 | 数据需求 |
|------|------|---------|
| 概念板块动量 | Theme | concept_member + stock_daily |
| IPO 情绪 | Theme | 新股数据 |
| VPIN 增强 | Alpha | volume + return（已实现） |
| 行业轮动强度 | Sector | industry_daily（已实现） |

## 四、优先级排期

| 优先级 | 任务 | 工时 | 依赖 |
|--------|------|------|------|
| **P0** | 修复 defense_composite NaN bug | 0.5h | 无 |
| **P0** | 补下载 fina_indicator | 5min | Tushare token |
| **P0** | 用 free_cash_flow 计算 PCF | 1h | fina_indicator |
| **P0** | 补下载 concept_member | 5min | 现有接口 |
| **P1** | 概念板块收益合成 | 2h | concept_member |
| **P1** | IPO 数据源新增 | 1h | Tushare new_share |
| **P1** | Baker-Wurgler v2 | 2h | IPO + 封闭基金 |
| **P2** | 1年动量补足 | 0.5h | 已有价格 |
| **P2** | 利润 TTM 变化因子 | 1h | finance_indicators |

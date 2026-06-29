# 聚宽策略模式汇总报告 — 弹药库

> 基于 500+ 策略文件的 10 路并行分析。
> 定位：`ml/` 发射平台的**弹药库**——不是给人读的文档，而是可参考的模式库。
> 每个模式标注了：alpha 源分类、接入 ml/ 的优先级、ml/ 对应模块。
> 配套框架见 `analysis_v2/analysis_v2/ml/`。

---

## 一、整体概览

两个目录（jk2bt-main/strategies + 聚宽有价值策略558）共 569 个独特策略文件，覆盖以下策略类型：

| 策略类型 | 预估占比 | 说明 |
|---------|---------|------|
| 小市值/微盘 | ~18% | 基本面过滤后按流通市值排序，买最小N只 |
| ETF动量轮动 | ~16% | RSRS择时 + 动量评分，在ETF间轮动 |
| 多因子/基本面 | ~15% | get_fundamentals + get_factor_values 多条件过滤 |
| 打板/涨停/短线 | ~12% | 首板/连板/竞价/龙回头 |
| 价值/红利 | ~10% | PE/PB/ROE/股息率多条件过滤 |
| 动量/趋势 | ~8% | 年化收益×R²评分、均线交叉 |
| 机器学习 | ~6% | RF/XGBoost/SVR/LightGBM/PyTorch |
| 技术分析 | ~4% | MACD/KDJ/RSI/BOLL/缠论 |
| 择时/风控 | ~4% | RSRS择时、大盘/个股止损 |
| 期货/CTA | ~3% | 股指期货、期权 |
| 另类/其他 | ~4% | 网格/可转债/套利/FOF/大类资产 |

> ⚠️ 以下数据是 569 个聚宽社区策略的**实际使用统计**，不代表本框架的 alpha 源分类。

---

## 二、Alpha 源分类框架（弹药分类体系）

> 本节是理解"弹药库"和"发射平台"之间映射关系的理论基础。
> 不是社区策略的模式总结，而是**从 alpha 学术源出发的分类体系**，用于指导 `ml/` 的因子工程和策略组合。

### 2.1 11 大 Alpha 源

| # | Alpha 源 | 一句话 | 学术基础 | 信号类型 | 时间尺度 |
|---|---------|-------|---------|---------|---------|
| 1 | **小市值** | 买最小的 | Fama-French SMB | 截面 | 月/季 |
| 2 | **价值** | 买便宜的 | Fama-French HML | 截面 | 月/季 |
| 3 | **动量/反转** | 追趋势/赌回归 | Jegadeesh-Titman / De Bondt-Thaler | 时序+截面 | 月 |
| 4 | **质量** | 买好公司 | Fama-French RMW, Novy-Marx | 截面 | 季/年 |
| 5 | **低波** | 买不焦虑的 | Ang et al. 2006 | 时序+截面 | 月 |
| 6 | **红利** | 买爱分红的 | 股息折现模型 | 截面 | 季/年 |
| 7 | **可转债** | 转债独立大类 | 转债定价模型 | 跨资产 | 日 |
| 8 | **龙头/情绪** | A 股散户市特有 | Baker-Wurgler Sentiment | 事件 | 日 |
| 9 | **CTA/期货** | 趋势跟踪 | Hurst-Ooi-Pedersen | 时序 | 日 |
| 10 | **套利** | 价差回归 | 经典套利理论 | 截面 | 日/周 |
| 11 | **量价/资金流** | 跟机构走 | Easley-O'Hara 知情交易 | 事件+截面 | 日 |

#### 关键学术辨析

**质量 ≠ 价值（最常被混淆的一对）**

| 维度 | 价值 | 质量 |
|------|------|------|
| 一句话 | 买"便宜的" | 买"好公司的" |
| 指标 | 低 PE / 低 PB / 低 PCF | 高 ROE / 高毛利 / 低杠杆 / 盈利稳定 |
| 逻辑 | 市场对差公司便宜卖，迟早修复 | 好公司长期复利 |
| 风险 | 价值陷阱（夕阳行业、ST） | 估值贵（白酒/医药龙头长期 PE>30） |
| 学术 | Fama-French HML | Fama-French RMW（Quality-Minus-Junk） |

**Novy-Marx (2013) 关键发现**：价值因子长期包含了 quality 的反向敞口（value stocks 倾向于低质量）。纯价值策略的 alpha 里有一部分其实是负 quality 拖累。真正的纯价值 alpha 要 quality-neutral。这也是为什么纯 PE/PB 选股会掉进价值陷阱——F-Score/Piotroski 把 quality 显式纳入就是这个原因。

**实战结论**：价值+质量双重过滤比单独任何一个都好。两者正交但弱相关（好公司通常不便宜，便宜货通常质量差）。在分类上必须独立。

---

**低波 ≠ 风险溢价——是"风险厌恶溢价"**

学术反常（Ang/Hodrick/Xing/Zhang 2006）：低波股票长期跑赢高波股票，违反 CAPM。

| 解释 | 机制 | A 股证据 |
|------|------|---------|
| 彩票偏好 | 散户把高波股票当彩票买，抬高价格压低未来收益 | 散户主导 A 股 60% 交易 |
| 过度自信 | 投资者过度交易高波股票，承担非系统性风险 | A 股换手率全球第一 |
| 基准意识 | 相对收益考核使经理被迫买高波股票 | 公募基金高仓位 |
| 融券约束 | 做空限制，低波股票反而被低估 | 融券余额极小 |

**本质**：市场给"不让人焦虑"的股票额外奖励。与质量强正相关（好公司波动小），与红利强正相关（成熟行业波动小），与低 beta 高度重合。单独跑低波 alpha 较弱——最好与价值/质量/红利一起做"四因子防御"。

---

**质量 ≠ 事件 ≠ 知情交易——三个时间尺度的 alpha**

| 因子 | 时间尺度 | 信号来源 | 优势 | 劣势 |
|------|---------|---------|------|------|
| 质量 | 慢（季度/年度） | 公开财报 | 最稳、容量大 | 信号滞后 |
| 事件 | 中（数日/数周） | 公告/重组/涨停/竞价 | alpha 显著 | 题材风险 |
| 知情交易 | 快（日内/数日） | 机构调仓/北向/龙虎榜 | 灵敏 | 数据有缺口 |

**不是替代关系，是叠加关系**：质量做底仓，事件/知情交易做增强。实战组合中 50% 防御底仓（质量+红利+低波），30% 进攻 alpha（动量+量价），10% 事件 alpha（龙头/情绪），10% 知情交易 alpha。

---

### 2.2 11 大 → 5 大实战组合收敛

实战不需要 11 个独立仓位，收敛到 5 个组合：

| 组合 | 占比 | 包含 alpha 源 | 风险等级 | 学术对应 |
|------|------|-------------|---------|---------|
| **防御底仓** | 40-50% | #2 价值 + #4 质量 + #5 低波 + #6 红利 | 低 | Fama-French 5 因子 + 股息 |
| **进攻 alpha** | 20-30% | #3 动量/反转 + #11 量价/资金流 | 中 | Jegadeesh-Titman + Easley-O'Hara |
| **小盘暴露** | 10-15% | #1 小市值 | 中高 | Fama-French SMB |
| **短线题材** | 5-10% | #8 龙头/情绪 | 高 | Baker-Wurgler Sentiment |
| **独立 alpha** | 10-15% | #7 可转债 + #9 CTA + #10 套利 | 低-中 | 跨资产/套利 |

> **收敛原则**：11 大是 alpha 源（学术独立），5 大是组合（实战可操作）。再粗丢 alpha，再细分散无效。

---

### 2.3 弹药库→发射平台映射总图

```
弹药库（本文档）                     发射平台（ml/）
─────────────────                  ─────────────────
Section 三~八（因子获取/组合/处理）  → v2/factor_preprocessor.py, v2/rule_library/
Section 九（5 种策略模板）           → v2 pipeline / v3 pipeline / v4 参数化配置
Section 十（弹药库→发射平台映射）    → 本节（已整理）
Section 十一（QuantGPT 依赖模式）    → v3/rules/（规则层设计参考）
Section 十二（事件指标判断模式）      → v3/factors/event_features.py（待建）
```

---

## 三、因子获取模式（5种）

> 以下模式标注了对应的 Alpha 源类别（见 2.1 分类），用于直接映射到 ml/ 的因子工程。

### 模式 1: `get_fundamentals()` — 财报数据库查询（最主流，70%+策略使用）

从 `valuation`（市值/PE/PB）、`indicator`（ROE/EPS）、`income`（利润表）、`balance`（资产负债表）、`cash_flow`（现金流）获取因子。

**典型代码：**
```python
q = query(
    valuation.code, valuation.market_cap, valuation.circulating_market_cap,
    indicator.eps, indicator.roe,
    income.net_profit
).filter(
    valuation.code.in_(initial_list),
    valuation.pb_ratio > 0,
    valuation.market_cap.between(5, 300),
    indicator.roe > 0,
    income.net_profit > 0
).order_by(valuation.circulating_market_cap.asc()).limit(g.stock_num * 3)
df = get_fundamentals(q, date=yesterday)
```

**常用字段来源：**
- `valuation`：`market_cap`, `circulating_market_cap`, `pe_ratio`, `pb_ratio`, `turnover_ratio`
- `indicator`：`roe`, `eps`, `inc_return`, `inc_revenue_annual`, `roa`, `gross_profit_margin`
- `income`：`net_profit`, `operating_revenue`, `np_parent_company_owners`
- `balance`：`total_assets`, `total_liability`
- `cash_flow`：`net_operate_cash_flow`

### 模式 2: `get_factor_values()` — 聚宽因子库（40%+策略使用，核心模式）

一次性获取多个股票的预计算因子值，是**多因子策略**的标准方式。

**典型代码：**
```python
from jqfactor import get_factor_values

factor_values = get_factor_values(
    stock_list,
    ['operating_revenue_growth_rate', 'total_profit_growth_rate',
     'net_profit_growth_rate', 'earnings_growth', 'PEG', 'EBIT',
     'turnover_volatility', 'ARBR', 'sales_growth'],
    end_date=yesterday, count=1
)
df = pd.DataFrame(index=stock_list)
for factor in factor_list:
    df[factor] = factor_values[factor].iloc[0]
```

**最常用的因子：** `sales_growth`, `PEG`, `EBIT`, `ARBR`, `SGAI`, `turnover_volatility`, `MLEV`, `roic_ttm`, `gross_income_ratio`, `operating_revenue_growth_rate`, `total_profit_growth_rate`, `net_profit_growth_rate`, `earnings_growth`, `non_linear_size`, `residual_volatility`, `VROC12`

### 模式 3: `attribute_history()` / `get_price()` — 价量因子（80%+策略使用）

用于计算动量、均线、成交量、RSRS、涨停检测等。**几乎所有策略都用到**。

**典型用法：**
```python
# 动量因子（ETF轮动标配）
data = attribute_history(stock, g.momentum_day, '1d', ['close'])
y = np.log(data.close)
x = np.arange(len(y))
slope, intercept = np.polyfit(x, y, 1)
annualized_returns = math.pow(math.exp(slope), 250) - 1
r_squared = 1 - (sum((y - (slope*x + intercept))**2) / ((len(y)-1) * np.var(y, ddof=1)))
score = annualized_returns * r_squared

# RSRS择时
data = attribute_history(g.ref_stock, 18, '1d', ['high', 'low'])
slope, _ = np.polyfit(data.low, data.high, 1)

# 涨停检测（几乎每个策略）
df = get_price(g.hold_list, end_date=context.previous_date,
    fields=['close', 'high_limit'], count=1, panel=False)
```

### 模式 4: 自定义计算 — 策略内部手动合成（20%策略使用）

**典型用法：**
```python
# 自定义股息率
q = query(finance.STK_XR_XD.code, finance.STK_XR_XD.bonus_amount_rmb).filter(...)
dividend = finance.run_query(q)
dividend_ratio = dividend['bonus_amount_rmb'] / market_cap

# 自定义因子组合
df['EBIT/EV'] = df['EBIT'] / (df['market_cap'] + df['financial_liability'] - df['financial_assets'])

# 自定义动量（聚宽聚宽）
df = get_price(securities, fields=['open','high','low','close','high_limit','paused'], ...)
g.df_high_limit = df[(df.high >= df.high_limit) & (df.close < df.high_limit)]

# 自定义MACD/RSI
import talib
rsi = talib.RSI(prices['close'].values, timeperiod=14)
macd, signal, hist = talib.MACD(prices['close'].values)
```

### 模式 5: 外部加载 — pickle/CSV/PyTorch（5%策略使用，ML策略必须）

**典型用法：**
```python
# 随机森林预计算结果
tmp_df_dic = pickle.loads(read_file('test_predict_300_q.pkl'))

# XGBoost/LightGBM模型
g.model = pickle.loads(read_file('model_baseline.pkl'))

# PyTorch神经网络
import torch, io
buffer = io.BytesIO(read_file('model.pt'))
model.load_state_dict(torch.load(buffer))

# CSV预计算因子
g.factor_df = pd.read_csv(BytesIO(read_file('cpv.csv')), index_col=[0, 1])
```

---

## 四、因子组合方法（6种）

### 方法 1: 加权评分法（最多，~30%策略）

**子类型 A：人工指定权重**
```python
g.weights = [5, 5, 8, 4, 10]  # [流通市值, 总市值, 价格, 成交量, 涨幅]
df['total_score'] = 0.1*df['operating_revenue_growth_rate'] \
                  + 0.35*df['total_profit_growth_rate'] \
                  + 0.15*df['net_profit_growth_rate'] \
                  + 0.4*df['earnings_growth']
```

**子类型 B：ML回归系数加权**
```python
# 线性回归模型产出的系数（研究环境训练 → 回测环境直接使用）
coef_list = [-2.3425, -694.7936, -170.0463, -1362.5762]
df['total_score'] = coef_list[0]*df['ARBR'] + coef_list[1]*df['SGAI'] + ...
```

### 方法 2: 逐层过滤法（最常见漏斗模式，~40%策略）

```
初始股票池（全市场/指数成分股）
  → 基本面粗筛（PE>0, ROE>0, EPS>0, 市值范围）
  → 因子A分位数截取（取前10%）
  → 因子B分位数截取（在A结果中再取前50%）
  → 因子C排序 ← 这时通常只剩20-50只
  → 流通市值排序取Top-N
  → 风控过滤（涨停/停牌/ST）
  → 最终持仓
```

**标准化分位数过滤函数（出现 15+ 个策略）：**
```python
def get_factor_filter_list(context, stock_list, jqfactor, sort, p1, p2):
    score_list = get_factor_values(stock_list, jqfactor, end_date=yesterday, count=1)[jqfactor].iloc[0].tolist()
    df = pd.DataFrame(columns=['code', 'score'])
    df['code'] = stock_list
    df['score'] = score_list
    df = df.dropna()
    df.sort_values(by='score', ascending=sort, inplace=True)
    filter_list = list(df.code)[int(p1*len(stock_list)):int(p2*len(stock_list))]
    return filter_list
```

**链式调用：**
```python
peg_list = get_factor_filter_list(ctx, initial_list, 'PEG', True, 0, 0.1)
ebit_list = get_factor_filter_list(ctx, peg_list, 'EBIT', True, 0, 0.25)
tv_list  = get_factor_filter_list(ctx, ebit_list, 'turnover_volatility', True, 0, 0.5)
q = query(valuation.code, valuation.circulating_market_cap, indicator.eps
    ).filter(valuation.code.in_(tv_list)
    ).order_by(valuation.circulating_market_cap.asc())
final_list = list(get_fundamentals(q).code)[:g.stock_num]
```

### 方法 3: 单因子排序法（~20%策略，小市值策略的核心）

```python
# 仅按流通市值排序
check_out_lists = list(get_fundamentals(
    query(valuation.code).filter(valuation.code.in_(scu)
    ).order_by(valuation.circulating_market_cap.asc()).limit(g.stock_num)
).code)
```

### 方法 4: 多条件过滤法（~25%策略，基本面策略核心）

```python
df = get_fundamentals(query(
    valuation.code, indicator.roe, valuation.pe_ratio
).filter(
    valuation.code.in_(initial_list),
    valuation.pb_ratio.between(0, 10),
    valuation.pcf_ratio < 5,
    indicator.roe > 0.3,
    indicator.gross_profit_margin > 0.3,
    indicator.inc_net_profit_year_on_year > 1.5,
    valuation.market_cap.between(30, 3000)
))
```

### 方法 5: 机器学习模型（~6%策略）

```python
# RF/XGBoost预测概率
g.model = RandomForestClassifier(n_estimators=50, ...)
g.model.fit(before_df[features], before_df.label)
current_df['score'] = g.model.predict_proba(current_df[features])[:, 1]
stock_to_buy = current_df.sort_values('score', ascending=False).head(g.stock_num)

# SVR残差选股（找市值低于预测值的股票）
svr = SVR()
svr.fit(X, y)
factor = y - pd.DataFrame(svr.predict(X), ...)
```

### 方法 6: 并集/交集混合法（~10%策略）

```python
# 多因子独立选股后取并集
roa_list = get_factor_filter_list(ctx, initial_list, 'roa_ttm_8y', True, 0, 0.1)
reps_list = get_factor_filter_list(ctx, initial_list, 'retained_earnings_per_share', True, 0, 0.1)
nls_list = get_factor_filter_list(ctx, initial_list, 'non_linear_size', True, 0, 0.1)
union_list = list(set(roa_list) | set(reps_list) | set(nls_list))
```

---

## 五、因子处理技巧

**关键发现：>90%的策略不做任何因子处理（无中性化、无标准化、无去极值），直接使用原始因子值。** 这是聚宽社区策略与机构量化之间的最大差距。

仅少数高级策略做了以下处理：

| 处理方式 | 策略数 | 代码 |
|---------|--------|------|
| **去空值** | ~90% | `df.dropna()` — 几乎每个策略都做 |
| **排序/排名** | ~80% | `.sort_values()` / `.rank()` |
| **Z-score标准化** | ~5% | `(x - mean) / std` — RSRS系列策略 |
| **Min-Max归一化** | ~2% | `sklearn.preprocessing.MinMaxScaler` |
| **去极值（Winsorization）** | ~2% | `jqfactor.winsorize()` 或 IQR法 |
| **行业中性化** | ~1% | `jqfactor.neutralize(how=['jq_l1', 'market_cap'])` |
| **市值中性化** | ~1% | 同上 |
| **对数变换** | ~1% | `sign(x)*log(1+|x|)` — ML策略 |

---

## 六、选股逻辑模式

| 模式 | 占比 | 代码特征 |
|------|------|---------|
| **Top-N** | ~60% | `stock_list[:g.stock_num]` 或 `.limit(N)` |
| **分位数截取** | ~30% | `list(df.code)[int(p1*len):int(p2*len)]` |
| **阈值法** | ~40% | `valuation.pe_ratio > 0`, `indicator.roe > 0.3` |
| **条件组合** | ~50% | 多个 `.filter()` AND 组合 |

**终极模式：几乎所有策略的最后一步都是"按流通市值升序取Top-N"**，小市值是贯穿所有策略的最强Alpha。

---

## 七、交易执行模式

### 调仓频率

| 频率 | 占比 | 典型代码 |
|------|------|---------|
| **每周** | ~40% | `run_weekly(fn, weekday=1, time='9:30')` |
| **每日** | ~30% | `run_daily(fn, time='9:30')` |
| **每月** | ~25% | `run_monthly(fn, monthday=1, time='9:30')` |
| **日内多次** | ~5% | 打板策略：9:26竞价 + 9:30开盘 + 14:00尾盘 |

### 调仓时机

| 时间 | 占比 | 说明 |
|------|------|------|
| **开盘 9:30-9:35** | ~60% | 主流选择 |
| **盘前 9:00-9:05** | ~25% | 准备股票池 |
| **尾盘 14:00-14:55** | ~10% | 涨停检查/止损 |
| **盘中 10:00-11:30** | ~5% | ETF策略 |

### 下单方式

- **`order_target_value()`** 等权重买入 — 绝对主流（~90%）
- **`order_value()`** 固定金额买入 — 部分策略
- **`order_target(stock, 0)`** 清仓 — 几乎所有策略
- 打板策略使用 `LimitOrderStyle(high_limit)` 限价排板

### 滑点/手续费标准模板（90%策略相同）

```python
set_slippage(FixedSlippage(0))  # 或 0.02
set_order_cost(OrderCost(
    open_tax=0, close_tax=0.001,
    open_commission=0.0003, close_commission=0.0003,
    close_today_commission=0, min_commission=5
), type='stock')
```

---

## 八、风险控制模式

### 标准过滤函数族（几乎每个策略逐字复制的模板代码）

```python
# ST/退市过滤（~95%策略）
def filter_st_stock(stock_list):
    current_data = get_current_data()
    return [s for s in stock_list
            if not current_data[s].is_st
            and 'ST' not in current_data[s].name
            and '*' not in current_data[s].name
            and '退' not in current_data[s].name]

# 停牌过滤（~90%策略）
def filter_paused_stock(stock_list):
    current_data = get_current_data()
    return [s for s in stock_list if not current_data[s].paused]

# 涨停过滤（~80%策略）
def filter_limitup_stock(context, stock_list):
    last_prices = history(1, unit='1m', field='close', security_list=stock_list)
    current_data = get_current_data()
    return [s for s in stock_list if s in context.portfolio.positions.keys()
            or last_prices[s][-1] < current_data[s].high_limit]

# 次新股过滤（~50%策略）
def filter_new_stock(context, stock_list, days=250):
    yesterday = context.previous_date
    return [s for s in stock_list
            if (yesterday - get_security_info(s).start_date).days > days]
```

### 附加风控

| 风控措施 | 占比 | 实现 |
|---------|------|------|
| **涨停止盈** | ~25% | 昨日涨停今日打开则卖出 |
| **止损** | ~15% | 5%-20%固定比例止损 |
| **4月空仓** | ~10% | `'04-01' < today < '04-30'` 清仓 |
| **科创/创业板过滤** | ~30% | `stock[:2] != '68'` |
| **回撤管理** | ~5% | 净值从高点回撤 x% 则减仓 |
| **RSRS择时空仓** | ~10% | ETF轮动策略的清仓信号 |
| **黑名单机制** | ~10% | 卖出后N天内不重复买入 |

---

## 九、通用策略模板（5种核心模式）

### 模板 1: 小市值多因子（占~40%，最通用）

```
initialize(context):
    set_benchmark / use_real_price / set_slippage / set_order_cost
    g.stock_num = N
    run_daily(prepare_stock_list, '9:05')
    run_weekly(weekly_adjustment, weekday=1, '9:30')
    run_daily(check_limit_up, '14:00')

get_stock_list(context):
    initial_list = get_all_securities()
    → filter_new_stock() → filter_kcb_stock() → filter_st_stock()
    → get_factor_filter_list(factor_A, sort, p1, p2)    # 因子A分位数过滤
    → get_factor_filter_list(factor_B, sort, p1, p2)    # 因子B分位数过滤（可选）
    → get_fundamentals(q.order_by(valuation.circulating_market_cap.asc()))
    → filter_paused_stock() → filter_limitup/down()
    return final_list[:g.stock_num]

weekly_adjustment(context):
    target_list = get_stock_list(context)
    卖出不在target_list的持仓（涨停股保留）
    等权重买入target_list中未持有的
```

### 模板 2: ETF动量轮动（占~16%）

```
initialize():
    g.etf_pool = {'510050.XSHG': '上证50', '159915.XSHE': '创业板', ...}
    run_daily(trade, '9:30')

get_momentum_rank():
    for etf in etf_pool:
        data = attribute_history(etf, g.momentum_day, '1d', ['close'])
        slope = polyfit(log(data.close))[0]
        score = (exp(slope)^250 - 1) * R²  # 年化收益×拟合度
    return sorted(etf_pool by score)[0]

get_rsrs_signal():
    data = attribute_history(ref_index, 18, '1d', ['high', 'low'])
    slope, r2 = ols(data.low, data.high)
    zscore = (slope[-1] - mean(slope)) / std(slope)
    return 'BUY' if zscore * r2 > threshold else 'SELL'

trade():
    if get_rsrs_signal() == 'BUY':
        order_target_value(get_momentum_rank()[0], total_value)
    else:
        清仓 → 买入货币基金(511880)
```

### 模板 3: 打板/涨停短线（占~12%）

```
initialize():
    run_daily(prepare, '9:05')     # 准备：昨日涨停列表
    run_daily(buy, '09:26')        # 集合竞价买入
    run_daily(sell, '14:30')       # 尾盘卖出
    run_daily(check_limit_up, '14:00')  # 涨停打开卖出

get_stock_list():
    initial_list = get_all_securities()
    → filter_new/filter_st/filter_kcb
    → 取昨日涨停的股票
    → 过滤：低开/高开比例、金额、换手率、相对位置
    → 均线/成交量条件过滤
    return final_list

buy():
    for stock in target_list:
        order_value(stock, cash_per_stock, LimitOrderStyle(high_limit))

sell():
    for stock in hold_list:
        if 条件满足（不涨停/跌破均线/亏损）:
            order_target_value(stock, 0)
```

### 模板 4: 机器学习选股（占~6%）

```
# 研究端（研究环境执行）
g.model = RandomForestClassifier() / XGBRegressor() / SVR()
features = get_factor_values(stocks, factor_list, ...)
model.fit(features[train], labels[train])
pickle.dump(model, 'model.pkl')

# 回测端（回测环境执行）
initialize():
    g.model = pickle.loads(read_file('model.pkl'))
    g.factor_list = ['non_linear_size', 'beta', 'earnings_yield', 'growth', ...]
    run_weekly(trade, 1, '9:30')

trade():
    stocks = get_index_stocks('000905.XSHG')
    → filter_new/filter_st/filter_paused
    factor_data = get_factor_values(stocks, g.factor_list, ...)
    X = factor_data_to_df(factor_data, g.factor_list)
    X = data_preprocessing(X)  # 可选：中性化/标准化
    scores = g.model.predict_proba(X)[:, 1]  # 或用 predict()
    top_n = X.sort_values(by='score', ascending=False)[:g.stock_num]
    调仓
```

### 模板 5: 基本面多条件过滤（占~15%）

```
initialize():
    run_monthly(trade, monthday=1, time='9:30')

get_stock_list():
    stocks = get_index_stocks('000300.XSHG')
    → 条件1: get_fundamentals(PE > 0, PB < 10, ROE > 15%)
    → 条件2: get_fundamentals(净利润增长 > 20%, 营收增长 > 10%)
    → 条件3: 排除负债率 > 70%, 现金流为负的
    → 按股息率/ROE-PB/质量因子排序
    return top_n

trade():
    target = get_stock_list()[:g.stock_num]
    调仓（每月/每季度）
```

---

## 十、弹药库→发射平台：模式映射与接入指南

> 本节把本文档所有模式映射到 `ml/` 的对应模块。弹药库的价值在于**可被程序化消费**，而不是给人读。

### 10.1 文档模式 ↔ ml/ 模块映射表

| 文档章节 | 内容模式 | Alpha 源 | ml/ 对应模块 | 接入优先级 | 接入方式 |
|---------|---------|---------|-------------|-----------|---------|
| 三(因子获取) | get_fundamentals 5 表查询 | #2 价值 #4 质量 #6 红利 | bridge.py (FactorAPI→CSV) | P0 | 已有桥接 |
| 三(因子获取) | get_factor_values 因子库 | #2 价值 #3 动量 #4 质量 | v2/data/pit_panel.py | P0 | 已有 PIT 面板 |
| 三(因子获取) | attribute_history 价量 | #3 动量 #5 低波 #11 量价 | v3/factors/ | P0 | 直接用 |
| 四(因子组合) | 加权评分法 | 通用 | v2/synthesis/ | P0 | 已有 4 种合成 |
| 四(因子组合) | 分位数链式过滤 | 通用 | bridge_quality.py (QualityGate) | P1 | 已有 |
| 四(因子组合) | ML 模型评分 | #3 动量 | v3/ml/model_training.py | P0 | 已有 LightGBM |
| 五(因子处理) | 去极值/标准化/中性化 | 通用 | v2/preprocessing/factor_preprocessor.py | P0 | 已有 3 步处理 |
| 七(风控) | ST/停牌/涨停/次新过滤 | 通用 | v3/rules/tradability_rules.py | P0 | 已有 |
| 八(模板 2 ETF轮动) | 动量评分+RSRS择时 | #3 动量 | v3/rules/regime_gating_rules.py（待建） | P1 | 需新增 RSRS 规则 |
| 八(模板 3 打板) | 涨停/竞价/反包 | #8 龙头/情绪 | v3/factors/event_features.py（待建） | P1 | 需新增事件特征 |
| 十二(事件体系) | 涨停检测/连板/竞价/北向 | #8 龙头/情绪 #11 量价 | v3/factors/event_features.py（待建） | P1 | 需新增事件特征 |
| 十二(事件体系) | 尾盘止损/阶梯止损 | #8 龙头/情绪 | v3/rules/event_trading_rules.py（待建） | P2 | 需新增事件规则 |
| 十二(情绪体系) | 拥挤率/市场宽度/扩散 | 通用门控 | v3/rules/regime_gating_rules.py（待建） | P2 | 需新增门控 |

### 10.2 Alpha 源 → ml/ pipeline 接入路径

```
#2 价值 / #4 质量 / #6 红利
  → bridge.py → v2/pipeline (L0→L1→L2→L3→L4) → 族内/族间合成
  → v3/ml/ → 作为 LightGBM 特征

#3 动量 / #5 低波 / #11 量价
  → v3/factors/ → v3/ml/training → ML 评分
  → v3/rules/ RSRS 规则层门控

#8 龙头/情绪（事件类）
  → v3/factors/event_features.py（待建）
  → v3/rules/event_trading_rules.py（待建）

#1 小市值（贯穿所有策略的终极 alpha）
  → v2/portfolio/optimizer.py TopNEqualWeight
  → 无需单独建模，最终排序步骤天然包含

#7 可转债 / #9 CTA / #10 套利
  → 独立模块，不在当前 v2/v3 pipeline 范围内
  → 建议作为 v5 独立策略系统
```

### 10.3 从因子到策略的标准流水线（ml/ 已有）

```
ml factors (桥接或自定义)
  ↓
因子处理器 v2/preprocessing（winsorize → impute → standardize）
  ↓
因子组合器 v2/synthesis（族内 equal_rank/ridge/pc1/stack → 族间 elasticnet）
  ↓
ML 评分器 v3/ml（LightGBM/XGBoost/Ridge 评分）
  ↓
规则层 v3/rules（tradability + risk + constraints + event_trading）
  ↓
组合优化 v3/portfolio（position manager + holding decay + turnover cap）
  ↓
回测评估 v3/evaluation（IC/IR/Sharpe/attribution）
```

### 10.4 最高频复用的社区代码模式（弹药库精华）

```python
# 1. 分位数过滤函数（15+ 策略）→ bridge_quality.py QualityGate
get_factor_filter_list(context, stock_list, jqfactor, sort, p1, p2)

# 2. 动量评分（15+ ETF轮动）→ v3/ml/model_inference.py
slope, _ = np.polyfit(x, log(close), 1)
score = (exp(slope)^250 - 1) * r_squared

# 3. RSRS择时（10+ 策略）→ 待建 v3/rules/regime_gating_rules.py
slope = OLS(low, high), zscore * r2 → signal

# 4. 风控过滤函数族（几乎全部）→ v3/rules/tradability_rules.py
filter_st / filter_paused / filter_limitup / filter_new

# 5. 调仓模板 → v3/portfolio/rebalance.py
卖出不在target_list的 → 等权重买入target_list
```

### 10.5 因子库覆盖缺口（需从社区策略反向补充）

ml 已有的 52 个高置信因子主要来自价量技术指标，聚宽社区策略揭示的缺口：

| 缺口因子 | Alpha 源 | 聚宽 API | ml 覆盖状态 |
|---------|---------|---------|------------|
| ARBR/BR 情绪指标 | #8 龙头/情绪 | get_factor_values | ❌ 缺失 |
| SGAI/MLEV/DSRI/LVGI 财务质量异常 | #4 质量 | get_factor_values | ❌ 缺失 |
| non_linear_size | #1 小市值 | get_factor_values | ❌ 缺失 |
| 龙虎榜席位数据 | #11 量价/资金流 | finance.STK_EL_TOP_ACTIVATE | ❌ 缺失 |
| 北向资金持股比例 | #11 量价/资金流 | finance.STK_HK_HOLD_INFO | ❌ 缺失（2024-08 后数据断） |
| 集合竞价逐笔数据 | #8 龙头/情绪 | get_call_auction / get_ticks | ❌ 缺失 |

### 10.6 下一步开发优先级

| 优先级 | 任务 | 影响 alpha 源 | 预估工作量 | 前置依赖 |
|--------|------|-------------|-----------|---------|
| P0 | 事件特征桥 event_features.py | #8 龙头/情绪 #11 量价 | 3-5 天 | 无 |
| P0 | 事件规则层 event_trading_rules.py | #8 龙头/情绪 | 2-3 天 | event_features.py |
| P1 | 市场门控层 regime_gating_rules.py | 通用（拥挤率/宽度/RSRS） | 2-3 天 | 无 |
| P1 | 补齐 5 个缺口因子 | #4 质量 #8 龙头 | 3-5 天 | bridge.py 扩展 |
| P2 | 策略模板→YAML 参数化配置 | 通用 | 5-7 天 | v2/rule_search.py |
| P3 | 事件信号作为训练标签 | #8 龙头/情绪 | 3-5 天 | v3/ml/label_builder.py 扩展 |

---

## 十一、事件指标判断与因子依赖模式（QuantGPT 引擎内部）

> 本节重点：不是因子本身的计算，而是当各个因子都已存在时，它们之间的**信号触发关系**、**条件依赖链**、**替代/排他规则**和**状态机转换**。

### 11.1 轮动信号→因子选择依赖链

最核心的依赖模式：**时序信号先行，截面因子后动**。先判断"何时"，再决定"选什么"。

#### 模式 A：三信号门控因子选择

```
信号层（时序）            决策层                       执行层
────────────           ──────────                   ──────────
动量(20d)──rank──▶ mom_rank ──┐                    
                              ├── 0.6*mom + 0.4*trend 
趋势(NAV/MA60)──▶ trend_rank ─┘      │              
                                      ▼
                               composite_score         
                                      │              
                              trend>0 门控（else -inf）
                                      │              
                                      ▼
                               top_N 入选              
                                      │              
波动率(20d)──────────────────────▶ vol_parity_weight
```

**依赖规则：**
1. **动量信号** → rank 转换 → 决定排序位次
2. **趋势信号** → 二元门控（trend>0 入选，trend≤0 排除），同时提供连续加分
3. **波动率信号** → 最后一步调整权重（波动率越低权重越高）
4. 三个信号有严格的时序依赖：动量+趋势必须先算出 composite_score，波动率只在入选池内计算

```python
# 从 sector_rotation 提取的核心模式
for idx in rebal_dates:
    mom_rank = momentum.rank(pct=True)
    trend_rank = trend.clip(lower=0).rank(pct=True)
    
    # 复合评分 = 60%动量 + 40%趋势
    score = 0.6 * mom_rank + 0.4 * trend_rank
    
    # 趋势门控：trend≤0 的标的直接 -inf（永不入选）
    mask = trend > 0
    score_masked = score.where(mask, float("-inf"))
    
    # 选前 N 名
    selected = score_masked.nlargest(top_n).index
    
    # 波动率平价加权（入选后才算权重）
    weights = 1.0 / vol[selected] if use_vol_parity else 1.0/top_n
```

#### 模式 B：RSRS 择时门控

```
RSRS 信号                                ETF 因子
─────────                              ──────────
high/low(18d) → OLS斜率 → z-score ──▶  门控判断
                     × R²              │
                       │               ├── z*R² > th → 动量评分选ETF → 全仓
                       │               └── z*R² ≤ th → 清仓 → 买入货币基金
                       ▼
                RSRS 信号值
```

**依赖规则：** RSRS 信号是**前置门控**——动量评分只在 RSRS 看多时计算；看空时直接跳过因子选择步骤。

#### 模式 C：因子动量衰减门控

```
因子IC序列 ──▶ CUSUM 断点检测 ──▶ cusum_stat
            ──▶ IC_velocity  ──▶ ic_vel
            ──▶ decay_slope  ──▶ decay_factor = 1/(1+exp(slope×10))
            
            final_weight = regime_alignment × decay_factor
            
            if cusum_stat > 4.0 AND ic_vel < -0.002 → 拒绝该因子
```

**依赖规则：** 即使因子有历史表现，CUSUM 断点信号可以**覆盖**历史评分，直接淘汰因子。

---

### 11.2 多因子条件分支依赖

#### 模式 A：门级联（L0→L1→L2）

```
因子候选池
  │
  ├── L0 门（IC/IR 预过滤）
  │   └── IF |IC| ≥ 0.02 AND |IR| ≥ adjusted(0.3) → 进入 L1
  │       ELSE → 落选（L0✗）
  │
  ├── L1 门（zoo 质量门，~14 道串行检查）
  │   ├── 去重门（相同表达式+池）→ IF 重复 → 拒绝
  │   ├── FSA相似度门（子树指纹）→ IF 相似>0.75 → 拒绝
  │   ├── 家族饱和度门 → IF 超过配额 → 尝试淘汰或拒绝
  │   ├── |IC|≥0.005 硬下限 → IF 不满足 → 拒绝
  │   ├── mock 拒绝门 → IF metric_path=mock → 拒绝
  │   ├── |IR|>10 荒谬值门 → IF 超过 → 拒绝
  │   ├── 换手率退化门 → IF 0<turnover<0.001 → 拒绝
  │   ├── 覆盖度门（股票<10或日期<10）→ 拒绝
  │   ├── 夏普比率门（< -1.0）→ 拒绝
  │   ├── 行业集中度门（>50%）→ 拒绝
  │   ├── OOS IR 门（池感知阈值）→ 拒绝
  │   ├── OOS 方向门（方向反转）→ 拒绝
  │   ├── OOS 稳定性门 → 拒绝
  │   └── FDR 多重比较门（BH q<0.1）→ 拒绝
  │
  └── L2 门（持久化缓存）
      └── IF LRU 缓存未命中 → 查 SQLite 持久缓存
```

**依赖规则：** 每个门产生**二元结果**（通过/拒绝），必须全部通过才入库。任何一门失败，下游门不再执行（短路）。

#### 模式 B：池感知阈值分支

```
同一因子表达式 "rank(ts_sum(returns,20))"

大池(csi1000, 1000只)        小池(sz50, 50只)        测试池(small_scale, 5只)
      │                           │                         │
      ▼                           ▼                         ▼
L0 IR ≥ 0.300                 L0 IR ≥ 0.067            L0 IR ≥ 0.021
OOS IR ≥ 0.150                OOS IR ≥ 0.034           OOS IR ≥ 0.011
min_stocks=10                 min_stocks=10             min_stocks=2
GA min=30 (跳过)              GA min=30 (50>30, 运行)   GA min=2 (运行)
可用字段: 全字段               可用字段: 全字段           可用字段: 仅OHLCV
```

**依赖规则：** `pool_name` → `_infer_pool_size()` → `adjusted_ir_threshold(n, base)` → 动态阈值。因子本身不变，但通过的**门槛**因池而异。

#### 模式 C：风格乘数条件分支

```
检测市场体制 → RegimeCondition(6维)
                    │
    ┌───────────────┼───────────────┐
    ▼               ▼               ▼
K形分化           弱势震荡         科技爆发
    │               │               │
    ▼               ▼               ▼
防御×2.0          反转×2.0         科技×2.5
质量×1.8          低波×1.8         动量×1.8
低波×1.5          防御×1.5         量价×1.6
动量×0.3          动量×0.4         反转×0.5
科技×0.5          科技×0.6         防御×0.4
                                   低波×0.5
```

**依赖规则：** `classify_factor(name, expr)` → 因子被分配到风格桶 → `style_multiplier[style]` → 最终得分 = `composite_score × multiplier`。同样的因子在不同体制下得分可差 5-8 倍。

---

### 11.3 因子互斥与替代依赖

#### 模式 A：估值因子行业互斥

| 行业 | 首选因子 | 排除因子 | 原因 |
|------|---------|---------|------|
| 金融（银行） | PE | PB | 盈利可预测，低PE=价值 |
| 周期（钢铁/有色） | PB | PE | 资产密集型，低PB=资产折价 |
| 科技 | 营收增长 | PE/PB | 轻资产，成长性重于估值 |
| 消费 | PE+ROE | PB | 稳定现金流，质量优先 |
| 医药 | ROE+PE负相关 | PB | 研发投入代理 |

**依赖规则：** 行业标签 → 估值因子选择表 → 互斥规则。同一策略内不同行业使用不同估值因子。

#### 模式 B：字段缺失回退链

```
IF pe 字段不可用 → 尝试 pb（替代估值）
IF pe + pb 都不可用 → 降级到纯量价因子
IF roe 不可用 → 丢弃质量因子种子（不可替代）
IF industry 字段不可用 → 移除所有 indneutralize 包装
IF 北向资金不可用 → 丢弃北向流因子
```

**依赖规则：** `available_fields` → `filter_seeds_for_fields(seeds, available_fields)` → 自动回退。依赖链是**单向降级**的：基本面→量价→跳过。

#### 模式 C：算子家族饱和与淘汰

```
算子家族配额满了 → 新因子尝试加入
    │
    ├── 新 |IC| > 最弱成员 |IC| × 1.05 → 淘汰最弱，加入新因子
    └── 新 |IC| ≤ 最弱成员 |IC| × 1.05 → 拒绝（家族饱和）
```

**依赖规则：** `FamilyBalancer` 维护每个算子家族的计数 → 超配额后触发淘汰逻辑 → 依赖 `IC` 的相对大小做替换决策。

#### 模式 D：冗余检测（FSA 子树相似度）

```
新因子表达式 → 规范化 → 提取子树指纹哈希 → 与库内现有因子比较
    │
    ├── 完全相同表达式+池 → 拒绝（dup_norm_expr）
    ├── 子树相似度 > 动态阈值（0.75~0.90）→ 拒绝（fsa_similar）
    └── 都通过 → 允许入库
    
    动态阈值规则：
    zoo ≤ 20 只 → 阈值 0.90（严格）
    zoo ≤ 50 只 → 阈值 0.85
    zoo ≤ 100 只 → 阈值 0.80
    zoo > 100 只 → 阈值 0.75（宽松）
```

**依赖规则：** 相似度取决于库内现有因子集的大小 → 库越大越宽松（允许更多相似因子共存）。

#### 模式 E：GA SignFlip — 负 IC 因子的自动取反替代

```
GA 生成了一组因子 → eval_batch 算出每只的 IC
    │
    ├── median(ALL IC) ≥ -0.003 → 不触发，正常入库
    └── median(ALL IC) < -0.003 → 触发 SignFlip
            │
            ▼
        对每个负 IC 因子做 negate(expr) 包装
        IC = -IC（反转符号）
        IR = -IR（反转符号）
        因子值数组取反
             │
             ▼
        入库（方向已修正）
```

**依赖规则：** 群体中位数 IC（一个信号）→ 决定整组因子是否取反。这不是因子级别的判断，而是**批处理级别的集体决策**。

---

### 11.4 事件驱动→因子触发模式

#### 模式 A：市场体制转换触发

```
外部事件                         内部响应
─────────                       ──────────
                            P0: detect_regime() → 6维 RegimeCondition
市场数据(HS300每日更新) ──▶         │
                            ├── trend=up/bull → P1生成"牛市动量"主题
                            │      → 目标算子: ema, ts_delta, rank
                            │      → 种子: rank(ema/ema-1), rank(ts_delta(high))
                            │
                            ├── trend=down/bear → P1生成"熊市防御"主题
                            │      → 目标算子: ts_std, decay_linear
                            │      → 种子: rank(decay_linear(close)), rank(ts_std(high)/mean)
                            │
                            └── style=reversal → 均值回归主题
                                   → 种子: rank(close/mean-1), zscore(close)-zscore(mean)
```

**依赖规则：** 体制检测 `detect_regime()` → 主题生成器 `ThemeGenerator` → MCTS/GA 搜索空间限定。同一个因子搜索引擎，在不同体制下搜索**不同形状**的因子。

#### 模式 B：校准漂移事件

```
check_calibration_health() 在 P0 启动时运行
    │
    ├── 上次拟合 > 30 天 → stale 告警
    ├── 斜率变化 > 50%   → drifted 告警
    └── IC 上限变化 > 0.01 → drifted 告警
            │
            ▼
    cloud_pass_predicted() 使用过时映射
    → 边界因子可能被错误接受/拒绝
    → 下游 OOS 门提供第二道安全网
```

**依赖规则：** 时间（上次拟合日期）→ `age > 30天` → 校准可能不准确 → 但是不会阻塞管线（仅告警）。OOS 门作为最终防线。

#### 模式 C：因子生命周期状态机

```
                     ┌─────────────────────┐
                     │   DISCOVERY（发现）   │
                     │   刚生成，数据不足     │
                     └─────────┬───────────┘
                               │ velocity > 0 且有足够数据
                               ▼
                     ┌─────────────────────┐
                ┌───│     GROWTH（成长）     │◀────────────┐
                │   │   IC velocity > 0     │             │
                │   └─────────┬───────────┘             │
                │             │ CUSUM > 4.0              │ velocity > 0.001
                │             ▼                          │
                │   ┌─────────────────────┐             │
                │   │     DECAYING（衰减）  │────────────┘
                │   │   CUSUM > 4.0 但     │
                │   │   velocity 尚未<-0.002│
                │   └─────────┬───────────┘
                │             │ velocity < -0.002
                │             ▼
                │   ┌─────────────────────┐
                │   │     RETIRED（退役）   │
                │   │   从活动集移除        │
                │   └─────────┬───────────┘
                │             │ conviction > 0.5 AND vel > 0
                │             ▼
                │   ┌─────────────────────┐
                └───│   RESURRECT（复活）   │
                    │   重新进入活动集       │
                    └─────────────────────┘
```

**依赖规则：** IC velocity、CUSUM 统计量、conviction_score → 状态转换函数。不是硬阈值，而是**多维信号组合**触发的状态变迁。

#### 模式 D：定时调度事件（多频级联）

```
每日 cron 9:00 ──▶ FactorMonitor.check_all() ──▶ 健康检查 + 衰减告警
    每周 cron ──▶ 相关性分析 ──▶ 因子关注列表
    每月 cron ──▶ FactorUniverse.build() ──▶ 全因子 HTML/JSON 重建
    每季 cron ──▶ MultiPoolPipeline.run() ──▶ 全池全周期因子重新评分
                      │
                      └── 级联：每季包含月度 → 月度包含周度 → 周度包含日度
```

**依赖规则：** 时间触发 → 级联关系（季度调用内部运行月度逻辑）。上层频率覆盖下层频率。

---

### 11.5 风控信号→因子重排序

#### 模式 A：严格阶段健康级联

```
P3 MCTS 失败 ─┐
               ├──→ _degraded_phases.add("P3")
P4 GA 失败   ─┘
                       │
                       ▼
P6 入口检查：_degraded_phases & {"P3", "P4"}
    │
    ├── smart_strict_phase_health=True（默认）
    │       → RuntimeError("KB writeback blocked")
    │       → 0 个因子入库
    │
    └── smart_strict_phase_health=False（--no-smart-...）
            → 记录 ERROR，继续写回（降级模式）
```

**依赖规则：** 上游阶段失败信号 → 传播到 `_degraded_phases` 集合 → P6 检查 → 决定是否阻塞整个 KB 写回。这是一个**硬阻断链**。

#### 模式 B：风险多信号复合门控

```
组合收益率序列
    │
    ├── rolling_vol(60d) → vol_exposure = target_vol / roll_vol
    │       └── clip(0.5, 1.4) → 暴露度调整
    │
    ├── 高波动检测 → in_high_vol → regime_boost = +8% 现金
    │
    └── 回撤计算 → dd_ratio → dd_cash 递增
            │
            ▼
    total_cash = base_buffer(5%) + regime_boost(0~8%) + dd_cash(0~max)
    exposure = (1 - total_cash) × vol_exposure
```

**依赖规则：** 三个风险信号独立计算 → 在现金比例上**加性叠加** → 最终暴露度是乘积关系。信号之间不覆盖，而是累加。

#### 模式 C：数据不足降级链

```
OOSValidator 验证因子
    │
    ├── 数据总天数 < 窗口需要的天数 → InsufficientDataError
    │       ├── strict=True → re-raise，中断
    │       └── strict=False → 设置 _oos_data_insufficient=True
    │                           返回标记降级的结果
    │
    └── 数据足够 → 生成滑动窗口（3+1+1年，3个月步长）
            │
            ├── OOS IC 方向与样本内相反 → 综合评分 × 0.5（降权惩罚）
            └── OOS IC 方向一致 → 正常评分
```

**依赖规则：** 数据时长 → 窗口可用性 → 决定 OOS 验证结果是真实值还是降级标记 → 下游门根据标记决定是否接受。

---

### 11.6 市场状态→因子选择依赖

#### 模式 A：六维体制→风格乘数矩阵

最核心的"状态→因子选择"模式，使用 **6 维市场状态 × 9 风格乘数** 矩阵：

```
detect_regime() → RegimeCondition(6维)
    │
    ├─ trend:    strong_bull | bull | weak_bull | mixed | weak_bear | bear | strong_bear
    ├─ volatility: high | moderate | low
    ├─ size:      small | large | balanced
    ├─ style:     momentum | reversal | balanced
    ├─ liquidity: high | normal | low
    └─ dispersion: high | normal | low
    
    match_regime(current, condition)  // 偏匹配：空字符串=不限制
    → 因子只有在其声明的所有非空维度都匹配时才被激活
```

**依赖规则：** 当前市场状态（6 维向量） `match_regime()` 因子声明的适用条件 → 偏匹配（部分维度可空）。空字符串维度不参与比较，实现"部分约束"。

#### 模式 B：三体制自适应策略

```
detect_three_regime(df, lookback=60)
    │
    ├── "k_shape_divergence" → 防御×2.0, 质量×1.8, 低波×1.5, 动量×0.3
    │   target_vol=8%, cash_buffer=10%
    │
    ├── "weak_rangebound"   → 反转×2.0, 低波×1.8, 防御×1.5, 动量×0.4
    │   target_vol=7%, cash_buffer=12%
    │
    └── "tech_breakout"     → 科技×2.5, 动量×1.8, 量价×1.6, 反转×0.5
        target_vol=14%, cash_buffer=5%
              │
              ▼
    classify_factor(name, expr) → 风格桶
    sort by: composite_score × style_multiplier
    cluster_dedup(max_corr=0.7)
    compute_weights_cluster_sharpe()
    apply_risk_control(regime_params)
```

**依赖规则：** 体制检测 → `get_regime_config()` → 风格乘数字典 → 因子分类 → 得分 = 综合分 × 乘数 → 排序 → 选 Top-K。同一个因子在 K 形分化下可能排末位，在科技爆发下排首位。

#### 模式 C：体制对齐度动态权重

```
因子在当前体制的 IC_IR / 因子全历史最佳 IC_IR
    → regime_alignment(0~1)
    
conviction_score = 
    0.3 × tanh(ic_velocity × 50)     // IC 动量
    0.3 × regime_alignment            // 体制对齐
    0.2 × clip(ic_sharpe/2, 0, 1)    // IC 稳定性
    0.2 × break_penalty               // 断点惩罚
```

**依赖规则：** 当前体制 vs 因子历史表现 → `regime_alignment` 度量 → 进入 conviction_score（占 30% 权重）→ 决定因子在每日排序中的位次。因子随市场状态变化**连续调整**权重，而非硬开关。

---

### 11.7 分层因子筛选依赖链

#### 模式 A：14 层筛选漏斗

```
UNIVERSE（5210 只股票）
    │
    ├── 1. Pool 选择（csi500/csi1000 等）
    │      → 池感知跳过检查
    │
    ├── 2. 种子预过滤（FieldGuard）
    │      → 30-50% 被过滤（基础字段缺失时）
    │
    ├── 3. P2.5 → P3：MCTS 表达式生成
    │      → 500-5000 原始公式/池
    │
    ├── 4. Evaluator 评估
    │      → 解析器门（语法）
    │      → 真实指标计算（IC→IR→Sharpe→Turnover）
    │      → IC 衰减计算
    │      → OOS 拆分（70/30）
    │      → LLM 过拟合评分
    │
    ├── 5. Zoo.add() 门级联（~14 道门）
    │      → ~60-85% 累计拒绝率
    │
    ├── 6. P6a：LLM 软门（adopt/review/reject）
    │      → ~33% 被拒绝
    │
    ├── 7. P6b：统计硬门
    │      → OOS 回测（30-50% 通过）
    │      → 半衰期测试（70-80% 通过）
    │      → 安慰剂测试（90-95% 通过）
    │
    └── 8. KB 写回
           → 500-5000 原始公式 → 最终 2-20 只入库
           → 累计过滤率 99-99.6%
```

**依赖规则：** 每一层**完全依赖**上一层产生的候选集。空集传播：如果 P3 返回 0 个因子 → P4 自动跳过 → P6 无候选 → 无写回。

#### 模式 B：空集传播的短路点

```
路径上的多个短路点：

1. P3 MCTS 入口：无可用池 → 跳过，标记 degraded
2. P4 GA 入口：P3 产出 0 个因子 → 跳过，标记 degraded
3. P6 入口：top_factors 为空 → alert_zero_candidates → 返回
4. OOS 验证器：数据不足 → InsufficientDataError
5. GA 适配器：池太小（n<30）→ 跳过该池
6. 种子过滤：字段全缺失 → 种子列表为空
```

**依赖规则：** 每个短路点检查前置步骤的产出 → 如果为空则跳过自身，标记 degraded → 下游接收到 degraded 标记 → 最终 P6 决定是否允许写回。

#### 模式 C：分位数过滤链（聚宽模式）

```
initial_list（全市场/指数）
    │
    ├── get_factor_filter_list(factor_A, asc=True, p1=0, p2=0.1)
    │   → 取因子A 前 10%
    │
    ├── get_factor_filter_list(peg_list, factor_B, asc=True, p1=0, p2=0.25)
    │   → 在 A 的前 10% 中取 B 的前 25%
    │
    ├── get_factor_filter_list(ebit_list, factor_C, asc=True, p1=0, p2=0.5)
    │   → 在 B 的前 25% 中取 C 的前 50%
    │
    ├── query.order_by(市值.asc()).limit(N)
    │   → 最后按流通市值排序取 N 只
    │
    └── filter_paused/filter_limitup/filter_st → 最终持仓
```

**依赖规则：** 严格的**逐层收缩**链——每层在前一层的输出上操作。顺序敏感：因子 A→B→C 的排列顺序决定了最终池子构成的差异。

---

### 11.8 择时信号→选股因子门控

#### 模式 A：Pipeline 阶段门控（CLI→配置→执行）

```
CLI 层                        配置层                      执行层
─────                        ──────                      ──────
--mode smart                 SmartConfig                 SmartPipeline.run()
    │                            │                            │
    ├── --smart-skip-mcts    →  cfg.smart_skip_mcts=True  →  P3 跳过
    ├── --smart-skip-ga      →  cfg.smart_skip_ga=True    →  P4 跳过
    ├── --smart-skip-diff    →  cfg.smart_skip_diff=True  →  P5 跳过
    ├── --smart-skip-llm-agent→ cfg.smart_skip_llm=True   →  P3.5 跳过
    ├── --llm mock           →  llm_type=mock             →  合成因子替代 LLM
    └── --mode mock          →  MOCK_OVERRIDES            →  零阈值+最小迭代
                                     │
                                     ▼
                              MOCK_OVERRIDES 效果：
                              IC_threshold=0.0（全通过）
                              IR_threshold=0.0
                              stock_pools=["csi500"]
                              smart_skip_diff=True
                              smart_min_factors=3
```

**依赖规则：** CLI flag → config 属性 → phase 条件 lambda `lambda: not cfg.smart_skip_mcts` → 决定 phase_fn() 是否被调用。这是一个**静态门控**（运行前就确定）。

#### 模式 B：阈值门控链

```
L0 IC 门：|rank_ic| ≥ 0.02          ← 基本 IC 过滤
L0 IR 门：|ic_ir| ≥ adjusted(0.3)   ← 池感知 IR 过滤
ZOO 门：  |rank_ic| ≥ 0.005         ← 入库硬下限（不可 bypass）
OOS 门：  |oos_ic_ir| ≥ adj(0.15)   ← 样本外验证
HL 门：   HL_min(horizon) ≤ hl ≤ HL_max(horizon)  ← 半衰期上下限
Placebo： p < 0.05                   ← 随机化检验
FDR：     BH q < 0.1                 ← 多重比较校正
```

**依赖规则：** 这些门形成**严格递增的严格性**——每个门都比前一个更严格。任何门失败则因子被拒绝。门与门之间独立（不共享状态）。

#### 模式 C：Mock 模式门控层次

```
1. CLI 层：--mode mock → MOCK_OVERRIDES（所有阈值归零）
2. 管线层：流程用 SmartPipeline 但跳过高成本步骤（DiffSearch）
3. LLM 层：llm_type=mock → 不使用真实 LLM
4. 评估层：IC_threshold=0 → 所有因子通过 L0 门
5. Zoo 层：mock 因子被 zoo.add() 拒绝（除非 force=True）
6. 环境层：QUANTGPT_REQUIRE_NON_MOCK=1 → sys.exit(2)
```

**依赖规则：** 最外层的 mock flag 传播到所有内层——但 zoo 层有一个**硬防线**：`metric_path=="mock"` 时即使管线通过了，zoo 也不入库。只有 `force=True` 可以绕过（仅 GA 种子使用）。

#### 模式 D：内存感知自动门控

```
if free_memory < 4GB:
    config.smart_skip_ga = True  # 自动跳过 P4 GA
    logger.info("内存不足，跳过 GA 阶段")
```

**依赖规则：** 系统资源信号 → 配置覆写 → 阶段跳过。环境触发的外部门控。

---

### 11.9 因子合成依赖图

#### 模式 A：表达式树依赖

```
原始字段层（data）──▶ 时序算子层 ──▶ 截面算子层 ──▶ 排名输出
                        │               │              │
                    ts_mean(close,20)   rank(x)      rank(ts_mean(close,20))
                    ts_std(volume,10)   zscore(x)
                    ts_delta(high,5)
                    ts_corr(A,B,20)
                    decay_linear(x,10)
                        │               │
                        └──────┬────────┘
                               ▼
                    二元算子层（add/sub/mul/div）
                        │
                        ▼
                    特殊算子层（indneutralize, where, clip）
```

**依赖规则：** 数据流是**自底向上**的——原始字段不可再分 → 时序算子依赖原始字段 → 截面算子依赖时序输出 → 二元算子依赖两个子表达式 → 排名是最外层。求值顺序严格遵循这棵树。

#### 模式 B：三层复合评分

```
第一层（表达式内复合）：
    rank(decay_linear(close - ts_mean(close,20), 5))
    → 3 层嵌套，4 个操作符
    
第二层（单因子多目标评分）：
    composite_score = 0.40 × sharpe + 0.25 × |IC| + 0.15 × IR + 0.10 × stability - 0.10 × turnover
    → 5 个指标加权和为 1 个分数
    
第三层（投资组合多因子复合）：
    因子 A 权重 = 聚类间等权 × 聚类内 Sharpe 加权
    → 相关性分群 → 群间等权 → 群内绩效加权
```

#### 模式 C：缓存依赖链

```
求值缓存是三层级联：

1. LRU 缓存（进程内，线程安全）
   key = formula + pool + horizon + delay + start_date + end_date
   未命中 → 查下一层

2. SQLite 持久缓存（跨进程/跨运行）
   同一 key → 如果查到就 promote 到 LRU
   未命中 → 实际计算

3. 子树指纹索引（AlphaZoo 内，用于相似度检测）
   不缓存结果，缓存结构指纹
   用于去重而非加速
```

**依赖规则：** 缓存查询路径是严格线性的（L1→L2→compute）。缓存自动失效条件：`reset()` 调用清空 LRU；不同 start/end date 产生的不同 key 隐式无效化。

---

### 11.10 行业/市值分层→因子适配

#### 模式 A：6 大行业×4 因子矩阵

每个行业配 4 个因子（动量+低波是普适的，行业特异性因子不同）：

| 行业 | 动量(20d) | 低波(20d) | 行业因子 1 | 行业因子 2 |
|------|----------|----------|-----------|-----------|
| 金融 | 25% | 25% | PE 价值(25%) | 北向资金流(25%) |
| 周期 | 30% | 25% | PB 价值(25%) | 价格反轉(20%) |
| 科技 | 30% | - | 量价负相关(25%) | 营收增长(20%) |
| 消费 | 25% | 25% | ROE 质量(30%) | PE 价值(20%) |
| 医药 | 25% | 25% | ROE 质量(30%) | 估值-价格负相关(20%) |
| 新能源 | 30% | - | 北向资金流(25%) | 营收增长(25%) |

**依赖规则：** `sector_name` → `SECTOR_FACTORS[sector]` → 4 因子加权组合。动量+低波是所有行业的**共享基座**，行业特异性因子叠加在基座上。

#### 模式 B：池感知评分权重

同样的因子在不同池子中的**评分维度权重**不同：

| 评分维度 | hs300(大盘) | csi500(中盘) | csi1000/2000(小盘) |
|---------|------------|-------------|-------------------|
| effectiveness(有效性) | 0.25 | 0.40 | 0.40 |
| stability(稳定性) | **0.35** | 0.15 | 0.15 |
| turnover(换手率) | 0.10 | 0.15 | 0.15 |
| diversity(多样性) | 0.10 | 0.10 | 0.05 |
| overfitting(过拟合) | 0.10 | 0.05 | 0.05 |
| sharpe(夏普) | 0.05 | 0.10 | 0.10 |
| robustness(鲁棒性) | 0.05 | 0.05 | **0.10** |

**依赖规则：** `pool_name` → `POOL_WEIGHTS.get(pool, _default)` → 评分公式 `sum(dim × weight)`。大盘因子看重稳定性，小盘因子看重有效性+鲁棒性。

#### 模式 C：行业集中度惩罚

```
max_industry_weight > 0.5 → zoo 拒绝（hard gate）
max_industry_weight > 0.4 → aggregate_score 减分（soft penalty）
    penalty = -0.08 × min((max_ind - 0.4) / 0.3, 1.0)
```

**依赖规则：** 因子值在各行业的分布 → `max_industry_weight` → 软硬两层惩罚。超过 50% 直接拒绝，超过 40% 扣分不减权。

#### 模式 D：中性化依赖

```
indneutralize(rank(pb_lf), industry)     // 行业中性化：减去行业均值

cap_neutralize(factor, log_market_cap)   // 市值中性化：回归残差

combined：先行业中性化 → 再市值中性化（顺序可配置）
```

**依赖规则：** 中性化操作**消除**了因子对行业/市值的依赖（使因子在行业内选股，或在不同市值间可比）。代价是降低因子的原始区分度。

---

### 11.11 依赖模式全景总结

#### 6 种核心依赖类型

| # | 依赖类型 | 信号方向 | 示例 | 阻断方式 |
|---|---------|---------|------|---------|
| 1 | **门控链（Gate Cascade）** | 顺序→ | L0→L1→L2 | 任意门失败即阻断 |
| 2 | **条件分支（If-Else）** | 条件→目标 | 体制→风格乘数 | 不同分支选择不同路径 |
| 3 | **信号叠加（Signal Composite）** | 并行→聚合 | 风控多信号累加 | 各信号独立，最终叠加 |
| 4 | **状态机（State Machine）** | 状态←事件 | 因子生命周期 | 状态间有向转换 |
| 5 | **替代链（Fallback Chain）** | 回退← | 字段缺失回退 | 越高层越弱 |
| 6 | **互斥规则（Mutual Exclusion）** | 单向互斥 | 行业→估值因子选择 | 同一维度不能共存 |

#### 3 种依赖传播模式

```
1. 串联传播（Sequential）
   输入 → A → B → C → 输出
   每个步骤依赖前一步结果
   例：P0→P1→P2→P3→P4→P5→P6→P7

2. 并联传播（Parallel）
       ┌→ A ─┐
   输入 ┼→ B ─┼→ 聚合 → 输出
       └→ C ─┘
   多个信号独立计算 → 最终加权/门控组合
   例：动量+趋势+波动率 → 复合评分 × 门控

3. 反馈传播（Feedback）
   输入 → A → B → C → 输出
                ↑      │
                └──────┘
   下游输出反馈回上游作为下一次输入
   例：Multi-Round Feedback → 本轮 Top-10 → 下轮种子
```

#### 代码库中的依赖模式拓扑

```
P0 ──▶ P1 ──▶ P2 ──▶ P3 ──▶ P4 ──▶ P5 ──▶ P6 ──▶ P7
                      │       │       │
                      │       │       └── P6a(LLM门) ──┐
                      │       │                         ├── P6b(验证门) ──▶ KB 写回
                      │       └── P4 产出 ──▶ P6a ──────┘
                      │
                      └── P3 产出 ──▶ P3.5(LLM Agent) ──▶ P4(种子)
                      
调度层(定时/事件)
    │
    ├── 逐日：health check ──▶ decay alert ──▶ re-eval queue
    ├── 逐周：correlation analysis ──▶ attention list
    ├── 逐月：full universe rebuild ──▶ factor catalog
    └── 逐季：multi-pool pipeline ──▶ full re-scoring
```

---

## 十二、聚宽策略中的事件指标判断模式

> 基于 569+ 策略文件的 10 路并行分析。
> 本节覆盖第 1-11 节未涉及的**事件驱动型**模式——不是静态因子排序，而是通过检测特定事件（涨停、炸板、竞价异动、反包等）来触发交易决策。
> 策略来源：`jk2bt-main/strategies/` + `聚宽有价值策略558/` 两个目录，共 569+ 文件。

---

### 11.1 涨停/打板/连板事件体系

这是聚宽社区最核心的事件体系，约 40% 的策略直接或间接依赖涨停事件。

#### 11.1.1 涨停检测（封板识别）

```
close == high_limit → 封板
high >= high_limit AND close < high_limit → 炸板（盘中触及涨停但收盘未封住）
low == high_limit → 一字板（开盘即涨停封死至收盘）
```

**检测代码模板：**
```python
# 标准封板识别
df = get_price(stock_list, end_date=date, fields=['close', 'high_limit'], count=1, panel=False)
hl_list = list(df[df['close'] == df['high_limit']].code)

# 炸板识别
df = df[(df.high >= df.high_limit) & (df.close < df.high_limit) & (df.paused == 0)]

# 一字板识别
df[df.low == df.high_limit]
```

#### 11.1.2 连板计数算法（3 种实现）

| 算法 | watch_days | 策略数 | 特征 |
|------|-----------|--------|------|
| **逐天累加**（wywy1995 标准） | 10-20 | ~15 | `range(2, watch_days+1)` 逐天检查 `count == d`，取最大连续天数 |
| **Run-length**（冲天炮/叶松） | 10 | ~5 | 日期不连续则重置计数，最近一天的最大值为最高板 |
| **累积重置**（get_continue_count_df1） | 5-90 | ~3 | 利用 `diff==1` 判断连续性，`[0,1,2,0,1,2,3]` 模式输出最终板数 |

```python
# 最常用的连板计数（wywy1995 标准）
def get_continue_count_df(hl_list, date, watch_days=20):
    ccd = pd.DataFrame()
    for d in range(2, watch_days + 1):
        HLC = get_hl_count_df(hl_list, date, d)
        CHLC = HLC[HLC['count'] == d]
        ccd = pd.concat([ccd, CHLC])
    # 每个股票取最大连板数
    ccd = ccd.groupby(level=0).max().sort_values('count', ascending=False)
    return ccd  # index=股票, columns=[count, extreme_count]
```

#### 11.1.3 最高板龙头识别与情绪周期

```python
ccd = get_continue_count_df(hl_list, date, 20)
M = ccd['count'].max()          # 市场最高连板数 = 情绪高度
CCD = ccd[ccd['count'] == M]    # 最高板龙头

# 情绪周期判断
emo = M
cyc = 1 if emo == max(g.emo_count[-3:]) and emo != 0 else 0  # 3日滚动最高
l = len(CCD)                    # 龙头数量
r = 100 * len(CCD) / len(hl_list)  # 晋级率 = 最高板数/涨停总数
```

| 情绪指标 | 计算方式 | 含义 |
|---------|---------|------|
| **emo（最高板数）** | `ccd.count.max()` | 情绪高度，越高越好 |
| **cyc（周期）** | `emo == max(最近3日)` | 情绪是否处于上升周期 |
| **l（龙头数量）** | `len(CCD)` | 独食 vs 齐涨 |
| **r（晋级率）** | `高板数/涨停总数` | 资金接力意愿 |
| **extreme_count（一字板天数）** | `low == high_limit` 天数 | 独食程度，越小换手越充分 |

**使用这些模式的策略：** `02 连板龙头策略`, `07 连板龙头策略`, `20 冲天炮最高板策略`, `56 追总龙头`, `88 WY龙头打板`, `93 234板介入`, `95 冲天炮迭代`

#### 11.1.4 首板过滤（排除连板）

```python
# 方法 A：用连板计数排除
ccd = get_continue_count_df(hl_list, date, 10)
lb_list = list(ccd.index)
first_board_list = [s for s in hl_list if s not in lb_list]

# 方法 B：排除前 N 日曾涨停
hl1 = get_ever_hl_stock(initial_list, date_1)  # 前日曾涨停
hl2 = get_ever_hl_stock(initial_list, date_2)  # 前前日曾涨停
first_board_list = [s for s in hl_list if s not in set(hl1 + hl2)]
```

**常见参数：** 连板观察天数=10，排除前1-3日涨停

---

### 11.2 集合竞价事件体系

约 20 个策略使用集合竞价数据，按精细度分为 3 个层级。

#### 11.2.1 竞价量比（最基础，5+策略共用）

```python
auction_data = get_call_auction(s, start, end, fields=['time','volume','current'])
volume_ratio = auction_data['volume'][0] / prev_day_data['volume'][0]
if volume_ratio < 0.03:  # 竞价量/昨量 < 3% 则跳过
    continue
```

**阈值：** `≥ 0.03`（3%）是 5 个策略共享的硬阈值，无一例外。

#### 11.2.2 竞价涨幅区间（策略差异最大的参数）

| 子模式 | 下界 | 上界 | 参考基准 | 策略数 |
|-------|------|------|---------|--------|
| **高开型**（首板追涨/弱转强） | 0% (`1.0`) | 6% (`1.06`) | `prev_close` 或 `high_limit/1.1` | ~8 |
| **低开型**（首板低开） | -4.5% (`0.955`) | -3% (`0.97`) | `prev_close` | ~5 |
| **弱转强型**（炸板回封） | -2% (`0.98`) | +9% (`1.09`) | `high_limit/1.1` | ~3 |
| **低开宽幅**（韶华系列） | -5.5% (`0.945`) | -1.5% (`0.985`) | `prev_close` | ~2 |

```python
# 高开型
current_ratio = auction_data['current'][0] / prev_day_data['close'][-1]
if current_ratio <= 1.0 or current_ratio >= 1.06: continue

# 低开型
open_pct = current_data[s].day_open / prev_day_data['close'][-1]
if not (0.955 <= open_pct <= 0.97): continue

# 弱转强型（涨停价/1.1 = 前收盘）
current_ratio = auction_data['current'][0] / (current_data[s].high_limit / 1.1)
if current_ratio <= 0.98 or current_ratio >= 1.09: continue
```

#### 11.2.3 卖一价趋势分析（最高精细度）

使用 `get_ticks()` 获取 09:15-09:25 的逐笔数据，分析 `a1_p`（卖一价）趋势。

```python
def gather_call_auction_data(s, date):
    t = get_ticks(s, end, start, None, ['time','current','a1_p','a1_v','b1_v'], skip=False)
    df = pd.DataFrame(t)
    df.current[df.current==0] = df.a1_p[df.current==0]  # 沪市 tick 缺值修复
    return df

# 买入信号：a1_p 在竞价区间持续创新高（抢筹）
a1_p_max = df['a1_p'].max()
a1_p0 = df['a1_p'][-1]
if 1.0382 < a1_p0 / prev_close < 1.0618 and a1_p0 == a1_p_max:
    buy_list.append(s)  # 集合竞价摸奖

# 卖出信号：a1_p 最后 3 个 tick 持续下降
a1_p0, a1_p1, a1_p2 = df['a1_p'][-1], df['a1_p'][-2], df['a1_p'][-3]
if a1_p0 < a1_p1 or a1_p1 < a1_p2 or a1_p0/prev_close < 0.98:
    order_target(s, 0)  # 竞价走弱，开盘卖出
```

**策略实例：** `04/44 集合竞价摸奖策略`, `99 竞价异动`, `46 竞价研究`

#### 11.2.4 集竞三合一模式（最复杂的竞价系统）

策略 `16 集合竞价三合一` 将 3 个独立的竞价模式整合在一个策略中运行：

```
每日选股池 = 一进二(高开)标的 + 首板低开标的 + 弱转强标的
               │               │                │
          竞价涨幅0-6%      低开3-4.5%      竞价涨幅-2%+9%
          量比≥3%           成交额≥1亿       前日炸板
          左压突破                           量比≥3%
```

---

### 11.3 反包/分歧/弱转强事件体系

这是打板策略的核心事件链，约 30 个策略文件使用此类模式。

#### 11.3.1 分歧识别模式

| 分歧类型 | 检测条件 | 策略数 |
|---------|---------|--------|
| **首阴分歧**（连板后首根阴线） | `close < high * 0.976` AND `close >= prev_close` AND `open == high` | ~5 |
| **缩量分歧**（涨停次日量萎缩） | `今日量 < 昨量 * 0.75` | ~3 |
| **大阴线分歧** | `(close-open)/avg < -5%` | ~2 |
| **炸板分歧** | `high==high_limit AND close!=high_limit` | ~8 |

```python
# 首阴分歧（龙头首阴战法）
if df_close < df_high * 0.976 \
   and df_close >= df_pre_close \
   and df_open == df_high:  # 开盘即最高（光头阴）
    number_stock = count_limit_num(stock, context)
    if number_stock >= 2 and sum_plus_num_8 <= 6:
        g.help_stock.append(stock)

# 缩量分歧
if latest_vol >= prev_vol * 0.75: continue  # 量缩不足75%则跳过
if latest_close < prev_close * 0.94: continue  # 跌幅>6%也跳过

# 炸板分歧
df.query('close!=high_limit and high==high_limit and paused==0')
```

#### 11.3.2 反包买入确认（分歧转一致）

```python
# 共性条件链（5+ 策略共享的模板）
if current_price > pre_close * 1.05 \        # 涨幅>5%（突破确认）
   and current_price > day_open_price \      # 突破开盘价（日内转强）
   and current_price > low_allday * 1.03 \   # 高于日内最低点3%（非V转失败）
   and current_price < high_limit_price:     # 未封板（还有空间）
   买入
```

**参数变体：**

| 策略 | 涨幅阈值 | 突破开盘价 | 时间窗口 | 额外条件 |
|------|---------|-----------|---------|---------|
| 分歧反包二板 | `>5%` | 是 | 09:40-11:20 | 涨停次数>10 |
| 缩量分歧反包 | `>5%` | 是 | 盘中 | 阳线确认 |
| 大阳分歧反包 | `>6%` | 是 | 09:55前 | 前日涨停封死 |
| 龙头首阴 | `>3%` | 是 | 09:40-11:20 | 突破前涨停价 |
| 弱转强竞价 | `>0%` | 竞价涨幅1-6% | 09:30 | 量比≥3%+左压 |

#### 11.3.3 底分型形态（2 个策略）

```python
# 底分型三要素：
# 第-3天：涨停 close == high_limit
# 第-2天：十字星 |实体|<2.5% AND 振幅<8% AND 在MA60上方
# 第-1天：高开>2% AND 收盘>第-3天收盘*1.07
if df_close_three == df_high_limit_three \
   and df_close_two > df_close_mean_60 \
   and rate_two < 0.025 and rate_two_high < 0.08 \
   and df_open_one > df_close_two * 1.02 \
   and df_close_three > df_close_two * 1.07:
    help_stock.append(stock)
```

**策略实例：** `02 龙头底分型战法-两年23倍`, `37 三阳三阴战法`

#### 11.3.4 锤型结构（低开探底涨停）

```python
if df_open < 0.95 * df_high \           # 低开（开盘<最高*95%）
   and df_close == df_high_limit \       # 收盘涨停
   and df_open > df_pre_close * 0.986 \ # 开盘未大幅低开
   and df_low < df_pre_close * 0.92:    # 盘中深跌>8%
    # 8日内涨停≤5, 30日内涨停≤4
    if sum_plus_num_8 <= 5 and sum_plus_num_30 <= 4:
        g.help_stock.append(stock)
```

**策略实例：** `10 龙头首阴战法改版二`

---

### 11.4 市场情绪/宽度/扩散指标体系

约 15 个文件专门构建市场级别的情绪/宽度指标，用于大盘择时而非个股选择。

#### 11.4.1 拥挤率（成交额集中度）

```python
def crowding_rate(end_date, top_pct=0.05):
    df = get_price(all_stocks, end_date=day, count=1, fields=["money"], panel=False)
    df = df.dropna().sort_values("money", ascending=False)
    n_top = max(1, int(len(df) * top_pct))
    crowd = df.iloc[:n_top]["money"].sum() / df["money"].sum() * 100
    return crowd  # top 5% 成交额占比
```

| 阈值 | 信号 | 来源 |
|------|------|------|
| `>= 55` | 拥挤预警，大盘顶部 | #42 拥挤率极速版 |
| `<= 33` | 资金分散，大盘底部 | #42 拥挤率极速版 |
| `> 60` | 偏高 | `market_sentiment_indicators.py` |
| `< 40` | 偏低 | `market_sentiment_indicators.py` |

#### 11.4.2 市场宽度（MA20 上方比例）

```python
def market_breadth(end_date, window=20):
    bias = (close - close.rolling(window).mean()) / close.rolling(window).mean() * 100
    return (bias > 0).sum() / len(bias) * 100  # BIAS>0 的比例
```

**行业级宽度：** `close > MA20` → 按申万一级行业聚合 → 31×N 日矩阵，作为行业轮动筛选器。

#### 11.4.3 扩散指数

```python
# ROC 扩散指数
ks = (end_price - open_price) > 0  # 区间内正收益的股票
ks_index = len(ks[ks]) / len(ks)   # 正收益比例
# 双均线择时
EMA6 = talib.EMA(ks_index, 6)
EMA28 = talib.EMA(ks_index, 28)
signal = 1 if EMA6 < EMA28 else 0  # 空头信号→清仓
```

**关键参数：** watch_day=20（ROC窗口），EMA6/28，中证1000成分股。

#### 11.4.4 牛熊指标（波动率/换手率比值）

```python
kernel_index = std_200 / turnover_rate_200  # 波动率/换手率
# 与上证指数相关系数: -0.55
# 双均线/布林带作用于 kernel_index（而非直接作用于指数）
```

| 波动率 | 换手率 | 市场状态 | 交易动作 |
|-------|-------|---------|---------|
| ↑上行 | ↓下行 | **熊市** | 空仓 |
| ↑上行 | ↑上行 | **牛市** | 持仓 |
| ↓下行 | ↑上行 | **牛初/反弹** | 加仓 |
| ↓下行 | ↓下行 | **震荡** | 轻仓 |

**策略实例：** `63 研究 【复现】华泰-波动率和换手率构建牛熊指标`

#### 11.4.5 市场底部特征（9 维度合成）

`market_sentiment_indicators.py` 中的 `bottom_features()` 同时计算 9 个底部指标：

| 指标 | 计算方式 | 底部信号 |
|------|---------|---------|
| 低价股比例 | `close < 2` 的股票占比 | 高 |
| PB<1 比例 | `PB < 1` 的股票占比 | 高 |
| 成交量萎缩程度 | 当前总量/历史最大量 | <20% |
| 平均每只成交额 | 总成交额/交易股票数 | 低 |
| 中位数最大回撤 | `1 - 当前价/最高价` 的中位数 | 高 |
| IPO 破发率 | 1年内 IPO 首日涨幅<0 | 高 |

---

### 11.5 RSRS/动量/趋势择时体系

约 60+ 策略文件使用该体系，是 ETF 轮动策略的标配。

#### 11.5.1 经典 RSRS 修正标准分

最核心的时序择时信号，60+ 策略使用，其中 20+ 策略有独立参数调优。

```python
# RSRS 核心：OLS(high ~ low) → 斜率 Z-score × R²
def get_ols(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - (sum((y - (slope*x + intercept))**2) / ((len(y)-1) * np.var(y, ddof=1)))
    return intercept, slope, r2

high_low_data = attribute_history(ref_stock, N, '1d', ['high', 'low'])
intercept, slope, r2 = get_ols(high_low_data.low, high_low_data.high)
g.slope_series.append(slope)
rsrs_score = get_zscore(g.slope_series[-M:]) * r2

# 阈值判别
if rsrs_score > 0.7: return "BUY"
elif rsrs_score < -0.7: return "SELL"
else: return "KEEP"
```

| 参数 | 默认值 | 变异范围 | 含义 |
|------|--------|---------|------|
| N（回归窗口） | 18 | 16-18 | high~low 的 OLS 天数 |
| M（标准分历史窗口） | 600 | 200-1100 | 计算 Z-score 的历史长度 |
| threshold（阈值） | 0.7 | 0.4-1.0 | 不同指数独立配参 |

#### 11.5.2 RSRS 变形（7 种）

| 变形 | 公式 | 文件 |
|------|------|------|
| **标准修正** | `zscore × r²` | 20+ 策略 |
| **钝化** | `zscore × r²^(2×std_percentile)` | #24 |
| **成交量加权** | WLS(high~low, weights=volume) → `zscore × r²` | #67 |
| **右偏** | `zscore × β × r²` | #67 |
| **钝化右偏** | `zscore × β × r²^(2×std_percentile)` | #67 |
| **+MA双确认** | RSRS + MA(20) 上行 | #17 |
| **+MA60乖离** | RSRS + close > MA60 | #16 |

#### 11.5.3 动量评分（ETF 轮动核心）

```python
def get_momentum_score(stock, days=25):
    data = attribute_history(stock, days, '1d', ['close'])
    y = np.log(data.close)
    x = np.arange(len(y))
    slope, _ = np.polyfit(x, y, 1)
    annualized_returns = math.pow(math.exp(slope), 250) - 1
    r_squared = ...  # 拟合优度
    score = annualized_returns * r_squared
    return score
```

**乖离率动量变体：**
```python
bias = (close / close.rolling(90).mean())[-momentum_day:]  # 相对MA90乖离
score = np.polyfit(np.arange(g.momentum_day), bias/bias[0], 1)[0]
```

#### 11.5.4 标准组合管道（60+ 策略共享）

```
Step 1: 动量评分排序（log-close polyfit）
Step 2: RSRS 修正标准分（zscore × r²）
Step 3: 决策映射（BUY/SELL/KEEP）
Step 4: BUY → 全仓动量第一；SELL → 清仓→货币基金(511880)
```

**变形：** RSRS 信号可附加 MA 确认、北向资金门控、钝化处理、卡尔曼滤波、低通滤波。

---

### 11.6 北向资金/资金流体系

17 个文件使用北向资金数据，涵盖 9 种独特模式。

#### 11.6.1 数据源

| API 表 | link_id | 用途 |
|--------|---------|------|
| `finance.STK_ML_QUOTA` | 310001/310002 | 沪股通/深股通每日额度 | 大盘择时 |
| `finance.STK_HK_HOLD_INFO` | 310001/310002 | 个股港资持股比例 | 选股因子 |
| `finance.STK_EL_TOP_ACTIVATE` | 310001/310002 | 席位级买卖明细 | 事件驱动 |

#### 11.6.2 北向净流入方向→大盘择时

```python
def get_north_money(context):
    yesterday = context.previous_date
    # 查询沪/深股通最近 10 天买卖数据
    n_sh = finance.run_query(query(finance.STK_ML_QUOTA)
        .filter(finance.STK_ML_QUOTA.day <= yesterday,
                finance.STK_ML_QUOTA.link_id == 310001)
        .order_by(finance.STK_ML_QUOTA.day.desc()).limit(10))
    n_sz = finance.run_query(query(finance.STK_ML_QUOTA)
        .filter(finance.STK_ML_QUOTA.link_id == 310002)...)
    total_net_in = 0
    for i in range(0, 3):  # 累计最近 3 天
        sh_in = n_sh['buy_amount'][i] - n_sh['sell_amount'][i]
        sz_in = n_sz['buy_amount'][i] - n_sz['sell_amount'][i]
        total_net_in += sh_in + sz_in
    g.north_money = total_net_in  # < -10 亿 → 清仓门控
```

#### 11.6.3 北向资金布林带（5 个策略）

```python
money_df['net_amount'] = money_df['quota_daily'] - money_df['quota_daily_balance']
mid = money_df['net_amount'].mean()
upper = mid + stdev_n * stdev
lower = mid - stdev_n * stdev
mf = money_df['net_amount'].iloc[-1]

if mf > upper: BUY
elif mf < lower: SELL
```

**参数变体：** window=20~252，stdev=1.5~2.0，标的包括 IF 期货/ETF/个股。

#### 11.6.4 多周期北向布林带复合信号（最复杂的北向模式）

同时计算 252/150/80/20 四种周期的北向净流入布林带。若 ≥3 条上轨突破则买入，≥2 条下轨跌破则清仓。

#### 11.6.5 北向持股比例选股因子

```python
df_hk_hold = finance.run_query(query(finance.STK_HK_HOLD_INFO)
    .filter(finance.STK_HK_HOLD_INFO.code.in_(stock_list),
            finance.STK_HK_HOLD_INFO.link_id != '310005')
    .order_by(finance.STK_HK_HOLD_INFO.share_ratio.desc()))
# 取持股比例 Top10~Top15 买入
```

---

### 11.7 大盘/宏观择时体系

#### 11.7.1 指数级熔断（3 条件复合）

```python
# 策略 #50 的三重熔断
# 1. MA5 站上：3 个指数中 ≥2 个站上 MA5
on_ma5_num = sum(1 for idx in stop_loss_index if pre_close >= df_idx.mean())
if on_ma5_num < 2: g.trade_signal = False

# 2. MACD 柱状图上扬
if df_idx['macdhist'][-1] < df_idx['macdhist'][-2]: g.trade_signal = False

# 3. 开盘跌幅门控
open_down = sum(1 for idx in stop_loss_index if curr_data[idx].day_open < g.pre_close_index[idx]*0.99)
if open_down >= 2: g.trade_signal = False
```

#### 11.7.2 宏观大周期择时

| 指标 | 计算方式 | 买入区间 | 卖出区间 | 策略实例 |
|------|---------|---------|---------|---------|
| **FED 指标** | `1/PE - 10Y国债收益率` | 底部 10% 分位 | 顶部 10% 分位 | #97 |
| **格雷厄姆指数** | `(1/PE) / 10Y国债收益率` | 底部 5% 分位 | 顶部 5% 分位 | #97 |
| **PE 标准差偏离度** | `(当前PE - 均值PE) / 标准差` | <-1σ | >+1σ | #53 定投 |
| **股债比** | `股票预期收益 / 债券预期收益` | 高 | 低 | #07/57/58 |

#### 11.7.3 恐慌买入信号

```python
# 沪深 300 连续两日跌 > 3%（恐慌买入机会）
if (index_pct[-1] < -0.03) and (index_pct[-2] < -0.03):
    buy_signal = True
```

---

### 11.8 炸板/封板/排板事件体系

#### 11.8.1 炸板回封模式

```python
# 昨日炸板检测
g.df_high_limit = df[(df.high >= df.high_limit) &
                      (df.close < df.high_limit) &
                      (df.paused == 0)]

# 上影线过滤：上影线占比 < 30%
shadow_ratio = (high - max(open, close)) / (high - low)
if shadow_ratio >= 0.3: continue

# 今日买入：突破昨日最高价
if current_price >= yesterday_high:
    buy_list.append(stock)
```

#### 11.8.2 排板买入（限价单排队）

```python
if current_data[s].last_price == current_data[s].high_limit:
    order_value(s, value, LimitOrderStyle(current_data[s].day_open))
else:
    order_value(s, value, MarketOrderStyle(current_data[s].day_open))
```

#### 11.8.3 跌停排板卖出

```python
if current_data[s].last_price == current_data[s].low_limit:
    order_target_value(s, 0, LimitOrderStyle(current_data[s].low_limit))
else:
    order_target_value(s, 0, MarketOrderStyle())
```

---

### 11.9 形态识别/技术指标事件体系

#### 11.9.1 缠论笔/线段/中枢

Chan_Strategy 类实现完整的缠论交易系统：

```
K线包含处理(向上/向下合并)
  → 顶底分型识别(3K线比较)
    → 笔识别(交替+≥4K线间隔)
      → 中枢识别(前3笔重叠区间ZG>ZD)
        → 背驰判断(MACD面积比较)
          → B1/B2/B3 买点, S1/S2/S3 卖点
```

**策略实例：** `11 缠论交易策略`, `51 缠论交易策略`

#### 11.9.2 MACD 多周期共振

```python
# 周线 MACD(12,26,9): 0下第二低金叉
# 60分钟 MACD(12,26,9): 0下金叉
# 买入条件：周线第二低金叉 + 60分钟金叉 + DEA排名TOP3
```

**策略实例：** `74 MACD多周期共振，精准打击`

#### 11.9.3 RSI 超买超卖

| 参数 | 超卖买入 | 超买卖出 | 策略实例 |
|------|---------|---------|---------|
| `RSI(6)` | `15 < RSI < 25` | `RSI > 85` | #40 RSI学习贴 |
| `RSI(14)` | `RSI < 50` 筛选 | `RSI > 70` | #80 基本面+RSI |

#### 11.9.4 均线黏合后突破

```python
# 13/34/55 日均线黏合度 ≤ 3% + 突破 30 日最高点 + 多头排列
if (close13 > close34 > close55) \
   and (close > highest_30) \
   and all(abs((ma_a - ma_b)/ma_b) <= 0.03 for ma_a, ma_b in pairs):
    buy_list.append(stock)
```

**策略实例：** `41 均线黏合，突破前三十个交易日最高点选股法`

#### 11.9.5 其他技术指标

| 指标 | 策略实例 | 典型用法 |
|------|---------|---------|
| R-breaker | #76 | 6 个关键价位(R1-R3,S1-S3) 的日内突破/反转 |
| TD 序列 | #74 | Setup(4日比较)+Countdown(13) 的趋势反转 |
| 菲阿里四阶 | #58 | 昨高=卖, 昨低=买 的 T+1 短线挂单 |
| BOLL 收窄+突破 | #84 | 布林线<10%收窄+突破上轨+TRIX/MACD金叉 |
| BBI (3,6,12,24) | #85, #69 | 30分钟 BBI动量排序→全仓买入动量最小 |

---

### 11.10 事件驱动的止损/止盈体系

与因子策略不同，事件策略的止损/止盈同样**以事件为核心**而非固定比例。

#### 11.10.1 未涨停时间卖出（最普遍）

```python
# 尾盘 14:50 (或 11:28 早盘)
if hour >= 14 and minute >= 50:
    for s in context.portfolio.positions:
        if curr_data[s].last_price < curr_data[s].high_limit:
            order_target(s, 0)  # 非涨停即出
```

#### 11.10.2 分时阶梯止损（弱转强专属）

```python
# 3 道防线，止损线上移
09:30: if price < cost * 0.97 → 卖出（亏3%即走）
10:30: if price < cost * 1.00 → 卖出（不赚就走）
13:30: if price < cost * 1.03 → 卖出（不到3%利润就走）
# 最后防线：14:50 未涨停 → 卖出
```

#### 11.10.3 最高点回撤止损

```python
# 从日内最高点回落 N% 即卖出（N 通常 = 7-15%）
if current_price < high_allday * (1 - N/100):
    order_target(s, 0)
```

| 策略 | 回撤阈值 N | 备注 |
|------|-----------|------|
| 龙头首阴 | 13.1% | `df_max_high * 0.869` |
| 缩量分歧反包 | 8% | `high_allday * 0.92` |
| 昨日炸板股 | 7% | 从最高点回撤 7% |
| 分歧反包二板 | 8% | `high_allday * 0.92` |

#### 11.10.4 5 分钟 K 线暴跌检测

```python
# 两笔 5 分钟 K 线跌幅 > 5% → 立即卖出
df_5min = get_price(stock, count=2, frequency='minute', fields=['close'])
if df_5min['close'].iloc[0] > df_5min['close'].iloc[1] * 1.05:
    order_target(stock, 0)
```

#### 11.10.5 竞价走弱卖出

```python
# 集合竞价 a1_p 持续递减 → 开盘卖出
if a1_p_trend == 'down' or a1_p0 / prev_close < 0.98:
    order_target(s, 0)
```

---

### 11.11 事件指标与因子指标的核心差异总结

| 维度 | 因子指标（第1-11节） | 事件指标（本节） |
|------|-------------------|----------------|
| **信号类型** | 截面排序（哪只股票好） | 时序检测（发生了什么事件） |
| **数据来源** | `get_fundamentals`, `get_factor_values` | `get_price`, `attribute_history`, `get_call_auction`, `get_ticks` |
| **决策逻辑** | 排序 → Top-N | 条件链 → IF-THEN-ELSE |
| **风控方式** | 固定比例止损/ST过滤 | 事件止损（未涨停/竞价走弱/K线暴跌） |
| **调仓频率** | 周/月 | 日/盘中/分钟级 |
| **信号时效** | 可持有多天到数周 | 通常 T+0~T+3 |
| **关键参数** | 因子权重、分位数 | 涨停检测窗口、竞价区间、回撤阈值 |
| **策略占比** | ~60%（基本面/多因子） | ~40%（打板/涨停/竞价/短线） |
| **最大风险** | 因子失效、过拟合 | 封板率下降、打板次日低开 |

#### 事件指标体系的 3 层信号金字塔

```
Level 1：市场级（大盘择时 / 情绪 / 宽度 / 拥挤率）
  ↓  决定"能不能做"
Level 2：事件级（涨停 / 炸板 / 竞价 / 反包 / 北向）
  ↓  决定"做什么事件"
Level 3：个股级（突破确认 / 分时走强 / 左压量能）
      ↓  决定"何时买"
      交易执行
```

#### 最值得复用的 10 段事件检测代码

```python
# 1. 涨停检测
close == high_limit

# 2. 连板计数
sum((close == high_limit) for d in range(2, N+1))

# 3. 竞价量比 >= 3%
get_call_auction(s)['volume'][0] / prev_volume >= 0.03

# 4. RSRS 修正标准分
zscore(OLS(high~low).slope) * r2

# 5. 拥挤率
top5pct_money / total_money * 100

# 6. 竞价涨幅区间
0.955 < day_open/prev_close < 0.97 (低开)
1.0 < day_open/prev_close < 1.06 (高开)

# 7. 分歧转一致反包
current > prev_close*1.05 AND current > day_open AND current < high_limit

# 8. 尾盘非涨停即出
if last_price < high_limit: order_target(s, 0)

# 9. 北向净入方向门控
sum(north_buy - north_sell for 3 days) < -10亿 → SELL

# 10. 炸板回封
昨high==high_limit AND 昨close!=high_limit → 今突破昨高买入
```

---

## 附录：关键文件索引

| 文件 | 关键内容 | 行数 |
|------|---------|------|
| `quantgpt/core/thresholds.py` | 所有阈值 SSOT（L0_IC_MIN, L0_IR_MIN, OOS_*） | ~200 |
| `quantgpt/engine/zoo.py` | AlphaZoo 门级联（_add_locked, ~14 gates） | ~2700 |
| `quantgpt/engine/evaluator.py` | 多指标计算（IC/IR/Sharpe/Turnover/Decay） | ~2260 |
| `quantgpt/engine/_oos_validator.py` | OOS 滑动窗口验证（3+1+1年） | ~450 |
| `quantgpt/pipeline/smart_pipeline.py` | P0-P7 编排、P6 双门、阶段健康检查 | ~3672 |
| `quantgpt/pipeline/seed_utils.py` | 池感知阈值、字段过滤、pool actionability | ~320 |
| `quantgpt/pipeline/ga_adapter.py` | GA 适配器、池感知跳过、SignFlip | ~270 |
| `quantgpt/pipeline/ga_signflip.py` | SignFlip 方向反转检测 | ~130 |
| `quantgpt/core/regime.py` | 6 维市场体制检测 | ~380 |
| `quantgpt/core/calibration_drift.py` | 校准漂移检测 | ~250 |
| `quantgpt/core/config/pipeline.py` | PipelineConfig、SmartConfig、MOCK_OVERRIDES | ~670 |
| `quantgpt/services/expression.py` | 递归表达式解析器 | ~1733 |
| `strategies/sector_rotation/rotation_engine.py` | 信号门控+截面选择 | ~270 |
| `strategies/sector_rotation/sector_config.py` | 6 行业×4 因子矩阵 | ~240 |
| `strategies/run_stable_pipeline.py` | filter_factors + compute_composite_score | ~470 |
| `strategies/run_regime_adaptive.py` | 体制感知风格乘数 | ~960 |
| `quantgpt/pipeline/governor/factor_momentum.py` | 因子动量、CUSUM 断点、生命周期 | ~430 |
| `quantgpt/pipeline/governor/adaptive_ensemble.py` | 体制对齐×衰减感知权重 | ~270 |
| `quantgpt/pipeline/theme_generator.py` | 体制感知主题生成 | ~550 |
| `strategies/run_factor_scheduler.py` | 多频调度（日/周/月/季） | ~240 |
| `FACTOR_COMBINATION_GUIDE.md` | 15 种因子组合场景 | ~440 |

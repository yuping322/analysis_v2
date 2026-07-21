# 因子清单分析 101-234

> 分析日期：2026-07-21
> 分析范围：编号 101-234 共 134 个因子
> 分析方法：每个因子逐一对照 FactorRegistry（~1512 个已注册因子）及数据源映射

---

## 约定

| 标记 | 含义 |
|------|------|
| ✅ **已有** | 系统中已有同名/同类因子，可直接使用 |
| ⚠️ **部分已有** | 系统中有相似因子，但参数/实现有差异 |
| ❌ **未有** | 系统中未发现该因子，需新实现 |
| 🔧 **可组合** | 可用 Expression Engine 或复合因子快速实现 |

### 数据源表名速查

| 表 | 字段 | 来源 |
|----|------|------|
| `stock_daily` | open, high, low, close, volume, amount, change, change_pct, amplitude, pre_close | akshare/eastmoney/tushare |
| `stock_valuation` | pe_ratio, pe_ttm, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap, dv_ratio, dv_ttm | akshare/eastmoney/joinquant |
| `money_flow` | net_inflow, super_large_*, large_*, medium_*, small_* | eastmoney |
| `stock_minute` | open, high, low, close, volume, amount | eastmoney/akshare |
| `dragon_tiger` | buy_amount, sell_amount, net_amount | eastmoney |
| `block_trade` | price, volume, amount, premium_rate | eastmoney |
| `finance_indicators` | roe, roa, eps, bps, revenue, net_profit, debt_to_asset, etc. | joinquant/akshare |
| `financial_income` | operating_revenue, net_profit, eps | joinquant/akshare |
| `financial_balance` | total_assets, total_liabilities, total_equity | joinquant/akshare |
| `financial_cashflow` | operating_cf, investing_cf, financing_cf | joinquant/akshare |
| `analyst_forecast` | eps_mean, num_analysts | eastmoney/joinquant |
| `limit_up_pool` | limit_times, first_time, last_time | eastmoney/akshare |
| `limit_down_pool` | limit_times | eastmoney/akshare |

---

## 101-110

### 101 二阶动量加速度 ❌ 未有
- **公式**: `P_i,t = alpha + beta t + gamma t^2`
- **说明**: 对价格序列做二次回归，取二次项系数 gamma 作为加速度
- **数据需求**: `stock_daily.close`
- **现有参考**: Expression Engine 有 `ts_regression` 函数（`expression/phase2_ops.py:83`），可做一次回归，但无二次回归。二次项系数需新实现

### 102 累计振荡指标 (ASI) ⚠️ 部分已有
- **公式**: SI = 50 * E / (R * K) * K/M, ASI(N) = ΣSI
- **系统实现**: `momentum.py` 中 `mass` 因子为梅斯线（MASS），非 ASI；`technical.py` 无 ASI
- **⚠️ 注意**: 用户清单中序号 195 名为"振动升降指标(ASI)"，计算方式与此不同。此 102 号公式疑似重复/笔误，实际应为 **ASI = Σ[16 * X / (R * K)]**
- **数据需求**: `stock_daily.{open,high,low,close,pre_close}`
- **状态**: 需要实现

### 103 资金流量累积指标 (A/D) ✅ 已有
- **公式**: A/D_t = A/D_{t-1} + VOL_t * (2*CLOSE_t - HIGH_t - LOW_t)/(HIGH_t - LOW_t)
- **系统实现**: `technical_talib.py` 注册了 `talib_AD`（TA-Lib A/D 累积派发线，line 941）
- **数据需求**: `stock_daily.{high,low,close,volume}`
- **使用**: `FactorRegistry.get("talib_AD")`

### 104 主动成交额净额比率 ❌ 未有
- **公式**: (主动买入金额_{Large+Mid} - 主动卖出金额_{Large+Mid}) / (主动买入 + 主动卖出)
- **数据需求**: 需要 `money_flow` 表中 `buy_large_amount`, `buy_medium_amount`, `sell_large_amount`, `sell_medium_amount` 或类似分档字段
- **说明**: 涉及主动买入/卖出的分档成交明细，非标准 OHLCV 数据
- **数据表**: `money_flow`（需确认是否有 buy_xx/sell_xx 分列）
- **状态**: 需要实现

### 105 分析师目标价调整动量 ⚠️ 部分已有
- **公式**: WeightedTargetPrice_current - WeightedTargetPrice_lastyear
- **系统实现**: `analyst.py` 有 `analyst_factor`（分析师因子）；`consensus_revision.py` 有 `consensus_eps_revision_5d`, `consensus_eps_revision_20d`；`news_structure_factors.py` 有 `analyst_target_dispersion`（分析师目标价离散度）
- **数据需求**: 需要 `analyst_forecast` 表中目标价字段（若有）
- **状态**: 系统有分析师因子但缺少明确的"目标价调整动量"因子，可基于现有 API 组合实现

### 106 基于振幅阈值的低波动动量累积 ❌ 未有
- **公式**: Momentum_AC = ΣR_i（仅取振幅最低的 A% 交易日的收益）
- **数据需求**: `stock_daily.{close,high,low}`
- **状态**: 需全新实现

### 107 日内信息不对称强度因子 ❌ 未有
- **公式**: 两步回归：r_overnight = α + βR_overnight + ε_overnight → r_pm = α + βR_pm + ε_pm → stat(ε_overnight - ε_pm) → 残差再回归消除动量
- **数据需求**: 分钟级别行情（overnight/pm 段），`stock_minute` + 市场指数
- **状态**: 复杂因子，需全新实现

### 108 阿隆指标 (Aroon) ✅ 已有
- **系统实现**: `aroon_up_25`, `aroon_down_25`（`momentum.py:48-163`）；`technical.py:708` 另有 `aroon_down`；`technical_talib.py` 有 TA-Lib 版本
- **数据需求**: `stock_daily.{high,low}`
- **使用**: `FactorRegistry.get("aroon_up_25")`, `FactorRegistry.get("aroon_down_25")`, `FactorRegistry.get("talib_AROON")`

### 109 价格偏离移动均线百分比 (BIAS) ✅ 已有
- **系统实现**: `bias_5`, `bias_10`, `bias_20`, `bias_60`, `bias_6`, `bias_12`, `bias_24`（`technical.py:1427-1610`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("bias_5")` 等

### 110 布林买卖意愿比率 ❌ 未有
- **公式**: Σmax(0, High_i - Close_{i-1}) / Σmax(0, Close_{i-1} - Low_i)
- **说明**: 不同于布林带，是多日累积的上涨/下跌幅度比
- **数据需求**: `stock_daily.{high,low,close,pre_close}`
- **状态**: 需实现

---

## 111-120

### 111 蔡金资金流向指标 (CMF) ✅ 已有
- **公式**: CMF = ΣMFVOL / ΣVOL * 100, MFM = ((C-L)-(H-C))/(H-L)
- **系统实现**: `cmf_20`（`money_flow.py:29`）
- **数据需求**: `stock_daily.{high,low,close,volume}`
- **使用**: `FactorRegistry.get("cmf_20")`

### 112 钱德动量振荡器 (CMO) ✅ 已有
- **系统实现**: `technical_talib.py` 有 `talib_CMO_*` 系列（line 1088）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_CMO_14")` 等

### 113 商品通道指数 (CCI) ✅ 已有
- **系统实现**: `cci_10`, `cci_15`, `cci_20`, `cci_88`（`momentum.py:309-508`）
- **数据需求**: `stock_daily.{high,low,close}`
- **使用**: `FactorRegistry.get("cci_20")` 等

### 114 实体K线一致性买入强度 ❌ 未有
- **公式**: CBVR_t = (1/d) Σ(ConsistentVolume_rise / Volume)
- **数据需求**: `stock_daily.{open,high,low,close,volume}`，需区分阳线实体比例
- **状态**: 需实现

### 115 一致性下跌成交量比率 ❌ 未有
- **公式**: NCVR_t = -(1/d) Σ(ConsistentVolume_fall / Volume)
- **数据需求**: 同 114
- **状态**: 需实现

### 116 实体K线一致性交易强度 ❌ 未有
- **公式**: CTSI_t = (1/d) Σ(ConsistentVolume / Volume)
- **数据需求**: 同 114
- **状态**: 需实现

### 117 科波克曲线 (Coppock Curve) ❌ 未有
- **公式**: COPPOCK = WMA(RC(N1,N2), N3), RC = R(N1) + R(N2), R(N) = ((C - C[N])/C[N])*100
- **数据需求**: `stock_daily.close`
- **状态**: 需实现。过程中涉及 WMA，系统中有 MA/EMA/SMA 但需确认 WMA 函数

### 118 市场收益率协偏度 ❌ 未有
- **公式**: CS = Σ[(r_i - ṝ_i)(r_m - ṝ_m)²] / Σ(r_m - ṝ_m)³
- **数据需求**: 个股日收益率 `stock_daily.close` + 市场收益率
- **状态**: 需实现。涉及个股与市场收益率的协偏度，类似 Barra 协偏度

### 119 蔡金波动率指标 ❌ 未有
- **公式**: CVI = (EMA(H-L,N) - EMA(H-L,N)_lag(N)) / EMA(H-L,N) * 100
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 需实现。基础 EMA 计算已有，但 CVI 未注册

### 120 异同离差乖离率振荡器 (DBCD) ❌ 未有
- **公式**: BIAS = (C - MA(N1))/MA(N1); DIF = BIAS - BIAS[N2]; DBCD = SMA(DIF, N3)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现。BIAS 已有，但 DBCD 流程未注册

---

## 121-130

### 121 Dimson调整贝塔 ❌ 未有
- **公式**: Dimson = β_lag + β_current + β_lead，对 r_m,t-1 / r_m,t / r_m,t+1 回归
- **数据需求**: 个股收益率 + 市场指数收益率（需未来一期数据，含前瞻偏差）
- **系统参考**: `beta`, `beta_raw`（`barra.py`）；`gs_ivol_60`, `gs_ivr_60`（`guosheng.py`）为 OLS 回归残差
- **状态**: 需实现

### 122 方向性动量离散指标 (DDI) ⚠️ 部分已有
- **公式**: DDI = DIZ - DIF（基于 DMZ/DMF 的 N 日累积比）
- **系统参考**: `technical.py` 无 DDI 注册；但系统中 `guosheng.py` 有类似方向性指标
- **⚠️ 注意**: 用户清单中 189 号也名为"方向标准离差指数(DDI)"，公式相同
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 需实现

### 123 下行风险贝塔 (Downside Beta) ❌ 未有
- **公式**: β⁻ = Cov(r_i, r_m | r_m < μ_m) / Var(r_m | r_m < μ_m)
- **数据需求**: 个股日收益率 + 市场收益率
- **系统参考**: `downside_risk`（`volatility_extended.py`）为下行风险波动，非下行 Beta
- **状态**: 需实现

### 124 动态趋向指标 (DTMI) ❌ 未有
- **公式**: DTMI = (STM - SBM) / max(STM, SBM)，再 SMA 平滑
- **数据需求**: `stock_daily.{open,high,low}`
- **状态**: 需实现

### 125 外资券商关联网络牵引强度因子 ❌ 未有
- **公式**: Exp_ave^A = (1/N_A) Σ K_i^A * (chg_i - med)
- **数据需求**: 外资券商席位数据（龙虎榜/券商经纪业务数据）
- **状态**: 需实现，数据源需确认

### 126 基金持仓网络牵引强度因子 ❌ 未有
- **公式**: Exp_ave^A = (1/N_A) Σ W_i^A * (chg_i - Med_chg)
- **数据需求**: 基金持仓数据 `fund_portfolio`
- **状态**: 需实现。`fund_portfolio` 表有 weight 字段，可算持仓变化

### 127 日内收益偏度 (ISkew) ✅ 已有-类似
- **公式**: ISkew = √N * Σ(r_ij - ṝ_i)³ / (Σ(r_ij - ṝ_i)²)^(3/2)
- **系统实现**: `intraday_skewness`（`intraday.py:72`）：基于 5 分钟收益率的日内偏度
- **⚠️ 差异**: 系统用分钟数据，与描述一致
- **数据需求**: `stock_minute.close`
- **使用**: `FactorRegistry.get("intraday_skewness")`

### 128 高频上行已实现波动占比 ✅ 已有-类似
- **公式**: Σ(r_t | r_t > 0)² / Σ(r_t)²
- **系统实现**: `intraday_volatility.py` 有 `realized_variance`, `bipower_variation` 等，但未明确区分上行/下行已实现波动占比
- **数据需求**: `stock_minute.close`（高频收益率）
- **状态**: 需实现具体公式

### 129 成交额分位数反转强度因子 ❌ 未有
- **公式**: M = M_high - M_low（成交额 13/16 分位值的 10 日均值差）
- **数据需求**: 分钟逐笔成交额数据（非标准 OHLCV）
- **状态**: 需实现

### 130 残差偏度 ❌ 未有
- **公式**: Idiosyncratic Skewness = (1/T)Σε³ / ((1/T)Σε²)^(3/2)，ε 来自 CAPM 或 FF3 回归残差
- **系统参考**: `guosheng.py` 中 `gs_ivol_60`（残差波动率）和 `gs_ivr_60`（残差方差比）均通过 FF3 回归计算。偏度扩展可实现
- **数据需求**: `stock_daily.close` + 市场/因子收益率
- **状态**: 需在现有残差框架上扩展

---

## 131-140

### 131 收益动量一致性 (IDC) ❌ 未有
- **公式**: IDC = sign(PRET) * [%neg - %pos]
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 132 日内强度指标 (IMI) ❌ 未有
- **公式**: IMI = USUM(N) / (USUM(N) + DSUM(N)) * 100，USUM = Σmax(C-O, 0), DSUM = Σmax(O-C, 0)
- **数据需求**: `stock_daily.{open,close}`
- **⚠️ 注意**: Expression Engine（`factory.py:515`）识别了 "IMI" 关键字，但未注册为一个独立因子
- **状态**: 未注册为独立因子

### 133 佳庆波动率离散指标 ❌ 未有
- **公式**: CV = 100 * (REM - REM_M) / REM_M, REM = EMA(H-L, N)
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 需实现

### 134 蔡金资金流量震荡指标 (CMO) ⚠️ 名称冲突
- **公式**: CMO = EMA(MFA, N1) - EMA(MFA, N2), MFA = ΣMV_t, MV = VOL * (2C - H - L)/(H + L)
- **⚠️ 注意**: 112 号也叫 CMO（钱德动量振荡器 Chande Momentum Oscillator），此处 CMO 指 Chaikin Money Flow Oscillator。系统 `cmf_20` 是蔡金资金流向（CMF），非此 CMO
- **数据需求**: `stock_daily.{high,low,close,volume}`
- **状态**: 需实现

### 135 克林格成交量震荡指标 (KVO) ❌ 未有
- **公式**: KVO = EMA(VF, N1) - EMA(VF, N2), VF = VOL * |2*(DM/CM - 1)| * TR * 100
- **数据需求**: `stock_daily.{high,low,close,volume}`
- **状态**: 需实现

### 136 成交量动量摆动指标 ❌ 与 135 重复
- **公式**: 与 135 完全相同（Klinger Volume Oscillator）
- **状态**: 重复条目

### 137 大单成交量价动量 ❌ 未有
- **公式**: Π(1 + r_i,j,n·I_{j∈IdxSet}) - 1; 均单成交额 = ΣAmt / ΣTrdNum
- **数据需求**: 大单成交明细（非标准表）
- **状态**: 需实现

### 138 开盘时段大单净买入强度标准化均值 ❌ 未有
- **公式**: (1/T) Σ(NetTradeAmount / σ(NetTradeAmount))
- **数据需求**: 开盘时段大单成交数据
- **状态**: 需实现

### 139 多空意愿指标 (BBI) ⚠️ 部分已有
- **公式**: BBI = (MA(N1) + MA(N2) + MA(N3) + MA(N4)) / 4
- **系统实现**: 系统 `technical.py` 有 MAC5/MAC10/MAC20/MAC60/MAC120（移动平均），但无 BBI
- **⚠️ 注意**: 用户清单中 204 号也名为"多空指数(BBI)"，公式相同(MA3,6,12,24)
- **数据需求**: `stock_daily.close`
- **状态**: 可通过 Expression Engine 组合 `(MA5+MA10+MA20+MA60)/4` 快速实现
- **可组合度**: 🔧

### 140 主力成交同步性 ❌ 未有
- **公式**: TS = RankCorr(大单时机序列, 分钟时机序列)
- **数据需求**: 大单成交时机 + 分钟行情时间序列
- **状态**: 需实现

---

## 141-150

### 141 梅斯指数 (Mass Index) ✅ 已有
- **系统实现**: `mass`（`momentum.py:167`）
- **公式**: MassIndex = EMA_9(H-L) / EMA_9(EMA_9(H-L))
- **数据需求**: `stock_daily.{high,low}`
- **使用**: `FactorRegistry.get("mass")`

### 142 最大日收益率 (Max Ret) ✅ 已有-类似
- **公式**: max(T-K:T)R_t
- **系统实现**: `max_drawdown_20`（`price_position.py`）、`gs_quant_factors.py` 有 `gs_max_*` 系列
- **⚠️ 差异**: 系统有最大回撤/最大收益相关因子但未精确匹配
- **状态**: 可通过 `return_max_1m`（`guosheng.py` 表达式）近似

### 143 多周期标准化移动平均动量 ❌ 未有
- **公式**: MA_normalized = (ΣP/ L) / P_current
- **状态**: 日频多期 MA 归一化动量，需实现

### 144 20日区间收益率动量/反转因子 ✅ 已有
- **公式**: close_t / close_{t-20}
- **系统实现**: `price_1m`（`momentum.py`）、`roc_20`（`technical.py:1348`）、`reversal_10`（`return_derived.py`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("roc_20")` 或 `FactorRegistry.get("price_1m")`

### 145 MACD ✅ 已有
- **系统实现**: `macd`（`technical.py:508`，含 dif/dea/hist 三列）；`talib_MACD`（`technical_talib.py`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("macd")`

### 146 日内开盘净委买增额成交额比率 ❌ 未有
- **公式**: (1/T) Σ(Σ(Bid-Ask) / ΣTurnover)
- **数据需求**: 逐笔委托数据（level-2 行情）
- **状态**: 需实现

### 147 开盘后主动买入强度标准化均值 ❌ 未有
- **公式**: (1/T) Σ(mean(NetBuy) / std(NetBuy))
- **数据需求**: 分时主动买卖数据
- **状态**: 需实现

### 148 归母净利润同比增长率 ✅ 已有
- **公式**: (本期 - 去年同期) / |去年同期| * 100%
- **系统实现**: `yoy_np_q`（`guosheng.py`）、`yoy_or_q`, `yoy_op_q` 等 YoY 系列；`financials.py` 有 `operating_revenue`/`net_profit` 等
- **数据需求**: `financial_income.net_profit`（归属母公司股东净利润）
- **使用**: `FactorRegistry.get("yoy_np_q")`

### 149 新闻共现注意力溢出 ❌ 未有
- **公式**: nco_i = ΣΔw_ij, w_ij = N_ij / N_ii
- **数据需求**: 新闻共现矩阵（股票-股票新闻共现频次）
- **状态**: 需实现

### 150 开盘时段主动买入强度 ❌ 未有
- **公式**: (1/T) Σ(mean(净主动买入强度) / std(净主动买入强度))
- **数据需求**: 分时委托 + 成交数据
- **状态**: 需实现

---

## 151-160

### 151 双向价格差分自相关性标准化因子 ❌ 未有
- **公式**: CDPDP = zscore(CorrPos) + zscore(CorrNeg)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 152 市场反应滞后 ❌ 未有
- **公式**: PriceDelay = 1 - R²_restricted / R²_unrestricted（含滞后市场收益的回归）
- **数据需求**: 个股 + 市场指数日收益率
- **状态**: 需实现。概念上类似 Dimson Beta 的框架

### 153 非对称价格冲击偏度 ❌ 未有
- **公式**: gammabias = (γ_up - γ_down) / Var(γ_up - γ_down)
- **数据需求**: 资金流 + 收益率（`money_flow` + `stock_daily.close`）
- **状态**: 需实现

### 154 相对组合对数价差偏离度 ❌ 未有
- **公式**: SpreadBias = zscore(ln(P_i) - ln(mean(P_all)))
- **数据需求**: `stock_daily.close`（全市场收盘价）
- **状态**: 横截面标准化相对价差，可通过 Expression Engine 实现
- **可组合度**: 🔧

### 155 高频价量相关性趋势因子 ❌ 未有
- **公式**: 分钟级别价量 Pearson 相关系数 → 对时间回归取斜率 β → 横截面标准化
- **数据需求**: `stock_minute.{close,volume}`
- **系统参考**: `intraday_price_volume.py` 有 `vwap_deviation`, `price_impact` 等，但无边滚动相关系数趋势
- **状态**: 需实现

### 156 成交量价背离度 ✅ 已有-类似
- **公式**: CORR(VWAP_{t-d:t}, VOLUME_{t-d:t})
- **系统实现**: `corr_close_turnover`（`commercial_bridge.py` 注册的防御因子子项）；`defense_sentiment.py` 有 `defense_turnover_price_corr`
- **数据需求**: `stock_daily.{close,volume}` 或 `stock_daily.{vwap,volume}`
- **状态**: 相似因子存在，VWAP 版本的量价相关性需确认

### 157 价格成交量趋势指标 (PVT) ✅ 已有
- **系统实现**: `single_day_vpt`（`momentum.py:1172`）；`vpt_windowed_{window}`（`vpt_windowed.py`）
- **数据需求**: `stock_daily.{close,volume}`
- **使用**: `FactorRegistry.get("single_day_vpt")`, `FactorRegistry.get("vpt_windowed_20")`

### 158 价格变动速率 (ROC) ✅ 已有
- **系统实现**: `roc_6`, `roc_10`, `roc_12`, `roc_20`, `roc_60`, `roc_120`（`technical.py:1266-1425`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("roc_20")` 等

### 159 区域强度指数 (Region Strength Index) ❌ 未有
- **公式**: 基于价格区间的改进 RSI
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 非标准 RSI，需实现

### 160 相对波动性指标 (RVI) ⚠️ 部分已有
- **公式**: RVI = (RS(HIGH) + RS(LOW)) / 2，RS = 100*UA/(UA+DA)
- **系统参考**: `technical_talib.py` 无 RVI；`momentum.py` 无；有 `rvi` 未搜到
- **⚠️ 注意**: 用户清单中 233 号也名为"相对活力指数(RVI)"公式不同（基于 STD）
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

---

## 161-170

### 161 残差资金流强度因子 ❌ 未有
- **公式**: S_t = Σ(Buy-Sell)/Σ|Buy-Sell| → 残差回归
- **数据需求**: `money_flow` + `stock_daily.close`
- **状态**: 需实现

### 162 基于CAPM的残差动量因子 ❌ 未有
- **公式**: IMOM = Π(1+ε_i,t-j)（CAPM 残差的累积乘积）
- **系统参考**: `gs_ivol_60`, `gs_ivr_60` 已有 CAPM/FF3 回归框架；`strategy_a.py` 有 `defense_profitability` 等
- **数据需求**: `stock_daily.close` + 市场收益率
- **状态**: 需在现有残差框架上扩展

### 163 基于FF3的残差动量 ⚠️ 部分已有
- **公式**: residualmom = Σε / (T * σ_ε)（FF3 残差标准化均值）
- **系统参考**: `guosheng.py` 的 `gs_ivol_60`/`gs_ivr_60` 已实现 FF3 回归返回残差。但缺残差动量（mean/sigma 比）
- **数据需求**: `stock_daily.close` + SMB/HML 因子
- **状态**: 可在 `gs_ivol_60` 框架上扩展

### 164 成交量加权残差反转因子 ❌ 未有
- **公式**: Ret_t,20 = α + β * S_t + ε_t（S 为资金流强度）
- **数据需求**: 资金流 + 收益率
- **状态**: 需实现

### 165 滚动收益率偏度 ✅ 已有
- **系统实现**: `skewness_20`, `skewness_60`, `skewness_120`（`risk.py:1193-1310`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("skewness_60")` 等

### 166 机构活跃度因子 ❌ 未有
- **公式**: 机构活跃度 = VWAP_smart / VWAP_all，S_t = |R_t| / V^0.25
- **数据需求**: `stock_daily.{close,volume}` + 大单 VWAP
- **状态**: 需实现

### 167 随机摆动指标 (KDJ) ✅ 已有
- **系统实现**: `kdj`（`technical.py:604`，含 k,d,j 三列）
- **数据需求**: `stock_daily.{high,low,close}`
- **使用**: `FactorRegistry.get("kdj")`

### 168 随机动量指标 (SMI) ❌ 未有
- **公式**: SMI = EMA(EMA(close - C(N))) / (EMA(EMA(range))/2) * 100
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 169 下尾风险贝塔 ❌ 未有
- **公式**: β_tail 基于尾部 VaR 的协动性
- **数据需求**: `stock_daily.close` + 市场指数
- **状态**: 需实现

### 170 科技关联动量 ❌ 未有
- **公式**: TECHRET_it = Σ(TECH_ij × RET_jt) / ΣTECH_ij
- **数据需求**: 科技关联度 + 个股收益率
- **状态**: 需实现

---

## 171-180

### 171 时间加权平均相对价格位置 ❌ 未有
- **公式**: ARPP = (TWAP - L) / (H - L)
- **数据需求**: `stock_daily.{high,low,close,volume}`（需计算 TWAP）
- **系统参考**: `vwap`（`technical.py:1193`）已有 VWAP；价格位置有 `percentile_20`, `close_location_value` 等
- **状态**: 未精确匹配，可组合
- **可组合度**: 🔧

### 172 多时域移动平均动量因子 ❌ 未有
- **公式**: 多期 MA 回归预测 E[r_j,t+1] = ΣE[β_i]MA_j,t,Li
- **状态**: 需实现

### 173 三重指数移动平均 (TEMA) ✅ 已有
- **系统实现**: `technical_talib.py` 有 `talib_TEMA_*` 系列（line 1069）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_TEMA_20")` 等

### 174 日内换手率分布离散度 ❌ 未有
- **公式**: UTD = σ_日内 / μ_日内（变异系数）
- **数据需求**: `stock_minute.volume` + 流通股本
- **系统参考**: `intraday_price_volume.py` 有 `intraday_turnover`, `volume_skewness`, `volume_kurtosis`
- **状态**: 未精确匹配日内换手率变异系数

### 175 基于误差修正模型的估值偏离度 ❌ 未有
- **公式**: DR = (VR - C * SVR) / VR（估值偏离度，含 ECM 误差修正）
- **数据需求**: `stock_valuation.{pe_ratio,pb_ratio}` + 行业估值
- **状态**: 需实现

### 176 垂直水平滤波指标 (VHF) ❌ 未有
- **公式**: VHF = (MAX(H,N) - MIN(L,N)) / Σ|C_i - C_{i-1}|
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 177 成交量异同移动平均线 (VMACD) ✅ 已有
- **系统实现**: `vmacd`（`sentiment.py:738`，含 vdiff/vdea/vmacd）；另有 `vdiff`, `vdea`
- **数据需求**: `stock_daily.volume`
- **使用**: `FactorRegistry.get("vmacd")`

### 178 成交量相对强度指标 (VR) ✅ 已有
- **系统实现**: `vr`（`sentiment.py:460`）
- **数据需求**: `stock_daily.{close,volume}`
- **使用**: `FactorRegistry.get("vr")`

### 179 趋势强度指数 (TII) ❌ 未有
- **公式**: TII = 100 * SUMPOS / (SUMPOS + SUMNEG)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 180 价格震荡指标 (PO) ⚠️ 部分已有
- **公式**: PO = (EMA9 - EMA26) / EMA26 * 100
- **系统参考**: `technical_talib.py` 有 `talib_PPO`（line 1256）
- **⚠️ 差异**: PPO = (EMA12 - EMA26)/EMA26*100，参数不同（9/26 vs 12/26）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_PPO")`

---

## 181-190

### 181 T3 移动平均 ✅ 已有
- **系统实现**: `technical_talib.py` 有 `talib_T3_*` 系列（line 1069）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_T3_20")` 等

### 182 收益率位置指标 (POS) ❌ 未有
- **公式**: POS = (PRICE - MIN(PRICE,N)) / (MAX(PRICE,N) - MIN(PRICE,N))
- **数据需求**: `stock_daily.close`
- **系统参考**: `price_position.py` 有 `percentile_20`, `percentile_60` 等百分位因子
- **状态**: 类似 `percentile_20` 但归一化方式不同

### 183 价格通道 (PAC) ❌ 未有
- **公式**: UPPER = SMA(HIGH,N1), LOWER = SMA(LOW,N2)
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 需实现

### 184 三角移动平均 (TMA) ❌ 未有
- **公式**: TMA = MA(MA(CLOSE, N))
- **数据需求**: `stock_daily.close`
- **状态**: 可通过 Expression Engine 组合 MA(MA(close, 20), 20)

### 185 典型价格均线 (TYP) ❌ 未有
- **公式**: TYPMA = EMA((H+L+C)/3, N)
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 186 双随机指标(KDJD) ❌ 未有
- **公式**: 对随机指标再做一次随机
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 187 均价移动平均(VMA) ❌ 未有
- **公式**: VMA = MA((H+L+O+C)/4, N)
- **数据需求**: `stock_daily.{open,high,low,close}`
- **状态**: 简单组合，可快速实现

### 188 加权移动平均(WMA) ✅ 已有
- **系统实现**: `technical_talib.py` 有 `talib_WMA_*`（TA-Lib WMA）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_WMA_20")`

### 189 方向标准离差指数(DDI) ❌ 未有
- **公式**: 与 122 相同（DIZ - DIF）
- **状态**: 重复条目，参见 122

### 190 高价移动平均(HMA) ❌ 未有
- **公式**: HMA = MA(HIGH, N)
- **数据需求**: `stock_daily.high`
- **状态**: 简单 MA，可快速实现

---

## 191-200

### 191 平滑变动速率(SROC) ❌ 未有
- **公式**: SROC = (EMAP - REF(EMAP,M)) / REF(EMAP,M)
- **数据需求**: `stock_daily.close`
- **状态**: ROCOF EMA 版本，与 `roc_*` 参数不同，需实现

### 192 指数移动平均(EXPMA) ✅ 已有
- **系统实现**: `ema_12`, `ema_10`, `ema_20`, `ema_26`, `a_ema_5`（`technical.py`）及 TA-Lib EMA
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("ema_12")`

### 193 可变指数动态均线(VIDYA) ❌ 未有
- **公式**: VIDYA = VI * C + (1-VI) * REF(C,1)，VI = |C-REF(C,N)| / Σ|C-REF(C,1)|
- **系统参考**: `trend_efficiency.py` 有 `kama_ratio_20`（KAMA 自适应均线），与 VIDYA 类似但公式不同
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 194 Qstick 指标 ❌ 未有
- **公式**: Qstick = MA(C - O, N)
- **数据需求**: `stock_daily.{open,close}`
- **系统参考**: `candlestick.py` 有 `body_ratio`（实体比例），`close_open_ratio`
- **状态**: 简单组合可快速实现

### 195 振动升降指标(ASI) ❌ 未有
- **公式**: SI = 50*E/R * K/M, ASI = CUMSUM(SI)
- **⚠️**: 与 102 号"累计振荡指标(ASI)"不同。195 的公式更完整
- **数据需求**: `stock_daily.{open,high,low,close,pre_close}`
- **状态**: 需实现

### 196 肯特纳通道(KC) ❌ 未有
- **公式**: Middle = EMA20, UPPER = MIDDLE + 2*ATR, LOWER = MIDDLE - 2*ATR
- **数据需求**: `stock_daily.{high,low,close}`
- **系统参考**: 系统有布林带 `boll`，但肯特纳通道（基于 ATR）未注册
- **状态**: 需实现

### 197 动量指标(MTM) ✅ 已有
- **公式**: MTM = C - REF(C, N)
- **系统实现**: `momentum_10`（`technical.py`），`price_1m`, `price_3m`（`momentum.py`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("price_1m")` 等

### 198 能量指标(CR) ✅ 已有
- **系统实现**: `cr_20`（`momentum.py`）
- **数据需求**: `stock_daily.{high,low,close}`
- **使用**: `FactorRegistry.get("cr_20")`

### 199 均势指标(BOP) ❌ 未有
- **公式**: BOP = MA((C-O)/(H-L), N)
- **数据需求**: `stock_daily.{open,high,low,close}`
- **系统参考**: `candlestick.py` 有 `close_open_ratio`, `body_ratio`
- **状态**: 同名 TA-Lib 函数但未注册，可通过 Expression Engine 实现

### 200 Hull移动平均(HULLMA) ❌ 未有
- **公式**: HULLMA = WMA(2*WMA(N/2) - WMA(N), √N)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现。系统有 WMA 但 Hull MA 是特殊组合

---

## 201-210

### 201 移动平均通道(ENV) ❌ 未有
- **公式**: UPPER = MA*(1+PARAM), LOWER = MA*(1-PARAM)
- **数据需求**: `stock_daily.close`
- **状态**: 简单比例通道，可快速实现

### 202 高低价均线(HLMA) ❌ 未有
- **公式**: HMA = MA(HIGH), LMA = MA(LOW)
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 简单 MA，可快速实现

### 203 简单移动平均(MA) ✅ 已有
- **系统实现**: `ma_5`, `ma_10`, `ma_20`, `ma_60`, `ma_120`（`technical.py`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("ma_5")` 等

### 204 多空指数(BBI) ⚠️ 见 139
- **公式**: BBI = (MA3 + MA6 + MA12 + MA24) / 4
- **⚠️**: 与 139 相同指标，参数不同（139 为通用 N1-N4, 204 固定 3/6/12/24）
- **状态**: 参数不同的组合，可复用

### 205 加权收盘价(WC) ❌ 未有
- **公式**: WC = (H+L+2C)/4; EMA_WC(N1), EMA_WC(N2)
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 206 交易者动态指数(TDI) ❌ 未有
- **公式**: RSI 的三重 EMA 平滑线
- **数据需求**: `stock_daily.close`
- **系统参考**: `rsi_6`, `rsi_14`, `talib_RSI_*` 已有 RSI
- **状态**: RSI 的 EMA 组合，可快速实现

### 207 势能指标(IC) ❌ 未有
- **公式**: TS = (MAX(H,N1)+MIN(L,N1))/2, KS = (MAX(H,N2)+MIN(L,N2))/2, SPAN = (TS+KS)/2
- **数据需求**: `stock_daily.{high,low}`
- **状态**: 类似一目均衡表的计算

### 208 真实强度指数(TSI) ❌ 未有
- **公式**: TSI = EMA(EMA(ΔC)) / EMA(EMA(|ΔC|)) * 100
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 209 滞后移动平均(LMA) ❌ 未有
- **公式**: LMA = MA(LOW, N)
- **数据需求**: `stock_daily.low`
- **状态**: 简单 MA，可快速实现

### 210 Vortex指标(VI) ❌ 未有
- **公式**: VI+ = Σ|H - L_prev| / ΣTR, VI- = Σ|L - H_prev| / ΣTR
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

---

## 211-220

### 211 随机漫步指标(RWI) ❌ 未有
- **公式**: RWIH = (H - L_prev) / (ATR * √N), RWIL = (H_prev - L) / (ATR * √N)
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: 需实现

### 212 震荡量指标(OSC) ❌ 未有
- **公式**: OSC = C - MA(C,N); OSCMA = MA(OSC, M)
- **数据需求**: `stock_daily.close`
- **状态**: 可快速实现

### 213 平均K线(HA) ✅ 已有-类似
- **公式**: HA_Close = (O+H+L+C)/4, HA_Open = SMA(C,2,1).shift(), HA_High/Low
- **系统实现**: `candlestick.py` 有高开低收相关因子，但无完整 Heikin-Ashi
- **数据需求**: `stock_daily.{open,high,low,close}`
- **状态**: 系统无完整 Heikin-Ashi，需实现

### 214 收盘位置价值(CLV) ❌ 未有
- **公式**: CLV = (2C-L-H)/(H-L); CLVMA = MA(CLV, N)
- **数据需求**: `stock_daily.{high,low,close}`
- **系统参考**: `candlestick.py` 有 `close_location_value`
- **⚠️**: `close_location_value`（`candlestick.py`）公式不同，(C-L)/(H-L)
- **状态**: 同名，系统中有"收盘位置"但公式是 (C-L)/(H-L) 而非 (2C-L-H)/(H-L)

### 215 威廉累积派发(WAD) ❌ 未有
- **公式**: AD = IF(C>REF(C,1), C-TRL, C-TRH); WAD = CUMSUM(AD)
- **数据需求**: `stock_daily.{high,low,close}`
- **系统参考**: `technical_talib.py` 有 `talib_AD`（A/D 线），但公式不同
- **状态**: 不同于 A/D 线，需实现

### 216 线性回归指标(REG) ❌ 未有
- **公式**: REG = (C - REG_CLOSE) / REG_CLOSE
- **数据需求**: `stock_daily.close`
- **系统参考**: Expression Engine 有 `ts_regression` 函数（`expression/phase2_ops.py:83`）
- **状态**: 可在 Expression Engine 基础上组合实现

### 217 平均线差(DMA) ❌ 未有
- **公式**: DMA = MA(N1) - MA(N2); AMA = MA(DMA, N1)
- **数据需求**: `stock_daily.close`
- **状态**: 双均线差，可快速实现

### 218 确然指标(KST) ❌ 未有
- **公式**: KST = ROC_MA1 + ROC_MA2*2 + ROC_MA3*3 + ROC_MA4*4; Signal = MA(KST, 9)
- **数据需求**: `stock_daily.close`
- **系统参考**: 系统有 ROC 系列（`roc_10/12/20/60/120`），但 KST 未注册
- **状态**: 可通过组合已注册因子实现

### 219 MI动量变化率差(MICD) ❌ 未有
- **公式**: MI = C-REF(C,1); MTMMA = SMA(MI, N); DIF = MA(MTMMA[-1],N1) - MA(MTMMA[-1],N2); MICD = SMA(DIF, M)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 220 价格动量震荡(PMO) ❌ 未有
- **公式**: ROC_MA = DMA(ROC, 2/N1); PMO = DMA(ROC_MA10, 2/N2)
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

---

## 221-230

### 221 变化率差(RCCD) ❌ 未有
- **公式**: RC = C/REF(C,M); ARC1, DIF, RCCD
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 222 卡夫曼自适应均线(KAMA) ✅ 已有
- **系统实现**: `kama_ratio_20`（`trend_efficiency.py:73`，含完整 KAMA 计算）；`technical_talib.py` 有 `talib_KAMA`
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("kama_ratio_20")`, `FactorRegistry.get("talib_KAMA_*")`

### 223 动态区间CCI(DZCCI) ❌ 未有
- **公式**: CCI ± PARAM * STD(CCI,N) 构建动态区间
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: CCI 已有（113），动态区间需实现

### 224 趋向平均值(ADXR) ❌ 未有
- **公式**: ADXR = (ADX + REF(ADX,N)) / 2
- **数据需求**: `stock_daily.{high,low,close}`
- **系统参考**: `technical_talib.py` 有 `talib_ADX`（`expression/functions.py:359` 也注册了 ADX）
- **状态**: 需在 ADX 基础上实现

### 225 百分比价格震荡(PPO) ✅ 已有
- **公式**: PPO = (EMA12 - EMA26) / EMA26
- **系统实现**: `talib_PPO`（`technical_talib.py:1256`）
- **数据需求**: `stock_daily.close`
- **使用**: `FactorRegistry.get("talib_PPO")`

### 226 加速震荡指标(AWS) ❌ 未有
- **公式**: AWS = MACD(H+L/2)（将 MACD 的 close 替换为 (H+L)/2）
- **数据需求**: `stock_daily.{high,low,close}`
- **状态**: MACD 变种，可快速实现

### 227 人气意愿指标(ARBR) ✅ 已有
- **系统实现**: `ar`（`sentiment.py:27`）, `br`（`sentiment.py:297`）, `a_arbr`（复合因子）
- **数据需求**: `stock_daily.{open,high,low,close}`
- **使用**: `FactorRegistry.get("ar")`, `FactorRegistry.get("br")`

### 228 方向摆动指标(DO) ❌ 未有
- **公式**: DO = EMA(EMA(RSI, N), M)
- **数据需求**: `stock_daily.close`
- **状态**: RSI 的双重 EMA，可组合实现

### 229 波动摆动指标(SI) ❌ 未有
- **公式**: 与 195/102 的 SI 相同（复合公式）
- **状态**: 重复

### 230 动态区间RSI(DZRSI) ❌ 未有
- **公式**: RSI ± PARAM * STD(RSI,N) 构建动态区间
- **数据需求**: `stock_daily.close`
- **状态**: RSI 已有，动态区间需实现

---

## 231-234

### 231 相对动量指标(RMI) ❌ 未有
- **公式**: RMI = SMA(MAX(C-REF(C,4),0)) / SMA(|C-REF(C,1)|) * 100
- **数据需求**: `stock_daily.close`
- **状态**: RSI 变种（用 4 日变化替代 1 日），需实现

### 232 Schaff趋势周期(STC) ❌ 未有
- **公式**: 对 MACD 再做双重随机
- **数据需求**: `stock_daily.close`
- **状态**: 需实现

### 233 相对活力指数(RVI) ❌ 未有
- **公式**: RVI = 100 * USTD / (USTD + DSTD)（基于正/负收益的 STD 累积）
- **数据需求**: `stock_daily.close`
- **⚠️**: 与 160 号 RVI 不同，此处基于 STD 而非 UA/DA
- **状态**: 需实现

### 234 RSI交叉信号(RSIS) ❌ 未有
- **公式**: RSIS = (RSI - MIN(RSI,N)) / (MAX(RSI,N) - MIN(RSI,N)) * 100
- **数据需求**: `stock_daily.close`
- **状态**: RSI 的归一化，可组合实现

---

## 汇总

| 状态 | 数量 |
|------|------|
| ✅ **已有**（直接使用） | 26 |
| ⚠️ **部分已有**（参数/实现不同） | 9 |
| ❌ **未有**（需新实现） | 91 |
| 🔧 **可组合**（基于已有设施快速实现） | 8 |
| 重复条目 | 3 |
| **总计** | **134** |

### 已有因子清单（26个）

| 编号 | 因子名 | 系统名 |
|------|--------|--------|
| 103 | 资金流量累积指标(A/D) | `talib_AD` |
| 108 | 阿隆指标(Aroon) | `aroon_up_25`, `aroon_down_25` |
| 109 | BIAS | `bias_5/10/20/60/6/12/24` |
| 111 | 蔡金资金流向(CMF) | `cmf_20` |
| 112 | 钱德动量振荡器(CMO) | `talib_CMO_*` |
| 113 | 商品通道指数(CCI) | `cci_10/15/20/88` |
| 141 | 梅斯指数(Mass Index) | `mass` |
| 144 | 20日区间收益率 | `roc_20`, `price_1m` |
| 145 | MACD | `macd` |
| 148 | 归母净利润同比增长率 | `yoy_np_q` |
| 157 | 价格成交量趋势(PVT) | `single_day_vpt`, `vpt_windowed_*` |
| 158 | 价格变动速率(ROC) | `roc_6/10/12/20/60/120` |
| 165 | 滚动收益率偏度 | `skewness_20/60/120` |
| 167 | 随机摆动指标(KDJ) | `kdj` |
| 173 | 三重指数移动平均(TEMA) | `talib_TEMA_*` |
| 177 | 成交量异同移动平均(VMACD) | `vmacd` |
| 178 | 成交量相对强度(VR) | `vr` |
| 181 | T3移动平均 | `talib_T3_*` |
| 188 | 加权移动平均(WMA) | `talib_WMA_*` |
| 192 | 指数移动平均(EXPMA) | `ema_*` |
| 197 | 动量指标(MTM) | `price_1m/3m`, `momentum_10` |
| 198 | 能量指标(CR) | `cr_20` |
| 203 | 简单移动平均(MA) | `ma_5/10/20/60/120` |
| 222 | 卡夫曼自适应均线(KAMA) | `kama_ratio_20`, `talib_KAMA` |
| 225 | 百分比价格震荡(PPO) | `talib_PPO` |
| 227 | 人气意愿指标(ARBR) | `ar`, `br`, `a_arbr` |

### 数据依赖聚合

| 数据表 | 需要字段 | 涉及因子数 |
|--------|---------|-----------|
| `stock_daily` | open, high, low, close, volume, amount, pre_close | ~130 |
| `stock_minute` | open, high, low, close, volume, amount | ~10 |
| `money_flow` | 分档买卖金额/净额 | ~8 |
| `financial_income` | net_profit (归属母公司) | 1 |
| `analyst_forecast` | 目标价 | 1 |
| `fund_portfolio` | 持仓权重/变化 | 1 |
| 龙虎榜/大宗交易 | 买卖金额、券商席位 | 2 |
| 分钟逐笔成交 | 逐笔成交额 | 1 |
| 新闻共现矩阵 | 共现频次 | 1 |
| 大单成交明细 | 大单数据 | 3 |
| level-2 委托 | 逐笔委买/委卖 | 3 |
| 科技关联度 | TECH_ij 矩阵 | 1 |

### 实现优先级建议

**P0 - 缺失的基础技术指标**（高使用频率）：
- 196 肯特纳通道(KC) — ATR 变体
- 213 平均K线(HA) — 常见技术指标
- 193 可变指数动态均线(VIDYA) — 自适应均线
- 210 Vortex指标(VI) — 趋势判断

**P1 - 高频/日内因子**（需分钟数据）：
- 127 日内收益偏度（已有）
- 128 高频上行已实现波动占比
- 155 高频价量相关性趋势因子
- 174 日内换手率分布离散度

**P2 - 复杂回归类因子**（需残差框架）：
- 101 二阶动量加速度
- 121 Dimson调整贝塔
- 123 下行风险贝塔
- 130 残差偏度
- 152 市场反应滞后
- 162/163 残差动量

**P3 - 资金流/事件类因子**（需特定数据源）：
- 104 主动成交额净额比率
- 125 外资券商关联网络牵引
- 126 基金持仓网络牵引
- 137 大单成交量价动量
- 138/146/147/150 开盘行为因子

**P4 - 长尾/一次检索因子**：
- 106 振幅阈值低波动动量
- 107 日内信息不对称强度
- 110 布林买卖意愿比率
- 129 成交额分位数反转强度
- 149 新闻共现注意力溢出
- 170 科技关联动量
- 175 误差修正估值偏离度

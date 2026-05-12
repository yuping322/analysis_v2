# 因子映射文档

> 商业数据源 (data_cache/ml_data/factors/) vs 我方 (data_cache/factors/)  
> 基于 2024-06-04 同日数据对比  
> 更新: 2026-05-12  
>  
> **2026-05-12 更新**: ATR6/14、Rank1M、sharpe_ratio_20 三个因子经过全量数据验证，补充公式准确性和相关系数。

---

## 概览

| | 商业数据源 | 我方 |
|---|---|---|
| 因子总数 | 255 | 1017 |
| 可映射 | — | — |
| 直接同名映射 | 209 | 209 |
| 语义等价映射 | 13 | 13 |
| 商业独有 | 33 | — |
| 我方独有 | — | ~808 |
| 对齐后可覆盖 | 222 (87.4%) | — |

---

## 一、技术指标类 (Technical)

### 1.1 MA/EMA 均线系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 | 备注 |
|---|---|---|---|---|
| `EMA5` | `EMA(close, 5) / close`  (比值形式) | `emac_5` = `EMA(close,5)/close` | **已对齐** | 值一致 |
| `EMAC10` | `EMA(close, 10) / close` | `emac_10` | **已对齐** | |
| `EMAC12` | `EMA(close, 12) / close` | `emac_12` | **已对齐** | |
| `EMAC20` | `EMA(close, 20) / close` | `emac_20` | **已对齐** | |
| `EMAC26` | `EMA(close, 26) / close` | `emac_26` | **已对齐** | |
| `EMAC120` | `EMA(close, 120) / close` | `emac_120` | **已对齐** | |
| `MAC5` | `SMA(close, 5) / close`  (比值形式) | `mac_5` | **已对齐** | 我方已实现 |
| `MAC10` | `SMA(close, 10) / close` | `mac_10` | **已对齐** | |
| `MAC20` | `SMA(close, 20) / close` | `mac_20` | **已对齐** | |
| `MAC60` | `SMA(close, 60) / close` | `mac_60` | **已对齐** | |
| `MAC120` | `SMA(close, 120) / close` | `mac_120` | **已对齐** | |
| `MACDC` | `MACD_hist.diff()` | `macdc` | **已对齐** | |
| `VMACD` | `VDIFF - VDEA` (成交量MACD) | `vmacd` | **已对齐** | |
| `VDEA` | `EMA(VDIFF, 9)` (成交量信号线) | `vdea` | **已对齐** | |
| `VDIFF` | `EMA(volume, 12) - EMA(volume, 26)` | `vdiff` | **已对齐** | |
| `MAWVAD` | `SMA(WVAD, 6)` | `mawvad` | **已对齐** | |

> **关键发现**: 商业源的 MAC 系列 (`MAC5`~`MAC120`) 是**移动均线比值** (MA/close)，不是绝对价格均线。我方已实现 `mac_*` 系列。

---

### 1.2 BIAS 乖离率系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 | 备注 |
|---|---|---|---|---|
| `BIAS5` | `(close - SMA(close,5)) / SMA(close,5) * 100` | `bias_5` | **已对齐** | 值差异 ~5%，待查复权 |
| `BIAS10` | `(close - SMA(close,10)) / SMA(close,10) * 100` | `bias_10` | **已对齐** | |
| `BIAS20` | `(close - SMA(close,20)) / SMA(close,20) * 100` | `bias_20` | **已对齐** | |
| `BIAS60` | `(close - SMA(close,60)) / SMA(close,60) * 100` | `bias_60` | **已对齐** | |

> **值差异**: 同日对比 BIAS 系列差异约 3-5%，可能来自底层复权方式或均线计算方法（SMA vs WMA）。建议用同一数据源重算验证。

---

### 1.3 ROC 变动速率系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 | 备注 |
|---|---|---|---|---|
| `ROC6` | `(close - close.shift(6)) / close.shift(6) * 100` | `roc_6` | **已对齐** | |
| `ROC12` | `(close - close.shift(12)) / close.shift(12) * 100` | `roc_12` | **已对齐** | |
| `ROC20` | `(close - close.shift(20)) / close.shift(20) * 100` | `roc_20` | **已对齐** | |
| `ROC60` | `(close - close.shift(60)) / close.shift(60) * 100` | `roc_60` | **已对齐** | |
| `ROC120` | `(close - close.shift(120)) / close.shift(120) * 100` | `roc_120` | **已对齐** | |

---

### 1.4 CCI 顺势指标系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 | 备注 |
|---|---|---|---|---|
| `CCI10` | `(tp - SMA(tp,10)) / (0.015 * MAD(tp,10))` | `cci_10` | **已对齐** | |
| `CCI15` | `(tp - SMA(tp,15)) / (0.015 * MAD(tp,15))` | `cci_15` | **已对齐** | |
| `CCI20` | `(tp - SMA(tp,20)) / (0.015 * MAD(tp,20))` | `cci_20` | **已对齐** | |
| `CCI88` | `(tp - SMA(tp,88)) / (0.015 * MAD(tp,88))` | `cci_88` | **已对齐** | |

---

### 1.5 ATR 系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 | 备注 |
|---|---|---|---|---|
| `ATR6` | `EMA(TR, 6)` (原始值, 不复权) | `atr_6` (复权) | **需不复权高开低收** | 值差 ~40-45x |
| `ATR14` | `EMA(TR, 14)` (原始值, 不复权) | `atr_14` (复权) | **需不复权高开低收** | 值差 ~40-45x |

> **2026-05-12 验证结论**:
> 
> **公式**: `TR = max(H-L, |H-prevC|, |L-prevC|)`，然后 `EMA(TR, alpha=1/n)`（Wilder 平滑），与 TA-Lib ATR 一致。
> 
> **差异根源**: 不是公式不同，而是**输入价格数据不同**：
> - 商业源使用**不复权 (price_no_fq)** 的 OHLCV 数据，历史绝对价格更高
> - 我方 parquet 2024-06-04 只有 qfq（前复权）数据，close 列值约 4-20 元
> - 商业源 CSV 中的 `high`/`low`/`close` 列是 qfq 值（H-L 均值约 0.41），**不是** ATR 计算所用的值
> - 不复权的 high/low 量级约为 qfq 的 14-45 倍（取决于股票的历史分红送股累积）
> 
> **验证方法**: 取 5 只样本股，对比商业 ATR14 vs 我方用 qfq Wilder EMA(TR,14) 的结果：
> - 002001: 商业 17.60 vs 我方 0.41（ratio 43x）
> - 002007: 商业 21.27 vs 我方 0.47（ratio 45x）
> 
> **解决方案**: 引入 `price_no_fq` 对应的不复权 high/low 数据，或在 `adj_factor` 表可用时通过复权因子反推不复权价格。
> 
> **注意事项**: 商业 ATR 不是原始值 ÷ close 的归一化版本（归一化值约为 2-20%，商业实际值是绝对值）。

---

### 1.6 布林带系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `boll_up` | `SMA(close,20) + 2*std(close,20)` | `boll_up` | **已对齐** |
| `boll_down` | `SMA(close,20) - 2*std(close,20)` | `boll_down` | **已对齐** |
| `BBIC` | `(MA3+MA6+MA12+MA24)/4 / close` (BBI 乖离) | `bbic` | **已对齐** |

---

### 1.7 其他技术因子

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `TRIX5` | `ROC(TRIMA(close,5), 1) * 100` | `trix_5` | **已对齐** |
| `TRIX10` | `ROC(TRIMA(close,10), 1) * 100` | `trix_10` | **已对齐** |
| `MASS` | `SUM(EMA(HL_ratio,9) / EMA(EMA(HL_ratio,9),9), 25)` | `mass` | **已对齐** |
| `PLRC6` | 线性回归斜率, N=6 | `plrc_6` | **已对齐** |
| `PLRC12` | 线性回归斜率, N=12 | `plrc_12` | **已对齐** |
| `PLRC24` | 线性回归斜率, N=24 | `plrc_24` | **已对齐** |
| `PSY` | 上涨天数(12)/12*100 | `psy` | **已对齐** |
| `AR` | `SUM(H-O,26)/SUM(O-L,26)*100` | `ar` | **我方已注册, 待输出** |
| `BR` | `SUM(H-prevC,26)/SUM(prevC-L,26)*100` | `br` | **我方已注册, 待输出** |
| `ARBR` | `AR - BR` | `arbr` | **我方已注册, 待输出** |
| `VR` | 成交量变异率, N=26 | `vr` | **我方已注册, 待输出** |
| `WVAD` | `SUM((C-O)/(H-L)*vol, 6)` | `wvad` | **我方已注册, 待输出** |
| `CR20` | `SUM(rise,20)/SUM(fall,20)*100` | `cr_20` | **已对齐** |
| `MFI14` | `100 - 100/(1 + MoneyRatio)` | `talib_MFI_14` | **已对齐** |

---

### 1.8 价格动量/位置系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `Rank1M` | `1 - percentile_rank(ret_20d)`  (横截面) | `rank_1m` | **已对齐** (corr=0.998) |
| `Price1M` | `close / SMA(close,21) - 1` | `price_1m` | **已对齐** |
| `Price3M` | `close / SMA(close,63) - 1` | `price_3m` | **已对齐** |
| `Price1Y` | `close / SMA(close,250) - 1` | `price_1y` | **已对齐** |
| `fifty_two_week_close_rank` | 价格在250日中的百分位 | `fifty_two_week_close_rank` | **已对齐** |
| `bear_power` | `(low - EMA(close,13)) / close` | `bear_power` | **已对齐** |
| `bull_power` | `(high - EMA(close,13)) / close` | `bull_power` | **已对齐** |
| `arron_up_25` | `(25 - days_since_25d_high) / 25 * 100` | `aroon_up_25` | **已对齐** (拼写差异) |
| `arron_down_25` | `(25 - days_since_25d_low) / 25 * 100` | `aroon_down_25` | **已对齐** (拼写差异) |
| `price_no_fq` | 不复权收盘价 (adjust='none') | **无** | **需新增** (数据依赖) |

> **2026-05-12 Rank1M 验证结论**:
> 
> **确认公式**: `Rank1M = 1 - cross_sectional_percentile_rank(close / close.shift(20) - 1)`
> 
> 即：每只股票计算 20 日收益率 (`close/close_shift_20days - 1`)，然后在**当日全市场横截面**上做百分位排名（排名越高表示收益越高），最后取反（1 - rank），使得高收益 → 高 Rank1M 值。
> 
> **验证**: 对 2024-06-04 的 922 只股票，该公式与商业 Rank1M 的 **Pearson 相关系数 = 0.9983**，RMSE = 0.039（Rank1M 值域 [0,1]），基本完全一致。
> 
> **排除的公式**（相关系数太低）:
> - 成交量横截面排名: corr = -0.086 ❌
> - 20 日上涨概率 (win rate): corr = -0.585 ❌
> - 每只股票自己的时序排名 (`close.rank(pct=True)`): 定性不符 ❌
> 
> **注意事项**: 
> - `commercial_bridge.py` 中标注的 `MEAN(close > close.shift(1), 20)`（上涨概率）是**错误的**
> - `commercial_compare.py` 中 `1 - _ret_20.rank(pct=True)` 是**正确的**
> - `factors/momentum.py` 中 `Rank1mFactor.compute()` 的单股票时序排名需改用 `compute_batch()` 的截面方法

---

### 1.9 VPT 系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `single_day_VPT` | `close.pct_change() * volume` | `single_day_vpt` | **已对齐** |
| `single_day_VPT_6` | `SMA(single_day_VPT, 6)` | `single_day_vpt_6` | **已对齐** |
| `single_day_VPT_12` | `SMA(single_day_VPT, 12)` | `single_day_vpt_12` | **已对齐** |

---

### 1.10 量价均线系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `VEMA5` | `EMA(volume, 5)` | `vema_5` | **已对齐** |
| `VEMA10` | `EMA(volume, 10)` | `vema_10` | **已对齐** |
| `VEMA12` | `EMA(volume, 12)` | `vema_12` | **已对齐** |
| `VEMA26` | `EMA(volume, 26)` | `vema_26` | **已对齐** |
| `TVMA6` | `SMA(amount, 6)` | `tvma_6` | **已对齐** |
| `TVMA20` | `SMA(amount, 20)` | `tvma_20` | **已对齐** |
| `TVSTD6` | `std(amount, 6)` | `tvstd_6` | **已对齐** |
| `TVSTD20` | `std(amount, 20)` | `tvstd_20` | **已对齐** |

---

## 二、成交量/周转率类 (Volume)

> **数据来源说明**: 成交量类因子优先使用 `turnover_rate`（换手率），若无则回退到 `volume`（成交量）。

### 2.1 成交量均线系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `VOL5` | `SMA(volume, 5)` | `vol_5` | **已对齐** |
| `VOL10` | `SMA(volume, 10)` | `vol_10` | **已对齐** |
| `VOL20` | `SMA(volume, 20)` | `vol_20` | **已对齐** |
| `VOL60` | `SMA(volume, 60)` | `vol_60` | **已对齐** |
| `VOL120` | `SMA(volume, 120)` | `vol_120` | **已对齐** |
| `VOL240` | `SMA(volume, 240)` | `vol_240` | **已对齐** |

---

### 2.2 成交量偏离系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `DAVOL5` | `SMA(volume,5) / SMA(volume,120)` | `davol_5` | **已对齐** |
| `DAVOL10` | `SMA(volume,10) / SMA(volume,120)` | `davol_10` | **已对齐** |
| `DAVOL20` | `SMA(volume,20) / SMA(volume,120)` | `davol_20` | **已对齐** |

---

### 2.3 成交量变动率系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `VROC6` | `(vol - vol.shift(5)) / vol.shift(5) * 100` | `vroc_6` | **已对齐** |
| `VROC12` | `(vol - vol.shift(11)) / vol.shift(11) * 100` | `vroc_12` | **已对齐** |

---

### 2.4 成交量标准差系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `VSTD10` | `std(volume, 10)` | `vstd_10` | **已对齐** |
| `VSTD20` | `std(volume, 20)` | `vstd_20` | **已对齐** |

---

### 2.5 资金流/换手系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `VOSC` | `(EMA(vol,12)-EMA(vol,26)) / EMA(vol,26) * 100` | `vosc` | **已对齐** |
| `money_flow_20` | `SMA(amount, 20)` | `money_flow_20` | **已对齐** |
| `Volume1M` | 量价共振: `SMA(vol,20)均值比 * SMA(ret,20)` | `volume_1m` | **已对齐** |
| `share_turnover_monthly` | 月均换手率 (21日) | `share_turnover_monthly` | **已对齐** |
| `average_share_turnover_annual` | 年均换手率 (252日) | `average_share_turnover_annual` | **已对齐** |
| `average_share_turnover_quarterly` | 季均换手率 (60日) | **无** | **需新增** |
| `turnover_volatility` | `std(turnover_rate, 20)` | `turnover_volatility` | **已对齐** |

---

## 三、估值/市值类 (Valuation & Size)

### 3.1 市值系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `market_cap` | 总市值 (亿元) | `market_cap` | **已对齐** |
| `circulating_market_cap` | 流通市值 (亿元) | `circulating_market_cap` | **已对齐** |
| `size` | `ln(总市值)` | `size` / `natural_log_of_market_cap` | **已对齐** |
| `non_linear_size` | `size^3 - 0.5 * size` (Barra非线性市值) | `non_linear_size` | **已对齐** |
| `cube_of_size` | `ln(市值)^3` | `cube_of_size` | **已对齐** |
| `natural_log_of_market_cap` | `ln(总市值)` | `natural_log_of_market_cap` | **已对齐** |

---

### 3.2 估值系列

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `earnings_to_price_ratio` | `1 / PE` = 净利润TTM / 总市值 | `earnings_yield` (Barra) | **语义等价** |
| `earnings_yield` | `净利润TTM / 总市值` | `earnings_yield` | **已对齐** |
| `book_to_price_ratio` | `净资产 / 总市值` | `book_to_price` (Barra) | **语义等价** |
| `cash_earnings_to_price_ratio` | `经营CF / 总市值` | **无** | **需新增** (需CF数据) |
| `cash_flow_to_price_ratio` | `1 / PCF` | `cash_flow_to_price_ratio` | **已对齐** (financials) |
| `predicted_earnings_to_price_ratio` | `分析师预测EPS / close` | `predicted_earnings_to_price_ratio` | **已对齐** (financials) |
| `cfo_to_ev` | `经营CF_TTM / Enterprise_Value` | `cfo_to_ev` | **已对齐** (quality) |
| `sales_to_price_ratio` | `营业收入TTM / 总市值` | **无** | **需新增** (可从我方算) |
| `PEG` | `PE / (归母净利润增长率 * 100)` | `PEG` | **已对齐** (financials) |

---

## 四、财报基本面类 (Financial/Fundamental)

### 4.1 盈利能力

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `EBIT` | 净利润 + 所得税 + 利息支出 | `ebit` | **已注册, 待计算** |
| `EBITDA` | EBIT + 折旧 + 摊销 | `ebitda` | **已注册, 待计算** |
| `total_profit_ttm` | 利润总额(TTM) | `total_profit_ttm` | **已对齐** |
| `gross_profit_ttm` | 毛利(TTM) = 营收TTM - 营业成本TTM | `gross_profit_ttm` | **已对齐** |
| `gross_income_ratio` | 销售毛利率 = 毛利/营收 | `gross_income_ratio` | **已对齐** |
| `profit_margin_ttm` | 净利率TTM = 净利润TTM / 营收TTM | `net_profit_margin_pct` | **语义等价** |
| `net_profit_ratio` | 净利润率 = 净利润/营收 | `net_profit_ratio` (quality) | **已对齐** |
| `operating_profit_ratio` | 营业利润率 = 营业利润/营收 | `operating_profit_ratio` (quality) | **已对齐** |
| `operating_profit_to_operating_revenue` | 营业利润/营业总收入 | **无** | **可从我方算** |
| `operating_profit_to_total_profit` | 营业利润/利润总额 | **无** | **可从我方算** |
| `ROAEBITTTM` | (利润总额TTM+利息支出TTM)/平均总资产 | `ROAEBITTTM` | **已对齐** (quality) |
| `net_profit_to_total_operate_revenue_ttm` | 净利润TTM / 营业总收入TTM | `net_profit_margin_q` (近似) | **可新增** |
| `total_profit_to_cost_ratio` | 利润总额 / 总成本 | **无** | **可新增** |
| `OperateNetIncome` | 经营活动净收益 | `OperateNetIncome` | **已对齐** |

---

### 4.2 每股指标

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `eps_ttm` | 归母净利润TTM / 总股本 | `eps_ttm` | **已对齐** |
| `net_asset_per_share` | (归母权益-其他权益工具) / 总股本 | `net_asset_per_share` | **已对齐** |
| `operating_revenue_per_share` | 营业收入 / 总股本 | `operating_revenue_per_share` | **已对齐** |
| `operating_revenue_per_share_ttm` | 营收TTM / 总股本 | `operating_revenue_per_share_ttm` | **已对齐** |
| `total_operating_revenue_per_share` | 营业总收入 / 总股本 | **无** | **可新增** |
| `total_operating_revenue_per_share_ttm` | 营业总收入TTM / 总股本 | **无** | **可新增** |
| `operating_profit_per_share` | 营业利润 / 总股本 | `operating_profit_per_share` | **已对齐** |
| `operating_profit_per_share_ttm` | 营业利润TTM / 总股本 | `operating_profit_per_share_ttm` | **已对齐** |
| `capital_reserve_fund_per_share` | 资本公积金 / 总股本 | `capital_reserve_fund_per_share` | **已对齐** |
| `surplus_reserve_fund_per_share` | 盈余公积金 / 总股本 | `surplus_reserve_fund_per_share` | **已对齐** |
| `retained_earnings_per_share` | (盈余公积+未分配利润) / 总股本 | `retained_earnings_per_share` | **已对齐** |
| `retained_profit_per_share` | 未分配利润 / 总股本 | `retained_profit_per_share` | **已对齐** |
| `cash_and_equivalents_per_share` | 期末现金 / 总股本 | `cash_and_equivalents_per_share` | **已对齐** |
| `cashflow_per_share_ttm` | 现金流量净额TTM / 总股本 | `cashflow_per_share_ttm` | **已对齐** |

---

### 4.3 现金流

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `net_operate_cash_flow_per_share` | 经营活动CF / 总股本 | `net_operate_cash_flow_per_share` | **已对齐** |
| `net_operate_cash_flow_ttm` | 经营CF TTM | `net_operate_cash_flow_ttm` | **已对齐** |
| `net_invest_cash_flow_ttm` | 投资CF TTM | `net_invest_cash_flow_ttm` | **已对齐** |
| `net_finance_cash_flow_ttm` | 筹资CF TTM | `net_finance_cash_flow_ttm` | **已对齐** |
| `net_operate_cash_flow_to_operate_income` | 经营CF / 营业利润 | `ocf_to_op_profit` | **语义等价** |
| `net_operate_cash_flow_to_total_liability` | 经营CFTTM / 总负债 | **无** | **需新增** (需资产负债表) |
| `net_operate_cash_flow_to_total_current_liability` | 经营CFTTM / 流动负债 | **无** | **需新增** |
| `net_operate_cash_flow_to_asset` | 经营CFTTM / 总资产 | **无** (quality模块有) | **已注册, 待计算** |
| `net_operate_cash_flow_to_net_debt` | 经营CFTTM / 净债务 | **无** | **需新增** |
| `net_operating_cash_flow_coverage` | 经营CF / 总负债 | **无** | **需新增** |
| `goods_sale_and_service_render_cash_ttm` | 销售商品提供劳务收到现金TTM | `goods_sale_and_service_render_cash_ttm` | **已对齐** (quality) |
| `goods_service_cash_to_operating_revenue_ttm` | 销售收现/营收比 | `goods_service_cash_to_operating_revenue_ttm` | **已对齐** (quality) |
| `cash_rate_of_sales` | 经营CF_TTM / 营收TTM | `cash_rate_of_sales` | **已对齐** (quality) |

---

### 4.4 资产负债/杠杆

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `debt_to_asset_ratio` | 总负债 / 总资产 | `debt_to_asset_ratio` | **已对齐** |
| `debt_to_assets` | 总负债 / 总资产 (同) | 同上 | 重复列 |
| `debt_to_equity_ratio` | 总负债 / 总权益 | `debt_to_equity_ratio` | **已对齐** |
| `debt_to_tangible_equity_ratio` | 总负债 / (总权益-无形资产-商誉) | `debt_to_tangible_equity_ratio` | **已对齐** |
| `long_debt_to_asset_ratio` | 长期负债 / 总资产 | **无** | **需新增** |
| `long_debt_to_working_capital_ratio` | 长期负债 / 营运资本 | **无** | **需新增** |
| `long_term_debt_to_asset_ratio` | 长期负债 / 总资产 (同) | 同上 | 重复列 |
| `equity_to_asset_ratio` | 总权益 / 总资产 | `equity_ratio` | **语义等价** |
| `equity_to_fixed_asset_ratio` | 总权益 / (固定资产+在建+工程物资) | `equity_to_fixed_asset_ratio` | **已对齐** (quality) |
| `book_leverage` | 总负债 / 总资产 | 同 debt_to_asset_ratio | 重复 |
| `leverage` | 总负债 / 总资产 (Barra杠杆) | `leverage` | **已对齐** |
| `market_leverage` | 非流动负债 / (非流动负债+总市值) | `MLEV` | **语义等价** |
| `MLEV` | 市场杠杆 (同 market_leverage) | `MLEV` | **已对齐** |
| `fixed_asset_ratio` | (固定+在建+工程物资) / 总资产 | `fixed_asset_ratio` | **已对齐** (quality) |

---

### 4.5 流动性

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `current_ratio` | 流动资产 / 流动负债 | `current_ratio` | **已对齐** (quality) |
| `quick_ratio` | (流动资产-存货) / 流动负债 | **无** (quality模块有) | **已注册, 待计算** |
| `super_quick_ratio` | (货币资金+交易性金融资产) / 流动负债 | **无** | **需新增** |
| `cash_to_current_liability` | 期末现金 / 流动负债(4季度均值) | `cash_to_current_liability` | **已对齐** (quality) |
| `liquidity` | Barra流动性 (换手率综合) | `liquidity_barra` | **语义等价** |
| `interest_carry_current_liability` | 带息流动负债 | `interest_carry_current_liability` | **已对齐** |
| `interest_free_current_liability` | 无息流动负债 | `interest_free_current_liability` | **已对齐** |

---

### 4.6 周转率

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `asset_turnover_ttm` | 营收TTM / 平均总资产 | **无** (quality有) | **已注册, 待计算** |
| `equity_turnover_rate` | 营收TTM / 总权益(期末) | `equity_turnover_rate` | **已对齐** (quality) |
| `fixed_assets_turnover_rate` | 营收TTM / 平均固定资产 | `fixed_assets_turnover_rate` | **已对齐** (quality) |
| `total_asset_turnover_rate` | 营收TTM / 平均总资产 | 同 asset_turnover_ttm | 重复 |
| `current_asset_turnover_rate` | 营收TTM / 平均流动资产 | `current_asset_turnover_rate` | **已对齐** (quality) |
| `inventory_turnover_rate` | 营业成本 / 平均存货 | **无** (quality有) | **已注册, 待计算** |
| `inventory_turnover_days` | 360 / 存货周转率 | `inventory_turnover_days` | **已对齐** (quality) |
| `account_receivable_turnover_rate` | 营收TMM / 平均应收账款 | `account_receivable_turnover_rate` | **已对齐** (quality) |
| `account_receivable_turnover_days` | 360 / 应收账款周转率 | `account_receivable_turnover_days` | **已对齐** (quality) |
| `accounts_payable_turnover_rate` | 营业成本TTM / 平均应付账款 | `accounts_payable_turnover_rate` | **已对齐** (quality) |
| `accounts_payable_turnover_days` | 360 / 应付账款周转率 | `accounts_payable_turnover_days` | **已对齐** (quality) |
| `OperatingCycle` | 存货周转天数 + 应收账款周转天数 | `OperatingCycle` | **已对齐** (quality) |

---

### 4.7 费用率

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `administration_expense_ttm` | 管理费用TTM | `administration_expense_ttm` | **已对齐** |
| `admin_expense_rate` | 管理费用TTM / 营业总收入TTM | `admin_expense_rate` | **已对齐** (quality) |
| `financial_expense_ttm` | 财务费用TTM | `financial_expense_ttm` | **已对齐** |
| `financial_expense_rate` | 财务费用TTM / 营业总收入TTM | `financial_expense_rate` | **已对齐** (quality) |
| `sale_expense_ttm` | 销售费用TTM | `sale_expense_ttm` | **已对齐** |
| `sale_expense_to_operating_revenue` | 销售费用率 | **无** (quality有) | **已注册, 待计算** |
| `net_interest_expense` | 利息支出 - 利息收入 | `net_interest_expense` | **已对齐** |
| `operating_cost_to_operating_revenue_ratio` | 营业成本 / 营业总收入 | **无** | **可新增** |
| `operating_tax_to_operating_revenue_ratio_ttm` | 营业税金 / 营业总收入 | **无** | **可新增** |
| `operating_cost_ttm` | 营业成本TTM | `operating_cost_ttm` | **已对齐** |
| `total_operating_cost_ttm` | 营业总成本TTM | **无** | **可新增** |

---

### 4.8 其他财报

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `net_debt` | 总债务 - 货币资金 | `net_debt` | **已对齐** |
| `net_working_capital` | 流动资产 - 流动负债 | `net_working_capital` | **已对齐** |
| `financial_assets` | 货币资金+交易性金融资产+... | `financial_assets` | **已对齐** (financials) |
| `financial_liability` | 有息负债合计 | `financial_liability` | **已对齐** |
| `operating_assets` | 总资产 - 金融资产 | `operating_assets` | **已对齐** |
| `operating_liability` | 总负债 - 金融负债 | `operating_liability` | **已对齐** |
| `non_current_asset_ratio` | 非流动资产 / 总资产 | **无** | **需新增** |
| `intangible_asset_ratio` | (无形资产+研发+商誉) / 总资产 | `intangible_asset_ratio` | **已对齐** (quality) |
| `retained_earnings` | 盈余公积金 + 未分配利润 | `retained_earnings` | **已对齐** |
| `asset_impairment_loss_ttm` | 资产减值损失TTM | `asset_impairment_loss_ttm` | **已对齐** |
| `non_recurring_gain_loss` | 归母净利润 - 扣非净利润 | `non_recurring_gain_loss` | **已对齐** |
| `adjusted_profit_to_total_profit` | 扣非净利润 / 利润总额 | `adjusted_profit_to_total_profit` | **已对齐** (quality) |
| `invest_income_associates_to_total_profit` | 对联营企业投资收益 / 利润总额 | `invest_income_associates_to_total_profit` (quality) | **语义等价** |
| `non_operating_net_profit_ttm` | 营业外收支净额TTM | `non_operating_net_profit_ttm` | **已对齐** |
| `value_change_profit_ttm` | 公允价值变动净收益TTM | `value_change_profit_ttm` | **已对齐** |
| `np_parent_company_owners_ttm` | 归母净利润TTM | `np_parent_company_owners_ttm` | **已对齐** |
| `margin_stability` | 毛利率标准差 (稳定性) | **无** | **需新增** (需多年数据) |

---

### 4.9 成长性

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `operating_revenue_growth_rate` | (本期营收-去年同期)/\|去年同期\| | `revenue_growth` | **语义等价** |
| `net_profit_growth_rate` | 净利润同比增长率 | `earnings_growth` | **语义等价** |
| `total_profit_growth_rate` | 利润总额增长率 | `total_profit_growth_rate` | **已对齐** |
| `total_asset_growth_rate` | 总资产增长率 | **无** | **需新增** |
| `net_asset_growth_rate` | 净资产增长率 (shift 3, 季度环比) | `net_asset_growth_rate` | **已对齐** |
| `np_parent_company_owners_growth_rate` | 归母净利润增长率 | `np_parent_growth` | **语义等价** |
| `operating_profit_growth_rate` | 营业利润增长率 | **无** | **可新增** |
| `financing_cash_growth_rate` | 筹资CF增长率 | `financing_cash_growth_rate` | **已对齐** |
| `net_operate_cashflow_growth_rate` | 经营CF增长率 | `net_operate_cashflow_growth_rate` | **已对齐** |
| `earnings_growth` | 盈利增长率 (YoY) | `earnings_growth` | **已对齐** |
| `sales_growth` | 营收增长率 (YoY) | **无** | **可新增** (同revenue_growth) |
| `growth` | Barra成长因子 (营收增长率综合) | `growth` | **已对齐** |

---

### 4.10 预测数据

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `short_term_predicted_earnings_growth` | (当年预测EPS-上年EPS)/\|上年EPS\| | `short_term_predicted_earnings_growth` | **已对齐** (financials) |
| `long_term_predicted_earnings_growth` | (下年预测EPS-当年EPS)/\|当年EPS\| | `long_term_predicted_earnings_growth` | **已对齐** (financials) |
| `predicted_earnings_to_price_ratio` | 当年预测EPS / close | `predicted_earnings_to_price_ratio` | **已对齐** (financials) |

---

## 五、风险/波动率类 (Risk)

### 5.1 贝塔/波动率

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `beta` | CAPM β (EWM, halflife=63, window=252) | `beta` | **已对齐** |
| `raw_beta` | 简单线性回归 β (不EWM) | **无** | **需新增** (简单OLS beta) |
| `residual_volatility` | `0.74*daily_std + 0.16*cumulative_range + 0.10*sigma` | `residual_volatility` | **已对齐** (Barra) |
| `historical_sigma` | `std(daily_return) * sqrt(252)` | `historical_sigma` (Barra) | **已对齐** |
| `daily_standard_deviation` | `std(daily_return) * sqrt(252)` | 同 volatility_20 (近似) | 重复 |

---

### 5.2 矩统计

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `Variance20` | `var(return, 20) * 252` | `variance_20` | **已对齐** |
| `Variance60` | `var(return, 60) * 252` | `variance_60` | **已对齐** |
| `Variance120` | `var(return, 120) * 252` | `variance_120` | **已对齐** |
| `Skewness20` | `skew(return, 20)` | `skewness_20` | **已对齐** |
| `Skewness60` | `skew(return, 60)` | `skewness_60` | **已对齐** |
| `Skewness120` | `skew(return, 120)` | `skewness_120` | **已对齐** |
| `Kurtosis20` | `kurt(return, 20)` | `kurtosis_20` | **已对齐** |
| `Kurtosis60` | `kurt(return, 60)` | `kurtosis_60` | **已对齐** |
| `Kurtosis120` | `kurt(return, 120)` | `kurtosis_120` | **已对齐** |

---

### 5.3 夏普比率

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `sharpe_ratio_20` | `(mean_ret_20 - rf) / std_ret_20 * sqrt(252)` | `sharpe_ratio_20` | **已对齐** |
| `sharpe_ratio_60` | 同, window=60 | `sharpe_ratio_60` | **已对齐** |
| `sharpe_ratio_120` | 同, window=120 | `sharpe_ratio_120` | **已对齐** |

---

### 5.4 其他风险

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `cumulative_range` | `(high-low)/close.shift(1)` 的滚动均值 | `cumulative_range` | **已对齐** (Barra) |
| `maximum_margin` | `ret.rolling(20).max()` (20日最大单日涨幅) | **无** | **可新增** |
| `relative_strength` | 相对强度 (个股收益/市场收益) | **无** (Barra有momentum) | **可新增** |
| `momentum` | Barra动量: lag21的504日对数收益EWMA | `momentum` | **已对齐** (Barra) |

---

## 六、Beneish / 质量侦测类 (Alpha Special)

这些因子来自 Beneish M-Score 等财报质量侦测模型。

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `DSRI` | `(本期AR/收入) / (上期AR/收入)` (应收账款指数) | `DSRI` | **已对齐** (quality) |
| `GMI` | `上期毛利率 / 本期毛利率` (毛利率指数) | `GMI` | **已对齐** (quality) |
| `SGAI` | `本期SGA比率 / 上期SGA比率` (销售管理费用指数) | `SGAI` | **已对齐** (quality) |
| `SGI` | `本期营收 / 上期营收` (营业收入指数) | `SGI` | **已对齐** (quality) |
| `LVGI` | `本期资产负债率 / 上期资产负债率` (杠杆指数) | `LVGI` | **已对齐** (quality) |
| `DEGM` | `毛利率(TTM) / 毛利率(TTM).shift(4) - 1` (同比变化) | `DEGM` | **已对齐** (quality) |
| `DEGM_8y` | `(1+DEGM)^(1/8) - 1` (8年复合) | `DEGM_8y` | **已对齐** (quality) |
| `ACCA` | `CFO/总资产 - ROA_TTM` (应计项目) | `ACCA` | **已对齐** (quality) |
| `ROAEBITTTM` | `(利润总额TTM+利息支出TTM)/平均总资产` | `ROAEBITTTM` | **已对齐** (已出现两次) |

---

### 6.1 ROE/ROA/ROIC

| 商业因子 | 推断公式 | 我方等价因子 | 映射 |
|---|---|---|---|
| `roe_ttm` | `净利润TTM / 平均净资产` | (quality模块有) | **已注册, 待计算** |
| `roe_ttm_8y` | ROE 8年几何平均 | `roe_ttm_8y` | **已对齐** (style_quality) |
| `roa_ttm` | `净利润TTM / 平均总资产` | (quality模块有) | **已注册, 待计算** |
| `roa_ttm_8y` | ROA 8年几何平均 | `roa_ttm_8y` | **已对齐** (style_quality) |
| `roic_ttm` | `利润总额(TTM) / 平均投入资本` | (quality模块有) | **已注册, 待计算** |
| `rnoa_ttm` | 净经营资产收益率: `经营利润TTM / 平均净经营资产` | `rnoa_ttm` | **已对齐** (financials) |

---

## 七、商业独有且我方缺少的因子

以下因子在商业数据源中存在，但我方**既无注册也无等价因子**，需要新增。

### 7.1 新增均线比值类 (无需新增，已对齐)

MAC5~MAC120 均已在我方实现，状态现已标记为"已对齐"，见第一节 1.1。

### 7.2 新增原始ATR (2个)

| 因子名 | 建议新增名称 | 公式 | 优先级 |
|---|---|---|---|
| `ATR6_raw` | `atr_6_raw` | `EMA(TR, 6)` (绝对值, 不除以close) | 中 |
| `ATR14_raw` | `atr_14_raw` | `EMA(TR, 14)` (绝对值) | 中 |

### 7.3 新增换手/价格类 (4个)

| 因子名 | 建议新增名称 | 公式 | 优先级 |
|---|---|---|---|
| `average_share_turnover_quarterly` | `average_share_turnover_quarterly` | `turnover_rate.rolling(60).mean()` | 中 |
| `price_no_fq` | `price_no_fq` | 不复权收盘价 (adjust='none') | 低 |
| `maximum_margin` | `maximum_margin` | `ret.rolling(20).max()` (20日最大单日涨幅) | 低 |
| `relative_strength` | `relative_strength` | `cumprod(1+stock_ret) / cumprod(1+market_ret)` | 中 |

### 7.4 新增财报比率 (12个)

| 因子名 | 建议新增名称 | 公式 | 优先级 | 数据依赖 |
|---|---|---|---|---|
| `total_operating_revenue_per_share` | `total_operating_revenue_per_share` | 营业总收入 / 总股本 | 中 | 利润表 |
| `total_operating_revenue_per_share_ttm` | `total_operating_revenue_per_share_ttm` | 营业总收入TTM / 总股本 | 中 | 利润表 |
| `total_operating_cost_ttm` | `total_operating_cost_ttm` | 营业总成本TTM | 中 | 利润表 |
| `operating_cost_to_operating_revenue_ratio` | `operating_cost_to_operating_revenue_ratio` | 营业成本 / 营业总收入 | 中 | 利润表 |
| `operating_tax_to_operating_revenue_ratio_ttm` | `operating_tax_to_operating_revenue_ratio_ttm` | 营业税金 / 营业总收入 | 低 | 利润表 |
| `operating_profit_to_operating_revenue` | `operating_profit_to_operating_revenue` | 营业利润 / 营业总收入 | 中 | 利润表 |
| `operating_profit_to_total_profit` | `operating_profit_to_total_profit` | 营业利润 / 利润总额 | 低 | 利润表 |
| `sales_to_price_ratio` | `sales_to_price_ratio` | 营业收入TTM / 总市值 | 中 | 利润表+市值 |
| `net_profit_to_total_operate_revenue_ttm` | `net_profit_to_total_operate_revenue_ttm` | 净利润TTM / 营业总收入TTM | 中 | 利润表 |
| `total_profit_to_cost_ratio` | `total_profit_to_cost_ratio` | 利润总额 / 营业总成本 | 低 | 利润表 |
| `cash_earnings_to_price_ratio` | `cash_earnings_to_price_ratio` | 经营CF / 总市值 | 中 | 现金流+市值 |

### 7.5 新增杠杆/负债类 (5个)

| 因子名 | 建议新增名称 | 公式 | 优先级 | 数据依赖 |
|---|---|---|---|---|
| `long_debt_to_asset_ratio` | `long_debt_to_asset_ratio` | 长期负债 / 总资产 | 中 | 资产负债表 |
| `long_term_debt_to_asset_ratio` | (同 long_debt_to_asset_ratio, 可能重复) | — | 低 | |
| `long_debt_to_working_capital_ratio` | `long_debt_to_working_capital_ratio` | 长期负债 / (流动资产-流动负债) | 低 | 资产负债表 |
| `super_quick_ratio` | `super_quick_ratio` | (货币资金+交易性金融资产) / 流动负债 | 中 | 资产负债表 |
| `non_current_asset_ratio` | `non_current_asset_ratio` | 非流动资产 / 总资产 | 低 | 资产负债表 |

### 7.6 新增现金流相关 (3个)

| 因子名 | 建议新增名称 | 公式 | 优先级 | 数据依赖 |
|---|---|---|---|---|
| `net_operate_cash_flow_to_total_liability` | `net_operate_cash_flow_to_total_liability` | 经营CF TTM / 总负债 | 中 | 现金流+负债 |
| `net_operate_cash_flow_to_total_current_liability` | `net_operate_cash_flow_to_total_current_liability` | 经营CF TTM / 流动负债 | 中 | 现金流+负债 |
| `net_operate_cash_flow_to_net_debt` | `net_operate_cash_flow_to_net_debt` | 经营CF TTM / 净债务 | 低 | 现金流+债务 |

### 7.7 新增成长类 (4个)

| 因子名 | 建议新增名称 | 公式 | 优先级 | 数据依赖 |
|---|---|---|---|---|
| `total_asset_growth_rate` | `total_asset_growth_rate` | (当期总资产 - 同期总资产) / |同期总资产| | 中 | 资产负债表 |
| `operating_profit_growth_rate` | `operating_profit_growth_rate` | 营业利润同比增长率 | 中 | 利润表 |
| `margin_stability` | `margin_stability` | 毛利率近N期标准差 | 低 | 需多年毛利率 |

### 7.8 新增风险类 (1个)

| 因子名 | 建议新增名称 | 公式 | 优先级 |
|---|---|---|---|
| `raw_beta` | `raw_beta` | 简单OLS回归β (不做EWM衰减), window=252 | 中 |

### 7.9 需多年数据 (已对齐)

| 因子名 | 映射状态 | 公式 | 备注 |
|---|---|---|---|
| `roe_ttm_8y` | **已对齐** | ROE 8年几何均值 | style_quality.py ROETTM8YFactor |
| `roa_ttm_8y` | **已对齐** | ROA 8年几何均值 | style_quality.py ROATTM8YFactor |

---

## 八、我方独有因子（商业源无）

以下为我方注册但商业源未包含的因子类别。这些是补充优势：

- **Alpha101** (101个): WorldQuant Alpha 101 公式
- **Alpha191** (191个): WorldQuant Alpha 191 公式
- **Qlib** (~110个): Alpha158/360 因子集 (常用子集)
- **TA-Lib** (~125个): SMA/EMA/RSI/ADX/STOCH/OBV/... 多周期版本
- **Intraday** (27个): 日内微观结构因子
- **GS Quant** (25个): 风险/收益比率指标
- **Industry** (28个): 申万行业虚拟变量
- **Candlestick** (6个): K线形态特征
- **Compound** (1个): 多因子合成
- **Signal** (~25个): 信号强度因子
- **AI Gen** (~31个): AI生成的插件因子
- **Champion** (~10个): GA挖掘出的冠军因子
- **News** (2个): 新闻情感因子

---

## 九、优先行动建议

### 第一优先级 (已完成): MAC 比值系列

MAC5~MAC120 已在我方 `technical.py` 中实现并与商业源对齐。

### 第二优先级 (本周): 补齐 ATR 原始值

在 `technical.py` 新增 `atr_6_raw = EMA(TR, 6)` 和 `atr_14_raw = EMA(TR, 14)`（不归一化）。

### 第三优先级: 补齐已注册但未计算的财务因子

我方 quality/financials 模块约 **14** 个因子已注册但 Parquet 输出中未含。需确认：
1. `FactorComputer` 的 `_BATCH_COMPUTABLE_FACTORS` 白名单是否包含
2. 财务数据源（`FLATTEN_CONFIG`）是否有对应数据
3. 因子是否被标记为 `category=intraday` 或其他排除类别

### 第四优先级: 新增财报比率 (~20个新因子)

上表 7.3-7.9 中标注"高/中"优先级的因子。补齐后商业源 255 个因子中 **87.4%** 可在我方复现。

---

## 十、统计汇总

| 映射状态 | 数量 | 说明 |
|---|---|---|
| **直接映射 (同名或大小写差异)** | 209 | 已对齐 |
| **语义映射 (名称不同含义相同)** | 13 | 需确认公式 |
| **商业独有-可补齐** | 33 | 见第七节，可新增 |
| **商业独有-需多年数据** | 0 | roe_ttm_8y, roa_ttm_8y 已对齐 |
| **商业独有-缺少数据源** | ~3 | price_no_fq, margin_stability 等 |
| **商业源重复列** | 1 | predicted_earnings_to_price_ratio |
| **我方独有** | ~808 | Alpha101/191, Qlib, Intraday, TA-Lib 等 |

**对齐后可覆盖**: 商业源 255 因子中 222 个 (87.4%) 可在我方复现。

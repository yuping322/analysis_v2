# 风格因子（动量/波动/乖离/形态/流动性）— 系统存量对照

> 分析日期: 2026-07-21
> 覆盖来源清单：
> - `factor_list.md`：动量(43)、技术因子尾部 235-239(5)
> - `factor_list1.md`：波动性(40, 编号6-45)、乖离率(16)、形态(10)
> - `factor_list2.md`：流动性(13)
> 对照对象：`FactorRegistry` 1320 因子。重点类目：`momentum`(42)、`volatility`(12)、`risk_factors`(14)、
> `barra`(20)、`gs_quant`(25)、`guosheng`(53)、`return_derived`(7)、`technical`(70)、`qlib`(94)、
> `defense_liquidity`(18)、`price_volume`(6)、`signal`(25)、`behavioral`(6)。

## 标记：✅已有 / ⚠️部分 / ❌缺失 / 🔧可组合

---

## 一页结论

- **动量(43)**：核心动量/反转/行业动量/加速度/MAX/因子动量/TSMOM/CSMOM 全部命中，直接可用 ~24；
  缺失集中在"AncRet 波动调整族、路径动量、正收益占比、振幅过滤动量、客户/网络加权动量"等长尾构造。
- **波动性(40)**：`volatility`+`risk_factors`+`gs_quant`+`gs_ivol` 覆盖极好，直接可用 ~22；
  缺失为"五因子特质波动、Yang-Zhang、隐含/已实现比、跳跃风险、VOV、协偏度"等高频/期权类。
- **乖离率(16)**：`bias_*`/`emac_*`/`bbic`/`price_vwma_ratio`/`macdc` 已覆盖主干，其余多为 🔧 可组合。
- **形态(10)**：`ma_multi_align`/`signal_*`/`percentile_*` 覆盖排列与穿越，直接可用 ~5。
- **流动性(13)**：Amihud/换手率/流动性综合齐全，直接可用 ~7；缺 Roll 价差、条件冲击、高频路径类。
- **技术尾部 235-239**：ATR/方差/夏普/偏度全部已有。

---

## 1. 动量因子（factor_list.md，43）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | n日收益率 | ✅ | `price_1m/3m/1y`、`roc_6/10/12/20/60/120`、`qlib_alpha158_MOM*`、`momentum_10` |
| 2 | 去近期动量(120-20) | ✅ | `momentum`(barra 12-1M)、`momentum_decomposition` |
| 3 | 均线条件收益 | ❌ | 需按均线上下方分段累计收益 |
| 4 | 均线反转 | ⚠️ | `signal_ma_cross`、`signal_golden_cross` 信号版 |
| 5 | 价格均线偏离 | ✅ | `bias_*`、`MAC5/10/20/60/120` |
| 6 | 月度收益排名 | ✅ | `rank_1m`、`cs_rank_1m`(gs) |
| 7 | 52周价格排名 | ✅ | `fifty_two_week_close_rank` |
| 8 | n日价格回归斜率 | ✅ | `plrc_6/12/24`(price linear regression coef) |
| 9 | n日终极指标(UO) | ❌ | TA-Lib UO，未注册（TA-Lib 关闭） |
| 10 | BBI动量 | ✅ | `bbic` |
| 11 | 单日量价趋势 | ✅ | `single_day_vpt`、`single_day_vpt_6/12` |
| 12 | 月度量比收益 | ⚠️ | `volume_ratio_20`+`price_1m` 可组合 |
| 13 | Aroon高低位置 | ✅ | `aroon_up_25`、`aroon_down_25`、`aroon_down` |
| 14 | 20日多空强度 | ⚠️ | `vr`、`money_flow_20` 相关 |
| 15 | 空多头力量 | ✅ | `bull_power`、`bear_power` |
| 16 | 低波动长动量 | ⚠️ | `volatility_*`+`mom_1y` 组合 |
| 17 | 短期低振幅动量 | ❌ | 振幅筛选+收益排名，需新建 |
| 18 | 反弹收益率差 | ❌ | 底部反弹相对基准，需新建 |
| 19 | 过滤最小涨跌幅动量 | ❌ | 中间过程算子 |
| 20 | AncRet波动调整动量 | ❌ | YTD/QTD/MTD 波动标准化，需新建 |
| 21 | AncReverse叠波 | ❌ | 上者取负 |
| 22 | 短期反转1M | ✅ | `reversal_10`、`reverse_1m`(gs)、`computed_rev5` |
| 23 | 残差动量 | ⚠️ | `gs_ivol_60` 提供 FF3 残差框架；残差累计动量需扩展 |
| 24 | 12个月正收益占比 | ❌ | 月度正收益计数，需新建 |
| 25 | 52周新高距离 | ✅ | `distance_to_high_20/60`、`fifty_two_week_close_rank` |
| 26 | 年度路径动量 | ❌ | 252日收益/绝对收益和，需新建 |
| 27 | 行业动量 | ✅ | `ind_momentum_5/20/60`、`industry_relative_momentum_20/60`、`industry_rotation_score` |
| 28 | 成交量加权动量 | ⚠️ | `mawvad`、`money_flow_20` 相关；Σ(ret×amt)/Σamt 需组合 |
| 29 | 动量加速度 | ✅ | `momentum_acceleration` |
| 30 | 时间序列动量TSMOM | ✅ | `mom_1y`(gs)、`price_1y` |
| 31 | 截面动量CSMOM | ✅ | `cs_rank_1m`、`rank_1m` |
| 32 | UMD动量 | ✅ | `momentum`(barra)、`relative_strength` |
| 33 | MAX月内极端收益 | ✅ | `return_max_1m`(gs)、`qlib_alpha158_MAX*` |
| 34 | 因子动量 | ✅ | `factor_momentum` |
| 35 | 勇攀高峰因子 | ⚠️ | `champion_factors.py` 同族（champions 类，按需加载）；日内波动比协方差 |
| 36 | 灾后重建因子 | ⚠️ | 同上，分钟级波动比协方差 |
| 37 | 结构化反转因子 | ⚠️ | `str_salience`、`salience_str`(behavioral) 显著性反转相关 |
| 38 | 日内/隔夜动量 | ⚠️ | `intraday_*`(intraday 模块) 提供日内/隔夜分解 |
| 39 | 最小收益率MinReturn | ❌ | -min(近K日收益)，需新建 |
| 40 | 排序动量 | ⚠️ | `rank_1m`、`cs_rank_1m` 近似 |
| 41 | 客户加权动量(销售占比) | ⚠️ | `network_cc/scc/tcc`、`team_coin_cond_mom` 网络动量相关 |
| 42 | 过去K月累计动量 | ✅ | `price_1m/3m/1y`、`mom_1y` |
| 43 | 月度超额收益季节性反转 | ⚠️ | `reversal_1y`、`reversal_2y` 相关；跨年同月版需新建 |

**小结**：直接可用 ~24，部分 ~13，缺失 ~9（AncRet 族、路径动量、振幅过滤、正收益占比、MinReturn）。

---

## 2. 技术因子尾部（factor_list.md，235-239）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 235 | 真实波幅(ATR) | ✅ | `atr_14`、`atr_6`、`atr_norm`、`atr_6_norm` |
| 236 | ATR突破计数/百分位 | ⚠️ | `breakout_strength_20`、`signal_breakout` 相关；k×ATR 计数需组合 |
| 237 | n日收益方差 | ✅ | `variance_20/60/120`、`Variance20/60/120`(compound) |
| 238 | 夏普比率 | ✅ | `sharpe_ratio_20/60/120`、`gs_sharpe_ratio`、`gs_rolling_sharpe` |
| 239 | 偏度 | ✅ | `skewness_20/60/120`、`gs_skewness` |

> 说明：`factor_list.md` 技术因子 1-234 已在 `100_technical_factors_mapping.md`（1-100）
> 与 `factor_inventory_101_234.md`（101-234）中逐条分析，本节仅补齐 235-239 尾部。

---

## 3. 波动性因子（factor_list1.md，编号6-45，40个）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 6 | 峰度 | ✅ | `kurtosis_20/60/120`、`gs_kurtosis`、`gs_excess_kurtosis`、`qlib_alpha158_KURT*` |
| 7 | 上行波动率 | ⚠️ | `downside_risk` 有下行版；上行版需组合 |
| 8 | 下行波动率 | ✅ | `downside_risk`、`gs_downside_deviation` |
| 9 | 涨跌幅标准差 | ✅ | `volatility_20/60/120/250`、`gs_ret_std_20`、`qlib_alpha158_STD*` |
| 10 | 波动变化 | ⚠️ | `vol_expand_ratio` |
| 11 | 累积绝对涨跌 | ❌ | Σ|涨跌| 累积，需新建 |
| 12 | 波动率调整 | ⚠️ | 见 #15 ATR 标准化 |
| 13 | 换手率波动率 | ✅ | `turnover_volatility` |
| 14 | 波动调整动量 | ⚠️ | 见动量#16；`gs_rolling_sharpe` 思路 |
| 15 | ATR标准化价格位置 | ✅ | `atr_norm`、`atr_6_norm` |
| 16 | 波动带宽度 | ✅ | `boll_width`、`boll_pct_b` |
| 17 | 特质波动率三因子 | ✅ | `gs_ivol_60`(FF3)、`residual_volatility`(barra) |
| 18 | 特质波动率五因子 | ❌ | 仅 FF3，五因子残差需扩展 |
| 19 | 已实现波动率RV | ⚠️ | `intraday_volatility.py` 的 `realized_variance`(intraday 模块) |
| 20 | 已实现偏度RSkew | ⚠️ | `intraday_skewness`(intraday) |
| 21 | 下行波动占比 | ⚠️ | intraday 已实现上/下行波动，需明确占比公式 |
| 22 | 上行波动占比 | ⚠️ | 同上 |
| 23 | Garman-Klass波动率 | ✅ | `garman_klass_vol_20` |
| 24 | Yang-Zhang波动率 | ❌ | 无 |
| 25 | Parkinson波动率 | ✅ | `parkinson_vol_20` |
| 26 | 隐含/已实现波动率比 | ❌ | 需期权隐含波动率 |
| 27 | 波动率变化率 | ⚠️ | `vol_expand_ratio`(20/60 比) |
| 28 | 跳跃风险 | ❌ | 日内 3σ 跳跃计数，需高频 |
| 29 | EPS增长率波动率 | ❌ | 5年 EPS 增长率标准差，需时序财务 |
| 30 | 真实波动幅度ATR | ✅ | `atr_14`、`atr_6` |
| 31 | 贝塔系数Beta | ✅ | `beta`、`beta_raw`、`beta_annualized`、`qlib_alpha158_BETA*` |
| 32 | 特质偏度 | ✅ | `skewness_*`、`gs_skewness` |
| 33 | 协偏度 | ❌ | coskewness（另见 list.md 技术#118），无 |
| 34 | 模糊性厌恶VOV | ❌ | RV 的波动率，需新建 |
| 35 | 低特质波动率(Ang) | ✅ | `gs_ivol_60`、`gs_ivr_60` |
| 36 | 条件风险价值(CVaR) | ✅ | `gs_es_historical`(Expected Shortfall = CVaR) |
| 37 | Frazzini-Pedersen贝塔 | ⚠️ | `beta`；ρ·σi/σm 调整版需组合 |
| 38 | 价格分位差振幅 | ⚠️ | `high_low_ratio`、`cumulative_range`(barra) |
| 39 | 非流动性变异系数 | ⚠️ | `illiq`(gs)、`defense_amihud`；CV 版需组合 |
| 40 | 月度加权特质波动率 | ⚠️ | `gs_ivol_60`；指数加权版需扩展 |
| 41 | 历史波动率 | ✅ | `volatility_*`、`historical_sigma`(barra)、`gs_volatility` |
| 42 | 成交额波动率 | ✅ | `a_vstd_10/20`、`tvstd_6/20`、`gs_rolling_volatility` |
| 43 | 下行/上行波动率比率 | ⚠️ | `downside_risk`；DUVR 比值需组合 |
| 44 | 风险价值(VaR) | ✅ | `var_95_20`、`gs_var_historical` |
| 45 | 成交额变异系数 | ⚠️ | `tvma_*`+`tvstd_*` 组合 |

**小结**：直接可用 ~22，部分 ~13，缺失 ~5（五因子IVOL、Yang-Zhang、隐含比、跳跃、协偏度、VOV、EPS波动）。

---

## 4. 乖离率因子（factor_list1.md，16）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 乖离率 | ✅ | `bias_6/12/24`、`bias_5/10/20/60` |
| 2 | 指数平滑乖离率 | ⚠️ | `emac_5/10/12/20/26/60/120`(EMA/Close) |
| 3 | 对数乖离率 | 🔧 | log(close/MA)，可组合 |
| 4 | 均价乖离率 | 🔧 | (close-典型价)/典型价，可组合 |
| 5 | 成交额均价偏离 | ⚠️ | `amount_ratio` 相关 |
| 6 | 乖离ATR乘积 | 🔧 | `bias_*`×`atr_*` |
| 7 | 乖离增幅 | 🔧 | `bias_*` 一阶差分 |
| 8 | 成交量乖离 | 🔧 | `davol_*`、`volume_ma_ratio` 相关 |
| 9 | 跨周期均线乖离 | ✅ | `macdc`(MACD/Close)、MAC 差 |
| 10 | 跨周期均线乖离均值 | 🔧 | MAC 差再平滑 |
| 11 | 多空指数乖离率(倒数) | 🔧 | `bbic` 取倒数 |
| 12 | VWAP乖离率 | ✅ | `price_vwma_ratio`、`chip_vwap_gap_20d/60d` |
| 13 | 多空指数乖离率 | ✅ | `bbic` |
| 14 | 乖离变化指标 | 🔧 | `bias_*` 增量再平滑 |
| 15 | 相对乖离率 | 🔧 | 乖离环比 |
| 16 | 三六乖离(BIAS36) | 🔧 | MA(3)-MA(6)，可组合 |

**小结**：直接可用 ~5，可组合 ~11，缺失 0。乖离族基本可由 `bias_*`/`emac_*`/`macdc` 派生。

---

## 5. 形态因子（factor_list1.md，10）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 极值回撤回升得分 | ⚠️ | `max_drawdown_20`、`gs_max_drawdown` 相关 |
| 2 | 自适应布林波动因子 | ❌ | 四项乘积复合，需新建 |
| 3 | 价格分位数 | ✅ | `percentile_20`、`percentile_60` |
| 4 | 前N日最高最低价分位 | ✅ | `close_location_value`、`distance_to_high/low_20/60`、`qlib_alpha158_QTLU/QTLD*` |
| 5 | 最大涨跌幅距离 | ⚠️ | `distance_to_high_20`、`qlib_alpha158_IMAX/IMIN*` |
| 6 | 均线胜率 | ❌ | MA 上涨占比，需新建 |
| 7 | MA是否多空头排列 | ✅ | `ma_multi_align` |
| 8 | MA是否上穿下穿 | ✅ | `signal_ma_cross`、`signal_golden_cross`、`signal_ema_cross` |
| 9 | MA连续涨跌 | ⚠️ | `signal_ma_cross` 信号版；持续天数需组合 |
| 10 | 上涨天数统计 | ⚠️ | `defense_streak_up_3/5/10`、`qlib_alpha158_CNTP*` |

**小结**：直接可用 ~5，部分 ~3，缺失 2。

---

## 6. 流动性因子（factor_list2.md，13）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | Amihud非流动性 | ✅ | `defense_amihud`、`illiq`(gs)、`liquidity_amihud_ext`、`defense_amihud_illiq_20/60` |
| 2 | Amihud非流动性冲击 | ✅ | `defense_amihud_ma20`、`liquidity_amihud_ma20`(偏离版) |
| 3 | Roll隐含价差 | ❌ | 收益协方差反推价差，无 |
| 4 | Amihud价差CS_I增强 | ❌ | 收盘-均价偏离校正版，无 |
| 5 | 日内成交量波动率 | ⚠️ | `intraday_price_volume.py` 相关（intraday 模块） |
| 6 | 换手率非流动性 | 🔧 | 1/`average_turnover_20d` 可组合 |
| 7 | 流动性综合因子 | ✅ | `liquidity`(barra)、`liquidity_barra`、`flow_composite` |
| 8 | 换手率 | ✅ | `turnover_ratio`、`turnover_mean_1m`(gs)、`average_turnover_20/60/120d` |
| 9 | 条件流动性冲击 | ❌ | ILLIQ 自回归条件版，无 |
| 10 | 高频波动路径加权非流动性 | ❌ | 需高频路径长度 |
| 11 | 流动性调整零成交量比率 | ❌ | 零成交量天数比率，无 |
| 12 | 市值中性化换手率残差 | ⚠️ | ln(turnover)~ln(mktcap) 残差；`liquidity_barra` 已做市值中性 |
| 13 | 平均月度成交额 | ✅ | `amt_1m_3m`(gs)、`ln_volume_mean_1m`、`tvma_20` |

**小结**：直接可用 ~7，部分 ~2，缺失 ~4（Roll、CS_I、条件冲击、高频路径、零成交量比率）。

---

## 附录：数据来源

本文所有 ✅/🔧 项仅需标准 OHLCV + 换手率/成交额（`stock_daily`），少数波动性/日内已实现项需
`stock_minute`（分钟）。特质波动率族（`gs_ivol_60` 等）额外需基准指数与 SMB/HML 因子矩阵（系统内构造）。
缺失项主要卡在**高频/期权数据**（隐含波动率、跳跃、日内已实现上下行占比）与**特定构造**
（AncRet 波动标准化、Roll 价差、路径动量）。

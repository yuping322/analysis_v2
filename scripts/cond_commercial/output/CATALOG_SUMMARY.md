# Commercial Factors Catalog — 健康度盘点

**生成时间**: 2026-07-27 10:19:09
**数据源**: `data_cache/ml_data/factors_all`
**总因子数**: 2356
**总文件数**: 3677 (3677 已扫描)
**时间窗口**: 2017-01-01 ~ 2026-07-21 (3414 个唯一日期)
**本地共有**: 1402 / 商业独有: 954

## 1. 各年份文件分布

| 年份 | 文件数 | schema 列数 |
|---|---|---|
| 2017 | 365 | 35 |
| 2018 | 365 | 35 |
| 2019 | 365 | 36 |
| 2020 | 366 | 37 |
| 2021 | 365 | 37 |
| 2022 | 365 | 37 |
| 2023 | 260 | 37 |
| 2023.bak.1784690612 | 365 | 37 |
| 2024 | 365 | 389 |
| 2025 | 365 | 38 |
| 2026 | 131 | 1006 |

## 2. 因子类别分布

| 类别 | 数量 | 平均 coverage | 平均 NaN ratio |
|---|---|---|---|
| alpha101 | 101 | 0.182 | 0.870 |
| alpha191 | 191 | 0.174 | 0.873 |
| composite | 18 | 0.148 | 0.711 |
| fundamental | 153 | 0.152 | 0.840 |
| market_ohlcv | 5 | 0.218 | 0.791 |
| momentum | 59 | 0.096 | 0.571 |
| other | 1154 | 0.125 | 0.532 |
| technical | 286 | 0.079 | 0.522 |
| valuation | 154 | 0.096 | 0.700 |
| volume_flow | 220 | 0.197 | 0.354 |
| volume_tech | 15 | 0.081 | 0.476 |

## 3. 覆盖度分布

- **高覆盖 (cov≥0.5)**: 34 因子
- **中覆盖 (0.1≤cov<0.5)**: 1093 因子
- **低覆盖 (cov<0.1)**: 1229 因子

## 4. Top 30 高覆盖因子

| 因子 | 类别 | coverage | nan_ratio | first | last |
|---|---|---|---|---|---|
| `altman_z` | fundamental | 0.853 | 0.695 | 2017-01-01 | 2026-07-15 |
| `cash_to_current_liability` | fundamental | 0.801 | 0.703 | 2017-01-01 | 2026-07-15 |
| `moneycap_assets` | other | 0.800 | 0.703 | 2017-01-01 | 2026-07-15 |
| `DELTA_MARGIN` | fundamental | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `ROA2` | fundamental | 0.709 | 0.511 | 2017-01-01 | 2025-12-31 |
| `EQ_OFFSER` | other | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `M_SCORE` | fundamental | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `DELTA_TURN` | other | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `ROA1` | fundamental | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `DELTA_CATURN` | other | 0.709 | 0.509 | 2017-01-01 | 2025-12-31 |
| `DEPI` | other | 0.709 | 0.510 | 2017-01-01 | 2025-12-31 |
| `TATA` | other | 0.641 | 0.651 | 2017-01-01 | 2025-12-31 |
| `AQI` | other | 0.641 | 0.517 | 2017-01-01 | 2025-12-31 |
| `growth` | other | 0.615 | 0.725 | 2017-02-25 | 2026-07-02 |
| `growth_composite_score` | composite | 0.612 | 0.725 | 2017-02-25 | 2026-07-21 |
| `net_asset_growth_rate` | fundamental | 0.609 | 0.697 | 2017-01-01 | 2026-07-15 |
| `yoy_np_q` | fundamental | 0.595 | 0.698 | 2017-01-01 | 2026-07-15 |
| `yoy_or_q` | fundamental | 0.595 | 0.703 | 2017-01-01 | 2026-07-15 |
| `adm_exp_ratio` | other | 0.595 | 0.703 | 2017-01-01 | 2026-07-15 |
| `safexp_operrev` | other | 0.595 | 0.703 | 2017-01-01 | 2026-07-15 |
| `yoy_ocfps_q` | valuation | 0.595 | 0.698 | 2017-01-01 | 2026-07-15 |
| `yoy_orps_q` | valuation | 0.595 | 0.703 | 2017-01-01 | 2026-07-15 |
| `yoy_op_q` | fundamental | 0.595 | 0.698 | 2017-01-01 | 2026-07-15 |
| `market_leverage` | fundamental | 0.594 | 0.710 | 2017-01-01 | 2026-07-15 |
| `yoy_roe` | fundamental | 0.591 | 0.700 | 2017-01-01 | 2026-07-15 |
| `yoy_eps` | fundamental | 0.591 | 0.699 | 2017-01-01 | 2026-07-15 |
| `yoy_tot_equity` | fundamental | 0.590 | 0.701 | 2017-01-01 | 2026-07-15 |
| `yoy_ocfps` | fundamental | 0.590 | 0.701 | 2017-01-01 | 2026-07-15 |
| `yoy_orps` | fundamental | 0.590 | 0.706 | 2017-01-01 | 2026-07-15 |
| `fix_ratio` | other | 0.589 | 0.980 | 2017-01-01 | 2026-07-15 |

## 5. 商业独有 vs 本地共有

本地 FactorCache 注册因子: 1422
- **商业独有 (factors_all 中,本地没有)**: 954
- **本地共有 (同名本地)**: 1402

### 5.1 商业独有 Top 30 (按 coverage)

| 因子 | 类别 | coverage |
|---|---|---|
| `ROA1` | fundamental | 0.709 |
| `DELTA_MARGIN` | fundamental | 0.709 |
| `M_SCORE` | fundamental | 0.709 |
| `ROA2` | fundamental | 0.709 |
| `EQ_OFFSER` | other | 0.709 |
| `DEPI` | other | 0.709 |
| `DELTA_CATURN` | other | 0.709 |
| `DELTA_TURN` | other | 0.709 |
| `TATA` | other | 0.641 |
| `AQI` | other | 0.641 |
| `DELTA_LEVER` | other | 0.428 |
| `DLTA_LIQUID` | other | 0.428 |
| `PBRATIO` | valuation | 0.428 |
| `ACCRUAL` | fundamental | 0.428 |
| `LVGI` | other | 0.403 |
| `export_yoy` | other | 0.349 |
| `import_yoy` | other | 0.349 |
| `F_SCORE` | fundamental | 0.307 |
| `yield_spread_10y_1y` | other | 0.273 |
| `yield_10y` | other | 0.265 |
| `social_financing` | other | 0.265 |
| `yield_1y` | other | 0.265 |
| `amount` | volume_flow | 0.217 |
| `low` | market_ohlcv | 0.217 |
| `high` | market_ohlcv | 0.217 |
| `MAC10` | other | 0.217 |
| `open` | market_ohlcv | 0.217 |
| `volume` | volume_flow | 0.217 |
| `MAC60` | other | 0.217 |
| `MAC5` | other | 0.217 |

## 6. 全部商业独有因子列表

共 954 个,以 alphabet 顺序:

```
ACCA
ACCRUAL
AQI
CCI5
DEGM
DEGM_8y
DELTA_CATURN
DELTA_LEVER
DELTA_MARGIN
DELTA_TURN
DEPI
DLTA_LIQUID
DSRI
EMA120
EQ_OFFSER
F_SCORE
GMI
LVGI
MAC10
MAC120
MAC20
MAC5
MAC60
MFI14
MOM10
MOM120
MOM20
MOM5
MOM60
M_SCORE
OperatingCycle
PBRATIO
PEG
Price1M
Price1Y
Price3M
ROA1
ROA2
ROAEBITTTM
SGAI
SGI
SVMA
TATA
TRIX15
TRIX20
Variance120
Variance20
Variance60
Volume1M
WILLR14
a_arbr
account_receivable_turnover_rate
ad_talib
adx14_talib
alpha101_001
alpha101_002
alpha101_003
alpha101_004
alpha101_005
alpha101_006
alpha101_007
alpha101_008
alpha101_009
alpha101_010
alpha101_011
alpha101_012
alpha101_013
alpha101_014
alpha101_015
alpha101_016
alpha101_017
alpha101_018
alpha101_019
alpha101_020
alpha101_021
alpha101_022
alpha101_023
alpha101_024
alpha101_025
alpha101_026
alpha101_027
alpha101_028
alpha101_029
alpha101_030
alpha101_031
alpha101_032
alpha101_033
alpha101_034
alpha101_035
alpha101_036
alpha101_037
alpha101_038
alpha101_039
alpha101_040
alpha101_041
alpha101_042
alpha101_043
alpha101_044
alpha101_045
alpha101_046
alpha101_047
alpha101_048
alpha101_049
alpha101_050
alpha101_051
alpha101_052
alpha101_053
alpha101_054
alpha101_055
alpha101_056
alpha101_057
alpha101_058
alpha101_059
alpha101_060
alpha101_061
alpha101_062
alpha101_063
alpha101_064
alpha101_065
alpha101_066
alpha101_067
alpha101_068
alpha101_069
alpha101_070
alpha101_071
alpha101_072
alpha101_073
alpha101_074
alpha101_075
alpha101_076
alpha101_077
alpha101_078
alpha101_079
alpha101_080
alpha101_081
alpha101_082
alpha101_083
alpha101_084
alpha101_085
alpha101_086
alpha101_087
alpha101_088
alpha101_089
alpha101_090
alpha101_091
alpha101_092
alpha101_093
alpha101_094
alpha101_095
alpha101_096
alpha101_097
alpha101_098
alpha101_099
alpha101_100
alpha101_101
alpha191_001
alpha191_002
alpha191_003
alpha191_004
alpha191_005
alpha191_006
alpha191_007
alpha191_008
alpha191_009
alpha191_010
alpha191_011
alpha191_012
alpha191_013
alpha191_014
alpha191_015
alpha191_016
alpha191_017
alpha191_018
alpha191_019
alpha191_020
alpha191_021
alpha191_022
alpha191_023
alpha191_024
alpha191_025
alpha191_026
alpha191_027
alpha191_028
alpha191_029
alpha191_030
alpha191_031
alpha191_032
alpha191_033
alpha191_034
alpha191_035
alpha191_036
alpha191_037
alpha191_038
alpha191_039
alpha191_040
alpha191_041
alpha191_042
alpha191_043
alpha191_044
alpha191_045
alpha191_046
alpha191_047
alpha191_048
alpha191_049
alpha191_050
alpha191_051
alpha191_052
alpha191_053
alpha191_054
alpha191_055
alpha191_056
alpha191_057
alpha191_058
alpha191_059
alpha191_060
alpha191_061
alpha191_062
alpha191_063
alpha191_064
alpha191_065
alpha191_066
alpha191_067
alpha191_068
alpha191_069
alpha191_070
alpha191_071
alpha191_072
alpha191_073
alpha191_074
alpha191_075
alpha191_076
alpha191_077
alpha191_078
alpha191_079
alpha191_080
alpha191_081
alpha191_082
alpha191_083
alpha191_084
alpha191_085
alpha191_086
alpha191_087
alpha191_088
alpha191_089
alpha191_090
alpha191_091
alpha191_092
alpha191_093
alpha191_094
alpha191_095
alpha191_096
alpha191_097
alpha191_098
alpha191_099
alpha191_100
alpha191_101
alpha191_102
alpha191_103
alpha191_104
alpha191_105
alpha191_106
alpha191_107
alpha191_108
alpha191_109
alpha191_110
alpha191_111
alpha191_112
alpha191_113
alpha191_114
alpha191_115
alpha191_116
alpha191_117
alpha191_118
alpha191_119
alpha191_120
alpha191_121
alpha191_122
alpha191_123
alpha191_124
alpha191_125
alpha191_126
alpha191_127
alpha191_128
alpha191_129
alpha191_130
alpha191_131
alpha191_132
alpha191_133
alpha191_134
alpha191_135
alpha191_136
alpha191_137
alpha191_138
alpha191_139
alpha191_140
alpha191_141
alpha191_142
alpha191_143
alpha191_144
alpha191_145
alpha191_146
alpha191_147
alpha191_148
alpha191_149
alpha191_150
alpha191_151
alpha191_152
alpha191_153
alpha191_154
alpha191_155
alpha191_156
alpha191_157
alpha191_158
alpha191_159
alpha191_160
alpha191_161
alpha191_162
alpha191_163
alpha191_164
alpha191_165
alpha191_166
alpha191_167
alpha191_168
alpha191_169
alpha191_170
alpha191_171
alpha191_172
alpha191_173
alpha191_174
alpha191_175
alpha191_176
alpha191_177
alpha191_178
alpha191_179
alpha191_180
alpha191_181
alpha191_182
alpha191_183
alpha191_184
alpha191_185
alpha191_186
alpha191_187
alpha191_188
alpha191_189
alpha191_190
alpha191_191
alpha_composite_score
amount
amount_ma_10
amount_ma_20
amount_ma_5
analyst_attention
analyst_rating_change
analyst_rating_score
ar_indicator
arbr
arron_down_25
arron_up_25
atr14
atr14_raw
atr14_talib
atr21_talib
atr6
atr6_raw
atr_norm_14
audit_opinion_score
average_turnover_120d
average_turnover_20d
average_turnover_60d
avg_turnover_120d
avg_turnover_20d
avg_turnover_60d
bbic_x
bbic_y
bear_power_raw
bias10
bias12
bias20
bias24
bias5
bias6
bias60
boll_lower
boll_mid
boll_upper
bond_vol
bond_yield_10y
bond_yield_1y
br_indicator
bull_power_raw
bull_power_x
bull_power_y
cci10
cci15
cci20
cci20_talib
cci88
cci_5
circ_mv
circulating_shares
close
clv
cmf
combined_factor
combined_factor_x
combined_factor_y
computed_rev5
concept_heat
concept_sentiment
cr20
cross_asset_correlation
cross_asset_vol
cube_of_size_x
cube_of_size_y
daily_standard_deviation
davol10
davol20
davol5
defense_score
degm
degm_8y
dist_high_20
dist_low_20
dividend_yield_trailing
downside_risk_x
downside_risk_y
dv_ratio
dv_ttm
dv_ttm_x
dv_ttm_y
ema10
ema12
ema20
ema26
ema5
ema_120
ema_5
emac10
emac12
emac120
emac20
emac26
emac5
emac60
er_20
etf_alpha_score
etf_r2_momentum
etf_trend_r2
etf_vol_rank
etf_vol_trnd_score
export_yoy
free_share
future_return_1d
fx_beta
gold_beta
gs_ivol_60
gs_ivr_60
high
import_yoy
industry_composite_score
industry_news_breadth
industry_news_coverage
industry_news_momentum
industry_rank
industry_sentiment_mean
insider_buy_intensity
insider_sell_intensity
it设备
kdj_d
kdj_j
kdj_k
kurtosis120
kurtosis20
kurtosis60
kurtosis_120
kurtosis_20
kurtosis_60
liquidity_beta
log_ret_1
log_ret_5
low
ma10
ma120
ma20
ma5
ma60
macd_dea
macd_dif
macd_hist
macro_stress_index
mawvad_x
mawvad_y
meta_value
mfi14_talib
mfi_14
mom10_talib
mom_accel
mom_strength
momentum10
momentum_20
momentum_5
momentum_60
momentum_decomposition
momentum_x
momentum_y
moneyflow20
news_burst_intensity
news_heat_rank
news_sentiment_trend
news_volume
non_linear_size_cs
non_linear_size_x
non_linear_size_y
north_flow_ratio
north_momentum
north_net_inflow
north_stock_flow
obv_talib
oil_beta
open
pb
pct_change_1
pct_change_5
pe
pe_ttm
peg_ratio
performance_surprise
pledge_risk_score
plrc12
plrc24
plrc6
plrc_12_x
plrc_12_y
plrc_24_x
plrc_24_y
plrc_6_x
plrc_6_y
price1m
price3m
price_1m_x
price_1m_y
price_3m_x
price_3m_y
ps
ps_ttm
psy_indicator
psy_x
psy_y
pub_date
rank1m
rank_1m_x
rank_1m_y
rate_beta
raw_analyst_forecast_eps_mean
raw_analyst_forecast_num_analysts
relative_strength_x
relative_strength_y
repurchase_intensity
restricted_unlock_impact
rfscore7_pb10
roc10
roc12
roc12_talib
roc20
roc6
roc60
rogers_satchell_vol
rsi14
rsi14_talib
rsi21_talib
rsi6
rsi6_talib
rsi_talib
rsrs_slope
rsrs_z
score
shadow_imbalance
shareholder_count_change
sharpe_ratio_120
sharpe_ratio_20
sharpe_ratio_20_x
sharpe_ratio_20_y
sharpe_ratio_60
shibor_beta
signal_mtf_boll
skewness120
skewness20
skewness60
skewness_120
skewness_20
skewness_60
sma10
sma20
sma5
sma60
smb_composite_score
social_financing
sortino_ratio_120
sortino_ratio_20
sortino_ratio_60
stddev_talib
talib_AD
talib_ADOSC
talib_ADXR_14
talib_ADXR_21
talib_ADX_14
talib_APO
talib_AROONOSC_14
talib_ATR_14
talib_ATR_21
talib_AVGPRICE
talib_BETA_10
talib_BETA_20
talib_BETA_5
talib_CCI_20
talib_CMO_10
talib_CMO_14
talib_CMO_20
talib_CMO_21
talib_CMO_26
talib_CMO_30
talib_CMO_5
talib_CMO_50
talib_CMO_60
talib_CORREL_10
talib_CORREL_20
talib_CORREL_5
talib_DX_14
talib_DX_21
talib_EMA_12
talib_EMA_26
talib_HT_DCPERIOD
talib_HT_DCPHASE
talib_HT_TRENDMODE
talib_LINEARREG_14
talib_LINEARREG_ANGLE_14
talib_LINEARREG_INTERCEPT_14
talib_LINEARREG_SLOPE_14
talib_MAMA
talib_MEDPRICE
talib_MFI_14
talib_MIDPOINT_14
talib_MIDPOINT_20
talib_MIDPOINT_30
talib_MIDPRICE_14
talib_MIDPRICE_20
talib_MIDPRICE_30
talib_MINUS_DI_14
talib_MINUS_DM_14
talib_MINUS_DM_21
talib_MOM_10
talib_NATR_14
talib_NATR_21
talib_OBV
talib_PLUS_DI_14
talib_PLUS_DM_14
talib_PLUS_DM_21
talib_PPO
talib_ROCP_10
talib_ROCP_14
talib_ROCP_20
talib_ROCP_21
talib_ROCP_26
talib_ROCP_30
talib_ROCP_5
talib_ROCP_50
talib_ROCP_60
talib_ROCR100_10
talib_ROCR100_14
talib_ROCR100_20
talib_ROCR100_21
talib_ROCR100_26
talib_ROCR100_30
talib_ROCR100_5
talib_ROCR100_50
talib_ROCR100_60
talib_ROCR_10
talib_ROCR_14
talib_ROCR_20
talib_ROCR_21
talib_ROCR_26
talib_ROCR_30
talib_ROCR_5
talib_ROCR_50
talib_ROCR_60
talib_ROC_12
talib_RSI_14
talib_RSI_21
talib_RSI_6
talib_SMA_10
talib_SMA_20
talib_SMA_5
talib_SMA_60
talib_STDDEV_20
talib_T3_10
talib_T3_14
talib_T3_20
talib_T3_21
talib_T3_26
talib_T3_30
talib_T3_5
talib_T3_50
talib_T3_60
talib_TRANGE
talib_TRIX_10
talib_TRIX_14
talib_TRIX_20
talib_TRIX_21
talib_TRIX_26
talib_TRIX_30
talib_TRIX_5
talib_TRIX_50
talib_TRIX_60
talib_TSF_14
talib_TYPPRICE
talib_VAR_20
talib_WCLPRICE
talib_WILLR_14
talib_aroon_14
talib_bbands_20
talib_bbands_20_mid
talib_beta_10
talib_beta_20
talib_beta_5
talib_correl_10
talib_correl_20
talib_correl_5
talib_ht_phasor
talib_ht_sine
talib_macd
talib_macdext
talib_macdfix
talib_stoch
talib_stochf
talib_stochrsi
theme_resonance_20d
theme_temp_composite
total_mv
total_share
total_shares
trix10
trix5
trix_15
trix_20
tsf_talib
turnover_rate
turnover_volatility
tvma20
tvma6
tvstd20
tvstd6
value_book_to_price
value_composite
value_earnings_yield
value_pb_raw
value_pcf_inv
value_ps_inv
var_95_20_x
var_95_20_y
variance_120
variance_20
variance_60
vdea_x
vdea_y
vdiff_x
vdiff_y
vema10
vema12
vema26
vema5
vmacd_x
vmacd_y
vol10
vol120
vol20
vol240
vol5
vol60
vol_ma120
vol_ma20
vol_ma60
vol_ma_10
vol_ma_20
vol_ma_5
vol_ma_ratio
vol_zscore_20
volatility_120_x
volatility_120_y
volatility_20_x
volatility_20_y
volatility_60_x
volatility_60_y
volume
volume1m
volume_ratio
vpt
vpt12
vpt6
vpt_windowed_10
vpt_windowed_15
vpt_windowed_20
vpt_windowed_25
vpt_windowed_60
vr
vroc12
vroc12_price_rev
vroc6
vroc_6
vstd10
vstd20
vstd6
vstd_10
vstd_20
vstd_6
willr14_talib
willr_14
wvad_x
wvad_y
yield_10y
yield_1y
yield_spread_10y_1y
zscore
zscore_slope
zscore_slope_x
zscore_slope_y
专用机械
中成药
乳制品
互联网
交通运输
仓储物流
传媒
供气供热
元器件
全国地产
公共交通
公用事业
其他商业
其他建材
农业综合
农林牧渔
农用机械
农药化肥
出版业
动量
化学制药
化工原料
化工机械
化纤
区域地产
医疗保健
医药商业
医药生物
半导体
商贸代理
商贸零售
啤酒
园区开发
国防军工
基础化工
塑料
多元金融
季均换手率
家居用品
家用电器
小金属
工程机械
广告包装
建筑工程
建筑材料
建筑装饰
影视音像
房产服务
房地产
批发业
摩托车
文教休闲
新型电力
旅游景点
旅游服务
日用化工
普钢
有色金属
服饰
机场
机床制造
机械基件
机械设备
染料涂料
橡胶
水力发电
水泥
水运
汽车
汽车整车
汽车服务
汽车配件
渔业
港口
火力发电
煤炭
煤炭开采
特种钢
环保
环境保护
玻璃
生物制药
电力设备
电器仪表
电器连锁
电子
电气设备
白酒
百货
石油加工
石油开采
石油石化
矿物制品
社会服务
种植业
红黄酒
纺织
纺织服饰
纺织机械
综合
综合类
美容护理
航空
船舶
装修装饰
计算机
证券
超市连锁
路桥
软件服务
软饮料
轻工制造
轻工机械
运输设备
通信
通信设备
造纸
钢加工
钢铁
铁路
铅锌
铜
铝
银行
非银金融
食品
食品饮料
饲料
黄金
```

## 7. 商业独有高覆盖因子 (cov≥0.3)

Phase B 分析时优先测试这批因子:

共 18 个,清单:

```
DELTA_CATURN
DELTA_MARGIN
DELTA_TURN
DEPI
EQ_OFFSER
M_SCORE
ROA1
ROA2
AQI
TATA
ACCRUAL
DELTA_LEVER
DLTA_LIQUID
PBRATIO
LVGI
export_yoy
import_yoy
F_SCORE
```

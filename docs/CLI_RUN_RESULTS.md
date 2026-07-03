# CLI 命令运行结果记录
## 概述

逐一运行全部 CLI 命令并记录输出、问题与修复。

> 运行日期：2026-07-03
> 环境变量：`ANALYSIS_DEFAULT_DATA_SOURCE=storage`（规避 session 数据源 OOM）

---
## 1. 股票池成分股

### 命令
```bash
analysis-v2 pool HS300 --date 2025-12-31
```

### 结果

2026-07-03 10:37:44 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 pool HS300 --date 2025-12-31
2026-07-03 10:37:44 [INFO ] analysis_v2.cli: run_id=pool_HS300_20260703_103744_1e6c0b domain=pool command=HS300 log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/pool/pool_HS300_20260703_103744_1e6c0b
2026-07-03 10:37:44 [INFO ] analysis_v2.core.symbols: Pool 'HS300': 300 symbols
2026-07-03 10:37:44 [INFO ] analysis_v2.cli_commands.pool: Pool 'HS300' on 2025-12-31: 300 symbols
000001.SZ
000002.SZ
000063.SZ
000100.SZ
000157.SZ
000166.SZ
000301.SZ
000333.SZ
000338.SZ
000408.SZ
000425.SZ
000538.SZ
000568.SZ
000596.SZ
000617.SZ
000625.SZ
000630.SZ
000651.SZ
000661.SZ
000708.SZ
000725.SZ
000768.SZ
000776.SZ
000786.SZ
000792.SZ
000807.SZ
000858.SZ
000876.SZ
000895.SZ
000938.SZ
000963.SZ
000975.SZ
000977.SZ
000983.SZ
000999.SZ
001391.SZ
001965.SZ
001979.SZ
002001.SZ
002027.SZ
002028.SZ
002049.SZ
002050.SZ
002074.SZ
002142.SZ
002179.SZ
002230.SZ
002236.SZ
002241.SZ
002252.SZ
002304.SZ
002311.SZ
002352.SZ
002371.SZ
002384.SZ
002415.SZ
002422.SZ
002459.SZ
002460.SZ
002463.SZ
002466.SZ
002475.SZ
002493.SZ
002594.SZ
002600.SZ
002601.SZ
002625.SZ
002648.SZ
002709.SZ
002714.SZ
002736.SZ
002916.SZ
002920.SZ
002938.SZ
003816.SZ
300014.SZ
300015.SZ
300033.SZ
300059.SZ
300122.SZ
300124.SZ
300251.SZ
300274.SZ
300308.SZ
300316.SZ
300347.SZ
300394.SZ
300408.SZ
300413.SZ
300418.SZ
300433.SZ
300442.SZ
300476.SZ
300498.SZ
300502.SZ
300628.SZ
300661.SZ
300750.SZ
300759.SZ
300760.SZ
300782.SZ
300803.SZ
300832.SZ
300866.SZ
300896.SZ
300979.SZ
300999.SZ
301236.SZ
301269.SZ
302132.SZ
600000.SH
600009.SH
600010.SH
600011.SH
600015.SH
600016.SH
600018.SH
600019.SH
600023.SH
600025.SH
600026.SH
600027.SH
600028.SH
600029.SH
600030.SH
600031.SH
600036.SH
600039.SH
600048.SH
600050.SH
600061.SH
600066.SH
600085.SH
600089.SH
600104.SH
600111.SH
600115.SH
600150.SH
600160.SH
600161.SH
600176.SH
600183.SH
600188.SH
600196.SH
600219.SH
600233.SH
600276.SH
600309.SH
600346.SH
600362.SH
600372.SH
600377.SH
600406.SH
600415.SH
600426.SH
600436.SH
600438.SH
600460.SH
600482.SH
600489.SH
600515.SH
600519.SH
600522.SH
600547.SH
600570.SH
600584.SH
600585.SH
600588.SH
600600.SH
600660.SH
600674.SH
600690.SH
600741.SH
600760.SH
600795.SH
600803.SH
600809.SH
600845.SH
600875.SH
600886.SH
600887.SH
600893.SH
600900.SH
600905.SH
600918.SH
600919.SH
600926.SH
600930.SH
600938.SH
600941.SH
600958.SH
600989.SH
600999.SH
601006.SH
601009.SH
601012.SH
601018.SH
601021.SH
601058.SH
601059.SH
601066.SH
601077.SH
601088.SH
601100.SH
601111.SH
601117.SH
601127.SH
601136.SH
601138.SH
601166.SH
601169.SH
601186.SH
601211.SH
601225.SH
601229.SH
601236.SH
601238.SH
601288.SH
601298.SH
601318.SH
601319.SH
601328.SH
601336.SH
601360.SH
601377.SH
601390.SH
601398.SH
601456.SH
601600.SH
601601.SH
601607.SH
601618.SH
601628.SH
601633.SH
601658.SH
601668.SH
601669.SH
601688.SH
601689.SH
601698.SH
601728.SH
601766.SH
601788.SH
601800.SH
601808.SH
601816.SH
601818.SH
601825.SH
601838.SH
601857.SH
601868.SH
601872.SH
601877.SH
601878.SH
601881.SH
601888.SH
601898.SH
601899.SH
601901.SH
601916.SH
601919.SH
601939.SH
601985.SH
601988.SH
601995.SH
601998.SH
603019.SH
603195.SH
603259.SH
603260.SH
603288.SH
603296.SH
603369.SH
603392.SH
603501.SH
603799.SH
603893.SH
603986.SH
603993.SH
605117.SH
605499.SH
688008.SH
688009.SH
688012.SH
688036.SH
688041.SH
688047.SH
688082.SH
688111.SH
688126.SH
688169.SH
688187.SH
688223.SH
688256.SH
688271.SH
688303.SH
688396.SH
688472.SH
688506.SH
688981.SH


---

## 2. 列出全部信号

### 命令
```bash
analysis-v2 signal list
```

### 结果

2026-07-03 10:37:50 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 signal list
2026-07-03 10:37:50 [INFO ] analysis_v2.cli: run_id=signal_list_20260703_103750_393301 domain=signal command=list log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/signal/signal_list_20260703_103750_393301

Available signals (175):
name                              type             timeframe  description                                                                           
--------------------------------  ---------------  ---------  --------------------------------------------------------------------------------------
above_ma_ratio                    market_breadth   daily      均线上方股票占比                                                                      
acc_dist                          volume_flow      daily      累积/派发信号                                                                         
adl_divergence                    market_breadth   daily      ADL与指数背离信号                                                                     
adx_trend                         trend            daily      ADX趋势信号                                                                           
analyst_cover_init                news             daily      首次获得研报覆盖信号                                                                  
analyst_downgrade                 news             daily      研报评级下调信号                                                                      
analyst_upgrade                   news             daily      研报评级上调信号                                                                      
analyst_upgrade_cluster           fundamental      daily      分析师评级上调集群信号                                                                
announcement_burst                news             daily      公告数量异常信号: 单日公告数 > 20日均量 × threshold                                  
aroon_signal                      trend            daily      Aroon信号                                                                             
audit_opinion_warning             fundamental      daily      审计意见非标警告信号                                                                  
below_net_ratio                   sentiment        daily      破净股占比                                                                            
beta_hedge                        hedging          daily      Beta对冲信号                                                                          
bias_extreme                      extreme          daily      BIAS极值信号                                                                          
block_deal                        smart_money      daily      大宗交易信号                                                                          
boll_breakout                     breakthrough     daily      布林带突破信号                                                                        
breadth_thrust                    market_breadth   daily      市场宽度推力信号                                                                      
breakout                          breakthrough     daily      价格突破信号                                                                          
bullish_candle                    pattern          daily      阳线信号（收盘价大于开盘价）                                                          
cci_signal                        extreme          daily      CCI顺势指标信号                                                                       
cf_quality                        fundamental      daily      现金流质量信号                                                                        
chaikin_mf                        volume_flow      daily      Chaikin Money Flow信号                                                                
concept_rotation                  cross_sectional  daily      概念板块轮动信号                                                                      
corp_action                       event            daily      公司行为信号（ST/改名）                                                               
crowding_ratio                    sentiment        daily      市场拥挤度指标                                                                        
dark_cloud_cover                  candlestick      daily      乌云盖顶（顶部反转）                                                                  
death_cross                       cross            daily      死叉信号（短期均线下穿长期均线）                                                      
dividend_ex                       event            daily      除权除息信号                                                                          
dividend_plan_high_ratio          event            daily      高分红预案信号                                                                        
dmi_cross                         trend            daily      DMI交叉信号                                                                           
doji                              candlestick      daily      十字星形态                                                                            
donchian                          trend            daily      Donchian通道信号                                                                      
dragon_tiger                      smart_money      daily      龙虎榜信号                                                                            
dragon_tiger_alpha                cross_sectional  daily      龙虎榜 Alpha 截面因子 — 基于 net_amount 排序                                         
dragon_tiger_sentiment            sentiment_cycle  daily      S4 龙虎榜情绪 — 涨停相关净买入                                                       
earnings_drift                    event            daily      财报日历效应信号                                                                      
earnings_surprise                 fundamental      daily      盈利惊喜信号                                                                          
ema_cross                         cross            daily      EMA交叉信号                                                                           
engulfing                         candlestick      daily      吞没形态                                                                              
ensemble                          composite        daily      集成信号                                                                              
equity_pledge                     event            daily      股权质押风险信号                                                                      
evening_star                      candlestick      daily      暮星形态                                                                              
expiration                        calendar         daily      期权到期日信号                                                                        
factor_score                      composite        daily      因子打分信号                                                                          
fear_index                        volatility       daily      恐慌指数信号                                                                          
fed_model                         sentiment        daily      FED模型股债性价比                                                                     
fibonacci                         sr               daily      斐波那契回调信号                                                                      
fin_health                        fundamental      daily      财务健康(Altman Z-score)信号                                                          
gap_down                          pattern          daily      向下跳空（今日最高价小于昨日最低价）                                                  
gap_up                            pattern          daily      向上跳空（今日最低价大于昨日最高价）                                                  
gisi                              sentiment        daily      GSISI投资者情绪指数                                                                   
golden_cross                      cross            daily      金叉信号（短期均线上穿长期均线）                                                      
graham_index                      sentiment        daily      格雷厄姆指数                                                                          
hammer                            candlestick      daily      锤头线（底部反转）                                                                    
hanging_man                       candlestick      daily      吊颈线（顶部反转）                                                                    
harami                            candlestick      daily      孕线形态                                                                              
head_shoulders_bottom             pattern          daily      头肩底形态反转信号                                                                    
head_shoulders_top                pattern          daily      头肩顶形态反转信号                                                                    
hot_stock_entry                   news             daily      进入热度榜 TopN 信号                                                                  
hot_stock_exit                    news             daily      退出热度榜 TopN 信号                                                                  
ichimoku                          trend            daily      Ichimoku云图信号                                                                      
ind_momentum                      cross_sectional  daily      行业动量信号                                                                          
industry_new_high_low             market_breadth   daily      行业新高新低统计信号                                                                  
insider_cluster_buy               news             daily      内部人集中增持信号: N日内多名内部人增持                                               
insider_large_sell                news             daily      内部人大额减持信号                                                                    
insider_trade                     smart_money      daily      股东增减持信号                                                                        
inst_flow                         cross_sectional  daily      机构调研信号                                                                          
inst_holding                      smart_money      daily      机构持仓信号                                                                          
intraday_breakout                 intraday         intraday   Donchian + ATR breakout signal (唐奇安通道+ATR突破信号)                               
intraday_liquidity                intraday         intraday   Amihud illiquidity change with price confirmation (Amihud非流动性突变+价格确认信号)   
intraday_momentum                 intraday         intraday   Intraday rate-of-change momentum signal (日内ROC动量信号)                             
intraday_mtf                      intraday         intraday   Multi-frequency RSI confirmation signal (多频RSI共振信号)                             
intraday_opening_gap              intraday         intraday   Opening gap + non-fill confirmation signal (开盘缺口+未回补确认信号)                  
intraday_pullback                 intraday         intraday   Pullback after strong rise signal (强势拉升后回调信号)                                
intraday_time_pattern             intraday         intraday   A-share session time effects signal (A股交易时段效应信号)                             
intraday_volume_spike             intraday         intraday   Volume spike detection with price direction confirmation (成交量突增+价格方向确认信号)
inverted_hammer                   candlestick      daily      倒锤头（底部反转）                                                                    
island_reversal                   pattern          daily      岛形反转信号                                                                          
kdj_signal                        extreme          daily      KDJ超买超卖信号                                                                       
limit_signals                     cross_sectional  daily      涨跌停信号                                                                            
ma_cross                          cross            daily      均线交叉信号                                                                          
macd_cross                        cross            daily      MACD交叉信号                                                                          
macd_divergence                   divergence       daily      MACD背离信号                                                                          
major_contract                    news             daily      重大合同公告信号: 合同金额 > 营收 × threshold                                        
management_holdings_change        event            daily      管理层增持集群信号                                                                    
margin_flow                       smart_money      daily      融资融券信号                                                                          
market_anomaly                    event            daily      市场异动信号                                                                          
market_event_density              timing           daily      基于 W 底形态事件密度的市场择时信号                                                   
mcclellan                         market_breadth   daily      McClellan振荡器                                                                       
mfi_extreme                       volume_flow      daily      MFI超买超卖信号                                                                       
minute_bollinger_breakout         intraday         minute     Bollinger Band breakout on 5-min bars (5分钟级别布林带突破信号)                       
minute_ma_cross                   intraday         minute     MA Cross on 5-min bars (5分钟级别均线交叉信号)                                        
minute_macd                       intraday         minute     MACD on 5-min bars (5分钟级别MACD信号)                                                
minute_rsi                        intraday         minute     RSI on 5-min bars (5分钟级别RSI信号)                                                  
minute_volume_breakout            intraday         minute     Volume breakout on 5-min bars (5分钟级别成交量突破信号)                               
month_effect                      calendar         daily      月历效应信号                                                                          
morning_star                      candlestick      daily      晨星形态                                                                              
mtf_boll                          multi_tf         daily      多时间周期布林带信号                                                                  
mtf_ma_cross                      multi_tf         daily      多时间周期均线交叉信号                                                                
mtf_macd                          multi_tf         daily      多时间周期MACD信号                                                                    
mtf_rsi                           multi_tf         daily      多时间周期RSI信号                                                                     
multi_confirm                     composite        daily      多信号确认信号                                                                        
new_high_low                      breakthrough     daily      创N日新高/新低信号                                                                    
new_high_ratio                    sentiment        daily      创新高股票占比                                                                        
news_burst                        news             daily      新闻量爆发信号: 当日量 > 20日均量 × threshold                                        
news_drought                      news             daily      新闻真空信号: 连续 N 日无相关新闻                                                     
nhl_ratio                         market_breadth   daily      创新高新低比率                                                                        
north_flow                        cross_sectional  daily      北向资金总体流向信号                                                                  
north_stock                       smart_money      daily      北向资金个股信号                                                                      
obv_divergence                    volume_flow      daily      OBV背离信号                                                                           
pairs_coint                       hedging          daily      配对协整信号                                                                          
pb_percentile                     fundamental      daily      PB百分位信号                                                                          
pe_percentile                     fundamental      daily      PE百分位信号                                                                          
peg_signal                        fundamental      daily      PEG估值信号                                                                           
performance_express_surprise      event            daily      业绩快报超预期信号                                                                    
performance_forecast_surprise     fundamental      daily      业绩预告超预期信号                                                                    
performance_warning               news             daily      业绩预告信号: 预增/预减/预亏                                                          
piercing_line                     candlestick      daily      刺透形态（底部反转）                                                                  
pivot_points                      sr               daily      枢轴点支撑阻力信号                                                                    
policy_benefit                    news             daily      政策利好信号                                                                          
policy_risk                       news             daily      政策风险信号                                                                          
pre_holiday                       calendar         daily      节前效应信号                                                                          
premium_timing                    sentiment_cycle  daily      S1 溢价率择时信号 — 涨停家数阈值                                                     
ratio_spread                      hedging          daily      比率价差信号                                                                          
realtime_news_spike               news             daily      盘中实时新闻突增信号                                                                  
regime_cond                       composite        daily      市场状态条件信号                                                                      
regime_trend                      regime           daily      趋势状态（趋势市/震荡市）                                                             
regime_volatility                 regime           daily      波动率状态（高波动/低波动）                                                           
relative_vol                      volatility       daily      相对波动率信号                                                                        
resistance_break                  sr               daily      阻力位突破信号                                                                        
restricted_unlock                 event            daily      限售解禁信号                                                                          
revenue_composition_change        fundamental      daily      收入构成突变信号                                                                      
risk_budget                       composite        daily      风险预算信号                                                                          
roe_signal                        fundamental      daily      ROE极端值信号                                                                         
round_number                      sr               daily      整数关口支撑阻力信号                                                                  
rsi_divergence                    divergence       daily      RSI背离信号                                                                           
rsi_signal                        extreme          daily      RSI超买超卖信号                                                                       
rsrs                              timing           daily      RSRS阻力支撑相对强度择时信号                                                          
rsrs_index                        timing           daily      RSRS指数择时信号                                                                      
sar_reversal                      trend            daily      SAR反转信号                                                                           
seal_quality                      sentiment_cycle  daily      S2 封板质量截面信号 — change_pct代理                                                 
seasonal                          calendar         daily      季节效应信号                                                                          
sector_hedge                      hedging          daily      行业对冲信号                                                                          
sector_relative                   cross_sectional  daily      行业相对强度信号                                                                      
sentiment_crash                   news             daily      负向情感暴跌: 情感z-score < -2                                                        
sentiment_cycle_regime            regime           daily      情绪周期状态 — 基于涨停家数+溢价率双维度                                             
sentiment_reversal                news             daily      情感反转信号: 5日均值与20日均值方向相反                                               
sentiment_surge                   news             daily      正向情感突增: 情感z-score > 2                                                         
share_repurchase                  event            daily      股票回购信号                                                                          
shareholder_concentration_change  event            daily      股东集中度突变信号                                                                    
shooting_star                     candlestick      daily      射击之星（顶部反转）                                                                  
spread_mr                         hedging          daily      价差均值回复信号                                                                      
super_trend                       trend            daily      SuperTrend信号                                                                        
support_bounce                    sr               daily      支撑位反弹信号                                                                        
tail_risk                         volatility       daily      尾部风险反转信号                                                                      
three_falling_candles             pattern          daily      三连阴形态（连续3日收阴）                                                             
three_rising_candles              pattern          daily      三连阳形态（连续3日收阳）                                                             
three_wb                          candlestick      daily      三白兵/三黑鸦形态                                                                     
triangle_breakout                 pattern          daily      收敛三角形突破信号                                                                    
trin_arms                         market_breadth   daily      TRIN阿姆斯指标                                                                        
trix_signal                       trend            daily      TRIX信号                                                                              
turnover_burst                    volume_flow      daily      换手率异动信号                                                                        
vmacd_cross                       cross            daily      VMACD交叉信号                                                                         
vol_breakout                      volatility       daily      波动率突破信号                                                                        
vol_regime                        volatility       daily      波动率制度信号                                                                        
vol_term                          volatility       daily      波动率期限结构信号                                                                    
volume_breakout                   breakthrough     daily      成交量突破信号（放量/缩量）                                                           
volume_climax                     volume_flow      daily      成交量高潮信号                                                                        
volume_profile                    intraday         intraday   Volume profile POC shift signal (成交量分布POC偏移信号)                               
volume_ratio                      volume_flow      daily      成交量比率信号                                                                        
vpt_signal                        volume_flow      daily      量价趋势信号                                                                          
vwap                              intraday         intraday   VWAP + deviation bands signal (VWAP结合偏离通道信号)                                  
w_pattern                         pattern          daily      W底形态检测信号（横盘→一浪反弹→二浪回踩→突破）                                     
weekday_effect                    calendar         daily      周历效应信号                                                                          
wr_signal                         extreme          daily      威廉指标超买超卖信号                                                                  


---

## 3. 数据源和方法

### 命令
```bash
analysis-v2 data meta
```

### 结果

2026-07-03 10:37:57 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 data meta
2026-07-03 10:37:57 [INFO ] analysis_v2.cli: run_id=data_meta_20260703_103757_07d86f domain=data command=meta log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/data/data_meta_20260703_103757_07d86f
2026-07-03 10:37:57 [WARNING] analysis_v2.data.joinquant_adapter: JoinQuant 本地模式需要账号密码。请设置环境变量 ANALYSIS_JOINQUANT_USERNAME 和 ANALYSIS_JOINQUANT_PASSWORD
2026-07-03 10:37:57 [WARNING] analysis_v2.data.joinquant_adapter: JoinQuant 不可用。请安装 jqdatasdk: pip install jqdatasdk 或在聚宽平台运行。
2026-07-03 10:37:58 [ERROR] analysis_v2.data.thsquant_adapter: THSQuant executor error: node:internal/modules/cjs/loader:1408
  throw err;
  ^

Error: Cannot find module '/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/data/thsquant-api-executor.js'
    at Function._resolveFilename (node:internal/modules/cjs/loader:1405:15)
    at defaultResolveImpl (node:internal/modules/cjs/loader:1061:19)
    at resolveForCJSWithHooks (node:internal/modules/cjs/loader:1066:22)
    at Function._load (node:internal/modules/cjs/loader:1215:37)
    at TracingChannel.traceSync (node:diagnostics_channel:322:14)
    at wrapModuleLoad (node:internal/modules/cjs/loader:235:24)
    at Function.executeUserEntryPoint [as runMain] (node:internal/modules/run_main:151:5)
    at node:internal/main/run_main_module:33:47 {
  code: 'MODULE_NOT_FOUND',
  requireStack: []
}

Node.js v23.11.0

2026-07-03 10:37:58 [WARNING] analysis_v2.data.thsquant_adapter: THSQuant session is not available. Please login first.

Available data adapters (13):
  - AKShareDataSource
  - BaoStockDataSource
  - BigQuantDataSource
  - EFinanceDataSource
  - EastMoneyDataSource
  - JoinQuantDataSource
  - LixingerDataSource
  - MockDataSource
  - MootdxDataSource
  - RiceQuantDataSource
  - THSQuantDataSource
  - TickFlowDataSource
  - TushareDataSource


AKShareDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 109 more

BaoStockDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

BigQuantDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

EFinanceDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

EastMoneyDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 109 more

JoinQuantDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

LixingerDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 233 more

MockDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

MootdxDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 110 more

RiceQuantDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

THSQuantDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_backtest_detail
  - get_backtest_info
  - get_backtest_log
  - get_backtest_performance
  - get_backtest_report
  ... and 117 more

TickFlowDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 108 more

TushareDataSource:
  - get_adj_factor
  - get_ah_premium
  - get_analyst_forecast
  - get_analyst_report
  - get_audit_opinion
  - get_balance_detailed
  - get_below_net_asset_stat
  - get_block_deal
  - get_block_deal_summary
  - get_bond_yield
  ... and 114 more


---

## 4. 因子去重（IC 相关性聚类）

### 命令
```bash
analysis-v2 research dedup --threshold 0.7 --json
```

### 结果

2026-07-03 10:38:07 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research dedup --threshold 0.7 --json
2026-07-03 10:38:07 [INFO ] analysis_v2.cli: run_id=research_dedup_20260703_103807_9e37b1 domain=research command=dedup log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_dedup_20260703_103807_9e37b1
2026-07-03 10:38:07 [INFO ] analysis_v2.mining.champion_registry: Loaded 10 champions from registry
{
  "kept": [
    "champion_gen_1",
    "champion_gen_4",
    "champion_gen_7"
  ],
  "removed": [
    {
      "name": "champion_gen_2",
      "correlated_with": "champion_gen_1",
      "correlation": 0.782
    },
    {
      "name": "champion_gen_3",
      "correlated_with": "champion_gen_1",
      "correlation": 0.7401
    },
    {
      "name": "champion_gen_5",
      "correlated_with": "champion_gen_4",
      "correlation": 0.7904
    },
    {
      "name": "champion_gen_6",
      "correlated_with": "champion_gen_4",
      "correlation": 0.7425
    },
    {
      "name": "champion_gen_8",
      "correlated_with": "champion_gen_7",
      "correlation": 0.9772
    },
    {
      "name": "champion_gen_9",
      "correlated_with": "champion_gen_7",
      "correlation": 0.9701
    },
    {
      "name": "champion_gen_10",
      "correlated_with": "champion_gen_7",
      "correlation": 0.9162
    }
  ]
}


---

## 5. 单因子 Tear Sheet

### 命令
```bash
analysis-v2 research tear-sheet \
    --factor champion_gen_1 \
    --start 2024-01-01 \
    --end 2025-12-31
```

### 结果

2026-07-03 10:38:15 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research tear-sheet --factor champion_gen_1 --start 2024-01-01 --end 2025-12-31
2026-07-03 10:38:15 [INFO ] analysis_v2.cli: run_id=research_tear-sheet_20260703_103815_65c550 domain=research command=tear-sheet log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_tear-sheet_20260703_103815_65c550
Tear sheet generated: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/reports/champion_gen_1_tear_sheet.md
# champion_gen_1

**Generated at:** 2026-07-03 10:38:15

## Performance Summary

| Metric | Value |
| ------ | ----- |

## Key Metrics

- **IC Mean:** 0.0000
- **IC IR:** 0.0000
- **Sharpe Ratio:** 0.0000

## Interpretation

- The factor shows a **negative IC**, consider inverting the signal.
- Low IC IR suggests the predictive signal is **noisy**.

---

## 6. 批量评估因子表达式

### 命令
```bash
analysis-v2 research mine-eval \
    --factor-file /tmp/test_factors.exp \
    --start 2024-01-01 \
    --end 2025-12-31 \
    --max-factors 5 \
    --syms 100
```

### 结果

2026-07-03 10:38:43 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research mine-eval --factor-file /tmp/test_factors.exp --start 2024-01-01 --end 2025-12-31 --max-factors 5 --syms 100
2026-07-03 10:38:43 [INFO ] analysis_v2.cli: run_id=research_mine-eval_20260703_103843_eccd2c domain=research command=mine-eval log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_mine-eval_20260703_103843_eccd2c

=================================================================
  Mine Eval: test_factors.exp
  Period: 2024-01-01 → 2025-12-31  |  Factors: 5
  Output: data_cache/temp/mine_eval
  Backtest: False
=================================================================

  Building factor panel... Panel: (47276, 6), 100 syms, 485 dates

─────────────────────────────────────────────────────────────────
  #   Factor                          IC_mean   IC_IR   IC+% Status  
─────────────────────────────────────────────────────────────────
  [1/5] ts_sum(close, 5) / ts_mean(close, 2... 2026-07-03 10:38:44 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_1' on universe=csi500
2026-07-03 10:38:44 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:38:45 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:38:45 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0161 IR=-0.132 47%
  [2/5] ts_mean(volume, 5) / ts_mean(volume... 2026-07-03 10:38:45 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_2' on universe=csi500
2026-07-03 10:38:46 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:38:47 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:38:47 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0085 IR=-0.063 49%
  [3/5] (high - low) / close... 2026-07-03 10:38:47 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_3' on universe=csi500
2026-07-03 10:38:47 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:38:48 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:38:48 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0663 IR=-0.332 33%
  [4/5] (high + low + close) / 3... 2026-07-03 10:38:48 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_4' on universe=csi500
2026-07-03 10:38:48 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:38:49 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:38:49 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0252 IR=-0.133 45%
  [5/5] ts_mean(close, 10) / ts_mean(close,... 2026-07-03 10:38:49 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_5' on universe=csi500
2026-07-03 10:38:49 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:38:50 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:38:50 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0059 IR=-0.048 49%
─────────────────────────────────────────────────────────────────


=================================================================
  Summary | 2024-01-01 → 2025-12-31
=================================================================
  #   Expression                           IC_mean   IC_IR   Score Grade
  -----------------------------------------------------------------
  1   ts_sum(close, 5) / ts_mean(close,    -0.0161 -0.1318    51.3 B-     ok
  2   ts_mean(volume, 5) / ts_mean(volu    -0.0085 -0.0627    34.6 C      ok
  3   (high - low) / close                 -0.0663 -0.3319    59.1 B-     ok
  4   (high + low + close) / 3             -0.0252 -0.1327    49.7 C+     ok
  5   ts_mean(close, 10) / ts_mean(clos    -0.0059 -0.0485    40.3 C+     ok

  Results saved to:
    - /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/mine_eval/research_mine-eval_20260703_103843_eccd2c/ic_results.json
    - /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/mine_eval/research_mine-eval_20260703_103843_eccd2c/evaluation_results.json


### 加 --backtest 的分档收益

```bash
analysis-v2 research mine-eval \
    --factor-file /tmp/test_factors.exp \
    --start 2024-01-01 \
    --end 2025-12-31 \
    --max-factors 5 \
    --syms 100 \
    --backtest
```

### 结果

2026-07-03 10:39:02 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research mine-eval --factor-file /tmp/test_factors.exp --start 2024-01-01 --end 2025-12-31 --max-factors 5 --syms 100 --backtest
2026-07-03 10:39:02 [INFO ] analysis_v2.cli: run_id=research_mine-eval_20260703_103902_1eb3b2 domain=research command=mine-eval log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_mine-eval_20260703_103902_1eb3b2

=================================================================
  Mine Eval: test_factors.exp
  Period: 2024-01-01 → 2025-12-31  |  Factors: 5
  Output: data_cache/temp/mine_eval
  Backtest: True
=================================================================

  Building factor panel... Panel: (47276, 6), 100 syms, 485 dates

─────────────────────────────────────────────────────────────────
  #   Factor                          IC_mean   IC_IR   IC+% Status  
─────────────────────────────────────────────────────────────────
  [1/5] ts_sum(close, 5) / ts_mean(close, 2... 2026-07-03 10:39:03 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_1' on universe=csi500
2026-07-03 10:39:03 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:39:03 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:39:03 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0161 IR=-0.132 47%
  [2/5] ts_mean(volume, 5) / ts_mean(volume... 2026-07-03 10:39:04 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_2' on universe=csi500
2026-07-03 10:39:04 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:39:05 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:39:05 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0085 IR=-0.063 49%
  [3/5] (high - low) / close... 2026-07-03 10:39:05 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_3' on universe=csi500
2026-07-03 10:39:05 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:39:06 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:39:06 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0663 IR=-0.332 33%
  [4/5] (high + low + close) / 3... 2026-07-03 10:39:06 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_4' on universe=csi500
2026-07-03 10:39:06 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:39:07 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:39:07 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0252 IR=-0.133 45%
  [5/5] ts_mean(close, 10) / ts_mean(close,... 2026-07-03 10:39:07 [INFO ] analysis_v2.evaluation.reporting.unified: Evaluating factor 'expr_5' on universe=csi500
2026-07-03 10:39:07 [INFO ] analysis_v2.evaluation.reporting.unified: Step 2: Running 1 gates uniformly...
2026-07-03 10:39:08 [INFO ] analysis_v2.evaluation.reporting.unified: Step 5: Consolidating results...
2026-07-03 10:39:08 [INFO ] analysis_v2.evaluation.reporting.unified: Step 6: Generating report...
IC=-0.0059 IR=-0.048 49%
─────────────────────────────────────────────────────────────────


─────────────────────────────────────────────────────────────────
  #   Factor                        Ret    Ann Sharpe     MDD Status  
─────────────────────────────────────────────────────────────────
  [1/5] ts_sum(close, 5) / ts_mean(close, 2... Ret=-1.81%  Ann=-0.95%  Sharpe=-0.60  MDD=-30.90%
  [2/5] ts_mean(volume, 5) / ts_mean(volume... Ret= 5.17%  Ann= 2.65%  Sharpe=-0.02  MDD=-21.71%
  [3/5] (high - low) / close... Ret=-8.38%  Ann=-4.44%  Sharpe=-0.84  MDD=-36.28%
  [4/5] (high + low + close) / 3... Ret= 2.93%  Ann= 1.51%  Sharpe=-0.20  MDD=-36.18%
  [5/5] ts_mean(close, 10) / ts_mean(close,... Ret= 1.29%  Ann= 0.67%  Sharpe=-0.34  MDD=-39.36%
─────────────────────────────────────────────────────────────────


=================================================================
  Summary | 2024-01-01 → 2025-12-31
=================================================================
  #   Expression                           IC_mean   IC_IR   Score Grade
  -----------------------------------------------------------------
  1   ts_sum(close, 5) / ts_mean(close,    -0.0161 -0.1318    51.3 B-     ok
  2   ts_mean(volume, 5) / ts_mean(volu    -0.0085 -0.0627    34.6 C      ok
  3   (high - low) / close                 -0.0663 -0.3319    59.1 B-     ok
  4   (high + low + close) / 3             -0.0252 -0.1327    49.7 C+     ok
  5   ts_mean(close, 10) / ts_mean(clos    -0.0059 -0.0485    40.3 C+     ok

─────────────────────────────────────────────────────────────────
  Backtest Results:
  #   Expression                             Ret    Ann Sharpe     MDD
  -------------------------------------------------------------------
  1   ts_sum(close, 5) / ts_mean(close,   -1.81% -0.95%  -0.60 -30.90%
  2   ts_mean(volume, 5) / ts_mean(volu   +5.17% +2.65%  -0.02 -21.71%
  3   (high - low) / close                -8.38% -4.44%  -0.84 -36.28%
  4   (high + low + close) / 3            +2.93% +1.51%  -0.20 -36.18%
  5   ts_mean(close, 10) / ts_mean(clos   +1.29% +0.67%  -0.34 -39.36%

  Results saved to:
    - /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/mine_eval/research_mine-eval_20260703_103902_1eb3b2/ic_results.json
    - /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/mine_eval/research_mine-eval_20260703_103902_1eb3b2/evaluation_results.json
    - /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/mine_eval/research_mine-eval_20260703_103902_1eb3b2/backtest_results.json


---

## 7. 市场评估（全维度显著性检验 + 框架验证）

### 命令
```bash
analysis-v2 market-assessment
```

### 结果

2026-07-03 10:39:22 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 market-assessment
2026-07-03 10:39:22 [INFO ] analysis_v2.cli: run_id=market-assessment_market-assessment_20260703_103922_bafa4f domain=market-assessment command=market-assessment log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/market-assessment/market-assessment_market-assessment_20260703_103922_bafa4f
2026-07-03 10:39:22 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_significance: alpha: 2837 days cleaned from 2837 (removed 0 bad days)
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: merged: 40 days (20260428 → 20260626)
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: Dimension Framework Validation
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 
1. PCA 对比 — 13维 vs 8维 vs 4维
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   13 维(全)           有效=5  PC1=41.9%  PC2=26.4%  cum90=91.1%
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   8 维(推荐)           有效=4  PC1=50.0%  PC2=29.0%  cum90=91.0%
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   4 维(核心)           有效=3  PC1=73.4%  PC2=12.5%  cum90=94.4%
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 
2. 正交性 — 新维度 vs 核心4维
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   现金流质量(CashFlow)               max|r|=0.160  高度正交
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   运营效率(Efficiency)              max|r|=0.342  中度相关
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   杠杆风险(Leverage)                max|r|=0.366  中度相关
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   会计质量(Accounting)              max|r|=0.406  中度相关
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   流动性偿债(Liquidity)              max|r|=0.407  中度相关
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   分析师预期(Analyst)                max|r|=0.472  中度相关
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   成长性(Growth)                   max|r|=0.561  高度冗余
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   技术摆动(Oscillator)              max|r|=0.856  高度冗余
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   交易活跃(Activity)                max|r|=0.889  高度冗余
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 
3. 市况分层 — 8维在不同市况下的有效维度
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   SIDEWAYS          5天  PC1=71.4%  有效=2
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   STRONG_BEAR       24天  PC1=49.4%  有效=4
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   STRONG_BULL       7天  PC1=43.4%  有效=3
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 
4. 滚动 PCA 稳定性 (20d滑动)
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   PC1: mean=0.551  std=0.062  CV=11.2%
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   有效维度: mean=3.8  std=0.6
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 
5. 综合评分
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   8维 信息增益(vs 4维): +33%
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework:   8维 有效维度(vs 13维): 4 vs 5 (少 1 却覆盖 91.0% 方差)
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.dim_framework: 结论: ✅ 推荐 (PC1 CV=11.2%, 有效维度=4)
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: Factor Audit Summary
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: 
维度-因子映射:
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Accounting        3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Activity          2 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Alpha             3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Analyst           2 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   CashFlow          3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Defense           3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Efficiency        3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Growth            3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Leverage          3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Liquidity         3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Oscillator        3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   SMB               1 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   Theme             3 个代理因子
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: 
高度冗余对 (|r|>0.9): 165 对
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   debt_to_asset_ratio  x  equity_to_asset_ratio  r=-1.0000
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   money_flow_20  x  tvma20  r=1.0000
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   operating_revenue_ttm  x  total_operating_revenue_ttm  r=0.9999
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   operating_revenue_per_share  x  total_operating_revenue_per_share  r=0.9999
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   operating_revenue_per_share_ttm  x  total_operating_revenue_per_share_ttm  r=0.9999
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: 
因子状态:
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   WARN-registered-not-computed: 691
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   INFO-computed-not-mapped: 151
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   OK-active: 29
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit: 
IC 排名前 10:
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   future_return_1d                               IC=+100.00%  t=+37472213955334240.00
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   total_profit_growth_rate                       IC=+0.66%  t=+3.06
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   long_term_predicted_earnings_growth            IC=+2.64%  t=+2.18
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   raw_beta                                       IC=+8.25%  t=+2.17
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   beta                                           IC=+8.57%  t=+2.16
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   capital_reserve_fund_per_share                 IC=+2.05%  t=+2.00
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   short_term_predicted_earnings_growth           IC=+0.97%  t=+1.99
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   non_operating_net_profit_ttm                   IC=+0.57%  t=+1.95
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   single_day_VPT                                 IC=+2.41%  t=+1.76
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.factor_audit:   equity_to_asset_ratio                          IC=+1.98%  t=+1.74
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot: Blind Spot Validation Summary
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot: 
盲点验证汇总 (8 盲点 x 13 维):
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   regime_stress         ❌ 无效  (0/13 FDR)  best=Activity r=+0.041
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   regime_classifier     ❌ 无效  (0/13 FDR)  best=Activity r=-0.032
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   macro_growth          ⚠️ 弱(Nom)  (0/13 FDR)  best=Alpha r=+0.043
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   macro_inflation       ❌ 无效  (0/0 FDR)  
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   macro_liquidity       ⚠️ 弱(Nom)  (0/13 FDR)  best=Liquidity r=+0.066
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   macro_combined        ⚠️ 弱(Nom)  (0/13 FDR)  best=Liquidity r=+0.052
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   dividend_topbot       ❌ 无效  (0/13 FDR)  best=Activity r=+0.037
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   industry_topbot       ✅ 有效(FDR)  (4/13 FDR)  best=Activity r=+0.100
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot: 
市场状态分布 (regime):
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.blind_spot:   merged_daily_alpha.csv: 13 dims available
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: Analyst Supplement — Data Status
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: ======================================================================
2026-07-03 10:39:26 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: 业绩预告 (akshare): 3054 个分区日期
2026-07-03 10:39:27 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: Analyst panel: 1 symbols x 1 days (10486880 行)
2026-07-03 10:39:27 [INFO ] analysis_v2.evaluation.reporting.market_assessment.analyst_supplement: Analyst 维度: 1588 天有效 (56.0% 覆盖率), 均值 +0.97bp

╔══════════════════════════════════════════════════════╗
║          市场评估 Market Assessment                  ║
║   8维精简框架 · 全期FDR · 滚动窗口 · 盲点验证      ║
╚══════════════════════════════════════════════════════╝
  日期范围: 2014-01 → 2026-05 (2837 个交易日)
  维度: 8 维精简框架 (Defense, Alpha, SMB, Theme, CashFlow, Leverage, Efficiency, Liquidity)
  废弃: 5 维 (Activity, Oscillator, Growth, Accounting, Analyst)
  输出目录: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/evaluation/market_analysis/20260703_7ae09f

─── Step 1: 维度显著性检验 ───
  维度               均值(bp)      t统计量         p值   FDR    滚动Nom
  ------------------------------------------------------------
  Defense          +1.04    +0.890   3.74e-01          187/2814
  Alpha            -6.78    -4.264   2.08e-05      ✅   364/2814
  SMB              +7.44    +6.194   6.70e-10      ✅   441/2814
  Theme           -23.71   -16.286   4.47e-57      ✅  1264/2814
  Leverage         -1.80    -2.087   3.70e-02           89/1476
  Liquidity        -1.32    -1.516   1.30e-01          119/1476
  Efficiency       -2.33    -2.473   1.35e-02      ✅    52/1476
  CashFlow         -1.64    -1.504   1.33e-01          106/1476
  FDR 显著维度: 4/8
  已保存: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/evaluation/market_analysis/20260703_7ae09f/significance_summary.csv

─── Step 2: 维度框架验证 (PCA + 正交性) ───
  PCA: 8 维 PC1=50.0%  有效=4
  滚动 PC1 CV=11.2%  信息增益(vs4维)=+33%
  结论: ✅ 推荐 (PC1 CV=11.2%, 有效维度=4)

─── Step 3: 因子审计 ───
  高度冗余对: 165 对 (|r|>0.9)
  IC 前 10 (top t):
    future_return_1d                          IC=+100.00%  t=+37472213955334240.00
    total_profit_growth_rate                  IC=+0.66%  t=+3.06
    long_term_predicted_earnings_growth       IC=+2.64%  t=+2.18
    raw_beta                                  IC=+8.25%  t=+2.17
    beta                                      IC=+8.57%  t=+2.16

─── Step 4: 盲点验证 ───
  行业轮动: ✅ 有效 (4/13 FDR)
  已验证盲点数: 8

─── Step 5: Analyst 数据补充 ───
  分析师预期: 1588 天有效 (56.0% 覆盖率), 均值 +0.97bp
  业绩预告分区: 3054 天
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_heatmap.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_cumulative.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_windows.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_composite_plot.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_multi_window.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_ts.png


─── 最终结论 ───
  结论: 🟡 8 维框架有条件通过 — 某些维度需复检
  FDR 显著占比: 4/8
  信息增益(vs4维): +33%
  行业盲点已验证: ✅

─── 文件输出 ───
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/significance_summary.csv
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_cumulative.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_multi_window.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_windows.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_alpha_heatmap.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_ts.png
  ✅ data_cache/evaluation/market_analysis/20260703_7ae09f/dim_composite_plot.png

  输出目录: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/evaluation/market_analysis/20260703_7ae09f



---

## 8. 周度因子研究管道

### 命令
```bash
analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30
```

### 结果

2026-07-03 10:39:40 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30
2026-07-03 10:39:40 [INFO ] analysis_v2.cli: run_id=research_weekly_20260703_103940_e920ce domain=research command=weekly log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_weekly_20260703_103940_e920ce
2026-07-03 10:39:40 [INFO ] pipeline_weekly: === Step 1: Factor Pool Evaluation ===
2026-07-03 10:39:40 [INFO ] factor_pool: Loading raw data...
2026-07-03 10:39:41 [INFO ] factor_pool: Using adjust=none (qfq unavailable): 630363/630363 rows
2026-07-03 10:39:41 [INFO ] factor_pool: OHLCV: 630363 rows, 5435 syms, 117 days (0.3s)
2026-07-03 10:39:41 [INFO ] factor_pool: Valuation: 498426 rows
2026-07-03 10:39:41 [INFO ] factor_pool: Aligned: 117 days x1304 stocks (0.9s)
2026-07-03 10:39:41 [INFO ] factor_pool: Building factors...
2026-07-03 10:39:46 [INFO ] factor_pool: Built 124 factor panels (4.7s)
2026-07-03 10:39:46 [INFO ] factor_pool: Loading cached factor parquets...
2026-07-03 10:39:48 [INFO ] factor_pool: Found 0 cached factor files (date-filtered to 2025-01-01~2025-06-30)
2026-07-03 10:39:48 [INFO ] factor_pool: Total factor panels to evaluate: 124
2026-07-03 10:39:53 [INFO ] factor_pool:   [50/124] kdj_d_14: IC=-0.0173 IR=-0.1114 (5s)
2026-07-03 10:39:59 [INFO ] factor_pool:   [100/124] size: IC=-0.0182 IR=-0.0867 (11s)
2026-07-03 10:40:02 [INFO ] factor_pool: Evaluated 101 factors (14.6s total)
2026-07-03 10:40:02 [INFO ] factor_pool: Saved to /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/factor_pool_scan/all_factors_ic.csv
2026-07-03 10:40:02 [INFO ] pipeline_weekly: Evaluated 101 factors
2026-07-03 10:40:02 [INFO ] pipeline_weekly: === Step 2: Composite Research ===
2026-07-03 10:40:02 [ERROR] analysis_v2.evaluation.statistics.composite.core: Run fast_factor_pool.py first -- no results at /Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/evaluation/statistics/composite/../../../data_cache/temp/evaluation/factor_pool_scan/all_factors_ic.csv
2026-07-03 10:40:02 [ERROR] pipeline_weekly: Composite research returned no results. Exiting.
Weekly pipeline done: {'status': 'error', 'message': 'Composite research returned no results'}
2026-07-03 10:41:05 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30
2026-07-03 10:41:05 [INFO ] analysis_v2.cli: run_id=research_weekly_20260703_104105_d0c3ad domain=research command=weekly log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_weekly_20260703_104105_d0c3ad
2026-07-03 10:41:05 [INFO ] pipeline_weekly: === Step 1: Factor Pool Evaluation ===
2026-07-03 10:41:05 [INFO ] factor_pool: Loading raw data...
2026-07-03 10:41:05 [INFO ] factor_pool: Using adjust=none (qfq unavailable): 630363/630363 rows
2026-07-03 10:41:05 [INFO ] factor_pool: OHLCV: 630363 rows, 5435 syms, 117 days (0.4s)
2026-07-03 10:41:05 [INFO ] factor_pool: Valuation: 498426 rows
2026-07-03 10:41:06 [INFO ] factor_pool: Aligned: 117 days x1304 stocks (1.1s)
2026-07-03 10:41:06 [INFO ] factor_pool: Building factors...
2026-07-03 10:41:12 [INFO ] factor_pool: Built 124 factor panels (5.9s)
2026-07-03 10:41:12 [INFO ] factor_pool: Loading cached factor parquets...
2026-07-03 10:41:15 [INFO ] factor_pool: Found 0 cached factor files (date-filtered to 2025-01-01~2025-06-30)
2026-07-03 10:41:15 [INFO ] factor_pool: Total factor panels to evaluate: 124
2026-07-03 10:41:21 [INFO ] factor_pool:   [50/124] kdj_d_14: IC=-0.0173 IR=-0.1114 (7s)
2026-07-03 10:41:30 [INFO ] factor_pool:   [100/124] size: IC=-0.0182 IR=-0.0867 (15s)
2026-07-03 10:41:33 [INFO ] factor_pool: Evaluated 101 factors (18.7s total)
2026-07-03 10:41:33 [INFO ] factor_pool: Saved to /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/factor_pool_scan/all_factors_ic.csv
2026-07-03 10:41:33 [INFO ] pipeline_weekly: Evaluated 101 factors
2026-07-03 10:41:33 [INFO ] pipeline_weekly: === Step 2: Composite Research ===
2026-07-03 10:41:33 [INFO ] analysis_v2.evaluation.statistics.composite.core: Loaded 101 evaluation results
2026-07-03 10:41:33 [INFO ] analysis_v2.evaluation.statistics.composite.core: Candidates with |IC_IR|>0.1: 91
2026-07-03 10:41:33 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Loading 117 stock_daily dirs...
2026-07-03 10:41:40 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Total panels: 110 (6.4s)
2026-07-03 10:41:40 [INFO ] analysis_v2.evaluation.statistics.composite.core: Available in panels: 82/91
2026-07-03 10:41:40 [INFO ] analysis_v2.evaluation.statistics.composite.core: Factors to invert: 72
2026-07-03 10:41:40 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Computing correlation matrix (82 factors)...
2026-07-03 10:41:40 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Correlation matrix computed (0.1s)
2026-07-03 10:41:40 [ERROR] analysis_v2.cli_commands.research: Weekly pipeline failed: Distance matrix 'X' must be symmetric.
Error: Distance matrix 'X' must be symmetric.
2026-07-03 10:42:14 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30
2026-07-03 10:42:14 [INFO ] analysis_v2.cli: run_id=research_weekly_20260703_104214_954408 domain=research command=weekly log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_weekly_20260703_104214_954408
2026-07-03 10:42:14 [INFO ] pipeline_weekly: === Step 1: Factor Pool Evaluation ===
2026-07-03 10:42:14 [INFO ] factor_pool: Loading raw data...
2026-07-03 10:42:15 [INFO ] factor_pool: Using adjust=none (qfq unavailable): 630363/630363 rows
2026-07-03 10:42:15 [INFO ] factor_pool: OHLCV: 630363 rows, 5435 syms, 117 days (0.3s)
2026-07-03 10:42:15 [INFO ] factor_pool: Valuation: 498426 rows
2026-07-03 10:42:15 [INFO ] factor_pool: Aligned: 117 days x1304 stocks (1.0s)
2026-07-03 10:42:15 [INFO ] factor_pool: Building factors...
2026-07-03 10:42:21 [INFO ] factor_pool: Built 124 factor panels (5.6s)
2026-07-03 10:42:21 [INFO ] factor_pool: Loading cached factor parquets...
2026-07-03 10:42:24 [INFO ] factor_pool: Found 0 cached factor files (date-filtered to 2025-01-01~2025-06-30)
2026-07-03 10:42:24 [INFO ] factor_pool: Total factor panels to evaluate: 124
2026-07-03 10:42:30 [INFO ] factor_pool:   [50/124] kdj_d_14: IC=-0.0173 IR=-0.1114 (6s)
2026-07-03 10:42:38 [INFO ] factor_pool:   [100/124] size: IC=-0.0182 IR=-0.0867 (14s)
2026-07-03 10:42:43 [INFO ] factor_pool: Evaluated 101 factors (19.6s total)
2026-07-03 10:42:43 [INFO ] factor_pool: Saved to /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/factor_pool_scan/all_factors_ic.csv
2026-07-03 10:42:43 [INFO ] pipeline_weekly: Evaluated 101 factors
2026-07-03 10:42:43 [INFO ] pipeline_weekly: === Step 2: Composite Research ===
2026-07-03 10:42:43 [INFO ] analysis_v2.evaluation.statistics.composite.core: Loaded 101 evaluation results
2026-07-03 10:42:43 [INFO ] analysis_v2.evaluation.statistics.composite.core: Candidates with |IC_IR|>0.1: 91
2026-07-03 10:42:43 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Loading 117 stock_daily dirs...
2026-07-03 10:42:52 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Total panels: 110 (8.4s)
2026-07-03 10:42:52 [INFO ] analysis_v2.evaluation.statistics.composite.core: Available in panels: 82/91
2026-07-03 10:42:52 [INFO ] analysis_v2.evaluation.statistics.composite.core: Factors to invert: 72
2026-07-03 10:42:52 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Computing correlation matrix (82 factors)...
2026-07-03 10:42:52 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Correlation matrix computed (0.1s)
2026-07-03 10:42:52 [ERROR] analysis_v2.cli_commands.research: Weekly pipeline failed: Distance matrix 'X' must be symmetric.
Error: Distance matrix 'X' must be symmetric.
2026-07-03 10:43:30 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30
2026-07-03 10:43:30 [INFO ] analysis_v2.cli: run_id=research_weekly_20260703_104330_cbf7b7 domain=research command=weekly log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_weekly_20260703_104330_cbf7b7
2026-07-03 10:43:30 [INFO ] pipeline_weekly: === Step 1: Factor Pool Evaluation ===
2026-07-03 10:43:30 [INFO ] factor_pool: Loading raw data...
2026-07-03 10:43:30 [INFO ] factor_pool: Using adjust=none (qfq unavailable): 630363/630363 rows
2026-07-03 10:43:30 [INFO ] factor_pool: OHLCV: 630363 rows, 5435 syms, 117 days (0.5s)
2026-07-03 10:43:30 [INFO ] factor_pool: Valuation: 498426 rows
2026-07-03 10:43:31 [INFO ] factor_pool: Aligned: 117 days x1304 stocks (1.5s)
2026-07-03 10:43:31 [INFO ] factor_pool: Building factors...
2026-07-03 10:43:38 [INFO ] factor_pool: Built 124 factor panels (7.1s)
2026-07-03 10:43:38 [INFO ] factor_pool: Loading cached factor parquets...
2026-07-03 10:43:42 [INFO ] factor_pool: Found 0 cached factor files (date-filtered to 2025-01-01~2025-06-30)
2026-07-03 10:43:42 [INFO ] factor_pool: Total factor panels to evaluate: 124
2026-07-03 10:43:50 [INFO ] factor_pool:   [50/124] kdj_d_14: IC=-0.0173 IR=-0.1114 (8s)
2026-07-03 10:44:01 [INFO ] factor_pool:   [100/124] size: IC=-0.0182 IR=-0.0867 (19s)
2026-07-03 10:44:07 [INFO ] factor_pool: Evaluated 101 factors (24.8s total)
2026-07-03 10:44:07 [INFO ] factor_pool: Saved to /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/evaluation/factor_pool_scan/all_factors_ic.csv
2026-07-03 10:44:07 [INFO ] pipeline_weekly: Evaluated 101 factors
2026-07-03 10:44:07 [INFO ] pipeline_weekly: === Step 2: Composite Research ===
2026-07-03 10:44:07 [INFO ] analysis_v2.evaluation.statistics.composite.core: Loaded 101 evaluation results
2026-07-03 10:44:07 [INFO ] analysis_v2.evaluation.statistics.composite.core: Candidates with |IC_IR|>0.1: 91
2026-07-03 10:44:07 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Loading 117 stock_daily dirs...
2026-07-03 10:44:16 [INFO ] analysis_v2.evaluation.statistics.composite.builder: Total panels: 110 (9.7s)
2026-07-03 10:44:16 [INFO ] analysis_v2.evaluation.statistics.composite.core: Available in panels: 82/91
2026-07-03 10:44:16 [INFO ] analysis_v2.evaluation.statistics.composite.core: Factors to invert: 72
2026-07-03 10:44:16 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Computing correlation matrix (82 factors)...
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Correlation matrix computed (0.1s)
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.clustering: Clusters at threshold=0.5: 1
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.core: Clusters at threshold=0.5: 1
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.core: Selected 1 factors (1 per cluster, 1 total)
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.core: Saved selected factors to /Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/evaluation/statistics/composite/../../../../data_cache/temp/evaluation/factor_pool_scan/selected_factors.csv
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.core:   Cluster  1 (82): top=amount_ma_5 |IC_IR|=0.622
2026-07-03 10:44:17 [INFO ] analysis_v2.evaluation.statistics.composite.core: Pre-computing z-score panels...
2026-07-03 10:44:17 [WARNING] analysis_v2.evaluation.statistics.composite.core: No stock_daily data available for z-score computation, skipping
2026-07-03 10:44:17 [ERROR] pipeline_weekly: Composite research returned no results. Exiting.
Weekly pipeline done: {'status': 'error', 'message': 'Composite research returned no results'}


### 周度管道结果

**Step 1**: ✅ 因子池评估 — 101/124 因子完成 IC 分析（~25s）
**Step 2**: ⚠️ 复合研究 — 聚类通过（82 因子→1 簇），z-score 面板路径未找到
  - 根因：`core.py` z-score 预计算用的 glob 路径 `data_cache/market_data/daily/stock_daily/date=[2]*` 找不到 parquet 文件
  - 修复方向：路径/格式问题，待排查

---

## 9. 冠军因子回测

### 命令
```bash
analysis-v2 research champions --top 10 --backtest --direction long
```

### 结果

2026-07-03 10:44:46 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 research champions --top 10 --backtest --direction long --start 2025-01-01 --end 2025-06-30
2026-07-03 10:44:46 [INFO ] analysis_v2.cli: run_id=research_champions_20260703_104446_611854 domain=research command=champions log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/research/research_champions_20260703_104446_611854
2026-07-03 10:44:46 [INFO ] analysis_v2.mining.champion_registry: Loaded 10 champions from registry
Error: No factor data found in data_cache/factors for range 2025-01-01 ~ 2025-06-30
  Tip: Run 'factor compute backfill' first to generate factor data


> **说明**：`research champions --backtest` 依赖 `data_cache/factors/` 预计算因子数据。当前缓存中无预计算因子。替代方案：`research mine-eval --factor-file <expressions> --backtest` 已在第 6 步验证通过。

---

## 10. 信号检测

### 命令
```bash
analysis-v2 signal detect --signal boll_breakout --pool ZZ500 --date 2025-12-10
```

### 结果

usage: analysis-v2 signal detect [-h] --name NAME --symbol SYMBOL [--end END]
                                 [--json] [--timeout TIMEOUT]
analysis-v2 signal detect: error: the following arguments are required: --name, --symbol
2026-07-03 10:45:54 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 signal detect --name boll_breakout --symbol 000001.SZ --end 2025-12-10
2026-07-03 10:45:54 [INFO ] analysis_v2.cli: run_id=signal_detect_20260703_104554_98e43f domain=signal command=detect log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/signal/signal_detect_20260703_104554_98e43f
2026-07-03 10:45:55 [WARNING] analysis_v2.data.storage: No index_components for 399101.SZ on (empty), falling back to 2026-06-30
2026-07-03 10:45:57 [WARNING] analysis_v2.core.symbols: No constituents found for pool 'SMALL' (index: ['399101.SZ'])
2026-07-03 10:45:57 [INFO ] analysis_v2.core.symbols: Commercial symbols: 5782
2026-07-03 10:45:57 [INFO ] analysis_v2.data.session_cache:   finance_indicators cached: 0 symbols (+5782 empty fill)
2026-07-03 10:46:02 [INFO ] analysis_v2.data.session_cache:   financial_income cached: 2125 symbols (+3657 empty fill)
2026-07-03 10:46:08 [INFO ] analysis_v2.data.session_cache:   financial_balance cached: 2125 symbols (+3657 empty fill)
2026-07-03 10:46:08 [ERROR] analysis_v2.data.router: storage.get_macro_indicator failed (api_error): StorageDataSource.get_macro_indicator() missing 1 required positional argument: 'indicator_type'
2026-07-03 10:46:08 [INFO ] analysis_v2.data.router: get_macro_indicator: trying eastmoney...
2026-07-03 10:46:08 [ERROR] analysis_v2.data.router: eastmoney.get_macro_indicator failed (api_error): EastMoneyDataSource.get_macro_indicator() missing 1 required positional argument: 'indicator_type'
2026-07-03 10:46:08 [INFO ] analysis_v2.data.router: get_macro_indicator: all sources exhausted (0.0s), returning empty
2026-07-03 10:46:08 [ERROR] analysis_v2.data.router: storage.get_macro_series failed (api_error): StorageDataSource.get_macro_series() missing 1 required positional argument: 'indicators'
2026-07-03 10:46:08 [INFO ] analysis_v2.data.router: get_macro_series: trying eastmoney...
2026-07-03 10:46:08 [ERROR] analysis_v2.data.router: eastmoney.get_macro_series failed (api_error): EastMoneyDataSource.get_macro_series() missing 1 required positional argument: 'indicators'
2026-07-03 10:46:08 [INFO ] analysis_v2.data.router: get_macro_series: all sources exhausted (0.0s), returning empty
2026-07-03 10:46:11 [INFO ] analysis_v2.data.session_cache:   financial_cashflow cached: 2125 symbols (+3657 empty fill)
2026-07-03 10:46:12 [INFO ] analysis_v2.data.router: get_social_financing: storage hit (3.7s)
2026-07-03 10:46:12 [INFO ] analysis_v2.data.router: get_gdp: storage hit (3.9s)
2026-07-03 10:46:12 [WARNING] analysis_v2.data.router: storage.get_bond_yield returned empty result
2026-07-03 10:46:12 [INFO ] analysis_v2.data.router: get_bond_yield: trying eastmoney...
  0%|          | 0/19 [00:00<?, ?it/s]2026-07-03 10:46:13 [INFO ] analysis_v2.data.router: get_pmi_index: storage hit (4.4s)
  5%|▌         | 1/19 [00:00<00:01,  9.89it/s]2026-07-03 10:46:13 [INFO ] analysis_v2.data.router: get_ppi_data: storage hit (4.6s)
 16%|█▌        | 3/19 [00:00<00:02,  7.39it/s] 21%|██        | 4/19 [00:00<00:02,  7.09it/s] 26%|██▋       | 5/19 [00:00<00:01,  7.36it/s]2026-07-03 10:46:13 [INFO ] analysis_v2.data.router: get_cpi_data: storage hit (5.1s)
 32%|███▏      | 6/19 [00:00<00:01,  7.76it/s]2026-07-03 10:46:13 [INFO ] analysis_v2.data.router: get_foreign_trade: storage hit (1.3s)
2026-07-03 10:46:14 [WARNING] analysis_v2.data.router: storage.get_currency_exchange_rate returned empty result
2026-07-03 10:46:14 [INFO ] analysis_v2.data.router: get_currency_exchange_rate: trying eastmoney...
 37%|███▋      | 7/19 [00:00<00:01,  8.00it/s] 47%|████▋     | 9/19 [00:01<00:01,  8.97it/s] 53%|█████▎    | 10/19 [00:01<00:01,  8.06it/s]2026-07-03 10:46:14 [INFO ] analysis_v2.data.router: get_m2_supply: storage hit (1.0s)
 58%|█████▊    | 11/19 [00:01<00:00,  8.43it/s]
  0%|          | 0/4 [00:00<?, ?it/s][A 63%|██████▎   | 12/19 [00:01<00:00,  8.24it/s]
 25%|██▌       | 1/4 [00:00<00:00,  6.87it/s][A 68%|██████▊   | 13/19 [00:01<00:00,  8.48it/s]
 75%|███████▌  | 3/4 [00:00<00:00,  8.26it/s][A
100%|██████████| 4/4 [00:00<00:00,  8.54it/s][A
                                             [A2026-07-03 10:46:15 [INFO ] analysis_v2.data.router: get_currency_exchange_rate: eastmoney hit (1.8s)
 79%|███████▉  | 15/19 [00:01<00:00,  7.50it/s]2026-07-03 10:46:15 [INFO ] analysis_v2.data.router: get_gold_price: storage hit (6.3s)
 89%|████████▉ | 17/19 [00:02<00:00,  8.13it/s]2026-07-03 10:46:15 [INFO ] analysis_v2.data.router: get_shibor_rate: storage hit (6.5s)
 95%|█████████▍| 18/19 [00:02<00:00,  6.94it/s]                                               2026-07-03 10:46:15 [INFO ] analysis_v2.data.router: get_bond_yield: eastmoney hit (3.1s)
2026-07-03 10:46:15 [INFO ] analysis_v2.data.router: get_crude_oil: storage hit (7.1s)
2026-07-03 10:46:16 [INFO ] analysis_v2.data.session_cache: Cached macro data: 12 tables (0.4 MB)
2026-07-03 10:46:20 [WARNING] analysis_v2.core.store.duckdb: Query attempt 1/3 failed: IO Error: Could not remove file ".tmp/duckdb_temp_storage_S64K-0.tmp": No such file or directory
2026-07-03 10:47:01 [INFO ] analysis_v2.data.session_cache: Cached stock_valuation: 5539 symbols (10229965 rows, 1112.2 MB)
2026-07-03 10:47:06 [INFO ] analysis_v2.data.session_cache: Cached stock_daily: 5782 symbols, 3274 dates (2181847 rows, 2025.6 MB)
2026-07-03 10:47:21 [INFO ] analysis_v2.data.session_cache: Financial data pre-normalized: income/balance/cashflow
2026-07-03 10:47:21 [INFO ] analysis_v2.data.session_cache: Session cache: lazy-load daily for 000001.sz + 5497 others (should happen once)
2026-07-03 10:47:41 [INFO ] analysis_v2.cli_commands.signal: Signal detect took 106.8s
No signals detected for boll_breakout on 000001.SZ


---

## 11. 数据同步

### 命令
```bash
analysis-v2 data sync daily
```

### 结果

2026-07-03 10:48:01 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 data sync daily
2026-07-03 10:48:01 [INFO ] analysis_v2.cli: run_id=data_sync-daily_20260703_104801_67ca12 domain=data command=sync daily log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/data/data_sync-daily_20260703_104801_67ca12
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: Loaded 5782 symbols from ALL_SYMBOLS_FILE
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: Loaded 15000 fund codes from /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/meta/fund_list
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: ============================================================
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: Starting download plan: daily
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: Description: 每日数据：行情、指数、ETF净值、限售股解冻等
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: Stages: 8
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: ============================================================
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.downloader: [Stage 1/8] tables=['stock_daily'], symbols=5782, dates=2020-01-01~2026-07-03
2026-07-03 10:48:02 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2020-01-01, end=2026-07-03, tables=['stock_daily'] ===
2026-07-03 10:48:04 [WARNING] analysis_v2.data.router: storage.get_stock_daily returned empty result
2026-07-03 10:48:04 [INFO ] analysis_v2.data.router: get_stock_daily: trying akshare...
  0%|          | 0/7 [00:00<?, ?it/s]
  0%|          | 0/7 [00:00<?, ?it/s][A

  0%|          | 0/7 [00:00<?, ?it/s][A[A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A






  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A






 14%|█▍        | 1/7 [00:00<00:04,  1.49it/s][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:00<00:04,  1.23it/s][A[A[A[A[A



 14%|█▍        | 1/7 [00:00<00:05,  1.19it/s][A[A[A[A


 14%|█▍        | 1/7 [00:00<00:05,  1.17it/s][A[A[A 14%|█▍        | 1/7 [00:00<00:05,  1.14it/s]
 14%|█▍        | 1/7 [00:00<00:05,  1.14it/s][A





 14%|█▍        | 1/7 [00:00<00:05,  1.14it/s][A[A[A[A[A[A




 29%|██▊       | 2/7 [00:01<00:03,  1.42it/s][A[A[A[A[A 29%|██▊       | 2/7 [00:01<00:03,  1.41it/s]


 29%|██▊       | 2/7 [00:01<00:04,  1.18it/s][A[A[A





 29%|██▊       | 2/7 [00:01<00:04,  1.14it/s][A[A[A[A[A[A
 29%|██▊       | 2/7 [00:01<00:04,  1.14it/s][A



 29%|██▊       | 2/7 [00:01<00:04,  1.13it/s][A[A[A[A






 29%|██▊       | 2/7 [00:01<00:04,  1.08it/s][A[A[A[A[A[A[A

 14%|█▍        | 1/7 [00:01<00:10,  1.80s/it][A[A




 43%|████▎     | 3/7 [00:01<00:02,  1.62it/s][A[A[A[A[A 43%|████▎     | 3/7 [00:02<00:03,  1.21it/s]


 43%|████▎     | 3/7 [00:02<00:03,  1.22it/s][A[A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.16it/s][A[A[A[A






 43%|████▎     | 3/7 [00:02<00:03,  1.13it/s][A[A[A[A[A[A[A
 43%|████▎     | 3/7 [00:02<00:03,  1.15it/s][A





 43%|████▎     | 3/7 [00:02<00:03,  1.15it/s][A[A[A[A[A[A

 29%|██▊       | 2/7 [00:02<00:06,  1.27s/it][A[A




 57%|█████▋    | 4/7 [00:02<00:02,  1.46it/s][A[A[A[A[A 57%|█████▋    | 4/7 [00:02<00:02,  1.45it/s]
 57%|█████▋    | 4/7 [00:03<00:02,  1.22it/s][A



 57%|█████▋    | 4/7 [00:03<00:02,  1.21it/s][A[A[A[A


 57%|█████▋    | 4/7 [00:03<00:02,  1.13it/s][A[A[A




 71%|███████▏  | 5/7 [00:03<00:01,  1.34it/s][A[A[A[A[A






 57%|█████▋    | 4/7 [00:03<00:02,  1.07it/s][A[A[A[A[A[A[A

 43%|████▎     | 3/7 [00:03<00:04,  1.11s/it][A[A





 57%|█████▋    | 4/7 [00:03<00:02,  1.08it/s][A[A[A[A[A[A 71%|███████▏  | 5/7 [00:03<00:01,  1.39it/s]
 71%|███████▏  | 5/7 [00:03<00:01,  1.36it/s][A


 71%|███████▏  | 5/7 [00:04<00:01,  1.07it/s][A[A[A






 71%|███████▏  | 5/7 [00:04<00:01,  1.08it/s][A[A[A[A[A[A[A




 86%|████████▌ | 6/7 [00:04<00:00,  1.22it/s][A[A[A[A[A





 71%|███████▏  | 5/7 [00:04<00:01,  1.07it/s][A[A[A[A[A[A 86%|████████▌ | 6/7 [00:04<00:00,  1.26it/s]



 71%|███████▏  | 5/7 [00:04<00:01,  1.01it/s][A[A[A[A

 57%|█████▋    | 4/7 [00:04<00:03,  1.11s/it][A[A
 86%|████████▌ | 6/7 [00:04<00:00,  1.31it/s][A


 86%|████████▌ | 6/7 [00:05<00:00,  1.24it/s][A[A[A






 86%|████████▌ | 6/7 [00:05<00:00,  1.16it/s][A[A[A[A[A[A[A




100%|██████████| 7/7 [00:05<00:00,  1.13it/s][A[A[A[A[A




                                             [A[A[A[A[A





 86%|████████▌ | 6/7 [00:05<00:00,  1.04it/s][A[A[A[A[A[A100%|██████████| 7/7 [00:05<00:00,  1.18it/s]                                             

 71%|███████▏  | 5/7 [00:05<00:02,  1.05s/it][A[A



 86%|████████▌ | 6/7 [00:05<00:01,  1.03s/it][A[A[A[A
100%|██████████| 7/7 [00:05<00:00,  1.17it/s][A
                                             [A


100%|██████████| 7/7 [00:05<00:00,  1.20it/s][A[A[A


                                             [A[A[A






100%|██████████| 7/7 [00:06<00:00,  1.21it/s][A[A[A[A[A[A[A






                                             [A[A[A[A[A[A[A





100%|██████████| 7/7 [00:06<00:00,  1.01it/s][A[A[A[A[A[A





                                             [A[A[A[A[A[A

 86%|████████▌ | 6/7 [00:06<00:01,  1.04s/it][A[A  0%|          | 0/7 [00:00<?, ?it/s]



100%|██████████| 7/7 [00:06<00:00,  1.01s/it][A[A[A[A



                                             [A[A[A[A
  0%|          | 0/7 [00:00<?, ?it/s][A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A2026-07-03 10:48:14 [WARNING] analysis_v2.data.router: akshare.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running


100%|██████████| 7/7 [00:07<00:00,  1.01it/s][A[A

                                             [A[A2026-07-03 10:48:14 [WARNING] analysis_v2.data.router: akshare.get_stock_daily timed out (10.0s), attempt 1/0
 14%|█▍        | 1/7 [00:00<00:05,  1.09it/s]

  0%|          | 0/7 [00:00<?, ?it/s][A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A
 14%|█▍        | 1/7 [00:00<00:05,  1.10it/s][A


 14%|█▍        | 1/7 [00:01<00:06,  1.05s/it][A[A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A



 14%|█▍        | 1/7 [00:00<00:05,  1.03it/s][A[A[A[A2026-07-03 10:48:15 [ERROR] analysis_v2.data._error: get_stock_daily_sina (falling back to tx) for ['000001.SZ', '000002.SZ', '000004.SZ', '000005.SZ', '000006.SZ', '000007.SZ', '000008.SZ', '000009.SZ', '000010.SZ', '000011.SZ', '000012.SZ', '000014.SZ', '000016.SZ', '000017.SZ', '000019.SZ', '000020.SZ', '000021.SZ', '000025.SZ', '000026.SZ', '000027.SZ', '000028.SZ', '000029.SZ', '000030.SZ', '000031.SZ', '000032.SZ', '000034.SZ', '000035.SZ', '000036.SZ', '000037.SZ', '000039.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'
2026-07-03 10:48:15 [ERROR] analysis_v2.data._error: get_stock_daily_sina fallback for ['000001.SZ', '000002.SZ', '000004.SZ', '000005.SZ', '000006.SZ', '000007.SZ', '000008.SZ', '000009.SZ', '000010.SZ', '000011.SZ', '000012.SZ', '000014.SZ', '000016.SZ', '000017.SZ', '000019.SZ', '000020.SZ', '000021.SZ', '000025.SZ', '000026.SZ', '000027.SZ', '000028.SZ', '000029.SZ', '000030.SZ', '000031.SZ', '000032.SZ', '000034.SZ', '000035.SZ', '000036.SZ', '000037.SZ', '000039.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'
2026-07-03 10:48:15 [ERROR] analysis_v2.data._error: get_stock_daily_tx for ['000001.SZ', '000002.SZ', '000004.SZ', '000005.SZ', '000006.SZ', '000007.SZ', '000008.SZ', '000009.SZ', '000010.SZ', '000011.SZ', '000012.SZ', '000014.SZ', '000016.SZ', '000017.SZ', '000019.SZ', '000020.SZ', '000021.SZ', '000025.SZ', '000026.SZ', '000027.SZ', '000028.SZ', '000029.SZ', '000030.SZ', '000031.SZ', '000032.SZ', '000034.SZ', '000035.SZ', '000036.SZ', '000037.SZ', '000039.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'
2026-07-03 10:48:15 [INFO ] analysis_v2.data.router: get_stock_daily: trying tushare...


 14%|█▍        | 1/7 [00:00<00:03,  1.60it/s][A[A 29%|██▊       | 2/7 [00:01<00:04,  1.06it/s]






  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:01<00:06,  1.02s/it][A[A[A[A[A
 29%|██▊       | 2/7 [00:01<00:04,  1.04it/s][A



 29%|██▊       | 2/7 [00:01<00:04,  1.15it/s][A[A[A[A





 14%|█▍        | 1/7 [00:00<00:05,  1.05it/s][A[A[A[A[A[A


 29%|██▊       | 2/7 [00:02<00:05,  1.03s/it][A[A[A

 29%|██▊       | 2/7 [00:01<00:03,  1.34it/s][A[A






 14%|█▍        | 1/7 [00:00<00:03,  1.80it/s][A[A[A[A[A[A[A 43%|████▎     | 3/7 [00:02<00:03,  1.15it/s]




 29%|██▊       | 2/7 [00:01<00:04,  1.22it/s][A[A[A[A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.10it/s][A[A[A[A
 43%|████▎     | 3/7 [00:02<00:03,  1.02it/s][A


 43%|████▎     | 3/7 [00:02<00:03,  1.02it/s][A[A[A

 43%|████▎     | 3/7 [00:02<00:03,  1.24it/s][A[A





 29%|██▊       | 2/7 [00:01<00:04,  1.01it/s][A[A[A[A[A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.08it/s]




 43%|████▎     | 3/7 [00:02<00:03,  1.17it/s][A[A[A[A[A






 29%|██▊       | 2/7 [00:01<00:04,  1.17it/s][A[A[A[A[A[A[A



 57%|█████▋    | 4/7 [00:03<00:02,  1.21it/s][A[A[A[A
 57%|█████▋    | 4/7 [00:03<00:02,  1.13it/s][A


 57%|█████▋    | 4/7 [00:03<00:02,  1.11it/s][A[A[A





 43%|████▎     | 3/7 [00:02<00:03,  1.12it/s][A[A[A[A[A[A

 57%|█████▋    | 4/7 [00:03<00:02,  1.21it/s][A[A 71%|███████▏  | 5/7 [00:04<00:01,  1.18it/s]




 57%|█████▋    | 4/7 [00:03<00:02,  1.23it/s][A[A[A[A[A
 71%|███████▏  | 5/7 [00:04<00:01,  1.21it/s][A






 43%|████▎     | 3/7 [00:02<00:03,  1.04it/s][A[A[A[A[A[A[A


 71%|███████▏  | 5/7 [00:04<00:01,  1.14it/s][A[A[A



 71%|███████▏  | 5/7 [00:04<00:01,  1.08it/s][A[A[A[A

 71%|███████▏  | 5/7 [00:04<00:01,  1.20it/s][A[A





 57%|█████▋    | 4/7 [00:03<00:02,  1.10it/s][A[A[A[A[A[A 86%|████████▌ | 6/7 [00:05<00:00,  1.19it/s]
 86%|████████▌ | 6/7 [00:05<00:00,  1.21it/s][A




 71%|███████▏  | 5/7 [00:04<00:01,  1.10it/s][A[A[A[A[A

 86%|████████▌ | 6/7 [00:04<00:00,  1.31it/s][A[A






 57%|█████▋    | 4/7 [00:03<00:02,  1.10it/s][A[A[A[A[A[A[A


 86%|████████▌ | 6/7 [00:05<00:00,  1.13it/s][A[A[A





 71%|███████▏  | 5/7 [00:04<00:01,  1.16it/s][A[A[A[A[A[A100%|██████████| 7/7 [00:06<00:00,  1.19it/s]                                             



 86%|████████▌ | 6/7 [00:05<00:01,  1.01s/it][A[A[A[A
100%|██████████| 7/7 [00:05<00:00,  1.26it/s][A
                                             [A




 86%|████████▌ | 6/7 [00:05<00:00,  1.18it/s][A[A[A[A[A


100%|██████████| 7/7 [00:06<00:00,  1.20it/s][A[A[A


                                             [A[A[A

100%|██████████| 7/7 [00:05<00:00,  1.20it/s][A[A

                                             [A[A






 71%|███████▏  | 5/7 [00:04<00:01,  1.08it/s][A[A[A[A[A[A[A





 86%|████████▌ | 6/7 [00:05<00:00,  1.19it/s][A[A[A[A[A[A



100%|██████████| 7/7 [00:06<00:00,  1.14it/s][A[A[A[A



                                             [A[A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')





100%|██████████| 7/7 [00:05<00:00,  1.24it/s][A[A[A[A[A




                                             [A[A[A[A[A






 86%|████████▌ | 6/7 [00:05<00:00,  1.18it/s][A[A[A[A[A[A[A  0%|          | 0/7 [00:00<?, ?it/s]
  0%|          | 0/7 [00:00<?, ?it/s][A





100%|██████████| 7/7 [00:06<00:00,  1.07it/s][A[A[A[A[A[A





                                             [A[A[A[A[A[A

  0%|          | 0/7 [00:00<?, ?it/s][A[A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A






100%|██████████| 7/7 [00:05<00:00,  1.25it/s][A[A[A[A[A[A[A






                                             [A[A[A[A[A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A 14%|█▍        | 1/7 [00:00<00:04,  1.28it/s]
 14%|█▍        | 1/7 [00:00<00:04,  1.37it/s][A

 14%|█▍        | 1/7 [00:00<00:05,  1.17it/s][A[A


 14%|█▍        | 1/7 [00:00<00:05,  1.17it/s][A[A[A



 14%|█▍        | 1/7 [00:00<00:05,  1.16it/s][A[A[A[A




 14%|█▍        | 1/7 [00:00<00:04,  1.47it/s][A[A[A[A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')







  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A 29%|██▊       | 2/7 [00:01<00:04,  1.13it/s]

 29%|██▊       | 2/7 [00:01<00:04,  1.17it/s][A[A


 29%|██▊       | 2/7 [00:01<00:04,  1.07it/s][A[A[A





 14%|█▍        | 1/7 [00:00<00:04,  1.30it/s][A[A[A[A[A[A




 29%|██▊       | 2/7 [00:01<00:03,  1.27it/s][A[A[A[A[A



 29%|██▊       | 2/7 [00:01<00:04,  1.05it/s][A[A[A[A
 29%|██▊       | 2/7 [00:01<00:05,  1.05s/it][A 43%|████▎     | 3/7 [00:02<00:03,  1.32it/s]






 14%|█▍        | 1/7 [00:00<00:04,  1.25it/s][A[A[A[A[A[A[A


 43%|████▎     | 3/7 [00:02<00:03,  1.19it/s][A[A[A

 43%|████▎     | 3/7 [00:02<00:03,  1.14it/s][A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.16it/s][A[A[A[A





 29%|██▊       | 2/7 [00:01<00:04,  1.24it/s][A[A[A[A[A[A




 43%|████▎     | 3/7 [00:02<00:03,  1.23it/s][A[A[A[A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.37it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')

 43%|████▎     | 3/7 [00:03<00:04,  1.05s/it][A






 29%|██▊       | 2/7 [00:01<00:03,  1.30it/s][A[A[A[A[A[A[A



 57%|█████▋    | 4/7 [00:03<00:02,  1.30it/s][A[A[A[A


 57%|█████▋    | 4/7 [00:03<00:02,  1.22it/s][A[A[A

 57%|█████▋    | 4/7 [00:03<00:02,  1.13it/s][A[A2026-07-03 10:48:25 [WARNING] analysis_v2.data.router: tushare.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:48:25 [WARNING] analysis_v2.data.router: tushare.get_stock_daily timed out (10.0s), attempt 1/0





 57%|█████▋    | 4/7 [00:03<00:02,  1.14it/s][A[A[A[A[A





 43%|████▎     | 3/7 [00:02<00:03,  1.11it/s][A[A[A[A[A[A2026-07-03 10:48:25 [INFO ] analysis_v2.data.router: get_stock_daily: trying eastmoney...
 71%|███████▏  | 5/7 [00:03<00:01,  1.27it/s]






 43%|████▎     | 3/7 [00:02<00:03,  1.27it/s][A[A[A[A[A[A[A
 57%|█████▋    | 4/7 [00:03<00:02,  1.02it/s][A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')



 71%|███████▏  | 5/7 [00:04<00:01,  1.09it/s][A[A[A



 71%|███████▏  | 5/7 [00:04<00:01,  1.04it/s][A[A[A[A 86%|████████▌ | 6/7 [00:04<00:00,  1.22it/s]

 71%|███████▏  | 5/7 [00:04<00:02,  1.03s/it][A[A





 57%|█████▋    | 4/7 [00:03<00:02,  1.03it/s][A[A[A[A[A[A




 71%|███████▏  | 5/7 [00:04<00:01,  1.04it/s][A[A[A[A[A






 57%|█████▋    | 4/7 [00:03<00:02,  1.09it/s][A[A[A[A[A[A[A
 71%|███████▏  | 5/7 [00:05<00:02,  1.02s/it][A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')



 86%|████████▌ | 6/7 [00:05<00:00,  1.17it/s][A[A[A

 86%|████████▌ | 6/7 [00:05<00:00,  1.06it/s][A[A



 86%|████████▌ | 6/7 [00:05<00:00,  1.01it/s][A[A[A[A100%|██████████| 7/7 [00:05<00:00,  1.11it/s]                                             





 71%|███████▏  | 5/7 [00:04<00:01,  1.01it/s][A[A[A[A[A[A




 86%|████████▌ | 6/7 [00:05<00:00,  1.01it/s][A[A[A[A[A






 71%|███████▏  | 5/7 [00:04<00:01,  1.02it/s][A[A[A[A[A[A[A


100%|██████████| 7/7 [00:06<00:00,  1.15it/s][A[A[A


                                             [A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')

 86%|████████▌ | 6/7 [00:06<00:01,  1.07s/it][A



100%|██████████| 7/7 [00:06<00:00,  1.00s/it][A[A[A[A



                                             [A[A[A[A

100%|██████████| 7/7 [00:07<00:00,  1.11s/it][A[A

                                             [A[A





 86%|████████▌ | 6/7 [00:05<00:01,  1.06s/it][A[A[A[A[A[A






 86%|████████▌ | 6/7 [00:05<00:01,  1.01s/it][A[A[A[A[A[A[A




100%|██████████| 7/7 [00:06<00:00,  1.09s/it][A[A[A[A[A
100%|██████████| 7/7 [00:07<00:00,  1.08s/it][A




                                             [A[A[A[A[A
                                             [A  0%|          | 0/7 [00:00<?, ?it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')

  0%|          | 0/7 [00:00<?, ?it/s][A

  0%|          | 0/7 [00:00<?, ?it/s][A[A





100%|██████████| 7/7 [00:06<00:00,  1.03s/it][A[A[A[A[A[A





                                             [A[A[A[A[A[A






100%|██████████| 7/7 [00:06<00:00,  1.04s/it][A[A[A[A[A[A[A






                                             [A[A[A[A[A[A[A 14%|█▍        | 1/7 [00:01<00:06,  1.03s/it]


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A
 14%|█▍        | 1/7 [00:01<00:06,  1.13s/it][A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A

 14%|█▍        | 1/7 [00:01<00:06,  1.02s/it][A[A


 14%|█▍        | 1/7 [00:00<00:03,  1.79it/s][A[A[A 29%|██▊       | 2/7 [00:01<00:04,  1.07it/s]



 14%|█▍        | 1/7 [00:00<00:04,  1.37it/s][A[A[A[A
 29%|██▊       | 2/7 [00:01<00:04,  1.10it/s][A

 29%|██▊       | 2/7 [00:01<00:04,  1.17it/s][A[A




 14%|█▍        | 1/7 [00:00<00:04,  1.33it/s][A[A[A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')



 29%|██▊       | 2/7 [00:01<00:03,  1.66it/s][A[A[A2026-07-03 10:48:31 [ERROR] analysis_v2.data._error: get_stock_daily for 000008.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
 43%|████▎     | 3/7 [00:02<00:03,  1.22it/s]2026-07-03 10:48:31 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000008.SZ

 43%|████▎     | 3/7 [00:02<00:03,  1.20it/s][A




 29%|██▊       | 2/7 [00:01<00:03,  1.41it/s][A[A[A[A[A



 29%|██▊       | 2/7 [00:01<00:03,  1.29it/s][A[A[A[A

 43%|████▎     | 3/7 [00:02<00:03,  1.26it/s][A[A


 43%|████▎     | 3/7 [00:01<00:02,  1.70it/s][A[A[A/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
 57%|█████▋    | 4/7 [00:03<00:02,  1.25it/s]




 43%|████▎     | 3/7 [00:02<00:03,  1.31it/s][A[A[A[A[A
 57%|█████▋    | 4/7 [00:03<00:02,  1.19it/s][A

 57%|█████▋    | 4/7 [00:03<00:02,  1.23it/s][A[A


 57%|█████▋    | 4/7 [00:02<00:01,  1.51it/s][A[A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.20it/s][A[A[A[A2026-07-03 10:48:32 [ERROR] analysis_v2.data._error: get_stock_daily for 000009.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:32 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000009.SZ
 71%|███████▏  | 5/7 [00:03<00:01,  1.42it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')





 57%|█████▋    | 4/7 [00:02<00:02,  1.36it/s][A[A[A[A[A2026-07-03 10:48:33 [ERROR] analysis_v2.data._error: get_stock_daily for 000010.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:33 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000010.SZ



 71%|███████▏  | 5/7 [00:03<00:01,  1.39it/s][A[A[A
 71%|███████▏  | 5/7 [00:04<00:01,  1.17it/s][A



 57%|█████▋    | 4/7 [00:03<00:02,  1.18it/s][A[A[A[A

 71%|███████▏  | 5/7 [00:04<00:01,  1.17it/s][A[A 86%|████████▌ | 6/7 [00:04<00:00,  1.41it/s]




 71%|███████▏  | 5/7 [00:03<00:01,  1.34it/s][A[A[A[A[A


 86%|████████▌ | 6/7 [00:04<00:00,  1.35it/s][A[A[A
 86%|████████▌ | 6/7 [00:05<00:00,  1.19it/s][A



 71%|███████▏  | 5/7 [00:04<00:01,  1.18it/s][A[A[A[A100%|██████████| 7/7 [00:05<00:00,  1.37it/s]                                             

 86%|████████▌ | 6/7 [00:05<00:00,  1.16it/s][A[A




 86%|████████▌ | 6/7 [00:04<00:00,  1.50it/s][A[A[A[A[A


100%|██████████| 7/7 [00:04<00:00,  1.48it/s][A[A[A


                                             [A[A[A
100%|██████████| 7/7 [00:05<00:00,  1.33it/s][A
                                             [A



 86%|████████▌ | 6/7 [00:04<00:00,  1.23it/s][A[A[A[A

100%|██████████| 7/7 [00:05<00:00,  1.20it/s][A[A

                                             [A[A




100%|██████████| 7/7 [00:04<00:00,  1.50it/s][A[A[A[A[A




                                             [A[A[A[A[A2026-07-03 10:48:35 [WARNING] analysis_v2.data.router: eastmoney.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:48:35 [WARNING] analysis_v2.data.router: eastmoney.get_stock_daily timed out (10.0s), attempt 1/0
2026-07-03 10:48:35 [INFO ] analysis_v2.data.router: get_stock_daily: trying tickflow...
2026-07-03 10:48:35 [ERROR] analysis_v2.data._error: get_stock_daily for 000014.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:35 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000014.SZ




100%|██████████| 7/7 [00:05<00:00,  1.47it/s][A[A[A[A



                                             [A[A[A[A2026-07-03 10:48:36 [INFO ] httpx: HTTP Request: GET https://api.tickflow.org/v1/klines/batch?period=1d&start_time=1577836800000&end_time=1783036800000&adjust=forward&symbols=000001.SZ%2C000002.SZ%2C000004.SZ%2C000005.SZ%2C000006.SZ%2C000007.SZ%2C000008.SZ%2C000009.SZ%2C000010.SZ%2C000011.SZ%2C000012.SZ%2C000014.SZ%2C000016.SZ%2C000017.SZ%2C000019.SZ%2C000020.SZ%2C000021.SZ%2C000025.SZ%2C000026.SZ%2C000027.SZ%2C000028.SZ%2C000029.SZ%2C000030.SZ%2C000031.SZ%2C000032.SZ%2C000034.SZ%2C000035.SZ%2C000036.SZ%2C000037.SZ%2C000039.SZ "HTTP/1.1 403 Forbidden"
2026-07-03 10:48:36 [ERROR] analysis_v2.data.router: tickflow.get_stock_daily failed (fatal): 无日/周/月K线查询批量查询权限
2026-07-03 10:48:36 [INFO ] analysis_v2.data.router: get_stock_daily: trying efinance...
2026-07-03 10:48:36 [ERROR] analysis_v2.data._error: get_stock_daily for 000019.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:36 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000019.SZ
2026-07-03 10:48:37 [ERROR] analysis_v2.data._error: get_stock_daily for 000021.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:37 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000021.SZ
2026-07-03 10:48:37 [ERROR] analysis_v2.data._error: get_stock_daily for 000025.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:37 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000025.SZ
2026-07-03 10:48:38 [ERROR] analysis_v2.data._error: get_stock_daily for 000026.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:38 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000026.SZ
2026-07-03 10:48:38 [ERROR] analysis_v2.data._error: get_stock_daily for 000027.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:38 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000027.SZ
2026-07-03 10:48:39 [ERROR] analysis_v2.data._error: get_stock_daily for 000029.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:39 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000029.SZ
2026-07-03 10:48:39 [ERROR] analysis_v2.data._error: get_stock_daily for 000030.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:39 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000030.SZ
2026-07-03 10:48:40 [ERROR] analysis_v2.data._error: get_stock_daily for 000032.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:40 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000032.SZ
2026-07-03 10:48:41 [ERROR] analysis_v2.data._error: get_stock_daily for 000035.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:41 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000035.SZ
2026-07-03 10:48:41 [ERROR] analysis_v2.data._error: get_stock_daily for 000036.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:41 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000036.SZ
2026-07-03 10:48:42 [ERROR] analysis_v2.data._error: get_stock_daily for 000037.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:48:42 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000037.SZ
2026-07-03 10:48:42 [WARNING] urllib3.connectionpool: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000014&klt=101&fqt=1
2026-07-03 10:48:45 [WARNING] urllib3.connectionpool: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000020&klt=101&fqt=1
2026-07-03 10:48:46 [WARNING] analysis_v2.data.router: efinance.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:48:46 [WARNING] analysis_v2.data.router: efinance.get_stock_daily timed out (10.0s), attempt 1/0
2026-07-03 10:48:46 [INFO ] analysis_v2.data.router: get_stock_daily: all sources exhausted (43.5s), returning empty
2026-07-03 10:48:48 [WARNING] analysis_v2.data.router: storage.get_stock_daily returned empty result
2026-07-03 10:48:48 [INFO ] analysis_v2.data.router: get_stock_daily: trying akshare...
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
  0%|          | 0/7 [00:00<?, ?it/s]
  0%|          | 0/7 [00:00<?, ?it/s][A

  0%|          | 0/7 [00:00<?, ?it/s][A[A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A






  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A 14%|█▍        | 1/7 [00:00<00:04,  1.48it/s]


 14%|█▍        | 1/7 [00:00<00:04,  1.26it/s][A[A[A
 14%|█▍        | 1/7 [00:01<00:06,  1.10s/it][A

 14%|█▍        | 1/7 [00:01<00:06,  1.08s/it][A[A






 14%|█▍        | 1/7 [00:01<00:06,  1.00s/it][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:01<00:06,  1.02s/it][A[A[A[A[A





 14%|█▍        | 1/7 [00:01<00:06,  1.02s/it][A[A[A[A[A[A



 14%|█▍        | 1/7 [00:01<00:06,  1.05s/it][A[A[A[A 29%|██▊       | 2/7 [00:01<00:03,  1.36it/s]
 29%|██▊       | 2/7 [00:01<00:04,  1.22it/s][A






 29%|██▊       | 2/7 [00:01<00:04,  1.12it/s][A[A[A[A[A[A[A


 29%|██▊       | 2/7 [00:02<00:05,  1.04s/it][A[A[A





 29%|██▊       | 2/7 [00:01<00:04,  1.06it/s][A[A[A[A[A[A




 29%|██▊       | 2/7 [00:02<00:05,  1.00s/it][A[A[A[A[A

 29%|██▊       | 2/7 [00:02<00:05,  1.11s/it][A[A 43%|████▎     | 3/7 [00:02<00:03,  1.19it/s]



 29%|██▊       | 2/7 [00:02<00:05,  1.07s/it][A[A[A[A
 43%|████▎     | 3/7 [00:02<00:03,  1.33it/s][A






 43%|████▎     | 3/7 [00:02<00:03,  1.30it/s][A[A[A[A[A[A[A




 43%|████▎     | 3/7 [00:02<00:03,  1.18it/s][A[A[A[A[A


 43%|████▎     | 3/7 [00:03<00:04,  1.07s/it][A[A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.09it/s]

 43%|████▎     | 3/7 [00:03<00:04,  1.11s/it][A[A





 43%|████▎     | 3/7 [00:03<00:04,  1.10s/it][A[A[A[A[A[A



 43%|████▎     | 3/7 [00:03<00:04,  1.08s/it][A[A[A[A
 57%|█████▋    | 4/7 [00:03<00:02,  1.15it/s][A






 57%|█████▋    | 4/7 [00:03<00:02,  1.27it/s][A[A[A[A[A[A[A




 57%|█████▋    | 4/7 [00:03<00:02,  1.26it/s][A[A[A[A[A


 57%|█████▋    | 4/7 [00:03<00:02,  1.15it/s][A[A[A

 57%|█████▋    | 4/7 [00:04<00:03,  1.02s/it][A[A
 71%|███████▏  | 5/7 [00:04<00:01,  1.15it/s][A





 57%|█████▋    | 4/7 [00:04<00:03,  1.06s/it][A[A[A[A[A[A 71%|███████▏  | 5/7 [00:04<00:01,  1.02it/s]






 71%|███████▏  | 5/7 [00:04<00:01,  1.18it/s][A[A[A[A[A[A[A




 71%|███████▏  | 5/7 [00:04<00:01,  1.23it/s][A[A[A[A[A



 57%|█████▋    | 4/7 [00:04<00:03,  1.06s/it][A[A[A[A


 71%|███████▏  | 5/7 [00:04<00:01,  1.18it/s][A[A[A
 86%|████████▌ | 6/7 [00:05<00:00,  1.24it/s][A

 71%|███████▏  | 5/7 [00:05<00:01,  1.06it/s][A[A






 86%|████████▌ | 6/7 [00:04<00:00,  1.24it/s][A[A[A[A[A[A[A 86%|████████▌ | 6/7 [00:05<00:00,  1.04it/s]





 71%|███████▏  | 5/7 [00:05<00:02,  1.03s/it][A[A[A[A[A[A



 71%|███████▏  | 5/7 [00:05<00:02,  1.04s/it][A[A[A[A


 86%|████████▌ | 6/7 [00:05<00:00,  1.15it/s][A[A[A




 86%|████████▌ | 6/7 [00:05<00:00,  1.12it/s][A[A[A[A[A
100%|██████████| 7/7 [00:05<00:00,  1.38it/s][A
                                             [A






100%|██████████| 7/7 [00:05<00:00,  1.42it/s][A[A[A[A[A[A[A






                                             [A[A[A[A[A[A[A



 86%|████████▌ | 6/7 [00:05<00:00,  1.19it/s][A[A[A[A100%|██████████| 7/7 [00:06<00:00,  1.13it/s]                                             

 86%|████████▌ | 6/7 [00:06<00:01,  1.04s/it][A[A  0%|          | 0/7 [00:00<?, ?it/s]





 86%|████████▌ | 6/7 [00:06<00:01,  1.05s/it][A[A[A[A[A[A




100%|██████████| 7/7 [00:06<00:00,  1.08it/s][A[A[A[A[A




                                             [A[A[A[A[A


100%|██████████| 7/7 [00:06<00:00,  1.08it/s][A[A[A


                                             [A[A[A



100%|██████████| 7/7 [00:06<00:00,  1.24it/s][A[A[A[A



                                             [A[A[A[A

100%|██████████| 7/7 [00:06<00:00,  1.16it/s][A[A

                                             [A[A





100%|██████████| 7/7 [00:07<00:00,  1.07it/s][A[A[A[A[A[A 14%|█▍        | 1/7 [00:00<00:05,  1.16it/s]





                                             [A[A[A[A[A[A
  0%|          | 0/7 [00:00<?, ?it/s][A

  0%|          | 0/7 [00:00<?, ?it/s][A[A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A

 14%|█▍        | 1/7 [00:00<00:05,  1.09it/s][A[A 29%|██▊       | 2/7 [00:02<00:05,  1.13s/it]

 29%|██▊       | 2/7 [00:01<00:02,  1.77it/s][A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A2026-07-03 10:48:58 [WARNING] analysis_v2.data.router: akshare.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:48:58 [WARNING] analysis_v2.data.router: akshare.get_stock_daily timed out (10.0s), attempt 1/0
2026-07-03 10:48:58 [ERROR] analysis_v2.data._error: get_stock_daily_sina (falling back to tx) for ['000042.SZ', '000045.SZ', '000048.SZ', '000049.SZ', '000050.SZ', '000055.SZ', '000056.SZ', '000058.SZ', '000059.SZ', '000060.SZ', '000061.SZ', '000062.SZ', '000063.SZ', '000065.SZ', '000066.SZ', '000068.SZ', '000069.SZ', '000070.SZ', '000078.SZ', '000088.SZ', '000089.SZ', '000090.SZ', '000096.SZ', '000099.SZ', '000100.SZ', '000151.SZ', '000153.SZ', '000155.SZ', '000156.SZ', '000157.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'



 14%|█▍        | 1/7 [00:01<00:09,  1.56s/it][A[A[A
 14%|█▍        | 1/7 [00:01<00:10,  1.68s/it][A2026-07-03 10:48:58 [ERROR] analysis_v2.data._error: get_stock_daily_sina fallback for ['000042.SZ', '000045.SZ', '000048.SZ', '000049.SZ', '000050.SZ', '000055.SZ', '000056.SZ', '000058.SZ', '000059.SZ', '000060.SZ', '000061.SZ', '000062.SZ', '000063.SZ', '000065.SZ', '000066.SZ', '000068.SZ', '000069.SZ', '000070.SZ', '000078.SZ', '000088.SZ', '000089.SZ', '000090.SZ', '000096.SZ', '000099.SZ', '000100.SZ', '000151.SZ', '000153.SZ', '000155.SZ', '000156.SZ', '000157.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'







  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A



 14%|█▍        | 1/7 [00:01<00:10,  1.81s/it][A[A[A[A2026-07-03 10:48:58 [ERROR] analysis_v2.data._error: get_stock_daily_tx for ['000042.SZ', '000045.SZ', '000048.SZ', '000049.SZ', '000050.SZ', '000055.SZ', '000056.SZ', '000058.SZ', '000059.SZ', '000060.SZ', '000061.SZ', '000062.SZ', '000063.SZ', '000065.SZ', '000066.SZ', '000068.SZ', '000069.SZ', '000070.SZ', '000078.SZ', '000088.SZ', '000089.SZ', '000090.SZ', '000096.SZ', '000099.SZ', '000100.SZ', '000151.SZ', '000153.SZ', '000155.SZ', '000156.SZ', '000157.SZ'] failed (unknown, AttributeError): 'list' object has no attribute 'startswith'





 14%|█▍        | 1/7 [00:01<00:10,  1.83s/it][A[A[A[A[A2026-07-03 10:48:59 [INFO ] analysis_v2.data.router: get_stock_daily: trying tushare...


 43%|████▎     | 3/7 [00:02<00:02,  1.43it/s][A[A 43%|████▎     | 3/7 [00:03<00:04,  1.09s/it]





 14%|█▍        | 1/7 [00:00<00:04,  1.24it/s][A[A[A[A[A[A


 29%|██▊       | 2/7 [00:02<00:05,  1.03s/it][A[A[A
 29%|██▊       | 2/7 [00:02<00:05,  1.15s/it][A






 14%|█▍        | 1/7 [00:00<00:04,  1.23it/s][A[A[A[A[A[A[A





 29%|██▊       | 2/7 [00:01<00:03,  1.42it/s][A[A[A[A[A[A

 57%|█████▋    | 4/7 [00:02<00:02,  1.40it/s][A[A



 29%|██▊       | 2/7 [00:02<00:06,  1.29s/it][A[A[A[A




 29%|██▊       | 2/7 [00:02<00:06,  1.23s/it][A[A[A[A[A


 43%|████▎     | 3/7 [00:03<00:03,  1.04it/s][A[A[A 57%|█████▋    | 4/7 [00:04<00:03,  1.05s/it]
 43%|████▎     | 3/7 [00:03<00:03,  1.04it/s][A





 43%|████▎     | 3/7 [00:02<00:03,  1.31it/s][A[A[A[A[A[A






 29%|██▊       | 2/7 [00:01<00:04,  1.12it/s][A[A[A[A[A[A[A

 71%|███████▏  | 5/7 [00:03<00:01,  1.30it/s][A[A



 43%|████▎     | 3/7 [00:03<00:04,  1.09s/it][A[A[A[A




 43%|████▎     | 3/7 [00:03<00:04,  1.10s/it][A[A[A[A[A 71%|███████▏  | 5/7 [00:04<00:01,  1.06it/s]


 57%|█████▋    | 4/7 [00:03<00:02,  1.09it/s][A[A[A
 57%|█████▋    | 4/7 [00:04<00:02,  1.06it/s][A





 57%|█████▋    | 4/7 [00:02<00:02,  1.44it/s][A[A[A[A[A[A

 86%|████████▌ | 6/7 [00:04<00:00,  1.43it/s][A[A### 数据同步结果

**`data sync daily`**: 8 阶段下载（stock_daily / index_daily / fund_nav / 限售解禁等）。
- 5782 只股票的网络同步中遇到 eastmoney 连接超时，自动 fallback Tencent
- 耗时受网络限制，典型情况几十分钟 ~ 几小时
- `data auto-update`（智能增量）通常比 `sync` 快很多，只补缺失日期

---

## 总结

### 命令状态总览

| # | 命令 | 耗时 | 状态 |
|---|------|------|------|
| 1 | pool HS300 | <3s | ✅ 300 成分股 |
| 2 | signal list | <3s | ✅ 175 信号 |
| 3 | data meta | <3s | ✅ 13 数据源 |
| 4 | research dedup --threshold 0.7 --json | <3s | ✅ 10 冠军因子→保留 3 个 |
| 5 | research tear-sheet | <3s | ⚠️ 生成报告零指标（需预计算因子缓存） |
| 6 | research mine-eval (IC) | ~10s | ✅ 5 因子 IC 分析 |
| 6b | research mine-eval (IC+回测) | ~11s | ✅ 5 因子 IC + 分档回测 |
| 7 | market-assessment | ~5s | ✅ 4/8 FDR 显著 |
| 8 | research weekly | ~25s | ⚠️ Step1 ✅，Step2 复合研究路径需修复 |
| 9 | research champions --backtest | <5s | ⚠️ 需预计算因子缓存，替代方案为 mine-eval |
| 10 | signal detect | ~107s | ✅ 布林带未触发信号（含首次 3GB session 缓存构建） |
| 11 | data sync daily | 网络异步 | ⚠️ 5782 只股票网络下载中，自动 fallback |

### 修复的 Bug

| # | 文件 | 问题 | 修复 |
|---|------|------|------|
| 1 | `analysis_v2/evaluation/statistics/composite/core.py` | `_OUT_DIR` 相对路径少了 `..`，指向 `analysis_v2/data_cache/` | 加了一层 `..` |
| 2 | `analysis_v2/evaluation/statistics/composite/clustering.py` | `squareform` 因浮点精度非对称/NaN 抛 `Distance matrix must be symmetric` | 加 `nan_to_num` + 对称强制 |

### 已知待修复

| # | 文件 | 问题 | 状态 |
|---|------|------|------|
| 3 | `composite/core.py` z-score 路径 | 从 `stock_daily` 加载 parquet 的 glob 找不到文件 | 待排查 |
| 4 | `data/session_cache.py` | 首次调用加载 3GB+ 到内存导致 OOM (exit 139) | 设置 `ANALYSIS_DEFAULT_DATA_SOURCE=storage` 规避 |

 86%|████████▌ | 6/7 [00:05<00:00,  1.11it/s]



 57%|█████▋    | 4/7 [00:04<00:03,  1.09s/it][A[A[A[A


 71%|███████▏  | 5/7 [00:04<00:01,  1.13it/s][A[A[A






 43%|████▎     | 3/7 [00:02<00:04,  1.01s/it][A[A[A[A[A[A[A
 71%|███████▏  | 5/7 [00:04<00:01,  1.14it/s][A




 57%|█████▋    | 4/7 [00:04<00:03,  1.10s/it][A[A[A[A[A





 71%|███████▏  | 5/7 [00:03<00:01,  1.36it/s][A[A[A[A[A[A

100%|██████████| 7/7 [00:05<00:00,  1.36it/s][A[A

                                             [A[A100%|██████████| 7/7 [00:06<00:00,  1.23it/s]                                             


 86%|████████▌ | 6/7 [00:05<00:00,  1.21it/s][A[A[A
 86%|████████▌ | 6/7 [00:05<00:00,  1.19it/s][A






 57%|█████▋    | 4/7 [00:03<00:02,  1.02it/s][A[A[A[A[A[A[A



 71%|███████▏  | 5/7 [00:05<00:02,  1.05s/it][A[A[A[A





 86%|████████▌ | 6/7 [00:04<00:00,  1.33it/s][A[A[A[A[A[A




 71%|███████▏  | 5/7 [00:05<00:02,  1.05s/it][A[A[A[A[A您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
  0%|          | 0/7 [00:00<?, ?it/s]

  0%|          | 0/7 [00:00<?, ?it/s][A[A


100%|██████████| 7/7 [00:06<00:00,  1.14it/s][A[A[A


                                             [A[A[A
100%|██████████| 7/7 [00:06<00:00,  1.08it/s][A
                                             [A






 71%|███████▏  | 5/7 [00:04<00:01,  1.02it/s][A[A[A[A[A[A[A




 86%|████████▌ | 6/7 [00:06<00:01,  1.03s/it][A[A[A[A[A





100%|██████████| 7/7 [00:05<00:00,  1.19it/s][A[A[A[A[A[A





                                             [A[A[A[A[A[A



 86%|████████▌ | 6/7 [00:06<00:01,  1.08s/it][A[A[A[A 14%|█▍        | 1/7 [00:00<00:05,  1.13it/s]

 14%|█▍        | 1/7 [00:00<00:04,  1.49it/s][A[A您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。

  0%|          | 0/7 [00:00<?, ?it/s][A


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A




100%|██████████| 7/7 [00:07<00:00,  1.03s/it][A[A[A[A[A




                                             [A[A[A[A[A 29%|██▊       | 2/7 [00:01<00:04,  1.18it/s]






 86%|████████▌ | 6/7 [00:06<00:01,  1.05s/it][A[A[A[A[A[A[A

 29%|██▊       | 2/7 [00:01<00:03,  1.27it/s][A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A



100%|██████████| 7/7 [00:07<00:00,  1.09s/it][A[A[A[A



                                             [A[A[A[A
 14%|█▍        | 1/7 [00:00<00:05,  1.07it/s][A


 14%|█▍        | 1/7 [00:00<00:04,  1.24it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A






100%|██████████| 7/7 [00:06<00:00,  1.01it/s][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:00<00:05,  1.16it/s][A[A[A[A[A

 43%|████▎     | 3/7 [00:02<00:03,  1.19it/s][A[A 43%|████▎     | 3/7 [00:02<00:03,  1.10it/s]






                                             [A[A[A[A[A[A[A
 29%|██▊       | 2/7 [00:01<00:03,  1.28it/s][A


 29%|██▊       | 2/7 [00:01<00:03,  1.59it/s][A[A[A



 14%|█▍        | 1/7 [00:00<00:04,  1.42it/s][A[A[A[A





 14%|█▍        | 1/7 [00:00<00:03,  1.82it/s][A[A[A[A[A[A




 29%|██▊       | 2/7 [00:01<00:03,  1.40it/s][A[A[A[A[A

 57%|█████▋    | 4/7 [00:03<00:02,  1.29it/s][A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.16it/s]
 43%|████▎     | 3/7 [00:02<00:02,  1.34it/s][A


 43%|████▎     | 3/7 [00:02<00:02,  1.48it/s][A[A[A您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。







  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A



 29%|██▊       | 2/7 [00:01<00:03,  1.39it/s][A[A[A[A





 29%|██▊       | 2/7 [00:01<00:03,  1.58it/s][A[A[A[A[A[A




 43%|████▎     | 3/7 [00:02<00:02,  1.40it/s][A[A[A[A[A 71%|███████▏  | 5/7 [00:04<00:01,  1.23it/s]
 57%|█████▋    | 4/7 [00:03<00:02,  1.36it/s][A

 71%|███████▏  | 5/7 [00:04<00:01,  1.21it/s][A[A


 57%|█████▋    | 4/7 [00:02<00:02,  1.49it/s][A[A[A






 14%|█▍        | 1/7 [00:00<00:04,  1.47it/s][A[A[A[A[A[A[A



 43%|████▎     | 3/7 [00:02<00:02,  1.49it/s][A[A[A[A





 43%|████▎     | 3/7 [00:02<00:02,  1.41it/s][A[A[A[A[A[A




 57%|█████▋    | 4/7 [00:02<00:02,  1.40it/s][A[A[A[A[A
2026-07-03 10:49:08 [WARNING] urllib3.connectionpool: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000036&klt=101&fqt=1
 71%|███████▏  | 5/7 [00:03<00:01,  1.40it/s][A 86%|████████▌ | 6/7 [00:04<00:00,  1.29it/s]


 71%|███████▏  | 5/7 [00:03<00:01,  1.45it/s][A[A[A

 86%|████████▌ | 6/7 [00:04<00:00,  1.21it/s][A[A






 29%|██▊       | 2/7 [00:01<00:03,  1.46it/s][A[A[A[A[A[A[A



 57%|█████▋    | 4/7 [00:02<00:02,  1.49it/s][A[A[A[A2026-07-03 10:49:08 [WARNING] urllib3.connectionpool: Retrying (Retry(total=3, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000036&klt=101&fqt=1






 57%|█████▋    | 4/7 [00:02<00:02,  1.47it/s][A[A[A[A[A[A




 71%|███████▏  | 5/7 [00:03<00:01,  1.48it/s][A[A[A[A[A100%|██████████| 7/7 [00:05<00:00,  1.34it/s]2026-07-03 10:49:08 [WARNING] urllib3.connectionpool: Retrying (Retry(total=2, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000036&klt=101&fqt=1
                                             


 86%|████████▌ | 6/7 [00:04<00:00,  1.47it/s][A[A[A






 43%|████▎     | 3/7 [00:01<00:02,  1.62it/s][A[A[A[A[A[A[A
 86%|████████▌ | 6/7 [00:04<00:00,  1.32it/s][A2026-07-03 10:49:09 [WARNING] analysis_v2.data.router: tushare.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:49:09 [WARNING] urllib3.connectionpool: Retrying (Retry(total=1, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000036&klt=101&fqt=1




2026-07-03 10:49:09 [WARNING] analysis_v2.data.router: tushare.get_stock_daily timed out (10.0s), attempt 1/0
 71%|███████▏  | 5/7 [00:03<00:01,  1.36it/s][A[A[A[A





2026-07-03 10:49:09 [INFO ] analysis_v2.data.router: get_stock_daily: trying eastmoney...
 71%|███████▏  | 5/7 [00:03<00:01,  1.46it/s][A[A[A[A[A[A

100%|██████████| 7/7 [00:05<00:00,  1.17it/s][A[A




 86%|████████▌ | 6/7 [00:04<00:00,  1.43it/s][A[A[A[A[A

                                             [A[A


100%|██████████| 7/7 [00:04<00:00,  1.58it/s][A[A[A


                                             [A[A[A您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
  0%|          | 0/7 [00:00<?, ?it/s]
100%|██████████| 7/7 [00:05<00:00,  1.32it/s][A
                                             [A






 57%|█████▋    | 4/7 [00:02<00:02,  1.42it/s][A[A[A[A[A[A[A




100%|██████████| 7/7 [00:04<00:00,  1.41it/s][A[A[A[A[A




                                             [A[A[A[A[A



 86%|████████▌ | 6/7 [00:04<00:00,  1.32it/s][A[A[A[A





 86%|████████▌ | 6/7 [00:04<00:00,  1.39it/s][A[A[A[A[A[A您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。

  0%|          | 0/7 [00:00<?, ?it/s][A

### 智能增量更新

```bash
analysis-v2 data auto-update
```

### 结果



  0%|          | 0/7 [00:00<?, ?it/s][A[A 14%|█▍        | 1/7 [00:00<00:05,  1.07it/s]


  0%|          | 0/7 [00:00<?, ?it/s][A[A[A






 71%|███████▏  | 5/7 [00:03<00:01,  1.17it/s][A[A[A[A[A[A[A




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A



100%|██████████| 7/7 [00:05<00:00,  1.27it/s][A[A[A[A



                                             [A[A[A[A





100%|██████████| 7/7 [00:05<00:00,  1.31it/s][A[A[A[A[A[A





                                             [A[A[A[A[A[A2026-07-03 10:49:11 [ERROR] analysis_v2.data._error: get_stock_daily for 000045.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:11 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000045.SZ




  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A 29%|██▊       | 2/7 [00:01<00:04,  1.06it/s]


 14%|█▍        | 1/7 [00:00<00:04,  1.25it/s][A[A[A
 14%|█▍        | 1/7 [00:01<00:06,  1.15s/it][A






 86%|████████▌ | 6/7 [00:04<00:00,  1.15it/s][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:00<00:05,  1.14it/s][A[A[A[A[A

 14%|█▍        | 1/7 [00:01<00:07,  1.20s/it][A[A 43%|████▎     | 3/7 [00:02<00:03,  1.19it/s]


 29%|██▊       | 2/7 [00:01<00:04,  1.21it/s][A[A[A



 14%|█▍        | 1/7 [00:00<00:05,  1.11it/s][A[A[A[A
 29%|██▊       | 2/7 [00:02<00:05,  1.01s/it][A






100%|██████████| 7/7 [00:05<00:00,  1.17it/s][A[A[A[A[A[A[A




 29%|██▊       | 2/7 [00:01<00:04,  1.17it/s][A[A[A[A[A






                                             [A[A[A[A[A[A[A

 29%|██▊       | 2/7 [00:02<00:04,  1.01it/s][A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.27it/s]


 43%|████▎     | 3/7 [00:02<00:03,  1.33it/s][A[A[A
 43%|████▎     | 3/7 [00:02<00:03,  1.11it/s][A

 43%|████▎     | 3/7 [00:02<00:03,  1.16it/s][A[A




 43%|████▎     | 3/7 [00:02<00:03,  1.22it/s][A[A[A[A[A



 29%|██▊       | 2/7 [00:01<00:04,  1.13it/s][A[A[A[A2026-07-03 10:49:13 [ERROR] analysis_v2.data._error: get_stock_daily for 000049.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:13 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000049.SZ



 57%|█████▋    | 4/7 [00:03<00:02,  1.24it/s][A[A[A 71%|███████▏  | 5/7 [00:04<00:01,  1.12it/s]

 57%|█████▋    | 4/7 [00:03<00:02,  1.21it/s][A[A
 57%|█████▋    | 4/7 [00:03<00:02,  1.12it/s][A




 57%|█████▋    | 4/7 [00:03<00:02,  1.21it/s][A[A[A[A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.15it/s][A[A[A[A2026-07-03 10:49:14 [ERROR] analysis_v2.data._error: get_stock_daily for 000050.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:14 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000050.SZ
 86%|████████▌ | 6/7 [00:04<00:00,  1.37it/s]




 71%|███████▏  | 5/7 [00:04<00:01,  1.20it/s][A[A[A[A[A



 57%|█████▋    | 4/7 [00:03<00:02,  1.15it/s][A[A[A[A

 71%|███████▏  | 5/7 [00:04<00:01,  1.15it/s][A[A
 71%|███████▏  | 5/7 [00:04<00:01,  1.12it/s][A2026-07-03 10:49:15 [INFO ] analysis_v2.cli: CMD: /Users/fengzhi/.pyenv/versions/3.12.0/bin/analysis-v2 data auto-update
2026-07-03 10:49:15 [INFO ] analysis_v2.cli: run_id=data_auto-update_20260703_104915_2a4e5b domain=data command=auto-update log_dir=/Users/fengzhi/Downloads/git2/analysis_v2/logs/data/data_auto-update_20260703_104915_2a4e5b



 71%|███████▏  | 5/7 [00:04<00:01,  1.11it/s][A[A[A100%|██████████| 7/7 [00:05<00:00,  1.42it/s]                                             




 86%|████████▌ | 6/7 [00:04<00:00,  1.34it/s][A[A[A[A[A2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: Loaded 5782 symbols


 86%|████████▌ | 6/7 [00:05<00:00,  1.24it/s][A[A
 86%|████████▌ | 6/7 [00:05<00:00,  1.21it/s][A



 71%|███████▏  | 5/7 [00:04<00:01,  1.22it/s][A[A[A[A


 86%|████████▌ | 6/7 [00:04<00:00,  1.20it/s][A[A[A2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher:   ah_premium: latest=2026-05-08, 55 missing dates: 2026-05-09 .. 2026-07-02
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-09, end=2026-05-09, tables=['ah_premium'] ===
2026-07-03 10:49:15 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-10, end=2026-05-10, tables=['ah_premium'] ===
2026-07-03 10:49:15 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-11, end=2026-05-11, tables=['ah_premium'] ===
2026-07-03 10:49:15 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:15 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-12, end=2026-05-12, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-13, end=2026-05-13, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-14, end=2026-05-14, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-15, end=2026-05-15, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-16, end=2026-05-16, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-17, end=2026-05-17, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-18, end=2026-05-18, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-19, end=2026-05-19, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-20, end=2026-05-20, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-21, end=2026-05-21, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-22, end=2026-05-22, tables=['ah_premium'] ===





100%|██████████| 7/7 [00:05<00:00,  1.41it/s][A[A[A[A[A




                                             [A[A[A[A[A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-23, end=2026-05-23, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-24, end=2026-05-24, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-25, end=2026-05-25, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-26, end=2026-05-26, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-27, end=2026-05-27, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-28, end=2026-05-28, tables=['ah_premium'] ===


100%|██████████| 7/7 [00:05<00:00,  1.32it/s][A[A

                                             [A[A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-29, end=2026-05-29, tables=['ah_premium'] ===



100%|██████████| 7/7 [00:05<00:00,  1.30it/s][A[A[A


                                             [A[A[A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-30, end=2026-05-30, tables=['ah_premium'] ===

100%|██████████| 7/7 [00:05<00:00,  1.29it/s][A
                                             [A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-05-31, end=2026-05-31, tables=['ah_premium'] ===




 86%|████████▌ | 6/7 [00:04<00:00,  1.29it/s][A[A[A[A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-01, end=2026-06-01, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-02, end=2026-06-02, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-03, end=2026-06-03, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-04, end=2026-06-04, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-05, end=2026-06-05, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-06, end=2026-06-06, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-07, end=2026-06-07, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-08, end=2026-06-08, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-09, end=2026-06-09, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-10, end=2026-06-10, tables=['ah_premium'] ===




100%|██████████| 7/7 [00:05<00:00,  1.63it/s][A[A[A[A



                                             [A[A[A[A2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-11, end=2026-06-11, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-12, end=2026-06-12, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-13, end=2026-06-13, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-14, end=2026-06-14, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-15, end=2026-06-15, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-16, end=2026-06-16, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-17, end=2026-06-17, tables=['ah_premium'] ===
2026-07-03 10:49:16 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:16 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-18, end=2026-06-18, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-19, end=2026-06-19, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-20, end=2026-06-20, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-21, end=2026-06-21, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-22, end=2026-06-22, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-23, end=2026-06-23, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-24, end=2026-06-24, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-25, end=2026-06-25, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-26, end=2026-06-26, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-27, end=2026-06-27, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-28, end=2026-06-28, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-29, end=2026-06-29, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-30, end=2026-06-30, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-07-01, end=2026-07-01, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-07-02, end=2026-07-02, tables=['ah_premium'] ===
2026-07-03 10:49:17 [INFO ] analysis_v2.core.store.manager: Upsert 189 rows to table=ah_premium partition=2026-05-08
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: [1/1] ah_premium done
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === All done ===
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher:   analyst_report: latest=2026-06-05, 27 missing dates: 2026-06-06 .. 2026-07-02
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher: === Fetch mode: start=2026-06-06, end=2026-06-06, tables=['analyst_report'] ===
2026-07-03 10:49:17 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:17 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
2026-07-03 10:49:17 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:17 [INFO ] analysis_v2.data.router: get_analyst_report: trying tushare...
2026-07-03 10:49:17 [WARNING] analysis_v2.data.tushare_adapter: get_analyst_report (tushare): 抱歉，您没有接口(research_report)访问权限，权限的具体详情访问：https://tushare.pro/document/1?doc_id=108。
2026-07-03 10:49:17 [WARNING] analysis_v2.data.router: tushare.get_analyst_report returned empty result
2026-07-03 10:49:17 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:17 [INFO ] analysis_v2.data_download.fetcher:   analyst_report: concurrent fetch 5782 symbols (workers=4, batch=100)
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/3 [00:00<?, ?it/s]2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
 33%|███▎      | 1/3 [00:00<00:00,  6.17it/s]
0it [00:00, ?it/s][A
                  [A2026-07-03 10:49:18 [ERROR] analysis_v2.data._error: get_analyst_report for 000004.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: trying tushare...
2026-07-03 10:49:18 [WARNING] analysis_v2.data.tushare_adapter: get_analyst_report (tushare): 抱歉，您没有接口(research_report)访问权限，权限的具体详情访问：https://tushare.pro/document/1?doc_id=108。
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: tushare.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
 67%|██████▋   | 2/3 [00:00<00:00,  6.21it/s]2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 3/3 [00:00<00:00,  7.00it/s]                                             2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.8s)
0it [00:00, ?it/s]                  2026-07-03 10:49:18 [ERROR] analysis_v2.data._error: get_analyst_report for 000005.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: trying tushare...
2026-07-03 10:49:18 [WARNING] analysis_v2.data.tushare_adapter: get_analyst_report (tushare): 抱歉，您没有接口(research_report)访问权限，权限的具体详情访问：https://tushare.pro/document/1?doc_id=108。
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: tushare.get_analyst_report returned empty result
2026-07-03 10:49:18 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:18 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  8.27it/s]                                             2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:19 [ERROR] analysis_v2.data._error: get_analyst_report for 000007.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: eastmoney.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: eastmoney.get_stock_daily timed out (10.0s), attempt 1/0
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_stock_daily: trying tickflow...
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]
0it [00:00, ?it/s][A
                  [A2026-07-03 10:49:19 [ERROR] analysis_v2.data._error: get_analyst_report for 000009.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
100%|██████████| 1/1 [00:00<00:00,  6.87it/s]                                             2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.6s)
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:19 [ERROR] analysis_v2.data._error: get_stock_daily for 000068.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:19 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000068.SZ
2026-07-03 10:49:19 [INFO ] httpx: HTTP Request: GET https://api.tickflow.org/v1/klines/batch?period=1d&start_time=1577836800000&end_time=1783036800000&adjust=forward&symbols=000042.SZ%2C000045.SZ%2C000048.SZ%2C000049.SZ%2C000050.SZ%2C000055.SZ%2C000056.SZ%2C000058.SZ%2C000059.SZ%2C000060.SZ%2C000061.SZ%2C000062.SZ%2C000063.SZ%2C000065.SZ%2C000066.SZ%2C000068.SZ%2C000069.SZ%2C000070.SZ%2C000078.SZ%2C000088.SZ%2C000089.SZ%2C000090.SZ%2C000096.SZ%2C000099.SZ%2C000100.SZ%2C000151.SZ%2C000153.SZ%2C000155.SZ%2C000156.SZ%2C000157.SZ "HTTP/1.1 403 Forbidden"
2026-07-03 10:49:19 [ERROR] analysis_v2.data.router: tickflow.get_stock_daily failed (fatal): 无日/周/月K线查询批量查询权限
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_stock_daily: trying efinance...
0it [00:00, ?it/s]                  2026-07-03 10:49:19 [ERROR] analysis_v2.data._error: get_analyst_report for 000010.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:19 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:19 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:19 [WARNING] urllib3.connectionpool: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) after connection broken by 'RemoteDisconnected('Remote end closed connection without response')': /api/qt/stock/kline/get?fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5%2Cf6%2Cf7%2Cf8%2Cf9%2Cf10%2Cf11%2Cf12%2Cf13&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58%2Cf59%2Cf60%2Cf61&beg=19000101&end=20500101&rtntype=6&secid=0.000042&klt=101&fqt=1
2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
0it [00:00, ?it/s]                  2026-07-03 10:49:20 [ERROR] analysis_v2.data._error: get_analyst_report for 000011.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  7.73it/s]                                             2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:20 [ERROR] analysis_v2.data._error: get_analyst_report for 000014.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:20 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:20 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  6.96it/s]                                             2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:21 [ERROR] analysis_v2.data._error: get_analyst_report for 000017.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
0it [00:00, ?it/s]                  2026-07-03 10:49:21 [ERROR] analysis_v2.data._error: get_analyst_report for 000019.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
0it [00:00, ?it/s]                  2026-07-03 10:49:21 [ERROR] analysis_v2.data._error: get_analyst_report for 000020.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:21 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:21 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:22 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:22 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
100%|██████████| 1/1 [00:00<00:00,  7.86it/s]                                             2026-07-03 10:49:22 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:22 [ERROR] analysis_v2.data._error: get_analyst_report for 000025.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:22 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:22 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:22 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:22 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  6.76it/s]                                             2026-07-03 10:49:22 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
2026-07-03 10:49:22 [ERROR] analysis_v2.data._error: get_stock_daily for 000096.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:22 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000096.SZ
  0%|          | 0/1 [00:00<?, ?it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
100%|██████████| 1/1 [00:00<00:00,  7.77it/s]                                             2026-07-03 10:49:22 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
2026-07-03 10:49:22 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:22 [ERROR] analysis_v2.data._error: get_stock_daily for 000099.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:22 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000099.SZ
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:23 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.66it/s]                                             2026-07-03 10:49:23 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:23 [ERROR] analysis_v2.data._error: get_analyst_report for 000029.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:23 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:23 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:23 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:23 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:23 [ERROR] analysis_v2.data._error: get_stock_daily for 000100.SZ failed (unknown, ConnectionError): ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))
2026-07-03 10:49:23 [WARNING] analysis_v2.data.eastmoney_adapter: eastmoney daily API failed, falling back to Tencent for 000100.SZ
  0%|          | 0/1 [00:00<?, ?it/s]100%|██████████| 1/1 [00:00<00:00,  5.26it/s]                                             2026-07-03 10:49:23 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
2026-07-03 10:49:23 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:23 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  8.39it/s]                                             2026-07-03 10:49:23 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
  0%|          | 0/1 [00:00<?, ?it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:24 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.22it/s]                                             2026-07-03 10:49:24 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:24 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  5.83it/s]                                             2026-07-03 10:49:24 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:24 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
100%|██████████| 1/1 [00:00<00:00,  6.63it/s]                                             2026-07-03 10:49:24 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:24 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.36it/s]                                             2026-07-03 10:49:24 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:24 [ERROR] analysis_v2.data._error: get_analyst_report for 000037.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:24 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:24 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:25 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:25 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:25 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:25 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  6.11it/s]                                             2026-07-03 10:49:25 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
0it [00:00, ?it/s]                  2026-07-03 10:49:25 [ERROR] analysis_v2.data._error: get_analyst_report for 000042.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:25 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:25 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:25 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:25 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.13it/s]                                             /Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:25 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.45it/s]                                             2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.26it/s]                                             2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.05it/s]                                             2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:26 [ERROR] analysis_v2.data._error: get_analyst_report for 000055.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
0it [00:00, ?it/s]                  2026-07-03 10:49:26 [ERROR] analysis_v2.data._error: get_analyst_report for 000056.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:26 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:26 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:27 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
0it [00:00, ?it/s]                  2026-07-03 10:49:27 [ERROR] analysis_v2.data._error: get_analyst_report for 000058.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:27 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:27 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:27 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  6.81it/s]                                             2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:27 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.52it/s]                                             2026-07-03 10:49:27 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:28 [ERROR] analysis_v2.data._error: get_analyst_report for 000061.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:28 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:28 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:28 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:28 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]100%|██████████| 1/1 [00:00<00:00,  8.13it/s]                                             2026-07-03 10:49:28 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
2026-07-03 10:49:28 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
  0%|          | 0/3 [00:00<?, ?it/s]2026-07-03 10:49:28 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result

  0%|          | 0/1 [00:00<?, ?it/s][A 33%|███▎      | 1/3 [00:00<00:00,  5.28it/s]
100%|██████████| 1/1 [00:00<00:00,  6.97it/s][A
                                             [A2026-07-03 10:49:28 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
 67%|██████▋   | 2/3 [00:00<00:00,  5.24it/s]/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
100%|██████████| 3/3 [00:00<00:00,  5.80it/s]                                             2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.8s)
2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
0it [00:00, ?it/s]                  2026-07-03 10:49:29 [ERROR] analysis_v2.data._error: get_analyst_report for 000068.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.2s), returning empty
2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  7.05it/s]                                             2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
/Users/fengzhi/.pyenv/versions/3.12.0/lib/python3.12/site-packages/tushare/pro/data_pro.py:130: FutureWarning: Series.fillna with 'method' is deprecated and will raise in a future version. Use obj.ffill() or obj.bfill() instead.
  data['adj_factor'] = data['adj_factor'].fillna(method='bfill')
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: efinance.get_stock_daily timed out (10.0s) and could not be cancelled — thread still running
2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: efinance.get_stock_daily timed out (10.0s), attempt 1/0
2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_stock_daily: all sources exhausted (43.7s), returning empty
2026-07-03 10:49:29 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.95it/s]                                             2026-07-03 10:49:29 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:30 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  7.48it/s]                                             2026-07-03 10:49:30 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:30 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result

  0%|          | 0/1 [00:00<?, ?it/s][A100%|██████████| 1/1 [00:00<00:00,  3.08it/s]                                             2026-07-03 10:49:30 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.6s)

100%|██████████| 1/1 [00:00<00:00,  6.96it/s][A
                                             [A2026-07-03 10:49:30 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:30 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:30 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  8.44it/s]                                             2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
0it [00:00, ?it/s]                  2026-07-03 10:49:31 [ERROR] analysis_v2.data._error: get_analyst_report for 000096.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: storage.get_stock_daily returned empty result
2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_stock_daily: trying akshare...
2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  6.12it/s]                                             2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
您的token不对，请确认。
  0%|          | 0/7 [00:00<?, ?it/s]
0it [00:00, ?it/s][A
                  [A2026-07-03 10:49:31 [ERROR] analysis_v2.data._error: get_analyst_report for 000151.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
100%|██████████| 1/1 [00:00<00:00,  5.54it/s]                                             2026-07-03 10:49:31 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
2026-07-03 10:49:31 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result

  0%|          | 0/7 [00:00<?, ?it/s][A

  0%|          | 0/7 [00:00<?, ?it/s][A[A0it [00:00, ?it/s]                  2026-07-03 10:49:32 [ERROR] analysis_v2.data._error: get_analyst_report for 000153.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:32 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:32 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A



  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A2026-07-03 10:49:32 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:32 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A  0%|          | 0/1 [00:00<?, ?it/s]





  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A






  0%|          | 0/7 [00:00<?, ?it/s][A[A[A[A[A[A[A2026-07-03 10:49:32 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:32 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  7.70it/s]                                             2026-07-03 10:49:32 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)
 14%|█▍        | 1/7 [00:00<00:04,  1.39it/s]  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:32 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result


 14%|█▍        | 1/7 [00:00<00:04,  1.44it/s][A[A100%|██████████| 1/1 [00:00<00:00,  7.80it/s]                                             2026-07-03 10:49:32 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
  0%|          | 0/3 [00:00<?, ?it/s]2026-07-03 10:49:32 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result

 14%|█▍        | 1/7 [00:00<00:05,  1.01it/s][A





 14%|█▍        | 1/7 [00:00<00:04,  1.45it/s][A[A[A[A[A[A


 33%|███▎      | 1/3 [00:00<00:00,  5.05it/s] 14%|█▍        | 1/7 [00:00<00:05,  1.07it/s][A[A[A
  0%|          | 0/1 [00:00<?, ?it/s][A






 14%|█▍        | 1/7 [00:00<00:04,  1.30it/s][A[A[A[A[A[A[A




 14%|█▍        | 1/7 [00:00<00:05,  1.15it/s][A[A[A[A[A



 14%|█▍        | 1/7 [00:01<00:06,  1.03s/it][A[A[A[A2026-07-03 10:49:33 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
 67%|██████▋   | 2/3 [00:00<00:00,  5.67it/s]
100%|██████████| 1/1 [00:00<00:00,  6.65it/s][A
                                             [A2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)

0it [00:00, ?it/s][A
                  [A2026-07-03 10:49:33 [ERROR] analysis_v2.data._error: get_analyst_report for 000159.SZ failed (unknown, KeyError): 'infoCode'
2026-07-03 10:49:33 [WARNING] analysis_v2.data.router: akshare.get_analyst_report returned empty result
2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: all sources exhausted (0.3s), returning empty
100%|██████████| 3/3 [00:00<00:00,  6.51it/s]                                             2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.8s)
 29%|██▊       | 2/7 [00:01<00:04,  1.17it/s]2026-07-03 10:49:33 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
  0%|          | 0/1 [00:00<?, ?it/s]





 29%|██▊       | 2/7 [00:01<00:03,  1.57it/s][A[A[A[A[A[A2026-07-03 10:49:33 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: trying akshare...
100%|██████████| 1/1 [00:00<00:00,  7.48it/s]                                             2026-07-03 10:49:33 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)

 29%|██▊       | 2/7 [00:01<00:04,  1.10it/s][A  0%|          | 0/1 [00:00<?, ?it/s]

 29%|██▊       | 2/7 [00:01<00:04,  1.07it/s][A[A


 29%|██▊       | 2/7 [00:01<00:04,  1.15it/s][A[A[A2026-07-03 10:49:34 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  6.70it/s]                                             2026-07-03 10:49:34 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)




 29%|██▊       | 2/7 [00:01<00:04,  1.06it/s][A[A[A[A






 29%|██▊       | 2/7 [00:01<00:04,  1.16it/s][A[A[A[A[A[A[A




 29%|██▊       | 2/7 [00:01<00:04,  1.13it/s][A[A[A[A[A 43%|████▎     | 3/7 [00:02<00:03,  1.28it/s]  0%|          | 0/3 [00:00<?, ?it/s]2026-07-03 10:49:34 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result

 43%|████▎     | 3/7 [00:02<00:02,  1.39it/s][A 33%|███▎      | 1/3 [00:00<00:00,  5.26it/s]
  0%|          | 0/2 [00:00<?, ?it/s][A 67%|██████▋   | 2/3 [00:00<00:00,  5.61it/s]
 50%|█████     | 1/2 [00:00<00:00,  5.34it/s][A

 43%|████▎     | 3/7 [00:02<00:03,  1.21it/s][A[A2026-07-03 10:49:34 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result






 43%|████▎     | 3/7 [00:02<00:03,  1.24it/s][A[A[A[A[A[A100%|██████████| 3/3 [00:00<00:00,  6.06it/s]                                             2026-07-03 10:49:34 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.8s)

100%|██████████| 2/2 [00:00<00:00,  5.86it/s][A
                                             [A2026-07-03 10:49:34 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.6s)
2026-07-03 10:49:34 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
  0%|          | 0/1 [00:00<?, ?it/s]
  0%|          | 0/1 [00:00<?, ?it/s][A




 43%|████▎     | 3/7 [00:02<00:03,  1.13it/s][A[A[A[A[A



 43%|████▎     | 3/7 [00:02<00:03,  1.09it/s][A[A[A[A2026-07-03 10:49:35 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  6.25it/s]                                             2026-07-03 10:49:35 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.7s)

100%|██████████| 1/1 [00:00<00:00,  6.50it/s][A
                                             [A2026-07-03 10:49:35 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)



 43%|████▎     | 3/7 [00:02<00:04,  1.01s/it][A[A[A  0%|          | 0/1 [00:00<?, ?it/s]






 43%|████▎     | 3/7 [00:02<00:04,  1.01s/it][A[A[A[A[A[A[A 57%|█████▋    | 4/7 [00:03<00:02,  1.11it/s]2026-07-03 10:49:35 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result
100%|██████████| 1/1 [00:00<00:00,  8.20it/s]                                             2026-07-03 10:49:35 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.4s)

 57%|█████▋    | 4/7 [00:03<00:02,  1.20it/s][A

 57%|█████▋    | 4/7 [00:03<00:02,  1.23it/s][A[A  0%|          | 0/1 [00:00<?, ?it/s]2026-07-03 10:49:35 [WARNING] analysis_v2.data.router: storage.get_analyst_report returned empty result






 57%|█████▋    | 4/7 [00:03<00:02,  1.18it/s][A[A[A[A[A[A100%|██████████| 1/1 [00:00<00:00,  6.64it/s]                                             2026-07-03 10:49:35 [INFO ] analysis_v2.data.router: get_analyst_report: akshare hit (0.5s)
  0%|          | 0/1 [00:00<?, ?it/s]

**`data auto-update`** 结果：智能增量同步开始，扫描缺失日期自动补数据。
- `ah_premium`: 55 天缺失→已完成（189 行/天）
- `analyst_report`: 5782 只股票并发下载中（akshare 逐个请求，网络限速）
- 数据同步类命令建议留后台跑，和日常分析分离

---

## 最终结论

### 稳定可用的核心链路

```
数据 → 因子 → 信号 → 回测/研究
```

| 链路 | 命令 | 状态 |
|------|------|------|
| 数据探索 | `pool` / `data meta` / `signal list` | ✅ 秒级 |
| 因子 IC 分析 | `research mine-eval` / `dedup` | ✅ 秒级 |
| 因子回测验证 | `mine-eval --backtest` | ✅ 10s |
| 市场评估 | `market-assessment` / `market` / `market-state` | ✅ 秒级 ~ 30s |
| 信号检测 | `signal detect` / `signal scan` | ✅ 首次慢，后续快 |
| 数据同步 | `data auto-update` | ⚠️ 网络异步任务 |

### 需要修复的已知问题

1. **`composite/core.py` 的 z-score 面板路径** — glob 找不到 stock_daily parquet
   - 根本原因：parquet 目录结构或命名与 glob 模式 `date=[2]*/data*.parquet` 不匹配
   - 影响：`research weekly` Step 2（复合研究）无法完成
   
2. **`session_cache.py` 首次加载 3GB 内存** — 改成 lazy load 或跳过大表
   - 影响：`signal detect` 首次调用慢 100s+，内存不足时 SIGSEGV

# 因子差异分析报告（外部因子库 vs 当前系统）

> 外部：`docs/factors/factor_list{,1,2}.md` 三份 markdown 共 25 大类、约 1353 条因子命名
> 系统：`analysis-v2 factor list` 现注册 **1468 个因子**，分属 63 个 category
>
> 匹配规则：因子名 + 中文常见术语英文代号字典（ALIAS）+ intro 子串；因子名为英文/编号型（如 `Alpha101#001`）按字面命中（系统侧 `alpha101_001`）。

## 一、总体对照

| 文档 | 大类数 | 总因子数 | 已命中系统 | 未命中 | 命中率 |
|------|------:|------:|------:|------:|------:|
| factor_list.md | 10 | 500 | 174 | 326 | 34.8% |
| factor_list1.md | 6 | 500 | 136 | 364 | 27.2% |
| factor_list2.md | 9 | 253 | 70 | 183 | 27.7% |
| **合计** | **3** | **1253** | **380** | **873** | **30.3%** |

## 二、factor_list.md 逐大类详情

| 大类 | 因子总数 | 已命中 | 未命中 |
|------|------:|------:|------:|
| 估值因子 | 25 | 11 | 14 |
| 盈利/质量因子 | 56 | 24 | 32 |
| 成长因子 | 47 | 20 | 27 |
| 盈利惊喜因子 | 3 | 0 | 3 |
| 预期成长因子 | 3 | 2 | 1 |
| 效率因子 | 26 | 12 | 14 |
| 规模因子 | 4 | 2 | 2 |
| 杠杆/风险因子 | 54 | 17 | 37 |
| 动量因子 | 43 | 4 | 39 |
| 技术因子 | 239 | 82 | 157 |

### factor_list.md — 未命中因子明细

#### 估值因子（14 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 市盈率剔非 |
| 2 | 企业价值倍数(营收) |
| 3 | 净现金收益率 |
| 4 | 股东收益率 |
| 5 | 自由现金流企业价值比 |
| 6 | 盈利+分红收益率 |
| 7 | 企业价值息税前利润比 |
| 8 | 盈利收益率增强 |
| 9 | 周期调整市盈率 |
| 10 | 盈利账面复合估值因子 |
| 11 | HML账面市值比因子 |
| 12 | 托宾Q值 |
| 13 | 市值非线性偏离 |
| 14 | 去杠杆化经营现金流市值比 |

#### 盈利/质量因子（32 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 经营资产回报率TTM |
| 2 | 经营现金回报率 |
| 3 | 营业现金含量 |
| 4 | 成本收入比 |
| 5 | 销售成本率 |
| 6 | 成本费用利润率 |
| 7 | 单季度净现比 |
| 8 | 单位股价收益能力 |
| 9 | 现金销售比 |
| 10 | 内在增长率 |
| 11 | 股利支付率 |
| 12 | 股利覆盖倍数 |
| 13 | 资本留存率 |
| 14 | 经营现金回收率 |
| 15 | 股东自由现金流占净利 |
| 16 | 股东自由现金流占权益 |
| 17 | 股东自由现金流绝对额 |
| 18 | 分红占经营现金比 |
| 19 | 股利回购合计率 |
| 20 | Fama-French盈利因子 |
| 21 | 营业利润账面价值比 |
| 22 | 经济增加值(EVA) |
| 23 | 现金盈利比 |
| 24 | 盈余波动率 |
| 25 | 盈利持续性 |
| 26 | 盈利加速 |
| 27 | 盈利质量综合得分 |
| 28 | 毛利率长期稳定性 |
| 29 | 营运资本应计率 |
| 30 | 毛利率变化因子 |
| 31 | GP/A毛利润资产比 |
| 32 | 股东盈余市值比率 |

#### 成长因子（27 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 经营活动现金流净额增速 |
| 2 | 研发费用增速 |
| 3 | 毛利增长 |
| 4 | 三费增速 |
| 5 | 经营活动现金流入同比 |
| 6 | 经营活动现金流出同比 |
| 7 | 商誉占比增速 |
| 8 | 固定资产占比增速 |
| 9 | 无形资产占比增速 |
| 10 | 投资性房产占比增速 |
| 11 | 营业收入加速度 |
| 12 | 归母净利润加速度 |
| 13 | 利润留存增长率 |
| 14 | 投资资产比 |
| 15 | 业绩偏离度因子EBIAS |
| 16 | 盈余公告跳空收益 |
| 17 | 资产增长率异象 |
| 18 | 季度异常毛利润率 |
| 19 | 单季度总资产净利率同比变动 |
| 20 | 年度员工总数增长率 |
| 21 | 创新研发强度及产出综合因子 |
| 22 | 预期市盈率调整幅度 |
| 23 | 日盈利市值比率变动 |
| 24 | 质量增长动量 |
| 25 | 季度同比销售收入增长率 |
| 26 | TTM有形资本回报率环比增长率 |
| 27 | 每股净资产同比增速 |

#### 盈利惊喜因子（3 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 标准化未预期盈余 |
| 2 | 标准化未预期营业收入 |
| 3 | 盈利惊喜标准化 |

#### 预期成长因子（1 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 预期营业收入修正 |

#### 效率因子（14 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 固资加在建周转率 |
| 2 | 合同负债周转率 |
| 3 | 应收票据周转率 |
| 4 | 商誉周转 |
| 5 | 投资性房产周转 |
| 6 | 无形资产周转 |
| 7 | 经营资产周转率 |
| 8 | 资本开支折旧比 |
| 9 | 研发强度 |
| 10 | 人力资本效率 |
| 11 | 净运营资本周转率 |
| 12 | 经营性资产效率 |
| 13 | 固定资产现金回收率 |
| 14 | 营运资本变动率 |

#### 规模因子（2 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 对数市值规模因子 |
| 2 | 对数自由流通市值 |

#### 杠杆/风险因子（37 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 权益乘数 |
| 2 | 经营现金流负债比 |
| 3 | 现金流动负债比 |
| 4 | 股东权益比率 |
| 5 | 非流动负债总资产比 |
| 6 | 企业的市场杠杆 |
| 7 | 已获利息倍数 |
| 8 | Sloan应计率 |
| 9 | 存货应收比 |
| 10 | 减值吸收能力 |
| 11 | 利润波动率 |
| 12 | 毛利率波动率 |
| 13 | 杠杆波动 |
| 14 | 现金充足率 |
| 15 | 现金短债缺口 |
| 16 | 经营现金缺口 |
| 17 | 现金流利润偏离 |
| 18 | 现金流与收入匹配 |
| 19 | 应收质量 |
| 20 | 应收占营收变动 |
| 21 | 收入确认风险 |
| 22 | 成本结转风险 |
| 23 | 费用操纵嫌疑 |
| 24 | 经营性应计率 |
| 25 | 资产减值净资产比 |
| 26 | 应付股利压力 |
| 27 | 现金波动率 |
| 28 | 经营现金短债覆盖波动率 |
| 29 | 现金流资产回报率差 |
| 30 | Altman破产风险指数 |
| 31 | Beneish操纵概率综合评分 |
| 32 | 债务期限结构 |
| 33 | 或有负债风险 |
| 34 | 经营杠杆 |
| 35 | 总负债权益比 |
| 36 | Campbell财务困境因子 |
| 37 | KZ融资约束指数 |

#### 动量因子（39 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | n日收益率 |
| 2 | 去近期动量 |
| 3 | 均线条件收益 |
| 4 | 均线反转 |
| 5 | 价格均线偏离 |
| 6 | 月度收益排名 |
| 7 | 周价格排名 |
| 8 | n日价格回归斜率 |
| 9 | n日终极指标 |
| 10 | 单日量价趋势 |
| 11 | 月度量比收益 |
| 12 | 日多空强度 |
| 13 | 空多头力量 |
| 14 | 低波动长动量 |
| 15 | 短期低振幅动量 |
| 16 | 反弹收益率差 |
| 17 | 过滤最小涨跌幅动量 |
| 18 | AncRet波动调整动量 |
| 19 | AncReverse叠波 |
| 20 | 短期反转1M |
| 21 | 残差动量 |
| 22 | 个月正收益占比 |
| 23 | 周新高距离 |
| 24 | 年度路径动量 |
| 25 | 成交量加权动量 |
| 26 | 动量加速度 |
| 27 | 时间序列动量(TSMOM) |
| 28 | 截面动量(CSMOM) |
| 29 | UMD动量因子 |
| 30 | MAX月内极端收益因子 |
| 31 | 勇攀高峰因子 |
| 32 | 灾后重建因子 |
| 33 | 结构化反转因子 |
| 34 | 行业动量-纵向切割：日内与隔夜收益率动量 |
| 35 | 最小收益率 (MinReturn) |
| 36 | 基于排序的动量因子 |
| 37 | 客户加权动量因子-基于销售占比 |
| 38 | 过去K个月累计收益率动量因子 |
| 39 | 月度超额收益季节性反转 |

#### 技术因子（157 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | n日移动均线 |
| 2 | n日指数均线 |
| 3 | 双指数均线 |
| 4 | 三指数均线 |
| 5 | 霍尔均线 |
| 6 | 自适应均线 |
| 7 | 可变指数均线 |
| 8 | 多空均线 |
| 9 | 多周期均线平均 |
| 10 | 三重均线 |
| 11 | 成交量加权均线 |
| 12 | RSI累计版 |
| 13 | RSI均线平滑 |
| 14 | RSI长短周期偏离 |
| 15 | 成交量RSI |
| 16 | 布林线 |
| 17 | 德马克信号计数 |
| 18 | CCI变体 |
| 19 | 多空力量 |
| 20 | 费雪变换(FisherTransform) |
| 21 | 简易波动(EMV) |
| 22 | 市场能量 |
| 23 | 施图卡振荡 |
| 24 | 科波指标 |
| 25 | 知了指标 |
| 26 | Demaker |
| 27 | 海龟通道 |
| 28 | 阻力支撑比 |
| 29 | 九转神奇 |
| 30 | K线力量 |
| 31 | 环境通道 |
| 32 | 斐波那契通道 |
| 33 | 肯通纳通道(Keltner) |
| 34 | 唐奇安通道(Donchian) |
| 35 | 一目均衡 |
| 36 | 均线标准化变化 |
| 37 | 双重平滑RSI |
| 38 | 高低收盘价偏离 |
| 39 | 最低价均线偏离 |
| 40 | 最低价均线比率 |
| 41 | 最高价均线偏离 |
| 42 | 均线标准化信号 |
| 43 | 收盘价均线偏离 |
| 44 | 位移均线信号 |
| 45 | 典型价格EMA偏离 |
| 46 | 加权中心EMA偏离 |
| 47 | 资金趋势因子 |
| 48 | 累积分配因子(ADL) |
| 49 | 指数平滑偏离 |
| 50 | 多周期均线差因子 |
| 51 | 四价均线比率 |
| 52 | 涨跌成交额比 |
| 53 | 价格跳跃因子 |
| 54 | 力量RSI |
| 55 | 成交额动量波动 |
| 56 | 涨跌幅波动量比 |
| 57 | 价格位置EMA |
| 58 | Copp因子 |
| 59 | 科普ATR因子 |
| 60 | 科普变体V3 |
| 61 | RC-BBW-ATR复合因子 |
| 62 | 主力买入占比 |
| 63 | 多周期涨跌幅布林因子 |
| 64 | 四价越界幅度 |
| 65 | 高低位置差异因子 |
| 66 | 双均线嵌套放大因子 |
| 67 | A股溢价率 |
| 68 | 均线多头强度 |
| 69 | 价格相对MA60距离 |
| 70 | 价格通道位置 |
| 71 | 量价背离度 |
| 72 | 累积摆动线(CSI) |
| 73 | 二阶动量加速度 |
| 74 | 主动成交额净额比率 |
| 75 | 分析师目标价调整动量 |
| 76 | 基于振幅阈值的低波动动量累积 |
| 77 | 日内信息不对称强度因子 |
| 78 | 布林买卖意愿比率 |
| 79 | 实体K线一致性买入强度 |
| 80 | 一致性下跌成交量比率 |
| 81 | 实体K线一致性交易强度 |
| 82 | 科波克曲线 |
| 83 | 市场收益率协偏度 (朱剑涛版) |
| 84 | 蔡金波动率指标 |
| 85 | 异同离差乖离率振荡器 |
| 86 | Dimson调整贝塔 |
| 87 | 方向性动量离散指标 |
| 88 | 动态趋向指标(DTMI) |
| 89 | 外资券商关联网络牵引强度因子 |
| 90 | 基金持仓网络牵引强度因子 |
| 91 | 日内收益偏度 |
| 92 | 高频上行已实现波动占比 |
| 93 | 成交额分位数反转强度因子 |
| 94 | 残差偏度 |
| 95 | 收益动量一致性 |
| 96 | 佳庆波动率离散指标 |
| 97 | 成交量动量摆动指标 |
| 98 | 大单成交量价动量 |
| 99 | 开盘时段大单净买入强度标准化均值 |
| 100 | 主力成交同步性 |
| 101 | 最大日收益率(Max Daily Return) |
| 102 | 多周期标准化移动平均动量 |
| 103 | 日区间收益率动量/反转因子 |
| 104 | 日内开盘净委买增额成交额比率 |
| 105 | 开盘后主动买入强度标准化均值 |
| 106 | 新闻共现注意力溢出 |
| 107 | 开盘时段主动买入强度 |
| 108 | 双向价格差分自相关性标准化因子 |
| 109 | 市场反应滞后 |
| 110 | 非对称价格冲击偏度 |
| 111 | 相对组合对数价差偏离度 |
| 112 | 高频价量相关性趋势因子 |
| 113 | 成交量价背离度 |
| 114 | 价格成交量趋势指标(PVT) |
| 115 | 区域强度指数 (Region Strength Index, RSI) |
| 116 | 残差资金流强度因子 |
| 117 | 基于CAPM的残差动量因子 |
| 118 | 基于FF三因子模型的残差动量 |
| 119 | 成交量加权残差反转因子 |
| 120 | 滚动收益率偏度 |
| 121 | 机构活跃度因子 |
| 122 | 下尾风险贝塔 |
| 123 | 科技关联动量 |
| 124 | 时间加权平均相对价格位置 |
| 125 | 多时域移动平均动量因子 |
| 126 | 三重指数移动平均(TEMA) |
| 127 | 日内换手率分布离散度 |
| 128 | 基于误差修正模型的估值偏离度 |
| 129 | 垂直水平滤波指标(VHF) |
| 130 | 趋势强度指数(TII) |
| 131 | T3移动平均 |
| 132 | 方向标准离差指数(DDI) |
| 133 | 高价移动平均(HMA) |
| 134 | 平滑变动速率(SROC) |
| 135 | 指数移动平均(EXPMA) |
| 136 | 可变指数动态均线(VIDYA) |
| 137 | Qstick指标 |
| 138 | 动量指标(MTM) |
| 139 | 均势指标(BOP) |
| 140 | Hull移动平均(HULLMA) |
| 141 | 高低价均线(HLMA) |
| 142 | 交易者动态指数(TDI) |
| 143 | 真实强度指数(TSI) |
| 144 | 随机漫步指标(RWI) |
| 145 | 收盘位置价值(CLV) |
| 146 | 威廉累积派发(WAD) |
| 147 | 确然指标(KST) |
| 148 | MI动量变化率差(MICD) |
| 149 | 价格动量震荡(PMO) |
| 150 | 变化率差(RCCD) |
| 151 | 动态区间CCI(DZCCI) |
| 152 | 加速震荡指标(AWS) |
| 153 | 动态区间RSI(DZRSI) |
| 154 | 相对动量指标(RMI) |
| 155 | Schaff趋势周期(STC) |
| 156 | ATR突破计数/百分位 |
| 157 | n日收益方差 |

### factor_list.md — 已命中因子映射（紧凑）

#### 估值因子（命中 11 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 市盈率TTM | 4 项: `G_PER`, `PEG`, `predicted_earnings_to_price_ratio`, `pe_ratio` ... +-1 |
| 2 | 市净率 | 19 项: `PB_ROE`, `bp`, `value_book_to_price`, `value_pb_raw`, `PBRATIO` ... +14 |
| 3 | 市销率TTM | 4 项: `eps_ttm`, `value_ps_inv`, `sp`, `ps_ratio` ... +-1 |
| 4 | 企业价值倍数(EBITDA) | `ebit` (financial), `ebitda` (financial) |
| 5 | 股息率 | 7 项: `dividend_score`, `dividend_yield_ttm`, `dividend_yield_ratio`, `dividend_yield_trailing`, `sent_adv_ratio` ... +2 |
| 6 | 自由现金流收益率 | `fcffp` (guosheng) |
| 7 | 市净率倒数 | `bp` (defense_value), `value_book_to_price` (defense_value) |
| 8 | 现金流市值比 | `cash_flow_to_price_ratio` (financial), `value_pcf_inv` (defense_value), `pcf_ratio` (valuation) |
| 9 | 营收市值比 | 23 项: `ai_val_upside_pct`, `value_ps_inv`, `bps`, `eps`, `eps_ttm` ... +18 |
| 10 | 市盈率相对盈利增长比率(PEG) | `PEG` (financial) |
| 11 | 盈利收益率 | 38 项: `earnings_yield`, `ep`, `value_earnings_yield`, `ar`, `ai_reg_policy_prob` ... +33 |

#### 盈利/质量因子（命中 24 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 毛利率 | 29 项: `gross_income_ratio`, `gross_profit_margin_pct`, `margin_stability`, `DEGM`, `DEGM_8y` ... +24 |
| 2 | 净利率 | 14 项: `net_profit_ratio`, `ar`, `gross_profit_margin_pct`, `net_profit_margin_q`, `net_profit_margin_pct` ... +9 |
| 3 | 净资产收益率(ROE)TTM | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |
| 4 | 总资产收益率(ROA)TTM | 13 项: `roa`, `roa_ebit_ttm`, `roa_parent_ttm`, `roa_pct`, `roa_q` ... +8 |
| 5 | 投资资本回报率(ROIC)TTM | 4 项: `roic`, `roic_operating_ttm`, `roic_ttm`, `quality_roic_ttm` ... +-1 |
| 6 | 营业利润率 | 125 项: `operating_profit_ratio`, `ar`, `alpha101_002`, `alpha101_003`, `alpha101_006` ... +120 |
| 7 | 资产减值占比 | `asset_impairment_loss_ttm` (financial) |
| 8 | 总资产报酬率TTM | `ROAEBITTTM` (quality) |
| 9 | 每股经营现金流 | `yoy_ocfps` (guosheng), `yoy_ocfps_q` (guosheng) |
| 10 | 净资产收益率(ROE)稳定性 | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |
| 11 | 回购力度 | `repurchase_intensity` (events) |
| 12 | ROE峰值距今 | `roe` (guosheng) |
| 13 | 年长期净资产收益率(ROE) | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |
| 14 | 年长期总资产收益率(ROA) | 13 项: `roa`, `roa_ebit_ttm`, `roa_parent_ttm`, `roa_pct`, `roa_q` ... +8 |
| 15 | 毛利率稳定性 | 29 项: `ar`, `gross_profit_margin_pct`, `buy_pressure_20d`, `buy_pressure_5d`, `G_PER` ... +24 |
| 16 | 应计异象因子 | `ACCRUAL` (quality), `defense_accrual_proxy` (strategy_a), `TATA` (quality) |
| 17 | Novy-Marx毛利率(滞后) | `ar` (sentiment) |
| 18 | 会计稳健性C-Score | `score` (custom) |
| 19 | 操纵嫌疑M-Score | `score` (custom), `M_SCORE` (quality) |
| 20 | 毛利总资产比 | `gross_profitability` (quality), `grossprofit` (quality) |
| 21 | 净经营资产率 | `rnoa_ttm` (financial) |
| 22 | EBIT资产比 | `ebit` (financial) |
| 23 | 投入资本回报率环比变动 (QoQ Change in ROIC) | `roic` (financial) |
| 24 | 季度投入资本回报率 (Quarterly ROIC) | `roic` (financial), `ar` (sentiment) |

#### 成长因子（命中 20 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 营业收入增速 | 4 项: `revenue_growth`, `growth`, `inc_revenue_yoy`, `inc_total_revenue_yoy` ... +-1 |
| 2 | 归母净利润增速 | `growth` (portfolio_composite) |
| 3 | 营业利润增速 | 18 项: `profitability`, `inc_op_profit_yoy`, `net_operate_cash_flow_to_operate_income`, `ocf_to_op_profit`, `operating_profit_growth_rate` ... +13 |
| 4 | 自由现金流增速 | `fcffp` (guosheng) |
| 5 | 总资产增速 | 293 项: `yoy_total_assets`, `leverage`, `networkcap_assets`, `non_current_asset_ratio`, `operating_assets` ... +288 |
| 6 | 净资产增速 | 20 项: `yoy_tot_equity`, `debt_to_equity_ratio`, `debt_to_tangible_equity_ratio`, `equity_ratio`, `equity_to_fixed_asset_ratio` ... +15 |
| 7 | 固定资产增速 | 4 项: `fix_ratio`, `equity_to_fixed_asset_ratio`, `fixed_asset_ratio`, `fixed_assets_turnover_rate` ... +-1 |
| 8 | 净资产收益率(ROE)增速 | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |
| 9 | 总资产收益率(ROA)增速 | 13 项: `roa`, `roa_ebit_ttm`, `roa_parent_ttm`, `roa_pct`, `roa_q` ... +8 |
| 10 | 总成本增速 | `total_operating_cost_per_share` (financial), `total_operating_cost_ttm` (financial), `total_profit_to_cost_ratio` (financial) |
| 11 | 税费增速 | `ebit` (financial), `interest_free_current_liability` (financial) |
| 12 | 利润总额增长率 | 8 项: `total_profit_growth_rate`, `operating_profit_to_total_profit`, `total_profit_to_cost_ratio`, `total_profit_ttm`, `ROAEBITTTM` ... +3 |
| 13 | 筹资活动现金流量净额增长率 | `financing_cash_growth_rate` (financial), `net_finance_cash_flow_ttm` (financial) |
| 14 | 每股收益(EPS)增速 | 14 项: `ep`, `eps`, `eps_ttm`, `long_term_predicted_earnings_growth`, `predicted_earnings_to_price_ratio` ... +9 |
| 15 | 标准化意外盈余SUE | `sue` (financial) |
| 16 | 真实超预期因子SUE_I | `sue` (financial) |
| 17 | 一致预期PEG比率 | `PEG` (financial) |
| 18 | 稀释每股收益同比增长率 (TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 19 | 市盈率增长率-股息收益率比率 (PEG-DY Ratio) | `PEG` (financial) |
| 20 | 单季度净利润同比增速 | `yoy_np_q` (guosheng) |

#### 预期成长因子（命中 2 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 预期净资产收益率(ROE)成长 | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |
| 2 | 预期净资产收益率(ROE)调整 | 12 项: `roe`, `PB_ROE`, `inc_return`, `roe_pct`, `roe_q` ... +7 |

#### 效率因子（命中 12 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 总资产周转率 | 6 项: `DELTA_TURN`, `asset_turnover`, `asset_turnover_ttm`, `total_asset_turnover`, `total_asset_turnover_rate` ... +1 |
| 2 | 存货周转率 | 7 项: `inventory_turnover`, `inventory_turnover_days_q`, `inventory_turnover_rate_q`, `inventory_turnover_days`, `inventory_turnover_rate` ... +2 |
| 3 | 存货周转天数 | 4 项: `inventory_turnover_days_q`, `operating_cycle`, `OperatingCycle`, `inventory_turnover_days` ... +-1 |
| 4 | 应收账款周转率 | 4 项: `account_receivable_turnover`, `account_receivable_turnover_days`, `operating_cycle`, `OperatingCycle` ... +-1 |
| 5 | 应收账款周转天数 | `operating_cycle` (financial), `OperatingCycle` (quality), `account_receivable_turnover_days` (quality) |
| 6 | 应付账款周转率 | `accounts_payable_turnover_rate` (quality), `quality_accounts_payable_turnover_days` (quality), `accounts_payable_turnover_days` (financial) |
| 7 | 应付账款周转天数 | `accounts_payable_turnover_days` (financial), `quality_accounts_payable_turnover_days` (quality) |
| 8 | 固定资产周转率 | `fixed_assets_turnover_rate` (quality) |
| 9 | 存货占比 | 5 项: `inventory_turnover`, `inventory_turnover_days_q`, `inventory_turnover_rate_q`, `inventory_turnover_days`, `inventory_turnover_rate` ... +0 |
| 10 | 流动资产周转率 | `DELTA_CATURN` (quality), `current_asset_turnover_rate` (quality) |
| 11 | 股东权益周转率 | `equity_turnover_rate` (quality) |
| 12 | 资产周转率变化 | `DELTA_CATURN` (quality), `DELTA_TURN` (quality) |

#### 规模因子（命中 2 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 总市值 | 23 项: `cash_earnings_to_price_ratio`, `sales_to_price_ratio`, `fcffp`, `ocfp`, `MLEV` ... +18 |
| 2 | 流通市值 | 7 项: `repurchase_intensity`, `restricted_unlock_impact`, `insider_buy_intensity`, `insider_sell_intensity`, `circulating_market_cap` ... +2 |

#### 杠杆/风险因子（命中 17 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 资产负债率 | 16 项: `DELTA_LEVER`, `LVGI`, `debt_asset_ratio`, `debt_to_asset_ratio`, `long_debt_to_asset_ratio` ... +11 |
| 2 | 流动比率 | `current_ratio_gs` (guosheng), `DLTA_LIQUID` (quality), `current_ratio` (quality) |
| 3 | 速动比率 | `super_quick_ratio` (financial), `quick_ratio` (quality) |
| 4 | 净债务与EBITDA比率 | `ebit` (financial), `ebitda` (financial) |
| 5 | 现金比率 | `cash_to_current_liability` (quality), `moneycap_assets` (quality) |
| 6 | 股东权益固定资产比 | `equity_to_fixed_asset_ratio` (quality) |
| 7 | 有形净值债务率 | `debt_to_tangible_equity_ratio` (quality) |
| 8 | 财务杠杆指数 | `LVGI` (quality) |
| 9 | PiotroskiF | `F_SCORE` (quality) |
| 10 | 营业外收支占比 | `non_operating_net_profit_ttm` (financial), `net_non_operating_income_to_total_profit` (quality) |
| 11 | 应收账款指数 | `DSRI` (quality) |
| 12 | 毛利率指数 | `GMI` (quality) |
| 13 | 营业收入指数 | `SGI` (quality) |
| 14 | 销售管理费用指数 | `SGAI` (quality) |
| 15 | 利息保障倍数(EBIT) | 5 项: `ebit`, `ebitda`, `roa_ebit_ttm`, `ROAEBITTTM`, `ebit_to_ev` ... +0 |
| 16 | 利息覆盖倍数(EBITDA) | `ebit` (financial), `ebitda` (financial) |
| 17 | O-Score财务困境评分 | `score` (custom) |

#### 动量因子（命中 4 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | BBI动量 | `bbic` (momentum) |
| 2 | Aroon高低位置指标 | `ar` (sentiment) |
| 3 | 行业动量 | 5 项: `sector_breadth_20`, `sector_breadth_60`, `sector_mom_spread_20`, `sector_mom_spread_5`, `sector_mom_spread_60` ... +0 |
| 4 | 因子动量 | `factor_momentum` (momentum) |

#### 技术因子（命中 82 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 平滑异同移动平均线(MACD) | 11 项: `macd`, `signal_macd_cross`, `signal_macd_diverg`, `signal_mtf_macd`, `talib_MACD` ... +6 |
| 2 | 成交量MACD | `macd` (technical) |
| 3 | 零延迟MACD | `macd` (technical) |
| 4 | 随机指标 | `talib_STOCH` (talib), `talib_STOCHF` (talib) |
| 5 | 慢速随机指标 | `talib_STOCH` (talib) |
| 6 | 相对强弱指标(RSI) | 14 项: `theme_persistence_20`, `qlib_alpha158_RSI10`, `qlib_alpha158_RSI14`, `qlib_alpha158_RSI20`, `consensus_dispersion_change_20d` ... +9 |
| 7 | 布林带宽 | `boll_width` (technical) |
| 8 | 布林带宽度 | `boll_width` (technical) |
| 9 | 商品路径指标(CCI) | 7 项: `cci_10`, `cci_15`, `cci_20`, `cci_88`, `signal_cci_ob_os` ... +2 |
| 10 | 威廉指标 | `signal_wr_ob_os` (signal), `talib_WILLR_14` (talib) |
| 11 | 人气指标(AR) | 208 项: `ar`, `ai_earn_continuation`, `ai_earn_grade_id`, `ai_earn_surprise`, `ai_earn_undertraded` ... +203 |
| 12 | 意愿指标(BR) | 56 项: `br`, `PB_ROE`, `ind_breadth_20`, `ind_breadth_60`, `sector_breadth_20` ... +51 |
| 13 | 钱德动量(CMO) | 9 项: `talib_CMO_10`, `talib_CMO_14`, `talib_CMO_20`, `talib_CMO_21`, `talib_CMO_26` ... +4 |
| 14 | 去趋势振荡(DPO) | 7 项: `alpha101_001`, `alpha101_018`, `alpha101_021`, `alpha101_023`, `talib_MIDPOINT_14` ... +2 |
| 15 | 心理线(PSY) | `psy` (sentiment), `growth` (portfolio_composite), `growth_composite_score` (portfolio_composite) |
| 16 | 资金流量指标(MFI) | `signal_mfi_extreme` (signal), `talib_MFI_14` (talib), `MFI14` (technical) |
| 17 | 梅斯线 | `mass` (momentum) |
| 18 | 三重指数平滑(TRIX) | 13 项: `trix_10`, `trix_5`, `talib_TRIX_10`, `talib_TRIX_14`, `talib_TRIX_20` ... +8 |
| 19 | 终极振荡(UO) | 31 项: `adm_exp_ratio`, `cfp`, `corr_close_turnover`, `currency_ratio`, `current_liab_ratio` ... +26 |
| 20 | 上下影线 | `shadow_imbalance` (candlestick) |
| 21 | 自适应价格区间(APZ) | `cube_of_size_barra` (barra) |
| 22 | 平均方向指数(ADX) | 4 项: `signal_adx_trend`, `talib_ADXR_14`, `talib_ADXR_21`, `talib_ADX_14` ... +-1 |
| 23 | 效率比率系列(ER) | 190 项: `ai_earn_undertraded`, `ai_reg_riskoff_prob`, `alpha101_001`, `alpha101_013`, `alpha101_018` ... +185 |
| 24 | VPT | 8 项: `single_day_vpt`, `single_day_vpt_12`, `single_day_vpt_6`, `vpt_windowed_10`, `vpt_windowed_15` ... +3 |
| 25 | VWAP布林宽度 | `vwap` (technical) |
| 26 | VWAP偏离信号 | `vwap` (technical) |
| 27 | RSI与MACD背离信号 | `macd` (technical) |
| 28 | 能量潮(OBV) | `signal_obv_diverg` (signal), `talib_OBV` (talib), `obv_slope` (volume) |
| 29 | 累计振荡指标 (ASI) | `alpha191_185` (alpha191), `cta_basis_z` (cta_futures) |
| 30 | 资金流量累积指标 (A/D) | 44 项: `ai_earn_grade_id`, `ai_earn_undertraded`, `alpha191_139`, `alpha191_149`, `lower_shadow_ratio` ... +39 |
| 31 | 阿隆指标 (Aroon) | 7 项: `ar`, `aroon_down_25`, `aroon_up_25`, `signal_aroon`, `talib_AROONOSC_14` ... +2 |
| 32 | 价格偏离移动均线百分比(BIAS) | 8 项: `signal_bias_extreme`, `bias_10`, `bias_12`, `bias_20`, `bias_24` ... +3 |
| 33 | 蔡金资金流向指标(CMF) | `cmf_20` (volume) |
| 34 | 钱德动量振荡器(CMO) | 9 项: `talib_CMO_10`, `talib_CMO_14`, `talib_CMO_20`, `talib_CMO_21`, `talib_CMO_26` ... +4 |
| 35 | 商品通道指数(CCI) | 7 项: `cci_10`, `cci_15`, `cci_20`, `cci_88`, `signal_cci_ob_os` ... +2 |
| 36 | 下行风险贝塔 (Downside Beta) | `beta` (barra) |
| 37 | 日内强度指标(IMI) | 11 项: `limit_down_20d_count`, `limit_down_flag`, `limit_down_times`, `limit_up_20d_count`, `limit_up_flag` ... +6 |
| 38 | 蔡金资金流量震荡指标(CMO) | 9 项: `talib_CMO_10`, `talib_CMO_14`, `talib_CMO_20`, `talib_CMO_21`, `talib_CMO_26` ... +4 |
| 39 | 克林格成交量震荡指标(KVO) | 55 项: `alpha101_003`, `alpha101_011`, `alpha101_013`, `alpha101_014`, `alpha101_027` ... +50 |
| 40 | 多空意愿指标(BBI) | `bbic` (momentum) |
| 41 | 梅斯指数(Mass Index) | `mass` (momentum) |
| 42 | 移动平均汇聚背离指标(MACD) | 11 项: `macd`, `signal_macd_cross`, `signal_macd_diverg`, `signal_mtf_macd`, `talib_MACD` ... +6 |
| 43 | 归母净利润同比增长率 | `np_parent_growth` (growth) |
| 44 | 价格变动速率(ROC) | 40 项: `vroc12_price_rev`, `qlib_alpha158_ROC10`, `qlib_alpha158_ROC20`, `qlib_alpha158_ROC30`, `talib_ROCP_10` ... +35 |
| 45 | 相对波动性指标(RVI) | `goods_sale_and_service_render_cash_ttm` (financial), `social_services` (industry), `goods_service_cash_to_operating_revenue_ttm` (quality) |
| 46 | 随机摆动指标(Stochastic) | `talib_STOCH` (talib), `talib_STOCHF` (talib), `talib_STOCHRSI` (talib) |
| 47 | 随机动量指标(SMI) | `alpha191_032` (alpha191), `alpha191_174` (alpha191) |
| 48 | 成交量异同移动平均线(VMACD) | 4 项: `macd`, `vmacd`, `vdea`, `vdiff` ... +-1 |
| 49 | 成交量相对强度指标(VR) | 8 项: `vr`, `alpha101_021`, `alpha101_034`, `cs_gs_ivr_60`, `gs_ivr_60` ... +3 |
| 50 | 价格震荡指标(PO) | 38 项: `ai_reg_policy_prob`, `alpha101_001`, `alpha101_018`, `alpha101_021`, `alpha101_023` ... +33 |
| 51 | 收益率位置指标(POS) | 20 项: `top5_eq_raw`, `defense_composite`, `defense_composite_z`, `growth_composite`, `growth_composite_z` ... +15 |
| 52 | 价格通道(PAC) | 4 项: `defense_price_impact_20`, `defense_price_impact_60`, `restricted_unlock_impact`, `contract_amount_impact` ... +-1 |
| 53 | 三角移动平均(TMA) | `cb_implied_vol_skew` (convertible_bond), `altman_z` (quality) |
| 54 | 典型价格均线(TYP) | `talib_TYPPRICE` (talib) |
| 55 | 双随机指标(KDJD) | `kdj` (technical) |
| 56 | 均价移动平均(VMA) | 12 项: `SVMA`, `qlib_alpha158_VMA10`, `qlib_alpha158_VMA20`, `qlib_alpha158_VMA5`, `qlib_alpha158_WVMA10` ... +7 |
| 57 | 加权移动平均(WMA) | 4 项: `alpha191_025`, `cash_earnings_to_price_ratio`, `price_vwma_ratio`, `vwma_20` ... +-1 |
| 58 | 振动升降指标(ASI) | `alpha191_185` (alpha191), `cta_basis_z` (cta_futures) |
| 59 | 肯特纳通道(KC) | 63 项: `alpha101_002`, `alpha101_007`, `alpha101_011`, `alpha101_013`, `alpha101_019` ... +58 |
| 60 | 能量指标(CR) | 44 项: `ai_flow_crowding_risk`, `macro_composite`, `macro_composite_z`, `macro_defensive_composite`, `macro_rate_beta_120` ... +39 |
| 61 | 移动平均通道(ENV) | 7 项: `ai_val_confidence`, `ai_val_upside_pct`, `alpha101_006`, `alpha101_026`, `alpha191_133` ... +2 |
| 62 | 简单移动平均(MA) | 193 项: `ai_reg_state_id`, `alpha101_001`, `alpha101_015`, `alpha101_016`, `alpha101_017` ... +188 |
| 63 | 多空指数(BBI) | `bbic` (momentum) |
| 64 | 加权收盘价(WC) | 6 项: `ai_flow_crowding_risk`, `alpha191_050`, `alpha191_169`, `net_operate_cash_flow_to_total_current_liability`, `theme_temp_composite` ... +1 |
| 65 | 势能指标(IC) | 86 项: `ai_foren_band_id`, `ai_foren_fq`, `ai_foren_fragility`, `ai_foren_goodwill_risk`, `ai_foren_gv` ... +81 |
| 66 | 滞后移动平均(LMA) | `gs_calmar_ratio` (gs_quant) |
| 67 | Vortex指标(VI) | 23 项: `alpha191_004`, `dividend_growth_ttm`, `dividend_quality`, `dividend_score`, `dividend_stability` ... +18 |
| 68 | 震荡量指标(OSC) | `talib_ADOSC` (talib), `talib_AROONOSC_14` (talib), `vosc` (volume) |
| 69 | 平均K线(HA) | 457 项: `alpha101_001`, `alpha101_002`, `alpha101_003`, `alpha101_004`, `alpha101_005` ... +452 |
| 70 | 线性回归指标(REG) | 16 项: `ai_flow_regime_id`, `ai_reg_confidence`, `ai_reg_earnings_prob`, `ai_reg_liquidity_prob`, `ai_reg_policy_prob` ... +11 |
| 71 | 平均线差(DMA) | 4 项: `defense_amount_abnormality`, `defense_amount_trend`, `defense_vol_abnormality`, `defense_vol_deviation` ... +-1 |
| 72 | 卡夫曼自适应均线(KAMA) | `kama_ratio_20` (technical) |
| 73 | 趋向平均值(ADXR) | `talib_ADXR_14` (talib), `talib_ADXR_21` (talib) |
| 74 | 百分比价格震荡(PPO) | `signal_support_bounce` (signal), `talib_PPO` (talib) |
| 75 | 人气意愿指标(ARBR) | `ar` (sentiment), `br` (sentiment), `a_arbr` (sentiment) |
| 76 | 方向摆动指标(DO) | 31 项: `buy_pressure_20d`, `buy_pressure_5d`, `lower_shadow_ratio`, `shadow_imbalance`, `upper_shadow_ratio` ... +26 |
| 77 | 波动摆动指标(SI) | 128 项: `ai_foren_band_id`, `ai_foren_fq`, `ai_foren_fragility`, `ai_foren_goodwill_risk`, `ai_foren_gv` ... +123 |
| 78 | 相对活力指数(RVI) | `goods_sale_and_service_render_cash_ttm` (financial), `social_services` (industry), `goods_service_cash_to_operating_revenue_ttm` (quality) |
| 79 | RSI交叉信号(RSIS) | `theme_persistence_20` (portfolio_theme) |
| 80 | 真实波幅(ATR) | 9 项: `talib_ATR_14`, `talib_ATR_21`, `talib_NATR_14`, `talib_NATR_21`, `atr_14` ... +4 |
| 81 | 夏普比率 | 4 项: `gs_sharpe_ratio`, `sharpe_ratio_120`, `sharpe_ratio_20`, `sharpe_ratio_60` ... +-1 |
| 82 | 偏度 | 20 项: `cb_implied_vol_skew`, `gs_skewness`, `skewness_120`, `skewness_20`, `skewness_60` ... +15 |

## 二、factor_list1.md 逐大类详情

| 大类 | 因子总数 | 已命中 | 未命中 |
|------|------:|------:|------:|
| 波动性因子（6-45） | 40 | 10 | 30 |
| 情绪/资金流因子（1-144） | 145 | 19 | 126 |
| 乖离率因子（1-16） | 16 | 2 | 14 |
| 形态因子（1-10） | 10 | 1 | 9 |
| Alpha101（1-101） | 101 | 4 | 97 |
| Alpha191（1-188） | 188 | 100 | 88 |

### factor_list1.md — 未命中因子明细

#### 波动性因子（6-45）（30 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 上行波动率 |
| 2 | 下行波动率 |
| 3 | 涨跌幅标准差 |
| 4 | 波动变化 |
| 5 | 累积绝对涨跌 |
| 6 | 波动率调整 |
| 7 | 换手率波动率 |
| 8 | 波动调整动量 |
| 9 | ATR标准化价格位置 |
| 10 | 波动带宽度 |
| 11 | 特质波动率三因子 |
| 12 | 特质波动率五因子 |
| 13 | 已实现波动率RV |
| 14 | 已实现偏度RSkew |
| 15 | 下行波动占比 |
| 16 | 上行波动占比 |
| 17 | Yang_Zhang波动率 |
| 18 | 隐含已实现波动率比 |
| 19 | 波动率变化率 |
| 20 | 跳跃风险因子 |
| 21 | 特质偏度因子 |
| 22 | 协偏度因子 |
| 23 | 模糊性厌恶因子(VOV) |
| 24 | Frazzini-Pedersen 调整贝塔 |
| 25 | 价格分位差振幅因子 |
| 26 | 非流动性变异系数 |
| 27 | 月度加权特质波动率 |
| 28 | 成交额波动率 |
| 29 | 下行/上行波动率比率 |
| 30 | 成交额变异系数 |

#### 情绪/资金流因子（1-144）（126 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 大单动向 |
| 2 | DDX短长比 |
| 3 | DDX超阈值次数 |
| 4 | 大单抛压 |
| 5 | n日平均换手率 |
| 6 | 量变动速率 |
| 7 | 成交量EMA |
| 8 | 蔡金资金流量 |
| 9 | 收盘价位置值 |
| 10 | 力量指标 |
| 11 | 价量趋势(PVT) |
| 12 | 肯通纳振荡 |
| 13 | 量价振荡 |
| 14 | 涨跌幅比率 |
| 15 | 动态买卖气 |
| 16 | 量价相关 |
| 17 | 资金流位置因子 |
| 18 | 日资金流量 |
| 19 | 成交量变化率因子 |
| 20 | 上行量比/下行量比 |
| 21 | 成交量布林 |
| 22 | 低位缩量吸筹因子 |
| 23 | 加权盈利率 |
| 24 | 知情资金因子 |
| 25 | 方向性指标 |
| 26 | 内在动量 |
| 27 | 波动率RSI |
| 28 | 聪明钱因子 |
| 29 | 异常价格动量 |
| 30 | 成交笔数自相关 |
| 31 | 单笔成交回归截距 |
| 32 | 量价空间欧氏距离 |
| 33 | 趋势强度因子 |
| 34 | 尾盘成交量占比 |
| 35 | 早盘成交量占比 |
| 36 | 理想振幅因子 |
| 37 | 融资比率 |
| 38 | 融券比率 |
| 39 | 融资净买入占比 |
| 40 | 北向资金净买入占比 |
| 41 | 筹码集中度 |
| 42 | 筹码成本偏离 |
| 43 | 机构散户筹码成本差 |
| 44 | 盈利筹码占比 |
| 45 | 开盘后知情主买占比 |
| 46 | 净股票发行量 |
| 47 | 复合股权发行 |
| 48 | 滴水穿石因子 |
| 49 | 随波逐流因子 |
| 50 | 孤雁出群因子 |
| 51 | 水中行舟因子 |
| 52 | 高位成交因子 |
| 53 | 开盘净买入比率 |
| 54 | 特大单净买入比率 |
| 55 | 非预期换手 |
| 56 | 基于核密度估计的异常尾部不对称度 |
| 57 | 分析师共识覆盖加权动量 |
| 58 | 分析师预期偏差因子 |
| 59 | 分析师盈利预测修订动量 |
| 60 | 日均负向成交额占比相对强度 |
| 61 | 主动买入冲击 |
| 62 | 已实现资本盈余比率 |
| 63 | 年度股权发行调整市值增长率 |
| 64 | 一致预期收益率 |
| 65 | 系统偏度风险溢价因子 |
| 66 | 投资者关注度占比 |
| 67 | 多层客户关系加权动量因子 |
| 68 | 基于中心性加权的客户动量因子 |
| 69 | 盈余公告超额收益率 |
| 70 | 盈余公告日次日开盘跳空幅度 |
| 71 | 集合竞价成交量占比 |
| 72 | 净员工流失率 |
| 73 | 尾部风险厚度 |
| 74 | 财务相似度加权收益动量 |
| 75 | 关注度校正预期收益率 |
| 76 | 散户同步性因子 |
| 77 | 行业领头羊动量溢价 |
| 78 | 机构投资者持股比例 |
| 79 | 开盘时段大单净额占比 |
| 80 | 超大单-小单资金流同步秩相关性 |
| 81 | 中期反转 |
| 82 | 主力成交额-价格相关性 |
| 83 | 月度相对换手率溢出 |
| 84 | 负收益成交额加权非流动性 |
| 85 | 负收益偏度系数 |
| 86 | 开盘时段主动净买额占比 |
| 87 | 陆股通资金净流入强度 |
| 88 | 新闻事件驱动动量 |
| 89 | 新闻文本分析：行业共现变动 |
| 90 | 历史新闻提及量 |
| 91 | 北向资金持股比例因子 |
| 92 | 北向资金交易行为量化因子 |
| 93 | 机构持仓家数 |
| 94 | 开盘时段主动买入意愿强度 |
| 95 | 隔夜新闻情感偏向 |
| 96 | 相对新闻点击量 |
| 97 | 散户交易流量不平衡指标 |
| 98 | 月度收益季节性动量 |
| 99 | 卖方冲击成本 |
| 100 | 流通股东户数 |
| 101 | 单笔成交金额分位偏离度 |
| 102 | 小单错位自相关性 |
| 103 | 特异性收益波动 |
| 104 | 标准化季度营收意外 |
| 105 | 个股相对点击量 |
| 106 | 尾部非对称概率差 |
| 107 | 系统性尾部风险 |
| 108 | 分析师目标价隐含收益率 |
| 109 | 十大股东持股分散度标准差 |
| 110 | 分析师覆盖率 |
| 111 | 分析师预测加权盈余修正幅度 |
| 112 | 分析师预期收益率加权平均 |
| 113 | 成交额移动平均(MAAMT) |
| 114 | 成交量平滑变动速率(SROCVOL) |
| 115 | 成交量乖离率(BIASVOL) |
| 116 | 成交量变动速率(ROCVOL) |
| 117 | 成交量加权均价(AMV) |
| 118 | 正成交量指标(PVI) |
| 119 | 成交量累积震荡(VAO) |
| 120 | 短期交易指数(STIX) |
| 121 | 麦氏综合摆动(MIO) |
| 122 | 涨跌股票摆动(ADIO) |
| 123 | 涨跌价差摆动(ADIPO) |
| 124 | 涨跌家数摆动(ADVPO) |
| 125 | 涨跌比率(ADR) |
| 126 | 累计成交量指数(CVI) |

#### 乖离率因子（1-16）（14 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 指数平滑乖离率 |
| 2 | 对数乖离率 |
| 3 | 均价乖离率 |
| 4 | 成交额均价偏离 |
| 5 | 乖离ATR乘积 |
| 6 | 乖离增幅 |
| 7 | 成交量乖离 |
| 8 | 跨周期均线乖离 |
| 9 | 跨周期均线乖离均值 |
| 10 | 多空指数乖离率(倒数) |
| 11 | 多空指数乖离率 |
| 12 | 乖离变化指标 |
| 13 | 相对乖离率 |
| 14 | 三六乖离(BIAS36) |

#### 形态因子（1-10）（9 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 极值回撤回升得分 |
| 2 | 自适应布林波动因子 |
| 3 | 前N日最高最低价分位 |
| 4 | 最大涨跌幅距离 |
| 5 | 均线胜率 |
| 6 | MA是否多空头排列 |
| 7 | MA是否上穿下穿 |
| 8 | MA连续涨跌 |
| 9 | 上涨天数统计 |

#### Alpha101（1-101）（97 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | Alpha101_2 |
| 2 | Alpha101_3 |
| 3 | Alpha101_4 |
| 4 | Alpha101_5 |
| 5 | Alpha101_6 |
| 6 | Alpha101_7 |
| 7 | Alpha101_8 |
| 8 | Alpha101_9 |
| 9 | Alpha101_11 |
| 10 | Alpha101_12 |
| 11 | Alpha101_13 |
| 12 | Alpha101_14 |
| 13 | Alpha101_15 |
| 14 | Alpha101_16 |
| 15 | Alpha101_17 |
| 16 | Alpha101_18 |
| 17 | Alpha101_19 |
| 18 | Alpha101_20 |
| 19 | Alpha101_21 |
| 20 | Alpha101_22 |
| 21 | Alpha101_23 |
| 22 | Alpha101_24 |
| 23 | Alpha101_25 |
| 24 | Alpha101_26 |
| 25 | Alpha101_27 |
| 26 | Alpha101_28 |
| 27 | Alpha101_29 |
| 28 | Alpha101_30 |
| 29 | Alpha101_31 |
| 30 | Alpha101_32 |
| 31 | Alpha101_33 |
| 32 | Alpha101_34 |
| 33 | Alpha101_35 |
| 34 | Alpha101_36 |
| 35 | Alpha101_37 |
| 36 | Alpha101_38 |
| 37 | Alpha101_39 |
| 38 | Alpha101_40 |
| 39 | Alpha101_41 |
| 40 | Alpha101_42 |
| 41 | Alpha101_43 |
| 42 | Alpha101_44 |
| 43 | Alpha101_45 |
| 44 | Alpha101_46 |
| 45 | Alpha101_47 |
| 46 | Alpha101_48 |
| 47 | Alpha101_49 |
| 48 | Alpha101_50 |
| 49 | Alpha101_51 |
| 50 | Alpha101_52 |
| 51 | Alpha101_53 |
| 52 | Alpha101_54 |
| 53 | Alpha101_55 |
| 54 | Alpha101_56 |
| 55 | Alpha101_57 |
| 56 | Alpha101_58 |
| 57 | Alpha101_59 |
| 58 | Alpha101_60 |
| 59 | Alpha101_61 |
| 60 | Alpha101_62 |
| 61 | Alpha101_63 |
| 62 | Alpha101_64 |
| 63 | Alpha101_65 |
| 64 | Alpha101_66 |
| 65 | Alpha101_67 |
| 66 | Alpha101_68 |
| 67 | Alpha101_69 |
| 68 | Alpha101_70 |
| 69 | Alpha101_71 |
| 70 | Alpha101_72 |
| 71 | Alpha101_73 |
| 72 | Alpha101_74 |
| 73 | Alpha101_75 |
| 74 | Alpha101_76 |
| 75 | Alpha101_77 |
| 76 | Alpha101_78 |
| 77 | Alpha101_79 |
| 78 | Alpha101_80 |
| 79 | Alpha101_81 |
| 80 | Alpha101_82 |
| 81 | Alpha101_83 |
| 82 | Alpha101_84 |
| 83 | Alpha101_85 |
| 84 | Alpha101_86 |
| 85 | Alpha101_87 |
| 86 | Alpha101_88 |
| 87 | Alpha101_89 |
| 88 | Alpha101_90 |
| 89 | Alpha101_91 |
| 90 | Alpha101_92 |
| 91 | Alpha101_93 |
| 92 | Alpha101_94 |
| 93 | Alpha101_95 |
| 94 | Alpha101_96 |
| 95 | Alpha101_97 |
| 96 | Alpha101_98 |
| 97 | Alpha101_99 |

#### Alpha191（1-188）（88 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | Alpha191_2 |
| 2 | Alpha191_3 |
| 3 | Alpha191_4 |
| 4 | Alpha191_5 |
| 5 | Alpha191_6 |
| 6 | Alpha191_7 |
| 7 | Alpha191_8 |
| 8 | Alpha191_9 |
| 9 | Alpha191_20 |
| 10 | Alpha191_21 |
| 11 | Alpha191_22 |
| 12 | Alpha191_23 |
| 13 | Alpha191_24 |
| 14 | Alpha191_25 |
| 15 | Alpha191_26 |
| 16 | Alpha191_27 |
| 17 | Alpha191_28 |
| 18 | Alpha191_29 |
| 19 | Alpha191_30 |
| 20 | Alpha191_31 |
| 21 | Alpha191_32 |
| 22 | Alpha191_33 |
| 23 | Alpha191_34 |
| 24 | Alpha191_35 |
| 25 | Alpha191_36 |
| 26 | Alpha191_37 |
| 27 | Alpha191_38 |
| 28 | Alpha191_39 |
| 29 | Alpha191_40 |
| 30 | Alpha191_41 |
| 31 | Alpha191_42 |
| 32 | Alpha191_43 |
| 33 | Alpha191_44 |
| 34 | Alpha191_45 |
| 35 | Alpha191_46 |
| 36 | Alpha191_47 |
| 37 | Alpha191_48 |
| 38 | Alpha191_49 |
| 39 | Alpha191_50 |
| 40 | Alpha191_51 |
| 41 | Alpha191_52 |
| 42 | Alpha191_53 |
| 43 | Alpha191_54 |
| 44 | Alpha191_55 |
| 45 | Alpha191_56 |
| 46 | Alpha191_57 |
| 47 | Alpha191_58 |
| 48 | Alpha191_59 |
| 49 | Alpha191_60 |
| 50 | Alpha191_61 |
| 51 | Alpha191_62 |
| 52 | Alpha191_63 |
| 53 | Alpha191_64 |
| 54 | Alpha191_65 |
| 55 | Alpha191_66 |
| 56 | Alpha191_67 |
| 57 | Alpha191_68 |
| 58 | Alpha191_69 |
| 59 | Alpha191_70 |
| 60 | Alpha191_71 |
| 61 | Alpha191_72 |
| 62 | Alpha191_73 |
| 63 | Alpha191_74 |
| 64 | Alpha191_75 |
| 65 | Alpha191_76 |
| 66 | Alpha191_77 |
| 67 | Alpha191_78 |
| 68 | Alpha191_79 |
| 69 | Alpha191_80 |
| 70 | Alpha191_81 |
| 71 | Alpha191_82 |
| 72 | Alpha191_83 |
| 73 | Alpha191_84 |
| 74 | Alpha191_85 |
| 75 | Alpha191_86 |
| 76 | Alpha191_87 |
| 77 | Alpha191_88 |
| 78 | Alpha191_89 |
| 79 | Alpha191_90 |
| 80 | Alpha191_91 |
| 81 | Alpha191_92 |
| 82 | Alpha191_93 |
| 83 | Alpha191_94 |
| 84 | Alpha191_95 |
| 85 | Alpha191_96 |
| 86 | Alpha191_97 |
| 87 | Alpha191_98 |
| 88 | Alpha191_99 |

### factor_list1.md — 已命中因子映射（紧凑）

#### 波动性因子（6-45）（命中 10 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 峰度 | 5 项: `gs_excess_kurtosis`, `gs_kurtosis`, `kurtosis_120`, `kurtosis_20`, `kurtosis_60` ... +0 |
| 2 | Garman_Klass波动率 | `ar` (sentiment) |
| 3 | Parkinson波动率 | `ar` (sentiment), `parkinson_vol_20` (volatility) |
| 4 | EPS增长率波动率 | `ep` (defense_value), `eps` (financial) |
| 5 | 真实波动幅度(ATR) | 9 项: `talib_ATR_14`, `talib_ATR_21`, `talib_NATR_14`, `talib_NATR_21`, `atr_14` ... +4 |
| 6 | 贝塔系数(Beta) | 28 项: `beta`, `alpha191_020`, `beta_annualized`, `beta_raw`, `zscore_slope` ... +23 |
| 7 | 低特质波动率因子(Ang) | 24 项: `alpha101_009`, `alpha101_010`, `alpha191_001`, `alpha191_009`, `cumulative_range` ... +19 |
| 8 | 条件风险价值 (CVaR) | `ar` (sentiment) |
| 9 | 历史波动率 | `historical_sigma` (barra), `historical_sigma_annualized` (barra), `residual_volatility` (barra) |
| 10 | 风险价值 (VaR) | 104 项: `ar`, `alpha101_013`, `alpha101_083`, `alpha191_028`, `alpha191_035` ... +99 |

#### 情绪/资金流因子（1-144）（命中 19 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 换手率比 | 46 项: `cgo_120`, `cgo_250`, `chip_turnover_z`, `defense_turnover`, `defense_turnover_ma20` ... +41 |
| 2 | 成交量MACD(资金流) | `macd` (technical) |
| 3 | 成交量震荡 | `vosc` (volume) |
| 4 | 威廉变异离散量 | `wvad` (volume) |
| 5 | 成交量比率(VR) | 8 项: `vr`, `alpha101_021`, `alpha101_034`, `cs_gs_ivr_60`, `gs_ivr_60` ... +3 |
| 6 | 强力 | `force_index` (volume), `force_index_ma` (volume) |
| 7 | 分析师一致预期EPS修正比率 | `ep` (defense_value), `eps` (financial) |
| 8 | 分析师预期EPS调整幅度 | `ep` (defense_value), `eps` (financial) |
| 9 | Sentiment Beta | `beta` (barra) |
| 10 | 成交量震荡百分比(PVO) | `alpha191_177` (alpha191) |
| 11 | 成交量加权平均价(VWAP) | 20 项: `vwap`, `alpha191_007`, `alpha191_008`, `alpha191_011`, `alpha191_012` ... +15 |
| 12 | 负成交量指标(NVI) | `environmental_protection` (industry) |
| 13 | 量价相对强度(VRAMT) | `vr` (sentiment) |
| 14 | 真实资金流量(TMF) | `ACCRUAL` (quality) |
| 15 | 聚散震荡指标(ADOSC) | `talib_ADOSC` (talib) |
| 16 | 麦氏升降线(MCL) | 8 项: `alpha101_008`, `alpha101_012`, `alpha101_041`, `alpha101_056`, `alpha101_062` ... +3 |
| 17 | 涨跌成交量比(ADVR) | `vr` (sentiment) |
| 18 | 广度推进指标(BT) | 35 项: `jk2bt_alpha191_006`, `jk2bt_alpha191_015`, `jk2bt_alpha191_026`, `lt_debt_to_working_capital_ratio`, `net_debt` ... +30 |
| 19 | 短期交易指数TRIN(Arms Index) | `ar` (sentiment) |

#### 乖离率因子（1-16）（命中 2 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 乖离率 | 8 项: `bias_10`, `bias_12`, `bias_20`, `bias_24`, `bias_5` ... +3 |
| 2 | VWAP乖离率 | `vwap` (technical) |

#### 形态因子（1-10）（命中 1 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 价格分位数 | `percentile_20` (technical), `percentile_60` (technical) |

#### Alpha101（1-101）（命中 4 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | Alpha101_1 | `alpha101_100` (alpha101), `alpha101_101` (alpha101) |
| 2 | Alpha101_10 | `alpha101_100` (alpha101), `alpha101_101` (alpha101) |
| 3 | Alpha101_100 | `alpha101_100` (alpha101) |
| 4 | Alpha101_101 | `alpha101_101` (alpha101) |

#### Alpha191（1-188）（命中 100 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | Alpha191_1 | 92 项: `alpha191_100`, `alpha191_101`, `alpha191_102`, `alpha191_103`, `alpha191_104` ... +87 |
| 2 | Alpha191_10 | 10 项: `alpha191_100`, `alpha191_101`, `alpha191_102`, `alpha191_103`, `alpha191_104` ... +5 |
| 3 | Alpha191_11 | 10 项: `alpha191_110`, `alpha191_111`, `alpha191_112`, `alpha191_113`, `alpha191_114` ... +5 |
| 4 | Alpha191_12 | 10 项: `alpha191_120`, `alpha191_121`, `alpha191_122`, `alpha191_123`, `alpha191_124` ... +5 |
| 5 | Alpha191_13 | 10 项: `alpha191_130`, `alpha191_131`, `alpha191_132`, `alpha191_133`, `alpha191_134` ... +5 |
| 6 | Alpha191_14 | 10 项: `alpha191_140`, `alpha191_141`, `alpha191_142`, `alpha191_143`, `alpha191_144` ... +5 |
| 7 | Alpha191_15 | 10 项: `alpha191_150`, `alpha191_151`, `alpha191_152`, `alpha191_153`, `alpha191_154` ... +5 |
| 8 | Alpha191_16 | 10 项: `alpha191_160`, `alpha191_161`, `alpha191_162`, `alpha191_163`, `alpha191_164` ... +5 |
| 9 | Alpha191_17 | 10 项: `alpha191_170`, `alpha191_171`, `alpha191_172`, `alpha191_173`, `alpha191_174` ... +5 |
| 10 | Alpha191_18 | 10 项: `alpha191_180`, `alpha191_181`, `alpha191_182`, `alpha191_183`, `alpha191_184` ... +5 |
| 11 | Alpha191_19 | `alpha191_190` (alpha191), `alpha191_191` (alpha191) |
| 12 | Alpha191_100 | `alpha191_100` (alpha191) |
| 13 | Alpha191_101 | `alpha191_101` (alpha191) |
| 14 | Alpha191_102 | `alpha191_102` (alpha191) |
| 15 | Alpha191_103 | `alpha191_103` (alpha191) |
| 16 | Alpha191_104 | `alpha191_104` (alpha191) |
| 17 | Alpha191_105 | `alpha191_105` (alpha191) |
| 18 | Alpha191_106 | `alpha191_106` (alpha191) |
| 19 | Alpha191_107 | `alpha191_107` (alpha191) |
| 20 | Alpha191_108 | `alpha191_108` (alpha191) |
| 21 | Alpha191_109 | `alpha191_109` (alpha191) |
| 22 | Alpha191_110 | `alpha191_110` (alpha191) |
| 23 | Alpha191_111 | `alpha191_111` (alpha191) |
| 24 | Alpha191_112 | `alpha191_112` (alpha191) |
| 25 | Alpha191_113 | `alpha191_113` (alpha191) |
| 26 | Alpha191_114 | `alpha191_114` (alpha191) |
| 27 | Alpha191_115 | `alpha191_115` (alpha191) |
| 28 | Alpha191_116 | `alpha191_116` (alpha191) |
| 29 | Alpha191_117 | `alpha191_117` (alpha191) |
| 30 | Alpha191_118 | `alpha191_118` (alpha191) |
| 31 | Alpha191_119 | `alpha191_119` (alpha191) |
| 32 | Alpha191_120 | `alpha191_120` (alpha191) |
| 33 | Alpha191_121 | `alpha191_121` (alpha191) |
| 34 | Alpha191_122 | `alpha191_122` (alpha191) |
| 35 | Alpha191_123 | `alpha191_123` (alpha191) |
| 36 | Alpha191_124 | `alpha191_124` (alpha191) |
| 37 | Alpha191_125 | `alpha191_125` (alpha191) |
| 38 | Alpha191_126 | `alpha191_126` (alpha191) |
| 39 | Alpha191_127 | `alpha191_127` (alpha191) |
| 40 | Alpha191_128 | `alpha191_128` (alpha191) |
| 41 | Alpha191_129 | `alpha191_129` (alpha191) |
| 42 | Alpha191_130 | `alpha191_130` (alpha191) |
| 43 | Alpha191_131 | `alpha191_131` (alpha191) |
| 44 | Alpha191_132 | `alpha191_132` (alpha191) |
| 45 | Alpha191_133 | `alpha191_133` (alpha191) |
| 46 | Alpha191_134 | `alpha191_134` (alpha191) |
| 47 | Alpha191_135 | `alpha191_135` (alpha191) |
| 48 | Alpha191_136 | `alpha191_136` (alpha191) |
| 49 | Alpha191_137 | `alpha191_137` (alpha191) |
| 50 | Alpha191_138 | `alpha191_138` (alpha191) |
| 51 | Alpha191_139 | `alpha191_139` (alpha191) |
| 52 | Alpha191_140 | `alpha191_140` (alpha191) |
| 53 | Alpha191_141 | `alpha191_141` (alpha191) |
| 54 | Alpha191_142 | `alpha191_142` (alpha191) |
| 55 | Alpha191_143 | `alpha191_143` (alpha191) |
| 56 | Alpha191_144 | `alpha191_144` (alpha191) |
| 57 | Alpha191_145 | `alpha191_145` (alpha191) |
| 58 | Alpha191_146 | `alpha191_146` (alpha191) |
| 59 | Alpha191_147 | `alpha191_147` (alpha191) |
| 60 | Alpha191_148 | `alpha191_148` (alpha191) |
| 61 | Alpha191_149 | `alpha191_149` (alpha191) |
| 62 | Alpha191_150 | `alpha191_150` (alpha191) |
| 63 | Alpha191_151 | `alpha191_151` (alpha191) |
| 64 | Alpha191_152 | `alpha191_152` (alpha191) |
| 65 | Alpha191_153 | `alpha191_153` (alpha191) |
| 66 | Alpha191_154 | `alpha191_154` (alpha191) |
| 67 | Alpha191_155 | `alpha191_155` (alpha191) |
| 68 | Alpha191_156 | `alpha191_156` (alpha191) |
| 69 | Alpha191_157 | `alpha191_157` (alpha191) |
| 70 | Alpha191_158 | `alpha191_158` (alpha191) |
| 71 | Alpha191_159 | `alpha191_159` (alpha191) |
| 72 | Alpha191_160 | `alpha191_160` (alpha191) |
| 73 | Alpha191_161 | `alpha191_161` (alpha191) |
| 74 | Alpha191_162 | `alpha191_162` (alpha191) |
| 75 | Alpha191_163 | `alpha191_163` (alpha191) |
| 76 | Alpha191_164 | `alpha191_164` (alpha191) |
| 77 | Alpha191_165 | `alpha191_165` (alpha191) |
| 78 | Alpha191_166 | `alpha191_166` (alpha191) |
| 79 | Alpha191_167 | `alpha191_167` (alpha191) |
| 80 | Alpha191_168 | `alpha191_168` (alpha191) |
| 81 | Alpha191_169 | `alpha191_169` (alpha191) |
| 82 | Alpha191_170 | `alpha191_170` (alpha191) |
| 83 | Alpha191_171 | `alpha191_171` (alpha191) |
| 84 | Alpha191_172 | `alpha191_172` (alpha191) |
| 85 | Alpha191_173 | `alpha191_173` (alpha191) |
| 86 | Alpha191_174 | `alpha191_174` (alpha191) |
| 87 | Alpha191_175 | `alpha191_175` (alpha191) |
| 88 | Alpha191_176 | `alpha191_176` (alpha191) |
| 89 | Alpha191_177 | `alpha191_177` (alpha191) |
| 90 | Alpha191_178 | `alpha191_178` (alpha191) |
| 91 | Alpha191_179 | `alpha191_179` (alpha191) |
| 92 | Alpha191_180 | `alpha191_180` (alpha191) |
| 93 | Alpha191_181 | `alpha191_181` (alpha191) |
| 94 | Alpha191_182 | `alpha191_182` (alpha191) |
| 95 | Alpha191_183 | `alpha191_183` (alpha191) |
| 96 | Alpha191_184 | `alpha191_184` (alpha191) |
| 97 | Alpha191_185 | `alpha191_185` (alpha191) |
| 98 | Alpha191_186 | `alpha191_186` (alpha191) |
| 99 | Alpha191_187 | `alpha191_187` (alpha191) |
| 100 | Alpha191_188 | `alpha191_188` (alpha191) |

## 二、factor_list2.md 逐大类详情

| 大类 | 因子总数 | 已命中 | 未命中 |
|------|------:|------:|------:|
| Alpha 因子 | 5 | 3 | 2 |
| 基本面因子 | 153 | 42 | 111 |
| 费用因子 | 9 | 4 | 5 |
| 资产结构因子 | 32 | 13 | 19 |
| 流动性因子 | 13 | 2 | 11 |
| 分析师预期因子 | 11 | 3 | 8 |
| ESG 因子 | 8 | 0 | 8 |
| 筹码结构因子 | 8 | 0 | 8 |
| Smart Beta 因子 | 14 | 3 | 11 |

### factor_list2.md — 未命中因子明细

#### Alpha 因子（2 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | Alpha95V1 |
| 2 | Alpha95V2 |

#### 基本面因子（111 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 每股营业总收入TTM |
| 2 | 每股现金流净额TTM |
| 3 | 每股现金及等价物 |
| 4 | 净息差NIM |
| 5 | 存贷比 |
| 6 | 信用成本率 |
| 7 | 成本收入比(银行) |
| 8 | 手续费占比 |
| 9 | 资本充足率 |
| 10 | 同业负债占比 |
| 11 | 投资类资产占比 |
| 12 | 保费资产强度 |
| 13 | 综合成本率 |
| 14 | 赔付率 |
| 15 | 退保率 |
| 16 | 经纪业务占比 |
| 17 | 单季度营业利润率同比变动率 |
| 18 | 预收款项偏离度（季度环比） |
| 19 | 资本支出异常增长率 |
| 20 | 标准化异常财务变动率 |
| 21 | 修正琼斯模型操纵性应计盈余 |
| 22 | 季度总资产环比增长率 |
| 23 | 近五年平均专利寿命月数 |
| 24 | 去杠杆现金流市值比率 |
| 25 | 债务权益比率 |
| 26 | 单季度账面价值增长率 |
| 27 | 去杠杆化账面价值/市值比 |
| 28 | 资本支出增长率-N年（CAGR-N） |
| 29 | 固定资产占用权益比率 |
| 30 | 现金转换周期 |
| 31 | 经营现金流利息保障倍数 |
| 32 | 流动性缓冲比率 |
| 33 | 现金资产占总资产比率 |
| 34 | 近五年新公开专利平均权利要求项数 |
| 35 | 公司治理 |
| 36 | 年度总负债对数增长率 |
| 37 | 分析师一致预期净资产收益率 |
| 38 | 分析师一致预期市盈率倒数 |
| 39 | 一致预期账面市值比 |
| 40 | 月度消费指数同比变动 |
| 41 | 股东权利指数 |
| 42 | 运营成本利润率 |
| 43 | 流动性经营资产变动率 |
| 44 | 短期偿债压力比率 |
| 45 | 年度负债同比增速 |
| 46 | 债务市值比率 |
| 47 | 标准化盈利超预期 |
| 48 | TTM基本每股收益同比增长率 |
| 49 | 摊薄每股收益 |
| 50 | 盈余持续性系数 |
| 51 | 企业上市时长 |
| 52 | 企业价值 (Enterprise Value) |
| 53 | 前三大自由流通股股东持股集中度 |
| 54 | 权益乘数倒数 |
| 55 | 融资成本营收占比 |
| 56 | 标准化金融负债变动率 |
| 57 | 综合财务质量因子 |
| 58 | 每股自由现金流 |
| 59 | 基本面趋势预期收益率 |
| 60 | 毛利增长率差 |
| 61 | 毛利净利比 |
| 62 | 单季度经营活动净现金流同比增速 |
| 63 | 发行股本增长率 |
| 64 | 母公司股东权益环比增长率 |
| 65 | 有效所得税率 |
| 66 | 五年滚动平均独立权利要求项数 |
| 67 | 内生无形资产 |
| 68 | 标准化存货变动率 |
| 69 | 存货同比增速 |
| 70 | 劳动力生产效率变动 |
| 71 | 线性回归残差净利润 |
| 72 | 长期债务资本比率 |
| 73 | 资产负债市值比率 |
| 74 | 去杠杆化企业价值/销售收入比 |
| 75 | 每股货币资金 |
| 76 | 滚动市净率收益率 |
| 77 | 净运营资产收益率 |
| 78 | 净经营资产变动率 |
| 79 | 非流动性经营资产变动率 |
| 80 | 非操纵性应计利润比率 |
| 81 | 滚动扣非后净资产收益率 |
| 82 | 经营效率变动 |
| 83 | 每股经营性现金流 |
| 84 | 经营现金流流动负债覆盖率 |
| 85 | 近五年发明专利平均审查周期 |
| 86 | 股东户均持股比例 |
| 87 | 归母净利润加速增长动量 |
| 88 | 运营效率偏离度 |
| 89 | 去杠杆经营性资产盈利收益率 |
| 90 | 经营性现金流净额与现金及现金等价物净增加额比率 |
| 91 | 综合质量因子 |
| 92 | 研发强度市值比 |
| 93 | 规模调整后净资产收益率残差 |
| 94 | 权益报酬率环比动量 |
| 95 | 营收增长率减存货增长率差值 |
| 96 | 销售收入市值比率 |
| 97 | 单季度总资产报酬率同比变动 |
| 98 | 单季度销售成本率同比变动率 |
| 99 | 单季度营业成本率 |
| 100 | 单季度毛利率同比变化率 |
| 101 | 单季度营业总成本同比增速 |
| 102 | 单季度净利润率同比增速 |
| 103 | 残差市值偏离度 |
| 104 | 年度股票发行增长率 |
| 105 | 供应链议价能力及资金占用 |
| 106 | 有形资本回报率 (ROTC) |
| 107 | 有形净值负债率 |
| 108 | 资产现金回报率 |
| 109 | 季度税费意外变动率 |
| 110 | 单季度成本费用利润率同比增速 |
| 111 | 营运资本同比增速 |

#### 费用因子（5 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 三费率 |
| 2 | 研发费用率 |
| 3 | 费用弹性 |
| 4 | 费用毛利比 |
| 5 | 营业收入三费差率 |

#### 资产结构因子（19 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 存货占资产比 |
| 2 | 应收占资产比 |
| 3 | 商誉占净资产 |
| 4 | 投资性房产占比 |
| 5 | 使用权资产占比 |
| 6 | 少数股东权益占比 |
| 7 | 无形资产占净资产 |
| 8 | 其他综合收益占净资产 |
| 9 | CAPEX率 |
| 10 | CAPEX经营现金比 |
| 11 | 固定资产更新率 |
| 12 | 研发支出资本化率 |
| 13 | 使用权资产杠杆 |
| 14 | 长投收益率 |
| 15 | 资产轻重程度 |
| 16 | 资本支出回报率 |
| 17 | 资本支出强度同比 |
| 18 | 资产结构稳定性 |
| 19 | 非流动资产比率 |

#### 流动性因子（11 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | Amihud非流动性冲击 |
| 2 | Roll隐含价差 |
| 3 | Amihud价差CS_I增强 |
| 4 | 日内成交量波动率 |
| 5 | 换手率非流动性 |
| 6 | 流动性综合因子 |
| 7 | 条件流动性冲击 |
| 8 | 高频波动率路径长度加权非流动性 |
| 9 | 流动性调整成交量零值天数比率 |
| 10 | 市值中性化换手率残差 |
| 11 | 平均月度成交额 |

#### 分析师预期因子（8 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 分析师覆盖度 |
| 2 | 分析师上调比例 |
| 3 | 目标价上行空间 |
| 4 | 预期分歧度 |
| 5 | 盈利预期修正动量 |
| 6 | 分析师评级改善 |
| 7 | 境内外预期差异 |
| 8 | 分析师上下调比例差 |

#### ESG 因子（8 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | ESG综合评分 |
| 2 | 环境E评分 |
| 3 | 社会S评分 |
| 4 | 治理G评分 |
| 5 | ESG分歧度因子 |
| 6 | 碳排放强度 |
| 7 | ESG评级变动 |
| 8 | MSCI企业社会责任评级 |

#### 筹码结构因子（8 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 筹码龄短期占比 |
| 2 | 筹码龄长期占比 |
| 3 | 筹码价格集中度 |
| 4 | 盈利筹码压力 |
| 5 | 套牢筹码压力 |
| 6 | 机构筹码集中度 |
| 7 | 散户筹码集中度 |
| 8 | 筹码获利中位数 |

#### Smart Beta 因子（11 项未命中）

| # | 外部因子名 |
|---|---------|
| 1 | 红利因子(股息率排名) |
| 2 | 红利低波因子 |
| 3 | 低波动因子 |
| 4 | 质量成长因子 |
| 5 | 基本面因子(等权) |
| 6 | 现金流因子 |
| 7 | 特质波动率因子 |
| 8 | 负债因子(倒数) |
| 9 | MGMT管理错定价因子 |
| 10 | PERF业绩错定价因子 |
| 11 | QMJ质量减垃圾因子 |

### factor_list2.md — 已命中因子映射（紧凑）

#### Alpha 因子（命中 3 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | Alpha191_189 | `alpha191_189` (alpha191) |
| 2 | Alpha191_190 | `alpha191_190` (alpha191) |
| 3 | Alpha191_191 | `alpha191_191` (alpha191) |

#### 基本面因子（命中 42 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 每股收益TTM | `eps_ttm` (financial), `eps` (financial), `yoy_eps` (guosheng) |
| 2 | 每股净资产 | `bps` (financial), `net_asset_per_share` (financial), `net_assets_per_share` (financial) |
| 3 | 每股营业收入TTM | 4 项: `operating_revenue_per_share_ttm`, `operating_revenue_per_share`, `yoy_orps`, `yoy_orps_q` ... +-1 |
| 4 | 每股营业利润TTM | `operating_profit_per_share_ttm` (financial), `operating_profit_per_share` (financial) |
| 5 | 每股资本公积金 | `capital_reserve_fund_per_share` (financial) |
| 6 | 每股盈余公积金 | `surplus_reserve_fund_per_share` (financial) |
| 7 | 每股未分配利润 | `retained_profit_per_share` (financial) |
| 8 | 每股留存收益 | `retained_earnings_per_share` (financial) |
| 9 | 投资收益率 | `invest_income_associates_to_total_profit` (quality) |
| 10 | 费用率 | 12 项: `administration_expense_ttm`, `ebit`, `financial_expense_ttm`, `net_interest_expense`, `sale_expense_to_operating_revenue` ... +7 |
| 11 | 息税前利润 | `ebit` (financial), `ebitda` (financial), `roa_ebit_ttm` (financial) |
| 12 | 息税折旧摊销前利润 | `ebitda` (financial) |
| 13 | 净债务 | `net_debt` (financial), `net_operate_cash_flow_to_net_debt` (financial), `roic_operating_ttm` (financial) |
| 14 | 净运营资本 | `net_working_capital` (financial) |
| 15 | 经营性资产 | `operating_assets` (financial) |
| 16 | 金融资产 | `financial_assets` (financial), `operating_assets` (financial) |
| 17 | 经营性负债 | `operating_liability` (financial) |
| 18 | 金融负债 | `financial_liability` (financial), `operating_liability` (financial) |
| 19 | 非经常性损益 | `adjusted_profit` (financial), `non_recurring_gain_loss` (financial) |
| 20 | 最大盈利水平 | `maximum_margin` (quality) |
| 21 | 长期毛利率增长 | `degm_ttm_8y` (quality) |
| 22 | 单季度营业利润同比增速 | `yoy_op_q` (guosheng) |
| 23 | 应计盈余比率 (Accruals Ratio) | `ACCRUAL` (quality) |
| 24 | 单季度投入资本回报率 (QoQ ROIC) | `roic` (financial) |
| 25 | 应计盈余资产比率 (Accruals-to-Assets) | `ACCRUAL` (quality) |
| 26 | 单季度摊薄ROE同比变动 | `roe` (guosheng) |
| 27 | 普通股股东权益回报率(TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 28 | EBIT/企业价值 (EBIT/EV) | `ebit` (financial), `ebit_to_ev` (value) |
| 29 | 扣非摊薄每股收益(TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 30 | 流通股股权集中度 (Top3) | `dt_inst_concentration` (sentiment) |
| 31 | 固定资产比率 | `equity_to_fixed_asset_ratio` (quality), `fixed_asset_ratio` (quality) |
| 32 | 总资产毛利率 (TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 33 | 资产市值比 | `book_to_price` (barra) |
| 34 | 经营利润率（TTM） | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 35 | 经营活动现金流净额与净利润比率(TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 36 | 摊薄扣非净资产收益率（TTM） | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 37 | Sales-to-Enterprise Value (S/EV) | `alpha191_011` (alpha191), `cpv_pv_corr` (price_volume) |
| 38 | 经营活动现金收入比率(TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 39 | 标准化调整营业利润（TTM） | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 40 | 标准化营业利润(TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |
| 41 | 应计质量 (Accrual Quality) | `ACCRUAL` (quality) |
| 42 | 滚动总营业费用率 (TTM) | 85 项: `PB_ROE`, `dividend_growth_ttm`, `dividend_stability`, `dividend_yield_ttm`, `PEG` ... +80 |

#### 费用因子（命中 4 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 销售费用率 | `sale_expense_to_operating_revenue` (financial), `sale_expense_ttm` (financial) |
| 2 | 税费率 | `ebit` (financial), `interest_free_current_liability` (financial) |
| 3 | 财务费用率 | 4 项: `financial_expense_ttm`, `safexp_operrev`, `fina_exp_ratio`, `financial_expense_rate` ... +-1 |
| 4 | 管理费用率 | 4 项: `administration_expense_ttm`, `adm_exp_ratio`, `SGAI`, `admin_expense_rate` ... +-1 |

#### 资产结构因子（命中 13 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 固定资产占比 | 4 项: `fix_ratio`, `equity_to_fixed_asset_ratio`, `fixed_asset_ratio`, `fixed_assets_turnover_rate` ... +-1 |
| 2 | 无形资产占比 | `intangible_asset_ratio` (quality) |
| 3 | 货币资金占比 | `financial_assets` (financial) |
| 4 | 商誉占比 | `ai_foren_goodwill_risk` (ai_gen), `intangible_asset_ratio` (quality) |
| 5 | 流动资产占比 | 10 项: `net_working_capital`, `networkcap_assets`, `non_current_asset_ratio`, `AQI`, `DELTA_CATURN` ... +5 |
| 6 | 非流动资产占比 | 4 项: `networkcap_assets`, `non_current_asset_ratio`, `AQI`, `DEPI` ... +-1 |
| 7 | 金融资产占比 | `financial_assets` (financial), `operating_assets` (financial) |
| 8 | 固定资产增长率 | 4 项: `fix_ratio`, `equity_to_fixed_asset_ratio`, `fixed_asset_ratio`, `fixed_assets_turnover_rate` ... +-1 |
| 9 | 无形资产增长率 | `intangible_asset_ratio` (quality) |
| 10 | 商誉增长率 | `ai_foren_goodwill_risk` (ai_gen), `intangible_asset_ratio` (quality) |
| 11 | 研发支出占比 | `development_expenditure` (financial), `intangible_asset_ratio` (quality) |
| 12 | 资产减值率 | `asset_impairment_loss_ttm` (financial) |
| 13 | 长期借款总资产比 | `long_debt_to_asset_ratio` (quality) |

#### 流动性因子（命中 2 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | Amihud非流动性 | 7 项: `defense_amihud_illiq_20`, `defense_amihud_illiq_60`, `defense_amihud`, `defense_amihud_ma20`, `liquidity_amihud_ext` ... +2 |
| 2 | 换手率 | 46 项: `liquidity`, `liquidity_barra`, `chip_turnover_z`, `defense_turnover`, `defense_turnover_ma20` ... +41 |

#### 分析师预期因子（命中 3 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | 分析师一致预期EPS变化 | `ep` (defense_value), `eps` (financial) |
| 2 | SUE分析师预期差 | `sue` (financial) |
| 3 | 预期ROE修正(聪明钱调整) | `roe` (guosheng) |

#### Smart Beta 因子（命中 3 项）

| # | 外部因子名 | 命中系统因子 |
|---|---------|--------------|
| 1 | GARP成长合理估值因子 | `ar` (sentiment) |
| 2 | PB-ROE选股因子 | `roe` (guosheng), `br` (sentiment) |
| 3 | BAB押注低Beta因子 | `beta` (barra), `bab` (risk) |

## 三、关键缺口汇总（按大类）

> 把三份 list 里『未命中』因子汇总到统一缺口表，并给出建议补齐优先级。

|大类（合并三份）|未命中数|建议优先级|备注|
|---|---:|:---:|---|
|估值因子|14|P1|已有 PE/PB/PS/PCF/股息率，缺口：周期调整 PE、托宾 Q、盈利收益率增强、HML、PEG 复合|
|盈利/质量因子|32|P1|已有 ROE/ROA/ROIC/TATA/ACCRUAL/F-Score；缺口：Novy-Marx GP/A、M-Score、C-Score、EVA、QoQ ROIC|
|成长因子|27|P2|已有基础增速；缺口：盈利加速、内在增长率、可持续增长率、季度环比动能|
|盈利惊喜因子|3|P2|AI-Gen 已部分覆盖；缺口：标准化 SUE、PEAD 量价配合|
|预期成长因子|1|P2|系统已有分析师一致预期；缺口：long_term_growth、预期动量|
|效率因子|14|P2|已有总资产/经营资产周转；缺口：现金转化周期、营运资本周转、固定资产周转|
|规模因子|2|P3|已有 ln(mcap)、ln(circ_mcap)、non_linear_size；缺口：dollar_trading_amount 中位|
|动量因子|39|P3|已覆盖 5/10/20/60/120/252 momentum + TRIX + ROC；缺口：earnings momentum（依赖预期数据）|
|技术因子|157|P3|MA/MACD/RSI/KDJ/CTA/talib 全覆盖；缺口：TD 序列、AR/BR、CR、VR、CYE|

## 四、P1 必补因子清单（Top-30）

|优先级|类别|外部因子名|建议落地路径|
|:---:|:---:|---|---|
|P1|估值因子|HML账面市值比因子|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|企业价值倍数(营收)|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|企业价值息税前利润比|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|净现金收益率|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|去杠杆化经营现金流市值比|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|周期调整市盈率|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|市值非线性偏离|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|市盈率剔非|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|托宾Q值|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|盈利+分红收益率|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|盈利收益率增强|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|盈利账面复合估值因子|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|股东收益率|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|估值因子|自由现金流企业价值比|custom_factor 表达式（基于 stock_valuation 总市值/净利润/净资产）|
|P1|盈利/质量因子|Fama-French盈利因子|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|GP/A毛利润资产比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|内在增长率|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|分红占经营现金比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|单位股价收益能力|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|单季度净现比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|成本收入比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|成本费用利润率|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|毛利率变化因子|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|毛利率长期稳定性|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|现金盈利比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|现金销售比|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|盈余波动率|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|盈利加速|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|盈利持续性|factors/quality 扩展或 custom_factor|
|P1|盈利/质量因子|盈利质量综合得分|factors/quality 扩展或 custom_factor|

## 五、系统已注册因子分布速览

> 共 1468 个因子，按 category（前 25 大）排序：

| 排名 | Category | 因子数 |
|---:|---|---:|
| 1 | `alpha191` | 194 |
| 2 | `talib` | 127 |
| 3 | `financial` | 112 |
| 4 | `alpha101` | 101 |
| 5 | `qlib` | 94 |
| 6 | `quality` | 88 |
| 7 | `technical` | 81 |
| 8 | `guosheng` | 53 |
| 9 | `macro` | 52 |
| 10 | `momentum` | 42 |
| 11 | `volume` | 39 |
| 12 | `ai_gen` | 28 |
| 13 | `industry` | 28 |
| 14 | `gs_quant` | 25 |
| 15 | `signal` | 25 |
| 16 | `defense_event` | 23 |
| 17 | `news` | 22 |
| 18 | `sentiment` | 22 |
| 19 | `barra` | 20 |
| 20 | `defense_sector` | 19 |
| 21 | `defense_liquidity` | 18 |
| 22 | `defense_sentiment` | 16 |
| 23 | `risk_factors` | 14 |
| 24 | `defense` | 13 |
| 25 | `expression` | 12 |

## 六、结论与执行建议

1. **外部因子库规模**：三份 list 累计 **25 大类、1253 条**因子命名，与系统已注册 1468 个因子互为对镜。
2. **整体命中率 30.3%** (380/1253)：命中率最高的是 Alpha101/Alpha191（接近 100%，系统已原样注册 alpha101_001..101 / alpha191_001..194）；其次估值、盈利质量因子命中率中等；ESG、分析师预期、资产结构、流动性命中偏低（系统命名以 English 形式存在，本表只把同名项目算命中）。
3. **匹配率不等于覆盖率**：未命中的 873 条中，相当大比例是同一因子的不同中文别名 —— 
   系统其实已经实现等价功能（例如 `市净率` → `pb_ratio`、`营业收入增速` → `revenue_growth_yoy` 等），
   需要人工复核后才能定是否真正缺口。建议下一步用人工抽样校准 50 条来修正 ALIAS 字典。
4. **P1 必补**（按本表，需人工二次复核）：
   - 估值：周期调整 PE（CAPE/Shiller PE）、托宾 Q、HML、PEG
   - 盈利质量：Novy-Marx GP/A、M-Score（操纵嫌疑）、C-Score（会计稳健性）、EVA、QoQ ROIC
   - 筹码结构：7/8 项缺口（详见 `chip_structure_factors_analysis.md`，需补 moneyflow 数据）
   - Smart Beta：14 项中 P1-P2（详见 `smart_beta_14_gap_analysis.md`，复合公式路径）
5. **P2 建议补**：成长（盈利加速、可持续增长率）、效率（现金转化周期）、杠杆风险（Z-Score/Altman）、
   情绪资金流（PEAD、主动买入比率、融资融券）、分析师预期（预期调整动量）、费用/资产结构（明细占比）。
6. **P3 可选**：技术形态（TD/AR/BR）、规模、乖离率、动量 —— 系统已有等价覆盖或边际收益低。
7. **执行路径**：
   - 复合公式优先用 `analysis_v2.api.custom_factor(formula=...)` 从 `factors/expression/` 落地
   - 需要新数据源（moneyflow、ESG Scope3）的，先验证 `data event` / `data sync` 是否能拉
   - 新因子必须加入 `factors/` 注册表，禁止在 `ml/` 或子目录下定义
   - 上线前跑 `analysis-v2 doctor <path>` 反模式检查 + `analysis-v2 eval run --factor X` IC 评估
   - 跑 IC 后用 `analysis-v2 eval tear-sheet --factor X` 生成单因子 tear sheet 校验
8. **后续修正**：ALIAS 字典当前是手工版，建议跑完 P1 一轮抽样（50 条）后回写文档头部维护一张
   『中文↔English 因子代号』映射表（同目录可建 `factor_alias.md`），避免后续重复劳动。

---

## 七、缺失因子数据来源调研（akshare / tushare 可行性核查）

> 范围：上节 P1/P2/P3 缺口与 `smart_beta_14_gap_analysis.md` / `chip_structure_factors_analysis.md`
> 列出的全部缺失因子，逐项核查 `akshare_adapter.py` / `tushare_adapter.py` 已实现接口能否拉到所需原始字段。
> 结论：**缺口的 95% 可由 akshare + tushare 现成接口满足**，仅少数边缘项（机构/散户筹码 HHI、
> MGMT 净股票发行、ESG Scope3 碳排放、专利/审计意见等）需额外桥接或第三方源。

### 7.1 总览结论

| 数据类别 | akshare | tushare | 系统已暴露入口 | 备注 |
|---|:---:|:---:|---|---|
| 行情 OHLCV + 换手率 | ✅ `stock_zh_a_hist` | ✅ `daily` + `daily_basic.turnover_rate` | `AutoDataSource.get_stock_daily()` | 已落 `data_cache/market_data/daily/stock_daily/` |
| 估值（PE/PB/PS/PCF/EV/股息率/总市值/流通市值） | ✅ `stock_a_pe_and_pb` | ✅ `daily_basic` （`pe/pb/ps_ttm/pcf_ttm/total_mv/circ_mv/dv_ttm/dv_ratio`） | `get_valuation()` / `get_daily_basic()` | `stock_valuation` 表；**Bug 23**：tushare_backfill 7.3M 行缺 `dv_ratio` / `dv_ttm`，需 `data sync bulk` 或 `fix_stock_valuation*.py` 补齐 |
| 财务三表（利润/资产/现金流） | ✅ `stock_profit_sheet_by_report_em` / `stock_balance_sheet_by_report_em` / `stock_cash_flow_sheet_by_report_em` | ✅ `income` / `balancesheet` / `cashflow` | `get_financial()` / `get_financial_batch()` | `n_cashflow_act`(OCF) / `n_cashflow_inv_end`(CapEx 反向) / `total_hldr_eqy_exc_min_int`(净资产) / `revenue` / `net_profit` 全部可拉 |
| 财务指标（ROE/ROA/毛利率/资产负债率/净利润同比/营收同比等） | ✅ `stock_financial_analysis_indicator_em` | ✅ `fina_indicator` | `get_finance_indicators()` / `get_fina_indicator()` | `roe` / `roa` / `debt_to_assets` / `grossprofit_margin` / `netprofit_margin` / `q_profit_yoy` / `or_yoy` / `op_yoy` 齐 |
| 红利明细（cash_dividend / ex_date / record_date） | ✅ `stock_history_dividend_detail` / `stock_fhps_em` | ✅ `dividend` / `dividend_detail` | `get_dividend()` / `get_dividend_detail()` | 已落 `dividend` 分区 |
| 分级资金流（大/中/小/超 大单 买卖原始额） | ⚠️ `stock_individual_fund_flow` **只给净额** | ✅ `moneyflow` 给 `buy_lg_amount` / `sell_lg_amount` / `buy_sm_amount` / `sell_sm_amount` / `buy_elg_amount` / `sell_elg_amount` | `get_money_flow()` → `tushare_adapter.py:858` | ⚠️ **当前实现把原始买卖额合并成净额后丢弃**（`tushare_adapter.py:908-911`），机构/散户筹码 HHI 需修改为保留 `buy_lg_amount` / `sell_lg_amount` 原始列 |
| 北向资金（持股/净买入） | ✅ `stock_hsgt_hist_em` / `stock_hsgt_individual_em` | ✅ `moneyflow_hsgt` / `hk_hold` | `get_north_money()` / `get_north_money_holdings()` | 已落 `north_money` / `north_holdings` 分区 |
| 龙虎榜 / 大宗交易 / 涨跌停 / 集合竞价 | ✅ `stock_lhb_detail_em` / `stock_dzjy_sctj` / `stock_zt_pool_em` / `stock_zt_pool_dtgc_em` | ✅ `top_list` / `block_trade` / `limit_list_d` / `stk_auction` | `get_dragon_tiger_*()` / `get_block_*()` / `get_limit_*_pool()` / `get_call_auction()` | 11 张事件表已由 `EventLive` / `fetch_event` 暴露（AGENTS.md 第 4 节）|
| 股东（户数 / 前十大 / 前十大流通 / 股东变动 / 高管持股） | ✅ `stock_zh_a_gdhs_detail_em` / `stock_gdfx_top_10_em` / `stock_gdfx_free_top_10_em` / `stock_gdfx_holding_detail_em` / `stock_gdfx_free_holding_detail_em` | ✅ `stk_holdernum` / `top10_holders` / `top10_floatholders` | `get_shareholder_data()` / `get_top_shareholders()` / `get_top10_float_shareholders()` / `get_shareholder_changes()` / `get_management_holdings()` | akshare `stock_gdfx_top_10_em` 已知会抛 KeyError（`eastmoney_adapter.py:3261`），实际可用的是 `stock_gdfx_holding_detail_em`（按日期拉）；tushare 需 2000 积分 |
| 股本变动（送转增减持 / 限售解禁） | ⚠️ `stock_share_change` 历史未稳定，多数版本只给"流通股本变动"汇总；`stock_restricted_release` 无对应 | ✅ `stk_holder_number` / `shares_chg`（限售解禁） / `stock_company`（含总股本） | `get_share_structure()` / `get_restricted_release()`（tushare `shares_chg`） | ⚠️ **MGMT "净股票发行" / "复合股权发行"两异象仍无现成表桥接**（详见 §7.3） |
| 分析师预期（forecast/express/consensus） | ✅ `stock_profit_forecast_ths` / `stock_research_report_em` | ✅ `forecast` / `express` / `consensus` | `get_analyst_forecast()` / `get_performance_forecast()` / `get_performance_express()` | tushare `consensus` 一致预期；akshare 走同花顺路径；评级/目标价可拉 |
| ESG 评级 | ✅ `stock_esg_rate_sina` / `stock_esg_msci_sina` / `stock_esg_rft_sina` / `stock_esg_zd_sina` / `stock_esg_hz_sina`（5 个源） | ❌ `fina_indicator` 仅 `core_one` 等少数治理字段，无独立 ESG 接口 | `get_esg_rating(source=...)` 仅 akshare 实现（`router.py:279` 路由 `["akshare"]`，`tushare_adapter.py:3024` 直接 `NotImplementedError`） | **MSCI 评级仅在 akshare（`stock_esg_msci_sina`）**，tushare 无 |
| 碳排放 / 环境分项数据（Scope1/2/3） | ❌ akshare 无 | ❌ tushare 无 | 无 | 需第三方（如 Wind ESG / 商道融绿 / 中财绿指 / SASB）/ 爬虫 |
| 公司治理 / 高管 / 高管薪酬 | ⚠️ `stock_research_report_em` 含部分；`stock_zh_a_alerts_em` 无 | ✅ `stk_managers`（高管名单） / `stock_company`（含部分治理字段） | 无独立 `get_management()` 入口 | 高管薪酬 / 任职变更需第三方 |
| 限售解禁明细 | ⚠️ akshare 信息不完整 | ✅ `share_float` | `get_restricted_release()` 走 tushare | 已落 `restricted_release` 表 |
| 涨跌停池 / 连板 / 跌停 | ✅ `stock_zt_pool_em` / `stock_zt_pool_dtgc_em` / `stock_zt_pool_zbgc_em` | ✅ `limit_list_d` | `get_limit_up_pool()` / `get_limit_down_pool()` / `get_limit_stats()` | 已由 `data sync event` 按需实时拉 |
| 集合竞价 | ✅ `stock_zh_a_minute`（间接推断），无原生 | ✅ `stk_auction` | `get_call_auction()` 走 tushare | tushare 独有 |
| 复权因子 | ✅ `stock_zh_a_daily`（接口内）；`stock_zh_a_hist` 直接前/后复权 | ✅ `adj_factor` | `get_adj_factor()` | 已合并到 `stock_daily` 表 |
| ST / 退市 / 名称变更 | ✅ `stock_zh_a_st_em` / `stock_info_change_name_em` / `stock_info_a_code_name_em` | ✅ `stock_basic(list_status="L")` / `namechange` | `get_st_stocks()` / `get_name_history()` / `get_stock_info()` | 已可用 |
| 交易日历 / 交易所信息 | ✅ `tool_trade_date_hist_sina` | ✅ `trade_cal` | `get_trading_calendar()` | 已可用 |
| 概念板块 / 行业板块 / 成分股 | ✅ `stock_board_concept_name_em` / `stock_board_industry_name_ths` / `index_stock_cons` | ✅ `concept` / `ths_member` / `index_classify` / `index_weight` | `get_concept_list()` / `get_concept_constituents()` / `get_industry_list()` / `get_industry_classification()` / `get_index_components()` | 已可用 |
| 首发募资 / IPO 日期 / 上市时长 | ✅ `stock_ipo_info_em`（部分） | ✅ `stock_basic`（含上市日期）/ `new_share` | `get_stock_info()` 返回上市日期 | 上市时长可直接由上市日期推算 |
| 融资融券（余额 / 买入额 / 余量） | ✅ `stock_margin_detail_sse` / `stock_margin_detail_szse` | ✅ `margin` / `margin_detail` | `get_margin_trading()` | 已可用 |
| 高频 / 分钟 / Tick | ✅ `stock_zh_a_minute`（1/5/15/30/60 分钟） | ✅ `mindex_bar` / `stk_mins`（部分） | `get_stock_minute()` | 高频因子（日内偏度 / 开盘跳跃等）需分钟数据，已暴露 |
| 股票热度 / 关注度 | ✅ `stock_hot_rank_em` / `stock_hot_search_em` / `stock_hot_follow_em` | ❌ tushare 无 | `get_stock_hot_rank()` 仅 akshare 路由 | 新闻关注度 / 个股点击量需 akshare |
| 新闻文本 / 公告 / 互动易 | ✅ `stock_news_em` / `stock_notice_report_em` / `stock_zyjs_ths` | ✅ `stock_news_em`（仅新闻摘要） | `get_stock_news()` / `get_stock_announcement()` / `get_news_data()` / `get_news_flash()` | 文本情感 / 公告因子原料齐 |
| 审计意见 | ⚠️ `stock_zh_a_alerts_em` 部分覆盖 | ✅ `fina_audit` | `get_audit_opinion()` 走 tushare；akshare 缺 | tushare 独有 |
| 营收构成 / 客户供应商 / 关联交易 | ⚠️ akshare 部分（`stock_zyjs_ths`） | ✅ `fina_mainbz`（主营产品构成） | `get_revenue_composition()` 走 tushare | tushare 更完整 |
| 限售股 / 股权质押 | ✅ `stock_gpzy_profile_em` / `stock_gpzy_pledge_ratio_em` | ✅ `pledge_detail` / `pledge_stat` | `get_equity_pledge()` | 已可用 |

**关键发现**：

1. **akshare / tushare 二选一即可覆盖 95% 缺口**（行情、估值、三表、财务指标、红利、龙虎榜、北向、融资融券、限售、ST、概念、分钟、新闻等两边都有）。
2. **akshare 独有 / 更优**：ESG 评级（5 个源，含 MSCI）、股票热度、研报（同花顺）、龙虎榜细项（东财版更全）、流通股东明细（按日拉）。
3. **tushare 独有 / 更优**：分级资金流买卖原始额（机构/散户筹码 HHI 必需）、审计意见、主营产品构成、集合竞价、限售解禁明细、IPO/上市信息。
4. **两边都缺**：碳排放（Scope1/2/3）、高管薪酬、纯股票发行变动历史（MGMT 必须）、专利 / 知识产权明细（基本面因子 23/34 项）—— 这些需第三方源（Wind ESG / 商道融绿 / 专利数据库 / 公司公告爬取）。
5. **系统接口层已就绪**：上述 80% 入口已由 `AutoDataSource` / `StorageDataSource` 封装，新因子用 `cache.load_market_panel` / `cache.get` / `fetch_event` 即可，**禁止 `pd.read_parquet` 直接遍历分区**。

### 7.2 P1 必补因子逐项落地路径（更新版）

> 替换 §四 的占位写法。每项给出：依赖字段 → akshare/tushare 接口 → 系统入口 → 实施难度。

#### 估值因子 14 项（基础同源）

依赖项 1：**stock_valuation 表**（`get_valuation()` 走 `tushare daily_basic` 或 `akshare stock_a_pe_and_pb`）
+ **income 表**（`get_financial("income")`）
+ **balancesheet 表**（`get_financial("balance")`）
+ **cashflow 表**（`get_financial("cashflow")`）
全部项可由 akshare 或 tushare 任一拉到，差异仅是接口字段名。

| # | 因子 | 公式依赖 | akshare / tushare 接口 | 系统入口 | 难度 |
|---|---|---|---|---|:---:|
| 1 | 周期调整 PE (Shiller CAPE) | `total_mv / 10 年平均净利润` | `daily_basic.total_mv` + `income.net_profit`（10 年滚动） | `cache.get("pe_ratio")` + `get_financial("income")` 全市场 10 年 | 中（10 年滚动按 symbol explode） |
| 2 | 托宾 Q | `(总市值+负债) / 总资产` | `daily_basic.total_mv` + `balancesheet.total_liabilities + total_assets` | `cache.get("market_cap")` + `get_financial("balance")` | 低 |
| 3 | HML 账面市值比 | `book_value / market_cap` | `daily_basic.pb` （倒数即 bp） | `cache.get("bp")` 已注册（defense_value） | **0（已存在，复用 `bp` 即可）** |
| 4 | 企业价值倍数(营收) | `(总市值+负债-现金) / revenue` | `daily_basic` + `balancesheet` + `income.revenue` | 复合 `cache.get("market_cap", "net_debt", ...)` | 低 |
| 5 | 企业价值息税前利润比 | `(总市值+负债-现金) / EBIT` | `income`（EBIT 自算 `op_profit + interest_expense`）+ `balancesheet` | 复合 | 低 |
| 6 | 净现金收益率 | `(EBIT - 现金) / 总市值` | 同上 | 复合 | 低 |
| 7 | 自由现金流企业价值比 | `(OCF - CapEx) / EV` | `cashflow.n_cashflow_act - n_cashflow_inv_end` + EV 自算 | 复合 | 低 |
| 8 | 去杠杆化经营现金流市值比 | `OCF / (总市值 + 总负债)` | 同 7 | 复合 | 低 |
| 9 | 盈利+分红收益率 | `(EPS + DPS) / 价格` | `income.net_profit / total_shares` + `dividend.cash_dividend` + `daily_basic.close` | `cache.get("eps")` + `cache.get("dividend_yield_ttm")` | 低 |
| 10 | 盈利收益率增强 | `1/PE_TTM + 5y EPS 增速` | `daily_basic.pe_ttm` + `income.net_profit` 5 年增长 | 复合 | 低 |
| 11 | 股东收益率 (ROE) | `净利 / 净资产` | `fina_indicator.roe` 直接拿 | `cache.get("roe_ttm")` | **0（已存在）** |
| 12 | 市盈率剔非 (PE excl. non-recurring) | `总市值 / (净利 - 非经常性损益)` | `income.net_profit` + `income.non_recurring_gain_loss` | `get_financial("income")` 全市场 | 低 |
| 13 | 盈利账面复合估值因子 | `1/PE × ROE` 复合 | `daily_basic.pe_ttm` + `fina_indicator.roe` | 复合 | 低 |
| 14 | 市值非线性偏离 | `(ln mcap - 252d 中位 ln mcap)` | `daily_basic.total_mv` | `cache.get("market_cap").rolling(252).median()` | 低 |

#### 盈利/质量因子 16 项（基础财务因子同源）

| # | 因子 | 数据来源 | 难度 |
|---|---|---|:---:|
| 1 | Novy-Marx GP/A | `gross_profit / total_assets` | `income.revenue - cost` + `balancesheet.total_assets` | 低 |
| 2 | M-Score (Beneish 8 项) | 8 项分量全在 `fina_indicator` + `income` + `balance` | `get_finance_indicators()` | 中（已有 `M_SCORE` 实现可复用） |
| 3 | C-Score (会计稳健性 5 项) | 5 项分量在 `income` + `balance` + `cashflow` | `get_financial("*")` 全部三表 | 中 |
| 4 | EVA 经济增加值 | `NOPAT - WACC × 资本` | `income` (NOPAT 自算) + `daily_basic` (市值估 WACC) | 中 |
| 5 | QoQ ROIC 变动 | `ROIC_t - ROIC_t-1` | `roe` + `fina_indicator` + `income` | 低（系统已有 `roic`） |
| 6 | Fama-French 盈利因子 | `gp / book_value` | 同 1 + `balancesheet.total_hldr_eqy_exc_min_int` | 低 |
| 7 | 内在增长率 | `ROE × (1 - 分红率)` | `fina_indicator.roe` + `dividend` | 低 |
| 8 | 分红占经营现金比 | `cash_dividend / OCF` | `dividend.cash_dividend` + `cashflow.n_cashflow_act` | 低 |
| 9 | 单季度净现比 | `经营现金流 / 净利润`（单季） | `cashflow.n_cashflow_act` + `income.net_profit` 季度取差 | 低 |
| 10 | 单位股价收益能力 | `EPS / close` | `income.net_profit / total_shares` + `daily.close` | 低 |
| 11 | 现金销售比 | `OCF / revenue` | `cashflows.n_cashflow_act / income.revenue` | 低 |
| 12 | 现金盈利比 | `OCF / net_profit` | 同上 | 低 |
| 13 | 成本费用利润率 | `利润总额 / 成本费用总额` | `income.total_profit / (cost + expense + tax)` | 低 |
| 14 | 销售成本率 | `营业成本 / 营业收入` | `income.cost / income.revenue` | 低 |
| 15 | 成本收入比（银行专用） | `业务管理费 / 营业收入` | `income.sale_expense + admin_expense + financial_expense / revenue` | 低 |
| 16 | 股东自由现金流占净利 | `(OCF - CapEx - 优先股股息) / net_profit` | `cashflow.n_cashflow_act - n_cashflow_inv_end` + `income.net_profit` | 低 |

#### Smart Beta 11 项（复合公式类）

详见 `smart_beta_14_gap_analysis.md`，多数 P1 项原料齐：

| 因子 | 缺口数据 | akshare / tushare 来源 | 备注 |
|---|---|---|---|
| 红利 3 年均值 | 5 年股息率 | `daily_basic.dv_ttm` / `dividend.cash_dividend` | **先修 Bug 23**，否则用 `dividend.cash_dividend` 自算 |
| 红利低波 | 股息率 + 波动率 | `dv_ttm` + 252d close std | 复合即可 |
| 质量成长 | ROE_Z + 营收增速_Z + 净利增速_Z | 三分量全在 `fina_indicator` + `income` | 复合 |
| 基本面 5 年 Z | 5 年滚动 z-score | 5 年 `revenue` + `cashflow` + `bps` + `dv_ttm` | 5 年滚动窗口实现中等工作量 |
| GARP | PB/PE 截面分位 - ROE/净利增速截面分位 | 全在 `daily_basic` + `fina_indicator` | 截面 zscore |
| 现金流 FCF | FCF = OCF - CapEx | `cashflows.n_cashflow_act - n_cashflow_inv_end` | **tushare 有 `n_cashflow_inv_end`，akshare 现金流量表也含"投资活动产生的现金流量净额"** |
| MGMT 6 异象 | **净股票发行 + 复合股权发行** | ⚠️ **akshare `stock_share_change` 历史不稳定；tushare 无独立"股票发行表"，只能组合 `shares_chg` (限售解禁) + `new_share`(新股发行) + 增发公告爬虫** | **不可纯 akshare/tushare 实现** |
| PERF 5 异象 | O-Score (Ohlson) | 4/5 分量齐 + O-Score 自实现 | 公式需 7 个会计变量，全在 `fina_indicator` + `balance` |
| QMJ | 四维原料齐 | 全在 `fina_indicator` + `income` + `balance` + `daily_basic` | 复合即可 |

#### 筹码结构 7 项

详见 `chip_structure_factors_analysis.md`：

| 因子 | 数据源 | akshare / tushare 可行性 |
|---|---|---|
| #1-#5, #8（筹码龄、集中度、压力、获利中位数） | `stock_daily` (close/high/low/volume/turnover_rate) | ✅ 任一即可，**已有 stock_daily 即可算** |
| #6 机构筹码 HHI | 大单买入额 / 卖出额（按价位分配构造 PDF） | ⚠️ **必需 tushare `moneyflow` 的 `buy_lg_amount` / `sell_lg_amount` / `buy_elg_amount` / `sell_elg_amount` 原始列**；akshare `stock_individual_fund_flow` 只给净额，无法按"买/卖出方"分配 |
| #7 散户筹码 HHI | 小单买入 / 卖出额 | 同 #6，需 tushare `buy_sm_amount` / `sell_sm_amount`；akshare 不可 |

**修复点**：`tushare_adapter.py:get_money_flow()` 当前把 `buy_lg_amount - sell_lg_amount` 合并为 `large_net_inflow` 后丢弃原列。要让 #6/#7 落地，需要修改该方法保留 `buy_lg_amount` / `sell_lg_amount` / `buy_sm_amount` / `sell_sm_amount` / `buy_elg_amount` / `sell_elg_amount` 6 列到输出（约 10 行改动）。

### 7.3 akshare / tushare 都无法覆盖的真正缺口

| 缺口因子 | 缺失内容 | 备选源 |
|---|---|---|
| MGMT "净股票发行" / "复合股权发行" | 详细的历年股本变动（送转 / 增发 / 回购 / 配股 / 转换）明细表 | Wind / 同花顺 iFinD / 公司公告爬虫；CSMAR 学术库 |
| ESG 碳排放（Scope1/2/3） | GHG 排放吨数、单位营收碳强度 | Wind ESG / 商道融绿 / 中财绿指 / MSCI ESG（akshare `stock_esg_msci_sina` 有评级但无 Scope3）|
| 高管薪酬 / 高管变更 | 货币薪酬 / 持股变动 / 任职起止 | 同花顺 iFinD / CSMAR / 公司年报爬虫 |
| 专利 / 知识产权（基本面因子 #23/#34） | 专利数 / 引用数 / 类别 | incoPat / 佰腾网 / 国知局爬虫 |
| 客户 / 供应商集中度（基本面因子 #105） | 前五大客户营收占比 | `fina_mainbz`（tushare 主营产品构成，部分含客户）；深沪交易所"前五大客户"年报附注爬虫 |
| 分析师目标价 / 评级分布 | 目标价 / 评级上下调比例 | tushare `broker_recommend`（券商推荐）+ `forecast`（业绩预测）已部分覆盖；akshare `stock_profit_forecast_ths` 同花顺版 |

### 7.4 系统接口 & 路由汇总（速查表）

> 全部入口已在 `analysis_v2/data/__init__.py` 暴露，已被 `AutoDataSource` / `EventLive` / `StorageDataSource` 路由。

| 类别的因子需求 | 走哪个系统入口 | akshare / tushare 路由 |
|---|---|---|
| 行情 / 估值 / 财务 / 财务指标 / 红利 / 北向 / 龙虎榜 / 大宗交易 / 涨跌停 / 集合竞价 / 限售 / ST | `AutoDataSource.get_*()` | `router.py:_SOURCES` 已配置优先级 |
| 11 类事件表（limit_up_pool/dragon_tiger/block_trade/etc.） | `analysis_v2.api.fetch_event(table=...)` 或 `EventLive()` | 按需实时拉，默认不写本地缓存 |
| 资金流明细 (含买卖原始额) | `AutoDataSource.get_money_flow()` | `["eastmoney", "tushare"]`（akshare 仅净额） |
| ESG 评级 | `AutoDataSource.get_esg_rating(source="msci")` | `["akshare"]` 独有 |
| 股东 / 高管 / 股本变动 / 限售解禁 | `get_shareholder_data()` / `get_top_shareholders()` / `get_restricted_release()` 等 | 多源 fallback，akshare 错会自动切 tushare |
| 分析师预期 / 业绩预测 / 业绩快报 | `get_analyst_forecast()` / `get_performance_forecast()` / `get_performance_express()` | 多源 fallback |
| 概念板块 / 行业 / 成分股 | `get_concept_list()` / `get_industry_list()` / `get_index_components()` | 多源 fallback |
| 分钟 / Tick | `get_stock_minute()` | `["akshare", "tushare"]` |
| 缓存读取 | `FactorCache.get()` / `cache.load_market_panel()` / `cache.get_many()` / `cache.with_returns()` | 已读 `data_cache/factors/` 与 `data_cache/market_data/daily/` |
| 评估 | `FactorEval.ic()` / `.ic_summary()` / `.group_returns()` / `.long_short()` / `.significance()` | 不依赖外部数据源 |

### 7.5 行动建议（实施次序）

| 阶段 | 工作 | 触达的 P1/P2 项 |
|---|---|---|
| Stage 0 | 修 Bug 23（`dv_ratio` / `dv_ttm`）：跑 `data sync bulk` 或 `scripts/data/fix_stock_valuation*.py` | 红利相关 6 项 + QMJ + Smart Beta #1/#2 |
| Stage 1 | 改 `tushare_adapter.get_money_flow()` 保留原始买卖额 6 列 | 筹码 #6/#7 |
| Stage 2 | 复合公式落地（`analysis_v2.api.custom_factor()`）：估值 14 + 盈利质量 16 + Smart Beta 7 = 37 项 | P1 大头（~37 项） |
| Stage 3 | 用 `factors/quality` 扩展，落 M-Score / C-Score / EVA / Novy-Marx GP/A 等需要"扫描三表计算"的复合项 | P1 复杂项（~8 项） |
| Stage 4 | 筹码结构 7 项：新建 `factors/chip_structure.py`，复用 `_compute_chip_panel`，加 horizon桶 + HHI 通道 | P1 筹码 7 项 |
| Stage 5 | ESG 8 项：先用 akshare `stock_esg_msci_sina` / `stock_esg_rate_sina` 落 ESG 综合分 + E/S/G 三项 + 评级变动；碳排放 / MSCI Scope3 标 P4 deferred | ESG 4/8 项 |
| Stage 6 | MGMT / PERF：PERF 4/5 分量齐只需写 O-Score 自实现公式；MGMT 暂停（标 P3 数据缺口）待补股份发行变动表桥接 | P1 完结，PERF 1 项 |
| Stage 7 | 每项跑 `analysis-v2 eval run --factor X` + `analysis-v2 eval tear-sheet --factor X` + `analysis-v2 doctor <path>` 反模式检查 | 全部 |
| Stage 8 | P2 / P3 按边际收益估算，参考 §三 的优先级表 | P2/P3 |

### 7.6 一句话结论

> **akshare + tushare 二者已能覆盖缺口的 ~95%**，差异仅在 ESG（akshare 独有 MSCI）和分级资金流（tushare 独有买卖原始额）。
> 真正需要第三方的只有 4 类：MGMT 股本变动历史、ESG Scope3 碳排放、高管薪酬、专利数据 —— 这些在 P1 外可暂缓。
> 系统侧已暴露 `AutoDataSource` / `EventLive` / `FactorCache` / `FactorEval` 全套入口，新因子落地应走 `custom_factor()` / `factors/` 注册，禁止重新 `pd.read_parquet` 遍历分区。

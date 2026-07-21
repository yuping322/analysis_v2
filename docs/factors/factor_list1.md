# 因子定义大全

> 整理日期: 2026-07-21

## 目录

- [波动性因子（6-45）](#波动性因子6-45)
- [情绪/资金流因子（1-144）](#情绪资金流因子1-144)
- [乖离率因子（1-16）](#乖离率因子1-16)
- [形态因子（1-10）](#形态因子1-10)
- [Alpha101（1-101）](#alpha1011-101)
- [Alpha191（1-188）](#alpha1911-188)

---

## 波动性因子（6-45）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 6 | 峰度 | 波动性因子 | 个股收益的n日峰度；n=20/60/120 |
| 7 | 上行波动率 | 波动性因子 | 涨跌幅>0的STD(涨跌幅,n) |
| 8 | 下行波动率 | 波动性因子 | 涨跌幅<0的STD(涨跌幅,n) |
| 9 | 涨跌幅标准差 | 波动性因子 | N日涨跌幅标准差 |
| 10 | 波动变化 | 波动性因子 | EMA(H-L,n)的n日变化值；n=10 |
| 11 | 累积绝对涨跌 | 波动性因子 | 收盘价n日累积涨跌幅的绝对值 |
| 12 | 波动率调整 | 波动性因子 | MA(100×(H-H.shift)/C.shift+...)/n)×日波动率 |
| 13 | 换手率波动率 | 波动性因子 | n日换手率标准差 |
| 14 | 波动调整动量 | 波动性因子 | 动量除以波动,避免高波动放大动量信号；(C/SMAₙ(C)-1)/STDₙ(R) |
| 15 | ATR标准化价格位置 | 波动性因子 | 价格相对均线/区间的位置，用 ATR 做尺度化；(C-MAₙ)/ATRₘ |
| 16 | 波动带宽度 | 波动性因子 | 某种波动带（如布林/肯通纳）的上窄宽比；(Upper-Lower)/Middle, 如布林或ATR通道 |
| 17 | 特质波动率三因子 | 波动性因子 | 用 Fama–French 三因子回归残差标准差；STD(R-α-βₘ*Rₘ-βₛ*SMB-βₕ*HML) |
| 18 | 特质波动率五因子 | 波动性因子 | 三因子+动量+盈利等五因子模型残差波动；STD(R-α-Σ βₖ*Factorₖ),k=1..5 |
| 19 | 已实现波动率RV | 波动性因子 | √(Σ日内5分钟收益率²)；日度求和后取20日均值 |
| 20 | 已实现偏度RSkew | 波动性因子 | Σ日内5分钟收益率³/(Σ日内5分钟收益率²)^1.5 |
| 21 | 下行波动占比 | 波动性因子 | 已实现下行方差/(已实现上行方差+已实现下行方差)；日内高频计算 |
| 22 | 上行波动占比 | 波动性因子 | 已实现上行方差/(已实现上行方差+已实现下行方差)；日内高频计算 |
| 23 | Garman_Klass波动率 | 波动性因子 | √(均值:0.5×ln(H/L)²-(2ln2-1)×ln(C/O)²) |
| 24 | Yang_Zhang波动率 | 波动性因子 | 基于隔夜收益、开盘跳空和日内波动率的加权组合；20日滚动 |
| 25 | Parkinson波动率 | 波动性因子 | 只用高低价，对日内连续扩散过程波动估计；√(均值:ln(H/L)²/(4×ln2)) |
| 26 | 隐含已实现波动率比 | 波动性因子 | 30日隐含波动率/20日已实现波动率；反映市场恐慌溢价 |
| 27 | 波动率变化率 | 波动性因子 | 20日波动率/60日波动率-1 |
| 28 | 跳跃风险因子 | 波动性因子 | 日内收益中超出3σ的跳跃次数/总交易次数 |
| 29 | EPS增长率波动率 | 波动性因子 | 最近5个会计年度每股收益(EPS)增长率的标准差 |
| 30 | 真实波动幅度(ATR) | 波动性因子 | N=14；M=N/2；R=MAX(ABS(HIGH-LOW),ABS(HIGH-REF(CLOSE,1)),ABS(LOW-REF(CLOSE,1)))；R=SMA(TR,N,1)；R=MIN(LOW,M)+ATR*3；R=MAX(HIGH,M)-ATR*3 |
| 31 | 贝塔系数(Beta) | 波动性因子 | 个股收益率对市场收益率（如沪深300）进行线性回归所得的斜率 |
| 32 | 特质偏度因子 | 波动性因子 | 个股日收益相对其均值的三阶中心矩/(标准差^3)；投资者偏好正偏度 |
| 33 | 协偏度因子 | 波动性因子 | 个股收益与市场收益平方的协方差；衡量对下行风险的贡献 |
| 34 | 模糊性厌恶因子(VOV) | 波动性因子 | 已实现波动率的波动率(20日RV的20日标准差) |
| 35 | 低特质波动率因子(Ang) | 波动性因子 | 月内日收益对FF三因子回归残差的标准差；高IVOL未来收益偏低 |
| 36 | 条件风险价值 (CVaR) | 波动性因子 | CVaR_α = (1/α) ∫₀^α VaR_p(X) dp；CVaR_α = E[X \| X ≤ VaR_α] |
| 37 | Frazzini-Pedersen 调整贝塔 | 波动性因子 | β_FP = ρ_im (σ_i)/(σ_m) |
| 38 | 价格分位差振幅因子 | 波动性因子 | (High_t)/(Low_t) - 1；多窗口上下分位振幅合成 |
| 39 | 非流动性变异系数 | 波动性因子 | ILLIQ_i,t = (\|r_i,t\|)/(Amount_i,t)；CVILLIQ_i = σ(ILLIQ_i)/μ(ILLIQ_i) |
| 40 | 月度加权特质波动率 | 波动性因子 | (IV_i,t^WM)^2 = (1/Σ_{k=1}^T λ_k) Σ_{k=1}^T λ_k (ε_i,t+1-k)^2 |
| 41 | 历史波动率 | 波动性因子 | σ = sqrt((1/(K-1)) Σ_{i=1}^K (r_i - μ_r)^2) |
| 42 | 成交额波动率 | 波动性因子 | σ(Daily Trading Volume_{t-K:t}) |
| 43 | 下行/上行波动率比率 | 波动性因子 | DUVR = sqrt(((n_d-1)Σ_{r_it<μ}(r_it-μ)²)/((n_u-1)Σ_{r_it≥μ}(r_it-μ)²)) |
| 44 | 风险价值 (VaR) | 波动性因子 | P(ΔP ≤ -VaR) = 1-α |
| 45 | 成交额变异系数 | 波动性因子 | μ(成交额_{t-K+1:t})/σ(成交额_{t-K+1:t}) |

---

## 情绪/资金流因子（1-144）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 1 | 大单动向 | 情绪/资金流因子 | (机构净流入+大户净流入)/流通市值；n日均值 |
| 2 | DDX短长比 | 情绪/资金流因子 | n日平均DDX/m日平均DDX，捕捉大单加速/衰减 |
| 3 | DDX超阈值次数 | 情绪/资金流因子 | n日内DDX绝对值超过阈值的计数，大单活跃度 |
| 4 | 大单抛压 | 情绪/资金流因子 | 大户资金卖出额/大户资金买入额 |
| 5 | n日平均换手率 | 情绪/资金流因子 | n日换手率均值；n=5/10/20/60/120/240 |
| 6 | 换手率比 | 情绪/资金流因子 | n日平均换手率/120日平均换手率；n=5/10/20 |
| 7 | 量变动速率 | 情绪/资金流因子 | (成交量-n日前成交量)/n日前成交量×100；n=6/12 |
| 8 | 成交量EMA | 情绪/资金流因子 | 成交量的n日指数移动平均；n=5/10/12/26 |
| 9 | 成交量MACD(资金流) | 情绪/资金流因子 | EMA(VOL,12)-EMA(VOL,26)；DEA=EMA(DIFF,9) |
| 10 | 成交量震荡 | 情绪/资金流因子 | (VEMA12-VEMA26)/VEMA26×100 |
| 11 | 威廉变异离散量 | 情绪/资金流因子 | (C-O)/(H-L)×VOL的n日和/归一化 |
| 12 | 成交量比率(VR) | 情绪/资金流因子 | N=40；上涨日成交量/下跌日成交量比值，衡量多空力量对比 |
| 13 | 蔡金资金流量 | 情绪/资金流因子 | SMAₙ(V*((C-L)-(H-C))/(H-L+ε)) |
| 14 | 收盘价位置值 | 情绪/资金流因子 | (2C-L-H)/(H-L)的n日均值 |
| 15 | 力量指标 | 情绪/资金流因子 | EMA(Zscore(VOL×(C-昨C),n),n) |
| 16 | 强力 | 情绪/资金流因子 | 成交额×(C-昨C)/MA(Force,n) |
| 17 | 价量趋势(PVT) | 情绪/资金流因子 | 以价格变化率加权的成交量累计 |
| 18 | 肯通纳振荡 | 情绪/资金流因子 | (C-EMA)/ATR 或 (C-中轨)/ATR，通道内振荡 |
| 19 | 量价振荡 | 情绪/资金流因子 | MA(WV,n)-MA(WV,3n)；WV=VOL×(C-0.5H-0.5L) |
| 20 | 涨跌幅比率 | 情绪/资金流因子 | 上涨日平均涨跌幅/下跌日平均涨跌幅绝对值；n日窗口 |
| 21 | 动态买卖气 | 情绪/资金流因子 | (DTM-DBM)/MAX(DTM,DBM)；基于开盘价变化；n=20 |
| 22 | 量价相关 | 情绪/资金流因子 | n日涨跌幅和成交量的相关性 |
| 23 | 资金流位置因子 | 情绪/资金流因子 | (2C-H-L)/(H-L)×成交额的n日和 |
| 24 | 20日资金流量 | 情绪/资金流因子 | (H+L+C)/3×VOL的20日和 |
| 25 | 成交量变化率因子 | 情绪/资金流因子 | 成交量/成交量.shift(n)-1 |
| 26 | 上行量比/下行量比 | 情绪/资金流因子 | 上涨段与下跌段成交量之比 |
| 27 | 成交量布林 | 情绪/资金流因子 | V的SMA±k*STD(V)；成交额突破布林上下轨的累计信号 |
| 28 | 低位缩量吸筹因子 | 情绪/资金流因子 | 同时描述低位+波动收缩+缩量+吸筹四现象的乘积因子 |
| 29 | 加权盈利率 | 情绪/资金流因子 | n日内涨跌幅>(指数涨跌幅+pct)的天数占比 |
| 30 | 知情资金因子 | 情绪/资金流因子 | Corr(abs(开盘价/前收-1), 成交量, n)；n=20 |
| 31 | 方向性指标 | 情绪/资金流因子 | 基于方向性分解的SUM_pos/SUM_neg比率 |
| 32 | 内在动量 | 情绪/资金流因子 | INC/(INC+DEC)；上涨日差值和/总差值和；n=14 |
| 33 | 波动率RSI | 情绪/资金流因子 | 对波动率序列算RSI，衡量波动自身的超调/萎缩 |
| 34 | 聪明钱因子 | 情绪/资金流因子 | VWAP_smart/VWAP_all；smart为基于涨跌幅筛选的知情交易 |
| 35 | 异常价格动量 | 情绪/资金流因子 | 价格动量-成交量支持的部分，残差视作异常 |
| 36 | 成交笔数自相关 | 情绪/资金流因子 | 成交笔数序列的lag-k自相关，微观结构持续性 |
| 37 | 单笔成交回归截距 | 情绪/资金流因子 | 单笔平均成交金额对分钟成交量做线性回归的截距 |
| 38 | 量价空间欧氏距离 | 情绪/资金流因子 | 成交笔数与成交金额之间的欧氏距离；流动性结构断裂信号 |
| 39 | 趋势强度因子 | 情绪/资金流因子 | (Pn-P1)/SUM(abs(P_t-P_{t-1}), n)；n=20 |
| 40 | 尾盘成交量占比 | 情绪/资金流因子 | 14:30-15:00成交量/全天成交量 |
| 41 | 早盘成交量占比 | 情绪/资金流因子 | 9:30-10:00成交量/全天成交量 |
| 42 | 理想振幅因子 | 情绪/资金流因子 | 基于高低收的开高低理想K线振幅与实际振幅的偏离 |
| 43 | 融资比率 | 情绪/资金流因子 | 融资余额/流通市值 |
| 44 | 融券比率 | 情绪/资金流因子 | 融券余额/流通市值 |
| 45 | 融资净买入占比 | 情绪/资金流因子 | 融资净买入额/成交额 |
| 46 | 北向资金净买入占比 | 情绪/资金流因子 | 北向资金净买入额/成交额；20日均值 |
| 47 | 筹码集中度 | 情绪/资金流因子 | 筹码分布的Herfindahl指数；各价位筹码占比平方和 |
| 48 | 筹码成本偏离 | 情绪/资金流因子 | (加权平均持仓成本-收盘价)/收盘价 |
| 49 | 机构散户筹码成本差 | 情绪/资金流因子 | 机构筹码加权成本-散户筹码加权成本；基于大单/小单分类 |
| 50 | 盈利筹码占比 | 情绪/资金流因子 | 持仓成本低于当前价的筹码占总筹码的比例 |
| 51 | 开盘后知情主买占比 | 情绪/资金流因子 | 基于日内收益回归模型残差，识别预期外的主动买入占比 |
| 52 | 净股票发行量 | 情绪/资金流因子 | ln(流通股数_t)-ln(流通股数_{t-12}) |
| 53 | 复合股权发行 | 情绪/资金流因子 | 12个月市值增幅-12个月股价累计涨幅 |
| 54 | 滴水穿石因子 | 情绪/资金流因子 | 日内成交量去脉冲→FFT功率谱→2-5分钟频带能量占比 |
| 55 | 随波逐流因子 | 情绪/资金流因子 | 价格处于相对高位时，个股分钟成交额与市场成交额序列的相关系数 |
| 56 | 孤雁出群因子 | 情绪/资金流因子 | 市场分化不明显时，个股成交额与其余股票成交额相关性的绝对值均值 |
| 57 | 水中行舟因子 | 情绪/资金流因子 | 随波逐流因子与孤雁出群因子等权合成 |
| 58 | 高位成交因子 | 情绪/资金流因子 | 价格处于n日高位区间时成交额占当日总成交额的比例；20日均值 |
| 59 | 开盘净买入比率 | 情绪/资金流因子 | (开盘后主动买入金额-主动卖出金额)/当日成交金额 |
| 60 | 特大单净买入比率 | 情绪/资金流因子 | (特大单主买金额-特大单主卖金额)/当日成交金额 |
| 61 | 非预期换手 | 情绪/资金流因子 | 盈余公告前后3日平均换手率-公告前20日平均换手率 |
| 62 | 基于核密度估计的异常尾部不对称度 | 情绪/资金流因子 | 基于核密度估计的上下尾差异 |
| 63 | 分析师共识覆盖加权动量 | 情绪/资金流因子 | CS_it = Σ_j w_ij × Ret_j,20 |
| 64 | 分析师预期偏差因子 | 情绪/资金流因子 | FOM = (K - M)/N |
| 65 | 分析师盈利预测修订动量 | 情绪/资金流因子 | FOM = (K - M)/N |
| 66 | 日均负向成交额占比相对强度 | 情绪/资金流因子 | 负向成交额占比的个股/市场相对强度 |
| 67 | 主动买入冲击 | 情绪/资金流因子 | r_i,t = α + β₁*S_i,t + β₂*B_i,t + ε_i,t |
| 68 | 已实现资本盈余比率 | 情绪/资金流因子 | RCGO_t = (P_{t-1} - RP_t)/P_{t-1} |
| 69 | 年度股权发行调整市值增长率 | 情绪/资金流因子 | (CurrentMarketCap/LaggedMarketCap) - (1+CumulativeReturn) |
| 70 | 一致预期收益率 | 情绪/资金流因子 | R_consensus = (1/N) Σ_i (P_i^e/P) - 1 |
| 71 | 系统偏度风险溢价因子 | 情绪/资金流因子 | CS = E[ε_i ε_m²]/sqrt(E[ε_i²]E[ε_m²]) |
| 72 | 投资者关注度占比 | 情绪/资金流因子 | 自选股池统计占比 |
| 73 | 多层客户关系加权动量因子 | 情绪/资金流因子 | 基于供应链网络的多层客户关系动量效应 |
| 74 | 基于中心性加权的客户动量因子 | 情绪/资金流因子 | 单层客户关系视角的动量加权 |
| 75 | 盈余公告超额收益率 | 情绪/资金流因子 | R_stock,event - R_benchmark,event |
| 76 | 盈余公告日次日开盘跳空幅度 | 情绪/资金流因子 | (Open_{t+1}/Close_t) - 1 |
| 77 | 集合竞价成交量占比 | 情绪/资金流因子 | 开盘集合竞价与收盘集合竞价成交量的加权占比 |
| 78 | 净员工流失率 | 情绪/资金流因子 | (月末员工总流出-月末员工总流入)/月初总员工数 |
| 79 | 分析师一致预期EPS修正比率 | 情绪/资金流因子 | (N_up - N_down)/(N_up + N_down) |
| 80 | 分析师预期EPS调整幅度 | 情绪/资金流因子 | (当前预期EPS - 三个月前预期EPS)/\|三个月前预期EPS\| |
| 81 | 尾部风险厚度 | 情绪/资金流因子 | 基于GPD分布的尾部参数估计 |
| 82 | 财务相似度加权收益动量 | 情绪/资金流因子 | F-Moment_it = (Σ_{j≠i} F-link_ijt · Ret_jt)/(Σ_{j≠i} F-link_ijt) |
| 83 | 关注度校正预期收益率 | 情绪/资金流因子 | CCR = Rank(WER) * Rank(C) |
| 84 | 散户同步性因子 | 情绪/资金流因子 | RankCorr(R_t, S_{t+1}) |
| 85 | 行业领头羊动量溢价 | 情绪/资金流因子 | 领头羊股票与跟随者股票的收益差 |
| 86 | 机构投资者持股比例 | 情绪/资金流因子 | 机构投资者持股数量/总股本 |
| 87 | 开盘时段大单净额占比 | 情绪/资金流因子 | 开盘时段大单净买入额/总成交额，T日均值 |
| 88 | 超大单-小单资金流同步秩相关性 | 情绪/资金流因子 | RankCorr(EL_t, S_t) |
| 89 | 中期反转 | 情绪/资金流因子 | R_{t-59:t-12}，过去60日扣除最近12日的累计收益 |
| 90 | 主力成交额-价格相关性 | 情绪/资金流因子 | RankCorr(V_minute, P_minute) |
| 91 | 月度相对换手率溢出 | 情绪/资金流因子 | μ(Turnover_{t-20:t})/μ(Turnover_{t-250:t}) |
| 92 | 负收益成交额加权非流动性 | 情绪/资金流因子 | ILLIQ_i,t = (1/N_neg) Σ_{D_neg} (\|r_i,t-k\|/V_i,t-k) |
| 93 | 负收益偏度系数 | 情绪/资金流因子 | NCSKEW_i，负收益偏度 |
| 94 | 开盘时段主动净买额占比 | 情绪/资金流因子 | 开盘时段净主动买入金额占比，T日均值 |
| 95 | 陆股通资金净流入强度 | 情绪/资金流因子 | 陆股通净流入/(买入成交额+卖出成交额) |
| 96 | 新闻事件驱动动量 | 情绪/资金流因子 | NewsEventMomentum_t = (1/N) Σ_i R_news_day,i |
| 97 | 新闻文本分析：行业共现变动 | 情绪/资金流因子 | NCO_i,t = NCO_i,t - NCO_{i,t-1} |
| 98 | 历史新闻提及量 | 情绪/资金流因子 | N_i,t = Σ_{k=t-d+1}^t n_i,k |
| 99 | 北向资金持股比例因子 | 情绪/资金流因子 | 月末持仓市值/月末流通市值及其20日均值 |
| 100 | 北向资金交易行为量化因子 | 情绪/资金流因子 | 持仓均值/流量稳定性/价格峰值流量/量能峰值流量 |
| 101 | 机构持仓家数 | 情绪/资金流因子 | 报告期内持有某股票的机构数量统计 |
| 102 | 开盘时段主动买入意愿强度 | 情绪/资金流因子 | 主动买入意愿/成交额，T日均值 |
| 103 | 隔夜新闻情感偏向 | 情绪/资金流因子 | Senti_t = (1/N) Σ_j (pos-neg)*(1-neu)*relevance |
| 104 | 相对新闻点击量 | 情绪/资金流因子 | 个股新闻点击量/全市场新闻点击量之和 |
| 105 | 散户交易流量不平衡指标 | 情绪/资金流因子 | NRBR = (B - S)/(B + S) |
| 106 | 月度收益季节性动量 | 情绪/资金流因子 | R_{t,m}^{excess}(t-12)；跨年同月收益 |
| 107 | 卖方冲击成本 | 情绪/资金流因子 | r_i,t = α + β₁*S_i,t + β₂*B_i,t + ε_i,t |
| 108 | Sentiment Beta | 情绪/资金流因子 | r_i^t = α_i + β_i·(CSMS_t/CSMS_{t-1}-1) + ε_i^t |
| 109 | 流通股东户数 | 情绪/资金流因子 | 上市公司定期报告中披露的流通股东户数 |
| 110 | 单笔成交金额分位偏离度 | 情绪/资金流因子 | S = (A_0.1 - A_min)/(A_max - A_min) |
| 111 | 小单错位自相关性 | 情绪/资金流因子 | RankCorr(S_t, S_{t+1}) |
| 112 | 特异性收益波动 | 情绪/资金流因子 | 1 - R²_FF3 |
| 113 | 标准化季度营收意外 | 情绪/资金流因子 | (ActualRevenue_t - ExpectedRevenue_t)/σ(过去8季意外) |
| 114 | 个股相对点击量 | 情绪/资金流因子 | Click_i(t)/Σ_j Click_j(t) |
| 115 | 尾部非对称概率差 | 情绪/资金流因子 | E_p = P(x ≥ k) - P(x ≤ -k) |
| 116 | 系统性尾部风险 | 情绪/资金流因子 | ζ_t = (1/K_t) Σ_k (r_tk/σ_t) |
| 117 | 分析师目标价隐含收益率 | 情绪/资金流因子 | P_target/P_current - 1 |
| 118 | 十大股东持股分散度标准差 | 情绪/资金流因子 | σ(w_1, w_2, ..., w_10) |
| 119 | 分析师覆盖率 | 情绪/资金流因子 | 覆盖上市公司的分析师/机构数量统计 |
| 120 | 分析师预测加权盈余修正幅度 | 情绪/资金流因子 | 各机构最后一次盈利预测调整幅度的加权平均 |
| 121 | 分析师预期收益率加权平均 | 情绪/资金流因子 | WTR = Σ_i w_i × (P_i^e - P_i^0)/P_i^0 |
| 122 | 成交额移动平均(MAAMT) | 情绪/资金流因子 | N=40；MAAMT=MA(AMOUNT,N) |
| 123 | 成交量平滑变动速率(SROCVOL) | 情绪/资金流因子 | N=20；M=10；SROCVOL=(EMA(VOL,N)-REF(EMA(VOL,N),M))/REF(EMA(VOL,N),M) |
| 124 | 成交量震荡百分比(PVO) | 情绪/资金流因子 | (EMA(VOL,12)-EMA(VOL,26))/EMA(VOL,26) |
| 125 | 成交量乖离率(BIASVOL) | 情绪/资金流因子 | (VOL-MA(VOL,N))/MA(VOL,N)；N=6/12/24 |
| 126 | 成交量变动速率(ROCVOL) | 情绪/资金流因子 | N=80；(VOL-REF(VOL,N))/REF(VOL,N) |
| 127 | 成交量加权平均价(VWAP) | 情绪/资金流因子 | N=20；VWAP=Σ(VOL*Typical)/Σ(VOL) |
| 128 | 负成交量指标(NVI) | 情绪/资金流因子 | N=144；缩量日累乘价格变动 |
| 129 | 成交量加权均价(AMV) | 情绪/资金流因子 | AMV(N)=Σ(VOL*(O+C)/2)/Σ(VOL)；N1=13,N2=34 |
| 130 | 量价相对强度(VRAMT) | 情绪/资金流因子 | 基于成交额的VR变体；N=40 |
| 131 | 正成交量指标(PVI) | 情绪/资金流因子 | N=40；放量日累计价格变动 |
| 132 | 真实资金流量(TMF) | 情绪/资金流因子 | N=80；真实高低价加权的资金流量指标 |
| 133 | 聚散震荡指标(ADOSC) | 情绪/资金流因子 | AD的EMA差：EMA(AD,N1)-EMA(AD,N2) |
| 134 | 成交量累积震荡(VAO) | 情绪/资金流因子 | 加权成交量累积及其MA |
| 135 | 短期交易指数(STIX) | 情绪/资金流因子 | N=40；上涨家数占比的EMA |
| 136 | 麦氏综合摆动(MIO) | 情绪/资金流因子 | 涨跌家数净额的两期EMA差 |
| 137 | 涨跌股票摆动(ADIO) | 情绪/资金流因子 | N=40；涨跌家数差的MA |
| 138 | 麦氏升降线(MCL) | 情绪/资金流因子 | 涨跌家数差的两期EMA差 |
| 139 | 涨跌价差摆动(ADIPO) | 情绪/资金流因子 | N=40；涨跌家数占比的MA |
| 140 | 涨跌成交量比(ADVR) | 情绪/资金流因子 | 上涨成交量/下跌成交量的MA |
| 141 | 涨跌家数摆动(ADVPO) | 情绪/资金流因子 | 涨跌成交量占比的MA |
| 142 | 涨跌比率(ADR) | 情绪/资金流因子 | 上涨家数/下跌家数的MA |
| 143 | 累计成交量指数(CVI) | 情绪/资金流因子 | 净上涨成交量的累计及其MA |
| 144 | 广度推进指标(BT) | 情绪/资金流因子 | 上涨家数占比的MA |
| 145 | 短期交易指数TRIN(Arms Index) | 情绪/资金流因子 | (上涨家数/下跌家数)/(上涨成交量/下跌成交量)的MA |

---

## 乖离率因子（1-16）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 1 | 乖离率 | 乖离率因子 | (收盘价-SMA(N))/SMA(N)×100；N=6/12/24 |
| 2 | 指数平滑乖离率 | 乖离率因子 | ((收盘价-EMA(n))/EMA(n)) |
| 3 | 对数乖离率 | 乖离率因子 | Log(收盘价/SMA(n))/0.03 |
| 4 | 均价乖离率 | 乖离率因子 | ((收盘价-高收低均值)/高收低均值) |
| 5 | 成交额均价偏离 | 乖离率因子 | 成交额/SMA(最高价,n)-1 |
| 6 | 乖离ATR乘积 | 乖离率因子 | 乖离用ATR标准化后再乘ATR，或乖离×ATR作放大因子 |
| 7 | 乖离增幅 | 乖离率因子 | 乖离的一阶差分或比率，衡量偏离加速/减速 |
| 8 | 成交量乖离 | 乖离率因子 | (VOL-SMA(VOL,N))/SMA(VOL,N) |
| 9 | 跨周期均线乖离 | 乖离率因子 | 用较长周期MA与短周期价格的乖离 |
| 10 | 跨周期均线乖离均值 | 乖离率因子 | SMA((SMA_X-SMA_Y),n)；X=3,Y=6 |
| 11 | 多空指数乖离率(倒数) | 乖离率因子 | (C-BBI)/BBI，取倒数用于极值反转视角 |
| 12 | VWAP乖离率 | 乖离率因子 | vwap/MA(vwap,n)-1 |
| 13 | 多空指数乖离率 | 乖离率因子 | (C-BBI)/BBI×100 |
| 14 | 乖离变化指标 | 乖离率因子 | Bias的3×n日增加值的3n+2日均值 |
| 15 | 相对乖离率 | 乖离率因子 | (C/SMA(n))/(昨C/SMA(n).shift(1))-1 |
| 16 | 三六乖离(BIAS36) | 乖离率因子 | BIAS36=MA(C,3)-MA(C,6)；MABIAS36=MA(BIAS36,N) |

---

## 形态因子（1-10）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 1 | 极值回撤回升得分 | 形态因子 | 上涨时相对极值回撤+下跌时相对极值回升的综合得分 |
| 2 | 自适应布林波动因子 | 形态因子 | 涨跌幅均值×价格波动率×涨跌幅波动率×涨跌幅均值波动率 |
| 3 | 价格分位数 | 形态因子 | 当期价格在过往N日价格序列中的时间序列百分位 |
| 4 | 前N日最高最低价分位 | 形态因子 | 收盘价在n日最高最低价区间中的分位数 |
| 5 | 最大涨跌幅距离 | 形态因子 | n日涨跌幅最大至距离今天的相对位置 |
| 6 | 均线胜率 | 形态因子 | m日内MA_n较上一个值上涨的占比 |
| 7 | MA是否多空头排列 | 形态因子 | MA_5>MA_10>MA_20为空头；MA_30<MA_60<MA_120为空头 |
| 8 | MA是否上穿下穿 | 形态因子 | MA(n)是否上穿/下穿MA(m) |
| 9 | MA连续涨跌 | 形态因子 | 金叉/死叉后持续天数；n=20,weight=0.7 |
| 10 | 上涨天数统计 | 形态因子 | n日上涨天数 |

---

## Alpha101（1-101）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 1 | Alpha101_1 | Alpha因子 | rank(Ts_ArgMax(SignedPower((returns<0?stddev(returns,20):close),2),5))-0.5 |
| 2 | Alpha101_2 | Alpha因子 | -1×correlation(rank(delta(log(volume),2)),rank((close-open)/open),6) |
| 3 | Alpha101_3 | Alpha因子 | -1×correlation(rank(open),rank(volume),10) |
| 4 | Alpha101_4 | Alpha因子 | -1×Ts_Rank(rank(low),9) |
| 5 | Alpha101_5 | Alpha因子 | rank(open-sum(vwap,10)/10)×(-1×abs(rank(close-vwap))) |
| 6 | Alpha101_6 | Alpha因子 | -1×correlation(open,volume,10) |
| 7 | Alpha101_7 | Alpha因子 | (adv20<volume)?(-1×ts_rank(abs(delta(close,7)),60)×sign(delta(close,7))):(-1×1) |
| 8 | Alpha101_8 | Alpha因子 | -1×rank((sum(open,5)×sum(returns,5))-delay(sum(open,5)×sum(returns,5),10)) |
| 9 | Alpha101_9 | Alpha因子 | 条件反转：连涨/连跌时取delta(close,1)，否则取反 |
| 10 | Alpha101_10 | Alpha因子 | 同#9但阈值窗为4日 |
| 11 | Alpha101_11 | Alpha因子 | (rank(ts_max(vwap-close,3))+rank(ts_min(vwap-close,3)))×rank(delta(volume,3)) |
| 12 | Alpha101_12 | Alpha因子 | sign(delta(volume,1))×(-1×delta(close,1)) |
| 13 | Alpha101_13 | Alpha因子 | -1×rank(covariance(rank(close),rank(volume),5)) |
| 14 | Alpha101_14 | Alpha因子 | (-1×rank(delta(returns,3)))×correlation(open,volume,10) |
| 15 | Alpha101_15 | Alpha因子 | -1×sum(rank(correlation(rank(high),rank(volume),3)),3) |
| 16 | Alpha101_16 | Alpha因子 | -1×rank(covariance(rank(high),rank(volume),5)) |
| 17 | Alpha101_17 | Alpha因子 | ((-1×rank(Ts_Rank(close,10)))×rank(delta(delta(close,1),1))×rank(Ts_Rank(volume/adv20,5))) |
| 18 | Alpha101_18 | Alpha因子 | -1×rank((stddev(abs(close-open),5)+(close-open))+correlation(close,open,10)) |
| 19 | Alpha101_19 | Alpha因子 | (-1×sign((close-delay(close,7))+delta(close,7)))×(1+rank(1+sum(returns,250))) |
| 20 | Alpha101_20 | Alpha因子 | ((-1×rank(open-delay(high,1)))×rank(open-delay(close,1))×rank(open-delay(low,1))) |
| 21 | Alpha101_21 | Alpha因子 | 均值回归三档结构：均线±标准差比较+量能阈值 |
| 22 | Alpha101_22 | Alpha因子 | -1×delta(correlation(high,volume,5),5)×rank(stddev(close,20)) |
| 23 | Alpha101_23 | Alpha因子 | (sum(high,20)/20<high)?-1×delta(high,2):0 |
| 24 | Alpha101_24 | Alpha因子 | 均线变化缓慢则做空价格距最低点偏离，否则做空3日动量 |
| 25 | Alpha101_25 | Alpha因子 | rank(((-1×returns)×adv20×vwap×(high-close))) |
| 26 | Alpha101_26 | Alpha因子 | -1×ts_max(correlation(ts_rank(volume,5),ts_rank(high,5),5),3) |
| 27 | Alpha101_27 | Alpha因子 | (0.5<rank(sum(correlation(rank(volume),rank(vwap),6),2)/2.0))?-1:1 |
| 28 | Alpha101_28 | Alpha因子 | scale(correlation(adv20,low,5)+(high+low)/2-close) |
| 29 | Alpha101_29 | Alpha因子 | 多层嵌套的微观结构与滞后动量复合 |
| 30 | Alpha101_30 | Alpha因子 | (1.0-rank((sign(C-delay(C,1))+sign(delay(C,1)-delay(C,2))+sign(delay(C,2)-delay(C,3)))×sum(V,5)))/sum(V,20) |
| 31 | Alpha101_31 | Alpha因子 | rank(rank(rank(decay_linear(-1×rank(rank(delta(close,10))),10))))+rank(-1×delta(close,3))+sign(scale(correlation(adv20,low,12))) |
| 32 | Alpha101_32 | Alpha因子 | scale(sum(close,7)/7-close)+20×scale(correlation(vwap,delay(close,5),230)) |
| 33 | Alpha101_33 | Alpha因子 | rank(-1×(1-open/close)^1) |
| 34 | Alpha101_34 | Alpha因子 | rank(1-rank(stddev(returns,2)/stddev(returns,5))+1-rank(delta(close,1))) |
| 35 | Alpha101_35 | Alpha因子 | ts_rank(volume,32)×(1-ts_rank((close+high-low),16))×(1-ts_rank(returns,32)) |
| 36 | Alpha101_36 | Alpha因子 | 2.21×rank(correlation(open-close,delay(volume,1),15))+0.7×rank(open-close)+0.73×rank(ts_rank(delay(-1×returns,6),5))+rank(abs(correlation(vwap,adv20,6)))+0.6×rank((sum(close,200)/200-open)×(close-open)) |
| 37 | Alpha101_37 | Alpha因子 | rank(correlation(delay(open-close,1),close,200))+rank(open-close) |
| 38 | Alpha101_38 | Alpha因子 | -1×rank(ts_rank(close,10))×rank(close/open) |
| 39 | Alpha101_39 | Alpha因子 | -1×rank(delta(close,7)×(1-rank(decay_linear(volume/adv20,9))))×(1+rank(sum(returns,250))) |
| 40 | Alpha101_40 | Alpha因子 | -1×rank(stddev(high,10))×correlation(high,volume,10) |
| 41 | Alpha101_41 | Alpha因子 | (high×low)^0.5 - vwap |
| 42 | Alpha101_42 | Alpha因子 | rank(vwap-close)/rank(vwap+close) |
| 43 | Alpha101_43 | Alpha因子 | ts_rank(volume/adv20,20)×ts_rank(-1×delta(close,7),8) |
| 44 | Alpha101_44 | Alpha因子 | -1×correlation(high,rank(volume),5) |
| 45 | Alpha101_45 | Alpha因子 | -1×rank(sum(delay(close,5),20)/20)×correlation(close,volume,2)×rank(correlation(sum(close,5),sum(close,20),2)) |
| 46 | Alpha101_46 | Alpha因子 | 分段斜率差判别：陡升看空，走平看多，否则叠加当日动量 |
| 47 | Alpha101_47 | Alpha因子 | (rank(1/close)×volume/adv20×(high×rank(high-close))/(sum(high,5)/5))-rank(vwap-delay(vwap,5)) |
| 48 | Alpha101_48 | Alpha因子 | 行业中性化后的1日收益自相关/收益平方和 |
| 49 | Alpha101_49 | Alpha因子 | 斜率差<-10%看多，否则看空+当日动量 |
| 50 | Alpha101_50 | Alpha因子 | -1×ts_max(rank(correlation(rank(volume),rank(vwap),5)),5) |
| 51 | Alpha101_51 | Alpha因子 | 斜率差<-5%看多，否则看空+当日动量 |
| 52 | Alpha101_52 | Alpha因子 | ((-1×ts_min(low,5)+delay(ts_min(low,5),5))×rank((sum(returns,240)-sum(returns,20))/220))×ts_rank(volume,5) |
| 53 | Alpha101_53 | Alpha因子 | -1×delta(((close-low)-(high-close))/(close-low),9) |
| 54 | Alpha101_54 | Alpha因子 | (-1×(low-close)×open^5)/((low-high)×close^5) |
| 55 | Alpha101_55 | Alpha因子 | -1×correlation(rank((close-ts_min(low,12))/(ts_max(high,12)-ts_min(low,12))),rank(volume),6) |
| 56 | Alpha101_56 | Alpha因子 | -1×(rank(sum(returns,10)/sum(sum(returns,2),3))×rank(returns×cap)) |
| 57 | Alpha101_57 | Alpha因子 | -(close-vwap)/decay_linear(rank(ts_argmax(close,30)),2) |
| 58 | Alpha101_58 | Alpha因子 | -1×Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,IndClass.sector),volume,3.92795),7.89291),5.50322) |
| 59 | Alpha101_59 | Alpha因子 | 行业中性化VWAP与成交量相关，经16.2日衰减后再8.2日排名取反 |
| 60 | Alpha101_60 | Alpha因子 | -1×(2×scale(rank(((close-low)-(high-close))/(high-low)×volume))-scale(rank(ts_argmax(close,10)))) |
| 61 | Alpha101_61 | Alpha因子 | rank(vwap-ts_min(vwap,16.1219))<rank(correlation(vwap,adv180,17.9282)) |
| 62 | Alpha101_62 | Alpha因子 | (rank(correlation(vwap,sum(adv20,22.4101),9.91009))<rank((rank(open)+rank(open))<(rank((high+low)/2)+rank(high))))×-1 |
| 63 | Alpha101_63 | Alpha因子 | (rank(decay_linear(delta(IndNeutralize(close,IndClass.industry),2.25164),8.22237))-rank(decay_linear(correlation(vwap×0.318108+open×(1-0.318108),sum(adv180,37.2467),13.557),12.2883)))×-1 |
| 64 | Alpha101_64 | Alpha因子 | (rank(correlation(sum(open×0.178404+low×(1-0.178404),12.7054),sum(adv120,12.7054),16.6208))<rank(delta((high+low)/2×0.178404+vwap×(1-0.178404),3.69741)))×-1 |
| 65 | Alpha101_65 | Alpha因子 | (rank(correlation(open×0.00817205+vwap×(1-0.00817205),sum(adv60,8.6911),6.40374))<rank(open-ts_min(open,13.635)))×-1 |
| 66 | Alpha101_66 | Alpha因子 | (rank(decay_linear(delta(vwap,3.51013),7.23052))+Ts_Rank(decay_linear(((low×0.96633+low×(1-0.96633))-vwap)/(open-(high+low)/2),11.4157),6.72611))×-1 |
| 67 | Alpha101_67 | Alpha因子 | (rank(high-ts_min(high,2.14593))^rank(correlation(IndNeutralize(vwap,IndClass.sector),IndNeutralize(adv20,IndClass.subindustry),6.02936)))×-1 |
| 68 | Alpha101_68 | Alpha因子 | (Ts_Rank(correlation(rank(high),rank(adv15),8.91644),13.9333)<rank(delta(close×0.518371+low×(1-0.518371),1.06157)))×-1 |
| 69 | Alpha101_69 | Alpha因子 | (Ts_Rank(ts_max(delta(IndNeutralize(vwap,IndClass.industry),2.72412),4.79344),4.79344)^Ts_Rank(correlation(close×0.490655+vwap×(1-0.490655),adv20,4.92416),9.0615))×-1 |
| 70 | Alpha101_70 | Alpha因子 | (rank(delta(vwap,1.29456))^Ts_Rank(correlation(IndNeutralize(close,IndClass.industry),adv50,17.8256),17.9171))×-1 |
| 71 | Alpha101_71 | Alpha因子 | max(Ts_Rank(decay_linear(correlation(Ts_Rank(close,3.43976),Ts_Rank(adv180,12.0647),18.0175),4.20501),15.6948),Ts_Rank(decay_linear(rank((low+open)-(vwap+vwap))^2,16.4662),4.4388)) |
| 72 | Alpha101_72 | Alpha因子 | rank(decay_linear(correlation((high+low)/2,adv40,8.93345),10.1519))/rank(decay_linear(correlation(Ts_Rank(vwap,3.72469),Ts_Rank(volume,18.5188),6.86671),2.95011)) |
| 73 | Alpha101_73 | Alpha因子 | max(rank(decay_linear(delta(vwap,4.72775),2.91864)),Ts_Rank(decay_linear(((delta(open×0.147155+low×(1-0.147155),2.03608))/(open×0.147155+low×(1-0.147155)))×-1,3.33829),16.7411))×-1 |
| 74 | Alpha101_74 | Alpha因子 | (rank(correlation(close,sum(adv30,37.4843),15.1365))<rank(correlation(rank(high×0.0261661+vwap×(1-0.0261661)),rank(volume),11.4791)))×-1 |
| 75 | Alpha101_75 | Alpha因子 | rank(correlation(vwap,volume,4.24304))<rank(correlation(rank(low),rank(adv50),12.4413)) |
| 76 | Alpha101_76 | Alpha因子 | max(rank(decay_linear(delta(vwap,1.24383),11.8259)),Ts_Rank(decay_linear(correlation(IndNeutralize(low,IndClass.sector),adv81,8.14941),19.569),17.1543),19.383)×-1 |
| 77 | Alpha101_77 | Alpha因子 | min(rank(decay_linear(((high+low)/2+high)-(vwap+high),20.0451)),rank(decay_linear(correlation((high+low)/2,adv40,3.1614),5.64125))) |
| 78 | Alpha101_78 | Alpha因子 | rank(correlation(sum(low×0.352233+vwap×(1-0.352233),19.7428),sum(adv40,19.7428),6.83313))^rank(correlation(rank(vwap),rank(volume),5.77492)) |
| 79 | Alpha101_79 | Alpha因子 | rank(delta(IndNeutralize(close×0.60733+open×(1-0.60733),IndClass.sector),1.23438))<rank(correlation(Ts_Rank(vwap,3.60973),Ts_Rank(adv150,9.18637),14.6644)) |
| 80 | Alpha101_80 | Alpha因子 | (rank(Sign(delta(IndNeutralize(open×0.868128+high×(1-0.868128),IndClass.industry),4.04545)))^Ts_Rank(correlation(high,adv10,5.11456),5.53756))×-1 |
| 81 | Alpha101_81 | Alpha因子 | (rank(Log(product(rank(rank(correlation(vwap,sum(adv10,49.6054),8.47743))^4),14.9655)))<rank(correlation(rank(vwap),rank(volume),5.07914)))×-1 |
| 82 | Alpha101_82 | Alpha因子 | min(rank(decay_linear(delta(open,1.46063),14.8717)),Ts_Rank(decay_linear(correlation(IndNeutralize(volume,IndClass.sector),open×0.634196+open×(1-0.634196),17.4842),6.92131),13.4283))×-1 |
| 83 | Alpha101_83 | Alpha因子 | (rank(delay((high-low)/(sum(close,5)/5),2))×rank(rank(volume)))/(((high-low)/(sum(close,5)/5))/(vwap-close)) |
| 84 | Alpha101_84 | Alpha因子 | SignedPower(Ts_Rank(vwap-ts_max(vwap,15.3217),20.7127),delta(close,4.96796)) |
| 85 | Alpha101_85 | Alpha因子 | rank(correlation(high×0.876703+close×(1-0.876703),adv30,9.61331))^rank(correlation(Ts_Rank((high+low)/2,3.70596),Ts_Rank(volume,10.1595),7.11408)) |
| 86 | Alpha101_86 | Alpha因子 | (Ts_Rank(correlation(close,sum(adv20,14.7444),6.00049),20.4195)<rank((open+close)-(vwap+open)))×-1 |
| 87 | Alpha101_87 | Alpha因子 | max(rank(decay_linear(delta(close×0.369701+vwap×(1-0.369701),1.91233),2.65461)),Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81,IndClass.industry),close,13.4132)),4.89768),14.4535))×-1 |
| 88 | Alpha101_88 | Alpha因子 | min(rank(decay_linear((rank(open)+rank(low))-(rank(high)+rank(close)),8.06882)),Ts_Rank(decay_linear(correlation(Ts_Rank(close,8.44728),Ts_Rank(adv60,20.6966),8.01266),6.65053),2.61957)) |
| 89 | Alpha101_89 | Alpha因子 | Ts_Rank(decay_linear(correlation(low×0.967285+low×(1-0.967285),adv10,6.94279),5.51607),3.79744)-Ts_Rank(decay_linear(delta(IndNeutralize(vwap,IndClass.industry),3.48158),10.1466),15.3012) |
| 90 | Alpha101_90 | Alpha因子 | (rank(close-ts_max(close,4.66719))^Ts_Rank(correlation(IndNeutralize(adv40,IndClass.subindustry),low,5.38375),3.21856))×-1 |
| 91 | Alpha101_91 | Alpha因子 | (Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close,IndClass.industry),volume,9.74928),16.398),3.83219),4.8667)-rank(decay_linear(correlation(vwap,adv30,4.01303),2.6809)))×-1 |
| 92 | Alpha101_92 | Alpha因子 | min(Ts_Rank(decay_linear(((high+low)/2+close)<(low+open),14.7221),18.8683),Ts_Rank(decay_linear(correlation(rank(low),rank(adv30),7.58555),6.94024),6.80584)) |
| 93 | Alpha101_93 | Alpha因子 | Ts_Rank(decay_linear(correlation(IndNeutralize(vwap,IndClass.industry),adv81,17.4193),19.848),7.54455)/rank(decay_linear(delta(close×0.524434+vwap×(1-0.524434),2.77377),16.2664)) |
| 94 | Alpha101_94 | Alpha因子 | (rank(vwap-ts_min(vwap,11.5783))^Ts_Rank(correlation(Ts_Rank(vwap,19.6462),Ts_Rank(adv60,4.02992),18.0926),2.70756))×-1 |
| 95 | Alpha101_95 | Alpha因子 | rank(open-ts_min(open,12.4105))<Ts_Rank(rank(correlation(sum((high+low)/2,19.1351),sum(adv40,19.1351),12.8742)^5),11.7584) |
| 96 | Alpha101_96 | Alpha因子 | max(Ts_Rank(decay_linear(correlation(rank(vwap),rank(volume),3.83878),4.16783),8.38151),Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close,7.45404),Ts_Rank(adv60,4.13242),3.65459),12.6556),14.0365),13.4143))×-1 |
| 97 | Alpha101_97 | Alpha因子 | (rank(decay_linear(delta(IndNeutralize(low×0.721001+vwap×(1-0.721001),IndClass.industry),3.3705),20.4523))-Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low,7.87871),Ts_Rank(adv60,17.255),4.97547),18.5925),15.7152),6.71659))×-1 |
| 98 | Alpha101_98 | Alpha因子 | rank(decay_linear(correlation(vwap,sum(adv5,26.4719),4.58418),7.18088))-rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open),rank(adv15),20.8187),8.62571),6.95668),8.07206)) |
| 99 | Alpha101_99 | Alpha因子 | (rank(correlation(sum((high+low)/2,19.8975),sum(adv60,19.8975),8.8136))<rank(correlation(low,volume,6.28259)))×-1 |
| 100 | Alpha101_100 | Alpha因子 | -1×(1.5×scale(indneutralize(indneutralize(rank(((close-low)-(high-close))/(high-low)×volume),IndClass.subindustry),IndClass.subindustry))-scale(indneutralize(correlation(close,rank(adv20),5)-rank(ts_argmin(close,30)),IndClass.subindustry)))×(volume/adv20) |
| 101 | Alpha101_101 | Alpha因子 | (close-open)/((high-low)+0.001) |

---

## Alpha191（1-188）

| 编号 | 名称 | 分类 | 公式/描述 |
|------|------|------|-----------|
| 1 | Alpha191_1 | Alpha因子 | -1×CORR(RANK(DELTA(log(VOLUME),1)),RANK((CLOSE-OPEN)/OPEN),6) |
| 2 | Alpha191_2 | Alpha因子 | -1×DELTA((((CLOSE-LOW)-(HIGH-CLOSE))/(HIGH-LOW)),1) |
| 3 | Alpha191_3 | Alpha因子 | SUM(方向性跳空偏离,6) |
| 4 | Alpha191_4 | Alpha因子 | 均线±标准差比较+量能符号信号 |
| 5 | Alpha191_5 | Alpha因子 | -1×TSMAX(CORR(TSRANK(VOLUME,5),TSRANK(HIGH,5),5),3) |
| 6 | Alpha191_6 | Alpha因子 | RANK(SIGN(DELTA((OPEN×0.85+HIGH×0.15),4)))×-1 |
| 7 | Alpha191_7 | Alpha因子 | (RANK(MAX(VWAP-CLOSE,3))+RANK(MIN(VWAP-CLOSE,3)))×RANK(DELTA(VOLUME,3)) |
| 8 | Alpha191_8 | Alpha因子 | RANK(DELTA(((HIGH+LOW)/2×0.2+VWAP×0.8),4)×-1) |
| 9 | Alpha191_9 | Alpha因子 | SMA(((H+L)/2-(delay(H,1)+delay(L,1))/2)×(H-L)/VOL,7,2) |
| 10 | Alpha191_10 | Alpha因子 | RANK(MAX(((RET<0)?STD(RET,20):CLOSE)^2,5)) |
| 11 | Alpha191_11 | Alpha因子 | SUM(((C-L)-(H-C))/(H-L)×VOL,6) |
| 12 | Alpha191_12 | Alpha因子 | RANK(OPEN-SUM(VWAP,10)/10)×(-1×RANK(ABS(CLOSE-VWAP))) |
| 13 | Alpha191_13 | Alpha因子 | (HIGH×LOW)^0.5-VWAP |
| 14 | Alpha191_14 | Alpha因子 | CLOSE-DELAY(CLOSE,5) |
| 15 | Alpha191_15 | Alpha因子 | OPEN/DELAY(CLOSE,1)-1 |
| 16 | Alpha191_16 | Alpha因子 | -1×TSMAX(RANK(CORR(RANK(VOLUME),RANK(VWAP),5)),5) |
| 17 | Alpha191_17 | Alpha因子 | RANK((VWAP-MAX(VWAP,15)))^DELTA(CLOSE,5) |
| 18 | Alpha191_18 | Alpha因子 | CLOSE/DELAY(CLOSE,5) |
| 19 | Alpha191_19 | Alpha因子 | 分段5日相对收益（跌/平/涨不同口径） |
| 20 | Alpha191_20 | Alpha因子 | (CLOSE-DELAY(CLOSE,6))/DELAY(CLOSE,6)×100 |
| 21 | Alpha191_21 | Alpha因子 | REGBETA(MEAN(CLOSE,6),SEQUENCE(6)) |
| 22 | Alpha191_22 | Alpha因子 | SMEAN(((C-MA(C,6))/MA(C,6)-delay((C-MA(C,6))/MA(C,6),3)),12,1) |
| 23 | Alpha191_23 | Alpha因子 | 上涨/下跌日波动SMA之比 |
| 24 | Alpha191_24 | Alpha因子 | SMA(CLOSE-DELAY(CLOSE,5),5,1) |
| 25 | Alpha191_25 | Alpha因子 | (-1×RANK((DELTA(C,7)×(1-RANK(DECAYLINEAR(VOL/MA(VOL,20),9)))))×(1+RANK(SUM(RET,250))) |
| 26 | Alpha191_26 | Alpha因子 | (SUM(C,7)/7-C)+CORR(VWAP,delay(C,5),230) |
| 27 | Alpha191_27 | Alpha因子 | WMA((C-delay(C,3))/delay(C,3)×100+(C-delay(C,6))/delay(C,6)×100,12) |
| 28 | Alpha191_28 | Alpha因子 | 3×SMA(RSV,3,1)-2×SMA(SMA(RSV,3,1),3,1) |
| 29 | Alpha191_29 | Alpha因子 | (C-delay(C,6))/delay(C,6)×VOL |
| 30 | Alpha191_30 | Alpha因子 | WMA(FF3残差平方,20) |
| 31 | Alpha191_31 | Alpha因子 | (C-MA(C,12))/MA(C,12)×100 |
| 32 | Alpha191_32 | Alpha因子 | -1×SUM(RANK(CORR(RANK(HIGH),RANK(VOL),3)),3) |
| 33 | Alpha191_33 | Alpha因子 | 底部回升幅度×斜率排名×量能排名 |
| 34 | Alpha191_34 | Alpha因子 | MA(C,12)/C |
| 35 | Alpha191_35 | Alpha因子 | MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR(VOL,OPEN×0.65+C×0.35,17),7)))×-1 |
| 36 | Alpha191_36 | Alpha因子 | RANK(SUM(CORR(RANK(VOL),RANK(VWAP)),6),2) |
| 37 | Alpha191_37 | Alpha因子 | -1×RANK((SUM(OPEN,5)×SUM(RET,5))-delay((SUM(OPEN,5)×SUM(RET,5)),10)) |
| 38 | Alpha191_38 | Alpha因子 | (MA(HIGH,20)<HIGH)?-1×DELTA(HIGH,2):0 |
| 39 | Alpha191_39 | Alpha因子 | (RANK(DECAYLINEAR(DELTA(C,2),8))-RANK(DECAYLINEAR(CORR(VWAP×0.3+OPEN×0.7,SUM(MA(VOL,180),37),14),12)))×-1 |
| 40 | Alpha191_40 | Alpha因子 | SUM(上涨日VOL,26)/SUM(下跌日VOL,26)×100 |
| 41 | Alpha191_41 | Alpha因子 | RANK(MAX(DELTA(VWAP,3),5))×-1 |
| 42 | Alpha191_42 | Alpha因子 | (-1×RANK(STD(HIGH,10)))×CORR(HIGH,VOL,10) |
| 43 | Alpha191_43 | Alpha因子 | SUM(涨VOL-跌VOL,6) |
| 44 | Alpha191_44 | Alpha因子 | TSRANK(DECAYLINEAR(CORR(LOW,MA(VOL,10),7),6),4)+TSRANK(DECAYLINEAR(DELTA(VWAP,3),10),15) |
| 45 | Alpha191_45 | Alpha因子 | RANK(DELTA(C×0.6+OPEN×0.4,1))×RANK(CORR(VWAP,MA(VOL,150),15)) |
| 46 | Alpha191_46 | Alpha因子 | (MA(C,3)+MA(C,6)+MA(C,12)+MA(C,24))/(4×C) |
| 47 | Alpha191_47 | Alpha因子 | SMA((MAX(HIGH,6)-C)/(MAX(HIGH,6)-MIN(LOW,6))×100,9,1) |
| 48 | Alpha191_48 | Alpha因子 | (-1×RANK(三日涨跌符号和))×SUM(VOL,5)/SUM(VOL,20) |
| 49 | Alpha191_49 | Alpha因子 | 下行真实波幅占比，n=12 |
| 50 | Alpha191_50 | Alpha因子 | 上行波幅占比-下行波幅占比 |
| 51 | Alpha191_51 | Alpha因子 | 上行真实波幅占比，n=12 |
| 52 | Alpha191_52 | Alpha因子 | SUM(MAX(0,HIGH-昨典型价),26)/SUM(MAX(0,昨典型价-LOW),26)×100 |
| 53 | Alpha191_53 | Alpha因子 | COUNT(C>delay(C,1),12)/12×100 |
| 54 | Alpha191_54 | Alpha因子 | -1×RANK(STD(ABS(C-O))+(C-O)+CORR(C,O,10)) |
| 55 | Alpha191_55 | Alpha因子 | 方向动量指标：16×方向值/真实波幅×最大波幅,20日累计 |
| 56 | Alpha191_56 | Alpha因子 | (RANK(OPEN-MIN(OPEN,12))<RANK(RANK(CORR(SUM((H+L)/2,19),SUM(MA(VOL,40),19),13))^5)) |
| 57 | Alpha191_57 | Alpha因子 | SMA((C-MIN(L,9))/(MAX(H,9)-MIN(L,9))×100,3,1) |
| 58 | Alpha191_58 | Alpha因子 | COUNT(C>delay(C,1),20)/20×100 |
| 59 | Alpha191_59 | Alpha因子 | SUM(方向性跳空偏离,20) |
| 60 | Alpha191_60 | Alpha因子 | SUM(((C-L)-(H-C))/(H-L)×VOL,20) |
| 61 | Alpha191_61 | Alpha因子 | MAX(RANK(DECAYLINEAR(DELTA(VWAP,1),12)),RANK(DECAYLINEAR(RANK(CORR(LOW,MA(VOL,80),8)),17)))×-1 |
| 62 | Alpha191_62 | Alpha因子 | -1×CORR(HIGH,RANK(VOLUME),5) |
| 63 | Alpha191_63 | Alpha因子 | SMA(MAX(C-delay(C,1),0),6,1)/SMA(ABS(C-delay(C,1)),6,1)×100 |
| 64 | Alpha191_64 | Alpha因子 | MAX(RANK(DECAYLINEAR(CORR(RANK(VWAP),RANK(VOL),4),4)),RANK(DECAYLINEAR(MAX(CORR(RANK(C),RANK(MA(VOL,60)),4),13),14)))×-1 |
| 65 | Alpha191_65 | Alpha因子 | MA(C,6)/C |
| 66 | Alpha191_66 | Alpha因子 | (C-MA(C,6))/MA(C,6)×100 |
| 67 | Alpha191_67 | Alpha因子 | SMA(MAX(C-delay(C,1),0),24,1)/SMA(ABS(C-delay(C,1)),24,1)×100 |
| 68 | Alpha191_68 | Alpha因子 | SMA(((H+L)/2-(delay(H,1)+delay(L,1))/2)×(H-L)/VOL,15,2) |
| 69 | Alpha191_69 | Alpha因子 | (SUM(DTM,20)-SUM(DBM,20))/MAX(SUM(DTM,20),SUM(DBM,20)) |
| 70 | Alpha191_70 | Alpha因子 | STD(AMOUNT,6) |
| 71 | Alpha191_71 | Alpha因子 | (C-MA(C,24))/MA(C,24)×100 |
| 72 | Alpha191_72 | Alpha因子 | SMA((MAX(H,6)-C)/(MAX(H,6)-MIN(L,6))×100,15,1) |
| 73 | Alpha191_73 | Alpha因子 | (TSRANK(DECAYLINEAR(DECAYLINEAR(CORR(C,VOL,10),16),4),5)-RANK(DECAYLINEAR(CORR(VWAP,MA(VOL,30),4),3)))×-1 |
| 74 | Alpha191_74 | Alpha因子 | RANK(CORR(SUM(LOW×0.35+VWAP×0.65,20),SUM(MA(VOL,40),20),7))+RANK(CORR(RANK(VWAP),RANK(VOL),6)) |
| 75 | Alpha191_75 | Alpha因子 | COUNT(C>O & 指数C<指数O,50)/COUNT(指数C<指数O,50) |
| 76 | Alpha191_76 | Alpha因子 | STD(ABS(ret)/VOL,20)/MA(ABS(ret)/VOL,20) |
| 77 | Alpha191_77 | Alpha因子 | MIN(RANK(DECAYLINEAR(((H+L)/2+H)-(VWAP+H),20)),RANK(DECAYLINEAR(CORR((H+L)/2,MA(VOL,40),3),6))) |
| 78 | Alpha191_78 | Alpha因子 | 典型价CCI：((H+L+C)/3-MA((H+L+C)/3,12))/(0.015×MA(ABS(TYP-MA(TYP,12)),12)) |
| 79 | Alpha191_79 | Alpha因子 | SMA(MAX(C-delay(C,1),0),12,1)/SMA(ABS(C-delay(C,1)),12,1)×100 |
| 80 | Alpha191_80 | Alpha因子 | (VOL-delay(VOL,5))/delay(VOL,5)×100 |
| 81 | Alpha191_81 | Alpha因子 | SMA(VOLUME,21,2) |
| 82 | Alpha191_82 | Alpha因子 | SMA((MAX(H,6)-C)/(MAX(H,6)-MIN(L,6))×100,20,1) |
| 83 | Alpha191_83 | Alpha因子 | -1×RANK(COVARIANCE(RANK(HIGH),RANK(VOL),5)) |
| 84 | Alpha191_84 | Alpha因子 | SUM(涨VOL-跌VOL,20) |
| 85 | Alpha191_85 | Alpha因子 | TSRANK(VOL/MA(VOL,20),20)×TSRANK(-1×DELTA(C,7),8) |
| 86 | Alpha191_86 | Alpha因子 | 斜率差分段：>0.25看空，<0看多，否则当日动量反转 |
| 87 | Alpha191_87 | Alpha因子 | (RANK(DECAYLINEAR(DELTA(VWAP,4),7))+TSRANK(DECAYLINEAR(((LOW×0.9+LOW×0.1)-VWAP)/(OPEN-((H+L)/2)),11),7))×-1 |
| 88 | Alpha191_88 | Alpha因子 | (C-delay(C,20))/delay(C,20)×100 |
| 89 | Alpha191_89 | Alpha因子 | 2×(SMA(C,13,2)-SMA(C,27,2)-SMA(SMA(C,13,2)-SMA(C,27,2),10,2)) |
| 90 | Alpha191_90 | Alpha因子 | RANK(CORR(RANK(VWAP),RANK(VOL),5))×-1 |
| 91 | Alpha191_91 | Alpha因子 | (RANK(C-MAX(C,5))×RANK(CORR(MA(VOL,40),LOW,5)))×-1 |
| 92 | Alpha191_92 | Alpha因子 | MAX(RANK(DECAYLINEAR(DELTA(C×0.35+VWAP×0.65,2),3)),TSRANK(DECAYLINEAR(ABS(CORR(MA(VOL,180),C,13)),5),15))×-1 |
| 93 | Alpha191_93 | Alpha因子 | SUM(开盘下行跳空幅度,20) |
| 94 | Alpha191_94 | Alpha因子 | SUM(涨VOL-跌VOL,30) |
| 95 | Alpha191_95 | Alpha因子 | STD(AMOUNT,20) |
| 96 | Alpha191_96 | Alpha因子 | SMA(SMA((C-MIN(L,9))/(MAX(H,9)-MIN(L,9))×100,3,1),3,1) |
| 97 | Alpha191_97 | Alpha因子 | STD(VOLUME,10) |
| 98 | Alpha191_98 | Alpha因子 | 均线变化缓慢则做空价格距100日最低，否则做空3日动量 |
| 99 | Alpha191_99 | Alpha因子 | -1×RANK(COVARIANCE(RANK(C),RANK(VOL),5)) |
| 100 | Alpha191_100 | Alpha因子 | STD(VOLUME,20) |
| 101 | Alpha191_101 | Alpha因子 | (RANK(CORR(C,SUM(MA(VOL,30),37),15))<RANK(CORR(RANK(HIGH×0.1+VWAP×0.9),RANK(VOL),11)))×-1 |
| 102 | Alpha191_102 | Alpha因子 | SMA(MAX(VOL-delay(VOL,1),0),6,1)/SMA(ABS(VOL-delay(VOL,1)),6,1)×100 |
| 103 | Alpha191_103 | Alpha因子 | ((20-LOWDAY(LOW,20))/20)×100 |
| 104 | Alpha191_104 | Alpha因子 | -1×(DELTA(CORR(HIGH,VOL,5),5)×RANK(STD(C,20))) |
| 105 | Alpha191_105 | Alpha因子 | -1×CORR(RANK(OPEN),RANK(VOL),10) |
| 106 | Alpha191_106 | Alpha因子 | C-delay(C,20) |
| 107 | Alpha191_107 | Alpha因子 | ((-1×RANK(OPEN-delay(HIGH,1)))×RANK(OPEN-delay(C,1))×RANK(OPEN-delay(LOW,1))) |
| 108 | Alpha191_108 | Alpha因子 | (RANK(HIGH-MIN(HIGH,2))^RANK(CORR(VWAP,MA(VOL,120),6)))×-1 |
| 109 | Alpha191_109 | Alpha因子 | SMA(H-L,10,2)/SMA(SMA(H-L,10,2),10,2) |
| 110 | Alpha191_110 | Alpha因子 | SUM(MAX(0,HIGH-delay(C,1)),20)/SUM(MAX(0,delay(C,1)-LOW),20)×100 |
| 111 | Alpha191_111 | Alpha因子 | SMA(VOL×((C-L)-(H-C))/(H-L),11,2)-SMA(VOL×((C-L)-(H-C))/(H-L),4,2) |
| 112 | Alpha191_112 | Alpha因子 | (SUM(上涨幅度,12)-SUM(下跌幅度,12))/(SUM(上涨幅度,12)+SUM(下跌幅度,12))×100 |
| 113 | Alpha191_113 | Alpha因子 | (-1×(RANK(SUM(delay(C,5),20)/20)×CORR(C,VOL,2)×RANK(CORR(SUM(C,5),SUM(C,20),2)))) |
| 114 | Alpha191_114 | Alpha因子 | (RANK(delay((H-L)/MA(C,5),2))×RANK(RANK(VOL)))/(((H-L)/MA(C,5))/(VWAP-C)) |
| 115 | Alpha191_115 | Alpha因子 | RANK(CORR(HIGH×0.9+C×0.1,MA(VOL,30),10))^RANK(CORR(TSRANK((H+L)/2,4),TSRANK(VOL,10),7)) |
| 116 | Alpha191_116 | Alpha因子 | REGBETA(C,SEQUENCE,20) |
| 117 | Alpha191_117 | Alpha因子 | TSRANK(VOL,32)×(1-TSRANK((C+H-L),16))×(1-TSRANK(RET,32)) |
| 118 | Alpha191_118 | Alpha因子 | SUM(HIGH-OPEN,20)/SUM(OPEN-LOW,20)×100 |
| 119 | Alpha191_119 | Alpha因子 | RANK(DECAYLINEAR(CORR(VWAP,SUM(MA(VOL,5),26),5),7))-RANK(DECAYLINEAR(TSRANK(MIN(CORR(RANK(OPEN),RANK(MA(VOL,15)),21),9),7),8)) |
| 120 | Alpha191_120 | Alpha因子 | RANK(VWAP-C)/RANK(VWAP+C) |
| 121 | Alpha191_121 | Alpha因子 | (RANK(VWAP-MIN(VWAP,12))^TSRANK(CORR(TSRANK(VWAP,20),TSRANK(MA(VOL,60),2),18),3))×-1 |
| 122 | Alpha191_122 | Alpha因子 | (SMA(SMA(SMA(LOG(C),13,2),13,2),13,2)-delay(SMA(SMA(SMA(LOG(C),13,2),13,2),13,2),1))/delay(SMA(SMA(SMA(LOG(C),13,2),13,2),13,2),1) |
| 123 | Alpha191_123 | Alpha因子 | (RANK(CORR(SUM((H+L)/2,20),SUM(MA(VOL,60),20),9))<RANK(CORR(LOW,VOL,6)))×-1 |
| 124 | Alpha191_124 | Alpha因子 | (C-VWAP)/DECAYLINEAR(RANK(MAX(C,30)),2) |
| 125 | Alpha191_125 | Alpha因子 | RANK(DECAYLINEAR(CORR(VWAP,MA(VOL,80),17),20))/RANK(DECAYLINEAR(DELTA(C×0.5+VWAP×0.5,3),16)) |
| 126 | Alpha191_126 | Alpha因子 | (C+H+L)/3 |
| 127 | Alpha191_127 | Alpha因子 | sqrt(MA((100×(C-MAX(C,12))/MAX(C,12))^2,12)) |
| 128 | Alpha191_128 | Alpha因子 | 100-100/(1+SUM(上涨日典型价×VOL,14)/SUM(下跌日典型价×VOL,14)) |
| 129 | Alpha191_129 | Alpha因子 | SUM(下跌幅度,12) |
| 130 | Alpha191_130 | Alpha因子 | RANK(DECAYLINEAR(CORR((H+L)/2,MA(VOL,40),9),10))/RANK(DECAYLINEAR(CORR(RANK(VWAP),RANK(VOL),7),3)) |
| 131 | Alpha191_131 | Alpha因子 | RANK(DELTA(VWAP,1))^TSRANK(CORR(C,MA(VOL,50),18),18) |
| 132 | Alpha191_132 | Alpha因子 | MA(AMOUNT,20) |
| 133 | Alpha191_133 | Alpha因子 | ((20-HIGHDAY(HIGH,20))/20)×100-((20-LOWDAY(LOW,20))/20)×100 |
| 134 | Alpha191_134 | Alpha因子 | (C-delay(C,12))/delay(C,12)×VOL |
| 135 | Alpha191_135 | Alpha因子 | SMA(delay(C/delay(C,20),1),20,1) |
| 136 | Alpha191_136 | Alpha因子 | (-1×RANK(DELTA(RET,3)))×CORR(OPEN,VOL,10) |
| 137 | Alpha191_137 | Alpha因子 | 16×方向值/真实波幅×最大波幅(单期) |
| 138 | Alpha191_138 | Alpha因子 | (RANK(DECAYLINEAR(DELTA(LOW×0.7+VWAP×0.3,3),20))-TSRANK(DECAYLINEAR(TSRANK(CORR(TSRANK(LOW,8),TSRANK(MA(VOL,60),17),5),19),16),7))×-1 |
| 139 | Alpha191_139 | Alpha因子 | -1×CORR(OPEN,VOL,10) |
| 140 | Alpha191_140 | Alpha因子 | MIN(RANK(DECAYLINEAR((RANK(OPEN)+RANK(LOW))-(RANK(HIGH)+RANK(C)),8)),TSRANK(DECAYLINEAR(CORR(TSRANK(C,8),TSRANK(MA(VOL,60),20),8),7),3)) |
| 141 | Alpha191_141 | Alpha因子 | RANK(CORR(RANK(HIGH),RANK(MA(VOL,15)),9))×-1 |
| 142 | Alpha191_142 | Alpha因子 | ((-1×RANK(TSRANK(C,10)))×RANK(DELTA(DELTA(C,1),1))×RANK(TSRANK(VOL/MA(VOL,20),5))) |
| 143 | Alpha191_143 | Alpha因子 | 上涨日累乘收益率，否则保持不变 |
| 144 | Alpha191_144 | Alpha因子 | 下跌日\|收益\|/成交额的条件均值 |
| 145 | Alpha191_145 | Alpha因子 | (MA(VOL,9)-MA(VOL,26))/MA(VOL,12)×100 |
| 146 | Alpha191_146 | Alpha因子 | 收益相对长窗SMA偏离的均值/方差归一 |
| 147 | Alpha191_147 | Alpha因子 | REGBETA(MA(C,12),SEQUENCE(12)) |
| 148 | Alpha191_148 | Alpha因子 | (RANK(CORR(OPEN,SUM(MA(VOL,60),9),6))<RANK(OPEN-MIN(OPEN,14)))×-1 |
| 149 | Alpha191_149 | Alpha因子 | 指数下跌日个股与指数的回归斜率 |
| 150 | Alpha191_150 | Alpha因子 | (C+H+L)/3×VOL |
| 151 | Alpha191_151 | Alpha因子 | SMA(C-delay(C,20),20,1) |
| 152 | Alpha191_152 | Alpha因子 | 9日相对价格SMA的12/26日均值差再SMA |
| 153 | Alpha191_153 | Alpha因子 | (MA(C,3)+MA(C,6)+MA(C,12)+MA(C,24))/4 |
| 154 | Alpha191_154 | Alpha因子 | (VWAP-MIN(VWAP,16))<CORR(VWAP,MA(VOL,180),18) |
| 155 | Alpha191_155 | Alpha因子 | SMA(VOL,13,2)-SMA(VOL,27,2)-SMA(SMA(VOL,13,2)-SMA(VOL,27,2),10,2) |
| 156 | Alpha191_156 | Alpha因子 | MAX(RANK(DECAYLINEAR(DELTA(VWAP,5),3)),RANK(DECAYLINEAR((DELTA(OPEN×0.15+LOW×0.85,2)/(OPEN×0.15+LOW×0.85))×-1,3)))×-1 |
| 157 | Alpha191_157 | Alpha因子 | MIN(PROD(RANK(RANK(LOG(SUM(TSMIN(RANK(RANK(-1×RANK(DELTA((C-1),5)))),2),1)))),1),5)+TSRANK(DELAY(-1×RET,6),5) |
| 158 | Alpha191_158 | Alpha因子 | ((HIGH-SMA(C,15,2))-(LOW-SMA(C,15,2)))/C |
| 159 | Alpha191_159 | Alpha因子 | 6/12/24日RSV加权合成 |
| 160 | Alpha191_160 | Alpha因子 | SMA(下跌日STD(C,20),20,1) |
| 161 | Alpha191_161 | Alpha因子 | MA(TR,12) |
| 162 | Alpha191_162 | Alpha因子 | RSI在12日区间的归一化位置 |
| 163 | Alpha191_163 | Alpha因子 | RANK(((-1×RET)×MA(VOL,20)×VWAP×(HIGH-C))) |
| 164 | Alpha191_164 | Alpha因子 | SMA(上涨日价差倒数相对12日最小的标准化振幅位置,13,2) |
| 165 | Alpha191_165 | Alpha因子 | (MAX(SUMAC(C-MA(C,48)))-MIN(SUMAC(C-MA(C,48))))/STD(C,48) |
| 166 | Alpha191_166 | Alpha因子 | 收益偏度：-20×(19)^1.5×Σ超额收益³/(19×18×(Σ收益²)^1.5) |
| 167 | Alpha191_167 | Alpha因子 | SUM(上涨幅度,12) |
| 168 | Alpha191_168 | Alpha因子 | -1×VOL/MA(VOL,20) |
| 169 | Alpha191_169 | Alpha因子 | SMA(MA(delay(SMA(C-delay(C,1),9,1),1),12)-MA(delay(SMA(C-delay(C,1),9,1),1),26),10,1) |
| 170 | Alpha191_170 | Alpha因子 | (RANK(1/C)×VOL/MA(VOL,20)×(HIGH×RANK(HIGH-C))/MA(HIGH,5))-RANK(VWAP-delay(VWAP,5)) |
| 171 | Alpha191_171 | Alpha因子 | (-1×(LOW-C)×(OPEN^5))/((C-HIGH)×(C^5)) |
| 172 | Alpha191_172 | Alpha因子 | ADX趋势强度6日均值 |
| 173 | Alpha191_173 | Alpha因子 | 3×SMA(C,13,2)-2×SMA(SMA(C,13,2),13,2)+SMA(SMA(SMA(LOG(C),13,2),13,2),13,2) |
| 174 | Alpha191_174 | Alpha因子 | SMA(上涨日STD(C,20),20,1) |
| 175 | Alpha191_175 | Alpha因子 | MA(TR,6) |
| 176 | Alpha191_176 | Alpha因子 | CORR(RANK((C-MIN(L,12))/(MAX(H,12)-MIN(L,12))),RANK(VOL),6) |
| 177 | Alpha191_177 | Alpha因子 | ((20-HIGHDAY(HIGH,20))/20)×100 |
| 178 | Alpha191_178 | Alpha因子 | (C-delay(C,1))/delay(C,1)×VOL |
| 179 | Alpha191_179 | Alpha因子 | RANK(CORR(VWAP,VOL,4))×RANK(CORR(RANK(LOW),RANK(MA(VOL,50)),12)) |
| 180 | Alpha191_180 | Alpha因子 | (MA(VOL,20)<VOL)?(-1×TSRANK(ABS(DELTA(C,7)),60)×SIGN(DELTA(C,7))):(-1×VOL) |
| 181 | Alpha191_181 | Alpha因子 | 个股超额收益三次矩相对指数偏离 |
| 182 | Alpha191_182 | Alpha因子 | COUNT(个股与指数同向阴阳,20)/20 |
| 183 | Alpha191_183 | Alpha因子 | (MAX(SUMAC(C-MA(C,24)))-MIN(SUMAC(C-MA(C,24))))/STD(C,24) |
| 184 | Alpha191_184 | Alpha因子 | RANK(CORR(delay(OPEN-C,1),C,200))+RANK(OPEN-C) |
| 185 | Alpha191_185 | Alpha因子 | RANK(-1×(1-OPEN/C)^2) |
| 186 | Alpha191_186 | Alpha因子 | (ADX当期+ADX滞后6期)/2 |
| 187 | Alpha191_187 | Alpha因子 | SUM(开盘上行跳空幅度,20) |
| 188 | Alpha191_188 | Alpha因子 | ((H-L-SMA(H-L,11,2))/SMA(H-L,11,2))×100 |

---


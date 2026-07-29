# CB 研究全景 Dashboard

数据源: `data_cache/temp/research/convertible_bond_20260727/`

| # | 方向 | Status | 核心指标 |
|---|------|--------|---------|
| dir1_longshort | 方向1: Long-Short 动量 | — | 未运行 |
| dir2_event_call | 方向2: 强赎事件 (t+0) | — | 未运行 |
| dir3_down_revision | 方向3: 下修博弈 (t+0) | — | 未运行 |
| dir4_data_quality | 方向4: 数据质量诊断 | — | 未运行 |
| dir5_akshare | 方向5: akshare 数据源 | — | 未运行 |
| dir6_maturity_converge | 方向6: 临到期收敛 | — | 未运行 |
| dir7_neg_premium | 方向7: 负溢价套利 | — | 未运行 |
| dir8_overnight_amp | 方向8: 隔夜动量 | — | 未运行 |
| dir9_conv_velocity | 方向9: 转股加速度 | — | 未运行 |
| dir10_ytm_carry | 方向10: YTM 套利 | — | 未运行 |
| dir11_downrev_t1 | 方向11: 下修 t+1 | — | 未运行 |
| dir12_call_t1 | 方向12: 强赎 t+1 | — | 未运行 |
| dir13_cross_market | 方向13: 跨市场 CB 数据源 | — | 未运行 |
| dir14_data_upgrade | 方向14: 数据源升级 | — | 未运行 |
| dir15_real_premium | 方向15: 真实溢价套利 | — | 未运行 |
| dir16_vol_pricing | 方向16: BS Vol Mispricing | — | 未运行 |
| dir17_redemption_prob | 方向17: 强赎概率回避 | — | 未运行 |
| dir18_segment | 方向18: 信用利差分层 | — | 未运行 |
| dir19_segment_coupon | 方向19: 分层 (旧) | — | 未运行 |
| dir20_liq_momentum | 方向20: 流动性加权动量 | — | 未运行 |

## 详细信息

### 方向1: Long-Short 动量

- **策略**: 动量 + 截面 LS
- **Kill**: ✅ Pass


### 方向2: 强赎事件 (t+0)

- **策略**: 公告后买入
- **Kill**: ✅ Pass


### 方向3: 下修博弈 (t+0)

- **策略**: 下修公告后跟单
- **Kill**: ✅ Pass


### 方向4: 数据质量诊断

- **策略**: 诊断
- **Kill**: ✅ Pass


### 方向5: akshare 数据源

- **策略**: 数据源探测
- **Kill**: ✅ Pass


### 方向6: 临到期收敛

- **策略**: 到期前价格向面值回归
- **Kill**: ✅ Pass


### 方向7: 负溢价套利

- **策略**: CB<转股价值时买入
- **Kill**: ✅ Pass


### 方向8: 隔夜动量

- **策略**: T-1 close → T open 收益
- **Kill**: ✅ Pass


### 方向9: 转股加速度

- **策略**: 转股速度突增信号
- **Kill**: ✅ Pass


### 方向10: YTM 套利

- **策略**: 高 YTM 持有到期
- **Kill**: ✅ Pass


### 方向11: 下修 t+1

- **策略**: T+1 跟踪
- **Kill**: ✅ Pass


### 方向12: 强赎 t+1

- **策略**: T+1 跟踪
- **Kill**: ✅ Pass


### 方向13: 跨市场 CB 数据源

- **策略**: 美/日 CB 探测
- **Kill**: ✅ Pass


### 方向14: 数据源升级

- **策略**: 1154 券全量回拉
- **Kill**: ✅ Pass


### 方向15: 真实溢价套利

- **策略**: 正股 + CB 双边
- **Kill**: ✅ Pass


### 方向16: BS Vol Mispricing

- **策略**: BS + realized vol
- **Kill**: ✅ Pass


### 方向17: 强赎概率回避

- **策略**: acc_ratio + 距到期
- **Kill**: ✅ Pass


### 方向18: 信用利差分层

- **策略**: coupon × maturity 分层
- **Kill**: ✅ Pass


### 方向19: 分层 (旧)

- **策略**: 合并到方向18
- **Kill**: ✅ Pass


### 方向20: 流动性加权动量

- **策略**: amount filter + 成本
- **Kill**: ✅ Pass


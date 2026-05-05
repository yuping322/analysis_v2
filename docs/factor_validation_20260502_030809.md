# 因子随机抽样验证报告

- 生成时间: 2026-05-02 03:08:09
- 总因子数: 889
- 抽样因子数: 20
- 测试日期: 2026-04-02, 2026-03-03, 2026-01-30
- 测试标的: 000001.XSHE

## 结果统计

| 指标 | 值 |
|------|-----|
| 通过 | 18 / 20 |
| P0问题 | 0 |
| P1问题 | 0 |
| P2问题 | 9 |

## 详细结果

| 因子名称 | 类别 | 描述 | 测试状态 | 错误 | 返回类型 | NaN比例 |
|---------|------|------|---------|------|---------|---------|
| analyst_consensus_strength | analyst | 分析师预测一致度：1 - (最高价-最低价)/均值 | ✅ 通过 | - | Series | 0.00% |
| qlib_alpha360vwap_OPEN0 | qlib | Qlib Alpha360vwap 因子: OPEN0 | ❌ 失败 | - | Series | - |
| ema_5 | technical | 5日指数移动平均线 | ✅ 通过 | - | Series | 0.00% |
| combined_factor | multi_factor | 多因子组合因子 | ✅ 通过 | - | Series | 0.00% |
| sharpe_ratio_60 | risk_factors | 60日夏普比率 = (Rp - Rf) / Sigma_p | ✅ 通过 | - | Series | 23.69% |
| north_flow_ratio | northbound | 北向资金流向比率 = (buy - sell) / (buy + sell) | ✅ 通过 | - | Series | 0.07% |
| alpha191_190 | alpha191 | Alpha191 factor 190: Volume-low correlation composite | ✅ 通过 | - | Series | 0.00% |
| shibor_beta | macro | 股票收益率对 Shibor 隔夜利率变化的 60 日回归系数 | ✅ 通过 | - | Series | 74.68% |
| score | custom | 多因子综合评分，Z-Score标准化，扩展窗口，估值因子取反 | ✅ 通过 | - | Series | 0.00% |
| alpha101_076 | alpha101 | Alpha101 factor 076 | ✅ 通过 | - | Series | 0.00% |
| obv_slope | money_flow | OBV近5日斜率（变化量） | ✅ 通过 | - | Series | 2.00% |
| gs_autocorrelation | gs_quant | 自相关 | ✅ 通过 | - | Series | 3.34% |
| qlib_alpha158_CNTP20 | qlib | Qlib Alpha158 因子: CNTP20 | ❌ 失败 | - | Series | - |
| ebit | financial | 息税前利润 = 净利润 + 所得税费用 + 利息支出 | ✅ 通过 | - | Series | 0.00% |
| DSRI | quality | 应收账款指数 = 本期应收账款占营业收入比例 / 上期应收账款占营业收入比例 | ✅ 通过 | - | Series | 7.41% |
| volatility_60 | volatility | 60日年化波动率 | ✅ 通过 | - | Series | 24.00% |
| price_momentum_strength | return_derived | 价格动量强度（20日收益率的绝对值） | ✅ 通过 | - | Series | 8.00% |
| max_drawdown_20 | price_position | 20日最大回撤 | ✅ 通过 | - | Series | 7.60% |
| shareholder_count_change | events | 股东人数较上期变化比例（取负值，正值代表人数减少） | ✅ 通过 | - | Series | 0.00% |
| alpha101_058 | alpha101 | Alpha101 factor 058 | ✅ 通过 | - | Series | 0.00% |

## 发现的问题

### P2 - 边界问题

- **qlib_alpha360vwap_OPEN0**: Empty result (date: 2026-04-02)
- **qlib_alpha360vwap_OPEN0**: Empty result (date: 2026-03-03)
- **qlib_alpha360vwap_OPEN0**: Empty result (date: 2026-01-30)
- **shibor_beta**: High NaN ratio: 74.68% (date: 2026-04-02)
- **shibor_beta**: High NaN ratio: 74.68% (date: 2026-03-03)
- **shibor_beta**: High NaN ratio: 74.68% (date: 2026-01-30)
- **qlib_alpha158_CNTP20**: Empty result (date: 2026-04-02)
- **qlib_alpha158_CNTP20**: Empty result (date: 2026-03-03)
- **qlib_alpha158_CNTP20**: Empty result (date: 2026-01-30)


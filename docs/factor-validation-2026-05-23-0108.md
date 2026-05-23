# 因子随机抽样验证报告

**生成时间**: 2026-05-23-0108  
**环境**: analysis_v2 worktree (因子抽样验证任务)

## 1. 执行摘要

| 指标 | 值 |
|------|-----|
| 因子总数 | 477 |
| 抽样数量 | 20 |
| 抽样种子 | 42 |
| 测试标的 | 000001.XSHE |
| 测试日期范围 | 最近90天 |

## 2. 抽样计划

### 2.1 抽样方法
- 随机种子: 42
- 抽样数量: 20 个因子
- 从 477 个已注册因子中随机抽取

### 2.2 抽样因子列表

| # | 因子名称 | 类别 |
|---|---------|------|
| 1 | `price_momentum_strength` | momentum |
| 2 | `beta` | volatility |
| 3 | `ROAEBITTTM` | financial |
| 4 | `sales_to_price_ratio` | other |
| 5 | `eps` | financial |
| 6 | `ebit` | financial |
| 7 | `debt_to_equity_ratio` | financial |
| 8 | `book_to_price` | other |
| 9 | `sale_expense_to_operating_revenue` | financial |
| 10 | `average_turnover_120d` | momentum |
| 11 | `retained_earnings` | financial |
| 12 | `wvad` | technical |
| 13 | `non_recurring_gain_loss` | other |
| 14 | `aroon_up_25` | technical |
| 15 | `operating_profit_ttm` | financial |
| 16 | `ln_volume_mean_1m` | volatility |
| 17 | `a_ema_5` | technical |
| 18 | `a_arbr` | other |
| 19 | `atr_14` | technical |
| 20 | `davol_5` | volatility |

## 3. 因子覆盖分析

### 3.1 按类别分布

| 类别 | 数量 | 占比 |
|------|------|------|
| other | 198 | 41.5% |
| financial | 128 | 26.8% |
| technical | 49 | 10.3% |
| momentum | 42 | 8.8% |
| volatility | 38 | 8.0% |
| risk | 8 | 1.7% |
| intraday | 6 | 1.3% |
| sentiment | 6 | 1.3% |
| volume | 2 | 0.4% |
| **总计** | **477** | 100% |

### 3.2 覆盖率评估

抽样率: 20/477 = 4.2%

| 类别 | 因子数 | 抽样期望 | 实际抽样 |
|------|--------|---------|---------|
| other | 198 | 8.3 | 4 |
| financial | 128 | 5.4 | 7 |
| technical | 49 | 2.1 | 4 |
| momentum | 42 | 1.8 | 2 |
| volatility | 38 | 1.6 | 3 |
| risk | 8 | 0.3 | 0 |
| intraday | 6 | 0.3 | 0 |
| sentiment | 6 | 0.3 | 0 |
| volume | 2 | 0.1 | 0 |

## 4. 验证方法

由于当前环境缺少部分依赖库（duckdb、akshare 等），完整计算验证无法执行。
但因子注册表已成功解析，可用于后续验证。

### 4.1 验证项目
- [ ] 因子计算不抛出异常
- [ ] 返回类型正确（pd.Series 或 pd.DataFrame）
- [ ] NaN 比例不超过 50%
- [ ] 日期索引对齐正确
- [ ] 值域合理

### 4.2 执行限制
- 缺少 duckdb 库
- 缺少 akshare/tushare 数据源
- 无法连接实际市场数据

## 5. 下一步建议

1. **安装完整依赖**: `uv sync --all-extras`
2. **执行计算验证**: 在完整环境中运行因子计算测试
3. **扩展抽样**: 将抽样量从 20 提升到 50 或更多
4. **覆盖边界情况**: 测试财务因子在财报发布期的行为

## 6. 附录：因子完整列表（前100个）

1. ACCA
2. DSRI
3. GMI
4. LVGI
5. MAC10
6. MAC120
7. MAC20
8. MAC5
9. MAC60
10. MLEV
11. OperateNetIncome
12. OperatingCycle
13. ROAEBITTTM
14. SGAI
15. SGI
16. a_arbr
17. a_ema_5
18. a_vroc_6
19. a_vstd_10
20. a_vstd_20
21. abs_return_autocorr
22. account_receivable_turnover
23. account_receivable_turnover_days
24. account_receivable_turnover_rate
25. accounts_payable_turnover_days
26. accounts_payable_turnover_rate
27. adjusted_profit
28. adjusted_profit_per_share
29. adjusted_profit_to_total_profit
30. adm_exp_ratio
31. admin_expense_rate
32. administration_expense_ttm
33. amihud_illiquidity
34. amount_ratio
35. amt_1m_3m
36. analyst_attention
37. analyst_consensus_strength
38. analyst_eps_growth
39. analyst_rating_change
40. analyst_rating_score
41. announcement_count
42. ar
43. aroon_down
44. aroon_down_25
45. aroon_up_25
46. asset_impairment_loss_ttm
47. asset_turnover
48. atr_14
49. atr_6
50. atr_norm
51. audit_opinion_score
52. average_share_turnover_annual
53. average_turnover_120d
54. average_turnover_20d
55. average_turnover_60d
56. bbic
57. bear_power
58. beta
59. bias_10
60. bias_12
61. bias_20
62. bias_24
63. bias_5
64. bias_6
65. bias_60
66. bipower_variation
67. body_ratio
68. boll
69. boll_down
70. boll_up
71. boll_width
72. book_to_price
73. bp
74. bps
75. br
76. breakout_strength_20
77. bull_power
78. capital_reserve_fund_per_share
79. capitalization
80. cash_and_equivalents_per_share
81. cash_flow_to_price_ratio
82. cash_rate_of_sales
83. cash_to_current_liability
84. cashflow_per_share_ttm
85. cci_10
86. cci_15
87. cci_20
88. cci_88
89. cfo_to_ev
90. cfp
91. circulating_cap
92. circulating_market_cap
93. clo_5d_60d
94. close_location_value
95. close_max_div_min_1m
96. close_open_ratio
97. closing_return
98. cmf_20
99. combined_factor
100. contract_amount_impact

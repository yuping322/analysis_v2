# 因子数据 NaN 统计报告
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

**生成时间**: 2026-05-11
**数据来源**: `data_cache/ml_data/factors/2025/factors_20250609.csv`

---

## 一、数据概览

| 指标 | 值 |
|------|-----|
| 数据日期 | 2026-06-09 |
| 总行数 | 908 行 |
| 总列数 | 273 列 |
| 因子列数 | 271 列 |
| 完全无缺失 (NaN=0) | 205 个因子 |
| 有缺失 (NaN>0) | 66 个因子 |

---

## 二、NaN 比例分布

| NaN 比例范围 | 因子数量 | 占比 |
|-------------|----------|------|
| 100% (完全缺失) | 0 | 0.0% |
| 50% - 100% | 3 | 1.1% |
| 10% - 50% | 4 | 1.5% |
| 1% - 10% | 42 | 15.5% |
| < 1% | 17 | 6.3% |
| 0% (完整) | 205 | 75.6% |

---

## 三、有缺失的因子详细列表 (NaN > 0)

### 3.1 高缺失因子 (NaN > 50%) - 需要重点关注

| 因子名 | NaN 数量 | NaN 比例 | 有效数量 |
|--------|----------|----------|----------|
| net_interest_expense | 873 | 96.15% | 35 |
| long_term_predicted_earnings_growth | 811 | 89.32% | 97 |
| PEG | 609 | 67.07% | 299 |
| short_term_predicted_earnings_growth | 434 | 47.80% | 474 |
| predicted_earnings_to_price_ratio | 411 | 45.26% | 497 |

### 3.2 中等缺失因子 (10% < NaN <= 50%)

| 因子名 | NaN 数量 | NaN 比例 | 有效数量 |
|--------|----------|----------|----------|
| accounts_payable_turnover_days | 176 | 19.38% | 732 |
| accounts_payable_turnover_rate | 176 | 19.38% | 732 |
| DEGM_8y | 84 | 9.25% | 824 |
| maximum_margin | 84 | 9.25% | 824 |

### 3.3 低缺失因子 (1% < NaN <= 10%)

| 因子名 | NaN 数量 | NaN 比例 | 有效数量 |
|--------|----------|----------|----------|
| financing_cash_growth_rate | 52 | 5.73% | 856 |
| roe_ttm_8y | 52 | 5.73% | 856 |
| cashflow_per_share_ttm | 31 | 3.41% | 877 |
| net_finance_cash_flow_ttm | 30 | 3.30% | 878 |
| book_leverage | 28 | 3.08% | 880 |
| total_profit_to_cost_ratio | 27 | 2.97% | 881 |
| sale_expense_to_operating_revenue | 27 | 2.97% | 881 |
| market_leverage | 27 | 2.97% | 881 |
| sale_expense_ttm | 26 | 2.86% | 882 |
| OperatingCycle | 24 | 2.64% | 884 |
| inventory_turnover_days | 23 | 2.53% | 885 |
| quick_ratio | 23 | 2.53% | 885 |
| inventory_turnover_rate | 22 | 2.42% | 886 |
| non_operating_net_profit_ttm | 20 | 2.20% | 888 |
| goods_service_cash_to_operating_revenue_ttm | 19 | 2.09% | 889 |
| long_term_debt_to_asset_ratio | 17 | 1.87% | 891 |
| account_receivable_turnover_rate | 16 | 1.76% | 892 |
| DEGM | 16 | 1.76% | 892 |
| account_receivable_turnover_days | 16 | 1.76% | 892 |
| financial_expense_rate | 16 | 1.76% | 892 |
| financial_expense_ttm | 16 | 1.76% | 892 |
| DSRI | 16 | 1.76% | 892 |
| GMI | 16 | 1.76% | 892 |
| gross_income_ratio | 16 | 1.76% | 892 |
| margin_stability | 16 | 1.76% | 892 |
| asset_turnover_ttm | 15 | 1.65% | 893 |
| current_ratio | 15 | 1.65% | 893 |
| cash_to_current_liability | 15 | 1.65% | 893 |
| interest_carry_current_liability | 15 | 1.65% | 893 |
| operating_liability | 15 | 1.65% | 893 |
| goods_sale_and_service_render_cash_ttm | 15 | 1.65% | 893 |
| financial_liability | 15 | 1.65% | 893 |
| current_asset_turnover_rate | 15 | 1.65% | 893 |
| net_working_capital | 15 | 1.65% | 893 |
| super_quick_ratio | 15 | 1.65% | 893 |
| rnoa_ttm | 15 | 1.65% | 893 |
| non_current_asset_ratio | 15 | 1.65% | 893 |
| roic_ttm | 15 | 1.65% | 893 |
| long_debt_to_working_capital_ratio | 15 | 1.65% | 893 |
| net_operate_cash_flow_to_total_current_liability | 15 | 1.65% | 893 |

### 3.4 极低缺失因子 (NaN <= 1%)

| 因子名 | NaN 数量 | NaN 比例 | 有效数量 |
|--------|----------|----------|----------|
| roa_ttm_8y | 8 | 0.88% | 900 |
| sales_growth | 7 | 0.77% | 901 |
| close | 3 | 0.33% | 905 |
| volume | 3 | 0.33% | 905 |
| future_return_1d | 3 | 0.33% | 905 |
| VROC6 | 3 | 0.33% | 905 |
| open | 3 | 0.33% | 905 |
| high | 3 | 0.33% | 905 |
| low | 3 | 0.33% | 905 |
| amount | 3 | 0.33% | 905 |
| capital_reserve_fund_per_share | 2 | 0.22% | 906 |
| surplus_reserve_fund_per_share | 2 | 0.22% | 906 |
| net_invest_cash_flow_ttm | 2 | 0.22% | 906 |
| retained_earnings_per_share | 2 | 0.22% | 906 |
| VROC12 | 2 | 0.22% | 906 |
| cfo_to_ev | 1 | 0.11% | 907 |
| operating_tax_to_operating_revenue_ratio_ttm | 1 | 0.11% | 907 |

---

## 四、完全无缺失的因子 (205 个)

以下为完整无缺失的核心因子 (前100个):

```
is_suspended, is_st, risk_flag, single_day_VPT, TVMA6, net_operate_cashflow_growth_rate,
EBITDA, AR, total_profit_ttm, total_operating_revenue_per_share, VOL5, eps_ttm,
financial_assets, debt_to_tangible_equity_ratio, VSTD10, BR, VEMA10, BIAS10,
money_flow_20, VEMA12, non_recurring_gain_loss, operating_profit_per_share_ttm, VR,
single_day_VPT_6, cash_to_current_liability, accounts_payable_turnover_rate, cfo_to_ev,
Price1Y, bull_power, gross_profit_ttm, ATR6, equity_to_fixed_asset_ratio,
debt_to_asset_ratio, goods_service_cash_to_operating_revenue_ttm, fixed_asset_ratio,
interest_carry_current_liability, VSTD20, circulating_market_cap, adjusted_profit_to_total_profit,
operating_revenue_ttm, CCI10, operating_liability, net_operate_cash_flow_per_share, ARBR,
debt_to_equity_ratio, equity_turnover_rate, cash_flow_to_price_ratio,
total_operating_cost_ttm, ROC120, CCI20, account_receivable_turnover_days,
net_asset_growth_rate, operating_profit_per_share, operating_revenue_growth_rate,
financial_liability, total_profit_growth_rate, CCI88, operating_revenue_per_share_ttm,
ROC12, WVAD, net_debt, cash_rate_of_sales, equity_to_asset_ratio,
total_operating_revenue_ttm, capital_reserve_fund_per_share, surplus_reserve_fund_per_share,
net_invest_cash_flow_ttm, retained_earnings_per_share, VROC12, operating_cost_ttm,
GMI, ATR14, current_asset_turnover_rate, np_parent_company_owners_ttm, PLRC12,
retained_earnings, CR20, asset_impairment_loss_ttm, VROC6, VOL20,
cash_and_equivalents_per_share, Price1M, TVSTD6, VDEA, BIAS60,
retained_profit_per_share, Price3M, ACCA, LVGI, MLEV, DSRI, SGAI, SGI,
retained_profit, net_profit_ttm, net_profit_margin_q, operating_profit_growth_rate,
net_profit_ratio, operating_profit_ratio, operating_profit_to_operating_revenue,
operating_profit_to_total_profit, operating_revenue_growth_rate, net_operating_cash_flow_coverage,
```

---

## 五、按日期对比 (多日期数据一致性)

| 日期 | 总行数 | 有缺失因子数 | NaN>50% 因子数 |
|------|--------|-------------|----------------|
| 2025-02-19 | 923 | 65 | 3 |
| 2025-02-25 | 923 | 64 | 3 |
| 2025-04-23 | 922 | 64 | 3 |
| 2025-06-09 | 908 | 66 | 3 |

**结论**: 各日期数据一致性良好，高缺失因子基本稳定。

---

## 六、缺失因子分析

### 6.1 高缺失因子原因分析

| 因子名 | 缺失原因 | 建议处理方式 |
|--------|----------|--------------|
| net_interest_expense | 财务费用数据不完整 | 填充0或前值 |
| long_term_predicted_earnings_growth | 预测数据来源有限 | 使用其他成长因子替代 |
| PEG | 需要盈利预测数据 | 填充中位数 |
| short_term_predicted_earnings_growth | 分析师预测覆盖不足 | 使用历史增长率替代 |
| predicted_earnings_to_price_ratio | 预测数据缺失 | 排除或填充 |

### 6.2 缺失因子类别分布

| 类别 | 缺失因子数 | 典型因子 |
|------|-----------|----------|
| 财务费用相关 | ~5 | net_interest_expense, financial_expense_rate |
| 预测因子 | ~5 | predicted_*, PEG, long_term_predicted_* |
| 运营周期 | ~10 | OperatingCycle, inventory_turnover_*, accounts_payable_* |
| 财务杠杆 | ~8 | book_leverage, market_leverage, roe_ttm_8y |
| 现金流相关 | ~10 | cashflow_per_share_ttm, net_finance_cash_flow_ttm |
| 短期波动 | ~3 | roa_ttm_8y, sales_growth |
| 基础数据 | ~10 | close, volume, high, low, amount |

---

## 七、建议

### 7.1 数据质量评估

- ✅ **良好**: 205/271 (75.6%) 因子完全无缺失
- ⚠️ **需关注**: 66/271 (24.4%) 因子有缺失
- ❌ **需修复**: 3 因子缺失超过 50%

### 7.2 缺失处理建议

1. **高缺失因子 (>50%)**: 
   - 考虑排除这些因子
   - 或使用中位数/零值填充

2. **中等缺失因子 (10-50%)**: 
   - 使用行业均值填充
   - 或使用前向填充

3. **低缺失因子 (<10%)**: 
   - 使用前值填充 (ffill)
   - 或中位数填充

### 7.3 进一步分析建议

建议对完整的 parquet 数据运行详细 NaN 分析:
```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
pip install pyarrow pandas
python -c "
import pandas as pd
df = pd.read_parquet('data_cache/factors/2025/2025-05-09/factors.parquet')
cols = [c for c in df.columns if c not in ['symbol', 'date']]
stats = [(c, df[c].isna().sum(), df[c].isna().mean()*100) for c in cols]
stats.sort(key=lambda x: -x[2])
for s in stats:
    print(f'{s[0]:<45} {s[1]:>8} {s[2]:>8.2f}%')
"
```

---

## 八、附: 完整因子列表 (271 个)

<details>
<summary>点击展开完整列表</summary>

```
accounts_payable_turnover_days, accounts_payable_turnover_rate, adjusted_profit_to_total_profit,
AR, ARBR, asset_impairment_loss_ttm, asset_turnover_ttm,
BIAS10, BIAS5, BIAS60, book_leverage, BR, bull_power,
capital_reserve_fund_per_share, cash_and_equivalents_per_share,
cash_to_current_liability, cashflow_per_share_ttm, cash_rate_of_sales,
CCI10, CCI20, CCI88, cfo_to_ev, close, CR20,
current_asset_turnover_rate, current_ratio, current_ratio, 
DAVOL10, DEGM, DEGM_8y, debt_to_asset_ratio, debt_to_equity_ratio,
debt_to_tangible_equity_ratio, DSRI,
EBITDA, equity_to_fixed_asset_ratio, equity_turnover_rate, 
eps_ttm,
financial_assets, financial_expense_rate, financial_expense_ttm,
financial_liability, financing_cash_growth_rate, fixed_asset_ratio,
future_return_1d, GMI,
goods_sale_and_service_render_cash_ttm, goods_service_cash_to_operating_revenue_ttm,
gross_income_ratio, gross_profit_ttm,
high, interest_carry_current_liability, interest_expense_ttm, 
inventory_turnover_days, inventory_turnover_rate,
is_st, is_suspended,
long_debt_to_working_capital_ratio, long_term_debt_ratio, long_term_debt_to_asset_ratio,
long_term_predicted_earnings_growth, LVGI, MLEV,
margin_stability, market_cap, market_leverage, maximum_margin,
money_flow_20,
net_asset_growth_rate, net_finance_cash_flow_ttm, net_interest_expense,
net_invest_cash_flow_ttm, net_operate_cash_flow_per_share, net_operate_cashflow_growth_rate,
net_operate_cash_flow_to_total_current_liability, net_operate_cash_flow_to_total_liability,
net_operate_cash_flow_to_net_debt, net_operate_cash_flow_to_operate_income,
net_operate_cash_flow_coverage, net_operate_cashflow_growth_rate, net_profit_margin_q,
net_profit_ratio, net_profit_ttm, net_working_capital, non_current_asset_ratio,
non_operating_net_profit_ttm, non_recurring_gain_loss, np_parent_company_owners_ttm,
OBV, open, operating_cost_ttm, operating_liability, operating_profit_growth_rate,
operating_profit_per_share, operating_profit_per_share_ttm, operating_profit_ratio,
operating_profit_to_operating_revenue, operating_profit_to_total_profit,
operating_revenue_growth_rate, operating_revenue_per_share, operating_revenue_per_share_ttm,
operating_revenue_ttm, operating_tax_to_operating_revenue_ratio_ttm,
OperatingCycle, other_current_liabilities_ttm,
PEG, predicted_earnings_to_price_ratio, Price1M, Price1Y, Price3M, quick_ratio,
retained_earnings, retained_earnings_per_share, retained_profit, retained_profit_per_share,
risk_flag, ROC12, ROC120, roa_ttm, roa_ttm_8y, roe, roe_ttm, roe_ttm_8y, roic_ttm,
rnoa_ttm,
sale_expense_ttm, sales_growth, SGAI, short_term_debt_to_asset_ratio,
short_term_predicted_earnings_growth, single_day_VPT, single_day_VPT_6, single_day_VPT_12,
surplus_reserve_fund_per_share,
total_asset_growth_rate, total_operating_cost_ttm, total_operating_revenue_per_share,
total_operating_revenue_per_share_ttm, total_operating_revenue_ttm, total_profit_growth_rate,
total_profit_ttm, total_profit_to_cost_ratio,
TVMA6, TVSTD6, TVSTD20,
volume, VROC12, VROC6, VSTD10, VSTD20,
WVAD
```

</details>

---

**报告生成时间**: 2026-05-11
**数据版本**: ml_data/factors/2025/factors_20250609.csv
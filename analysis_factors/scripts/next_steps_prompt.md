# 下一步：补齐剩余因子

## 问题 1：40 个财务因子 NaN（需走 FactorRegistry 单独路径）

### 背景
我方 `data_cache/market_data/daily/` 和 `data_cache/market_data/quarterly/` 下已有完整的财务数据：
- `financial_income/` — 利润表（25 列）
- `financial_balance/` — 资产负债表（22 列）
- `financial_cashflow/` — 现金流量表（10 列）

但这些因子在当前 parquet 中全是 NaN，因为 `_compute_batch_factors`（OHLCV 路径）无法访问财务数据，它们需要走 FactorRegistry 的 individual 路径。

### 需要实现的因子列表（40 个）

**现金流类（14 个）：**
`cash_earnings_to_price_ratio`, `cash_rate_of_sales`, `cashflow_per_share_ttm`, `cfo_to_ev`, `financing_cash_growth_rate`, `goods_sale_and_service_render_cash_ttm`, `goods_service_cash_to_operating_revenue_ttm`, `net_finance_cash_flow_ttm`, `net_invest_cash_flow_ttm`, `net_operate_cash_flow_per_share`, `net_operate_cash_flow_to_asset`, `net_operate_cash_flow_to_net_debt`, `net_operate_cash_flow_to_total_current_liability`, `net_operate_cash_flow_to_total_liability`, `net_operate_cash_flow_ttm`, `net_operate_cashflow_growth_rate`, `net_operating_cash_flow_coverage`

**资产负债表类（8 个）：**
`interest_carry_current_liability`, `interest_free_current_liability`, `operating_liability`, `super_quick_ratio`, `total_operating_cost_ttm`, `asset_turnover_ttm`, `accounts_payable_turnover_days`, `accounts_payable_turnover_rate`

**预测数据类（4 个）：**
`predicted_earnings_to_price_ratio`, `short_term_predicted_earnings_growth`, `long_term_predicted_earnings_growth`, `sales_growth`

**其他（5 个）：**
`price_no_fq`, `relative_strength`, `roa_ttm_8y`, `roe_ttm_8y`, `operating_tax_to_operating_revenue_ratio_ttm`, `net_profit_to_total_operate_revenue_ttm`

### 实现方案

```python
# 在 analysis_factors/scripts/ 下创建脚本，为每个日期：
# 1. 初始化数据源 DataSourceContext，使用真实财务数据源
# 2. 使用 FactorRegistry.compute_factors_batch() 批量计算 financial 类别因子
# 3. 合并到现有 parquet

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry

# 初始化带有财务数据的数据源
init_data_source("data_cache/market_data")

# 列出需要计算的因子
financial_factors = [...]  # 上面 40 个

# 逐个日期计算
for date_str in april_dates:
    syms = get_symbols_for_date(date_str)
    results = FactorRegistry.compute_factors_batch(financial_factors, syms, end_date=date_str)
    # 合并到 parquet
    ...
```

关键：确保 `get_financial(table="income"/"balance"/"cashflow", period="quarterly")` 能从数据源正确返回数据。先在单个 symbol 上测试再批量跑。

---

## 问题 2：CCI/PLRC/Aroon 因子过慢（需向量化重写）

### 症状
当前实现使用 `.apply()` 导致 900 个 symbol × 400 天时：
- CCI（4 个窗口）：1036 秒
- PLRC（3 个窗口）：303 秒
- Aroon（1 个窗口）：49 秒

### 根因
`.rolling(w).apply(func, raw=False)` 在 Python 层面逐窗口调用，对 900×400=360K 行不可接受。

### 解决方案：向量化重写

**CCI 向量化：**
```python
# 当前（慢）:
for w in [10, 15, 20, 88]:
    mad_tp = tp_grp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).apply(
        lambda y: np.abs(y - y.mean()).mean(), raw=False))

# 向量化（快）:
tp = (high + low + close) / 3
tp_grp = tp.groupby(symbol)
for w in [10, 15, 20, 88]:
    sma_tp = tp_grp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
    # MAD = mean(|x - mean(x)|) 可以用展开公式
    # 但更简单: 用 rolling 的 mean 和 mean_abs 组合
    # 先用 rolling sum + shift 展开
    # 或者用 numba 加速
    pass
```

**PLRC 向量化：**
可以用 rolling 的协方差公式：`slope = Cov(x,y)/Var(x)`，其中 `x = np.arange(w)`，`y = close`。

```python
# 向量化 PLRC:
for w in [6, 12, 24]:
    x_vals = np.arange(w)
    x_mean = x_vals.mean()
    x_var = ((x_vals - x_mean) ** 2).sum()
    # rolling sum of (x - x_mean) * (y - y_mean) / x_var
    y_mean = close.rolling(w).mean()
    cov = (close * x_vals).rolling(w).sum() - w * y_mean * x_mean
    slope = cov / x_var
    result[name] = slope / close * 100
```

**Aroon 向量化：**
```python
# Aroon 用 rolling 的 argmax/argmin:
for w in [25]:
    # 用 rolling 窗口的 idxmax
    high_rolling = high.rolling(w)
    # 滚动计算最高价位置
    # aroon_up = (w - days_since_high) / w * 100
```

---

## 执行顺序

1. 先解决 CCI 向量化（最简单，收益大）
2. 再解决 PLRC 向量化（中等难度）
3. 再解决 Aroon 向量化
4. 最后处理财务因子（最复杂，需验证数据源）

## 验证方式

每完成一个阶段，运行：
```bash
python3 analysis_factors/scripts/final_augment.py
python3 compare_factors.py --dates 2026-04-29 --output compare_verify.csv
```
检查该日期的 matched 数和关键因子的 corr。

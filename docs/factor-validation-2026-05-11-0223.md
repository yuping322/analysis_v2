# 因子随机抽样验证报告

**生成时间**: 2026-05-11-0223
**测试标的**: 000001.XSHE
**测试日期**: 2024-01-15, 2024-02-15, 2024-03-15
**随机种子**: 42
**总因子数**: 593
**抽样数量**: 36

---

## 1. 抽样计划

| 类别 | 抽样数 |
|------|--------|
| analyst | 1 |
| barra | 1 |
| base | 1 |
| candlestick | 1 |
| custom | 1 |
| events | 1 |
| financials | 2 |
| intraday | 1 |
| intraday_autocorr | 1 |
| intraday_distribution | 1 |
| intraday_pattern | 1 |
| intraday_price_volume | 1 |
| intraday_volatility | 1 |
| macro | 1 |
| momentum | 2 |
| money_flow | 1 |
| news_sentiment_factor | 1 |
| northbound | 1 |
| price_position | 1 |
| qlib_alpha | 3 |
| return_derived | 1 |
| risk | 1 |
| sentiment | 1 |
| style_quality | 1 |
| style_value | 1 |
| technical | 2 |
| trend_efficiency | 1 |
| volatility_extended | 1 |
| volume | 2 |
| volume_extended | 1 |


---

## 2. 执行环境

**工作树目录**: /tmp/wt-numerical-audit-20260511-0203
**FactorRegistry 导入**: 失败
**technical.ema_20 导入**: 失败
**barra.beta 导入**: 失败
**Python**: 系统默认 (pandas 2.3.3, numpy 2.2.6)

---

## 3. 验证结果统计

| 指标 | 数量 |
|------|------|
| 总测试数 | 108 |
| 通过 (pass) | 0 |
| 警告 (warning) | 0 |
| 错误 (error) | 0 |
| 崩溃 (crash) | 108 |
| 跳过 (skip) | 0 |

**优先级分布**:
- P0 (崩溃/未捕获异常): 108
- P1 (数值错误/类型错误): 0
- P2 (边界条件/高NaN/时间不对齐): 0

**通过率**: 0.0% (基于非跳过测试)

---

## 4. 发现的问题

### P0 - [style_quality] OperatingCycle

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [style_quality] OperatingCycle

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [style_quality] OperatingCycle

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_013

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_013

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_013

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_058

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_058

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha101_058

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha191_040

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha191_040

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [qlib_alpha] alpha191_040

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [analyst] analyst_consensus_strength

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [analyst] analyst_consensus_strength

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [analyst] analyst_consensus_strength

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [barra] beta

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [barra] beta

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [barra] beta

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] bias_24

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] bias_24

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] bias_24

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [style_value] circulating_market_cap

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [style_value] circulating_market_cap

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [style_value] circulating_market_cap

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_pattern] closing_return

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_pattern] closing_return

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_pattern] closing_return

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [events] dividend_yield_trailing

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [events] dividend_yield_trailing

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [events] dividend_yield_trailing

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [trend_efficiency] efficiency_ratio_20

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [trend_efficiency] efficiency_ratio_20

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [trend_efficiency] efficiency_ratio_20

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] ema_20

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] ema_20

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [technical] ema_20

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [custom] factor_momentum

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [custom] factor_momentum

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [custom] factor_momentum

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [money_flow] force_index

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [money_flow] force_index

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [money_flow] force_index

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] long_term_predicted_earnings_growth

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] long_term_predicted_earnings_growth

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] long_term_predicted_earnings_growth

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [base] ma_5

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [base] ma_5

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [base] ma_5

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] net_invest_cash_flow_ttm

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] net_invest_cash_flow_ttm

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [financials] net_invest_cash_flow_ttm

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [news_sentiment_factor] news_sentiment_raw

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [news_sentiment_factor] news_sentiment_raw

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [news_sentiment_factor] news_sentiment_raw

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [northbound] north_net_inflow

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [northbound] north_net_inflow

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [northbound] north_net_inflow

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volatility_extended] parkinson_vol_20

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volatility_extended] parkinson_vol_20

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volatility_extended] parkinson_vol_20

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [price_position] percentile_60

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [price_position] percentile_60

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [price_position] percentile_60

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [return_derived] price_momentum_strength

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [return_derived] price_momentum_strength

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [return_derived] price_momentum_strength

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] rank_1m

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] rank_1m

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] rank_1m

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_volatility] realized_variance

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_volatility] realized_variance

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_volatility] realized_variance

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday] realized_volatility

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday] realized_volatility

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday] realized_volatility

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [risk] sharpe_ratio_20

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [risk] sharpe_ratio_20

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [risk] sharpe_ratio_20

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [macro] shibor_beta

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [macro] shibor_beta

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [macro] shibor_beta

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_distribution] tail_ratio

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_distribution] tail_ratio

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_distribution] tail_ratio

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [candlestick] upper_shadow_ratio

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [candlestick] upper_shadow_ratio

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [candlestick] upper_shadow_ratio

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [sentiment] vdiff

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [sentiment] vdiff

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [sentiment] vdiff

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vol_20

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vol_20

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vol_20

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_autocorr] volatility_clustering

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_autocorr] volatility_clustering

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_autocorr] volatility_clustering

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] volume_1m

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] volume_1m

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [momentum] volume_1m

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_price_volume] volume_kurtosis

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_price_volume] volume_kurtosis

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [intraday_price_volume] volume_kurtosis

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume_extended] volume_ma_ratio

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume_extended] volume_ma_ratio

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume_extended] volume_ma_ratio

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vosc

- **状态**: crash
- **测试日期**: 2024-01-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vosc

- **状态**: crash
- **测试日期**: 2024-02-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

### P0 - [volume] vosc

- **状态**: crash
- **测试日期**: 2024-03-15
- **原因**: No module named 'analysis_v2'

```
Traceback (most recent call last):
  File "/tmp/factor_validation2.py", line 91, in compute_factor
    mod = __import__(mod_name, fromlist=[name])
ModuleNotFoundError: No module named 'analysis_v2'

```

---

---

## 5. 详细验证结果

| 因子 | 类别 | 状态 | 原因 | 严重度 |
|------|------|------|------|--------|
| alpha101_058 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha101_058 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha101_058 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha101_013 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha101_013 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha101_013 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha191_040 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha191_040 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| alpha191_040 | qlib_alpha | crash | No module named 'analysis_v2' | P0 |
| net_invest_cash_flow_ttm | financials | crash | No module named 'analysis_v2' | P0 |
| net_invest_cash_flow_ttm | financials | crash | No module named 'analysis_v2' | P0 |
| net_invest_cash_flow_ttm | financials | crash | No module named 'analysis_v2' | P0 |
| long_term_predicted_earnings_growth | financials | crash | No module named 'analysis_v2' | P0 |
| long_term_predicted_earnings_growth | financials | crash | No module named 'analysis_v2' | P0 |
| long_term_predicted_earnings_growth | financials | crash | No module named 'analysis_v2' | P0 |
| ema_20 | technical | crash | No module named 'analysis_v2' | P0 |
| ema_20 | technical | crash | No module named 'analysis_v2' | P0 |
| ema_20 | technical | crash | No module named 'analysis_v2' | P0 |
| bias_24 | technical | crash | No module named 'analysis_v2' | P0 |
| bias_24 | technical | crash | No module named 'analysis_v2' | P0 |
| bias_24 | technical | crash | No module named 'analysis_v2' | P0 |
| rank_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| rank_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| rank_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| volume_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| volume_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| volume_1m | momentum | crash | No module named 'analysis_v2' | P0 |
| vosc | volume | crash | No module named 'analysis_v2' | P0 |
| vosc | volume | crash | No module named 'analysis_v2' | P0 |
| vosc | volume | crash | No module named 'analysis_v2' | P0 |
| vol_20 | volume | crash | No module named 'analysis_v2' | P0 |
| vol_20 | volume | crash | No module named 'analysis_v2' | P0 |
| vol_20 | volume | crash | No module named 'analysis_v2' | P0 |
| vdiff | sentiment | crash | No module named 'analysis_v2' | P0 |
| vdiff | sentiment | crash | No module named 'analysis_v2' | P0 |
| vdiff | sentiment | crash | No module named 'analysis_v2' | P0 |
| sharpe_ratio_20 | risk | crash | No module named 'analysis_v2' | P0 |
| sharpe_ratio_20 | risk | crash | No module named 'analysis_v2' | P0 |
| sharpe_ratio_20 | risk | crash | No module named 'analysis_v2' | P0 |
| beta | barra | crash | No module named 'analysis_v2' | P0 |
| beta | barra | crash | No module named 'analysis_v2' | P0 |
| beta | barra | crash | No module named 'analysis_v2' | P0 |
| realized_volatility | intraday | crash | No module named 'analysis_v2' | P0 |
| realized_volatility | intraday | crash | No module named 'analysis_v2' | P0 |
| realized_volatility | intraday | crash | No module named 'analysis_v2' | P0 |
| upper_shadow_ratio | candlestick | crash | No module named 'analysis_v2' | P0 |
| upper_shadow_ratio | candlestick | crash | No module named 'analysis_v2' | P0 |
| upper_shadow_ratio | candlestick | crash | No module named 'analysis_v2' | P0 |
| force_index | money_flow | crash | No module named 'analysis_v2' | P0 |
| force_index | money_flow | crash | No module named 'analysis_v2' | P0 |
| force_index | money_flow | crash | No module named 'analysis_v2' | P0 |
| north_net_inflow | northbound | crash | No module named 'analysis_v2' | P0 |
| north_net_inflow | northbound | crash | No module named 'analysis_v2' | P0 |
| north_net_inflow | northbound | crash | No module named 'analysis_v2' | P0 |
| factor_momentum | custom | crash | No module named 'analysis_v2' | P0 |
| factor_momentum | custom | crash | No module named 'analysis_v2' | P0 |
| factor_momentum | custom | crash | No module named 'analysis_v2' | P0 |
| OperatingCycle | style_quality | crash | No module named 'analysis_v2' | P0 |
| OperatingCycle | style_quality | crash | No module named 'analysis_v2' | P0 |
| OperatingCycle | style_quality | crash | No module named 'analysis_v2' | P0 |
| volume_kurtosis | intraday_price_volume | crash | No module named 'analysis_v2' | P0 |
| volume_kurtosis | intraday_price_volume | crash | No module named 'analysis_v2' | P0 |
| volume_kurtosis | intraday_price_volume | crash | No module named 'analysis_v2' | P0 |
| news_sentiment_raw | news_sentiment_factor | crash | No module named 'analysis_v2' | P0 |
| news_sentiment_raw | news_sentiment_factor | crash | No module named 'analysis_v2' | P0 |
| news_sentiment_raw | news_sentiment_factor | crash | No module named 'analysis_v2' | P0 |
| ma_5 | base | crash | No module named 'analysis_v2' | P0 |
| ma_5 | base | crash | No module named 'analysis_v2' | P0 |
| ma_5 | base | crash | No module named 'analysis_v2' | P0 |
| analyst_consensus_strength | analyst | crash | No module named 'analysis_v2' | P0 |
| analyst_consensus_strength | analyst | crash | No module named 'analysis_v2' | P0 |
| analyst_consensus_strength | analyst | crash | No module named 'analysis_v2' | P0 |
| volume_ma_ratio | volume_extended | crash | No module named 'analysis_v2' | P0 |
| volume_ma_ratio | volume_extended | crash | No module named 'analysis_v2' | P0 |
| volume_ma_ratio | volume_extended | crash | No module named 'analysis_v2' | P0 |
| realized_variance | intraday_volatility | crash | No module named 'analysis_v2' | P0 |
| realized_variance | intraday_volatility | crash | No module named 'analysis_v2' | P0 |
| realized_variance | intraday_volatility | crash | No module named 'analysis_v2' | P0 |
| price_momentum_strength | return_derived | crash | No module named 'analysis_v2' | P0 |
| price_momentum_strength | return_derived | crash | No module named 'analysis_v2' | P0 |
| price_momentum_strength | return_derived | crash | No module named 'analysis_v2' | P0 |
| closing_return | intraday_pattern | crash | No module named 'analysis_v2' | P0 |
| closing_return | intraday_pattern | crash | No module named 'analysis_v2' | P0 |
| closing_return | intraday_pattern | crash | No module named 'analysis_v2' | P0 |
| tail_ratio | intraday_distribution | crash | No module named 'analysis_v2' | P0 |
| tail_ratio | intraday_distribution | crash | No module named 'analysis_v2' | P0 |
| tail_ratio | intraday_distribution | crash | No module named 'analysis_v2' | P0 |
| volatility_clustering | intraday_autocorr | crash | No module named 'analysis_v2' | P0 |
| volatility_clustering | intraday_autocorr | crash | No module named 'analysis_v2' | P0 |
| volatility_clustering | intraday_autocorr | crash | No module named 'analysis_v2' | P0 |
| shibor_beta | macro | crash | No module named 'analysis_v2' | P0 |
| shibor_beta | macro | crash | No module named 'analysis_v2' | P0 |
| shibor_beta | macro | crash | No module named 'analysis_v2' | P0 |
| percentile_60 | price_position | crash | No module named 'analysis_v2' | P0 |
| percentile_60 | price_position | crash | No module named 'analysis_v2' | P0 |
| percentile_60 | price_position | crash | No module named 'analysis_v2' | P0 |
| efficiency_ratio_20 | trend_efficiency | crash | No module named 'analysis_v2' | P0 |
| efficiency_ratio_20 | trend_efficiency | crash | No module named 'analysis_v2' | P0 |
| efficiency_ratio_20 | trend_efficiency | crash | No module named 'analysis_v2' | P0 |
| dividend_yield_trailing | events | crash | No module named 'analysis_v2' | P0 |
| dividend_yield_trailing | events | crash | No module named 'analysis_v2' | P0 |
| dividend_yield_trailing | events | crash | No module named 'analysis_v2' | P0 |
| parkinson_vol_20 | volatility_extended | crash | No module named 'analysis_v2' | P0 |
| parkinson_vol_20 | volatility_extended | crash | No module named 'analysis_v2' | P0 |
| parkinson_vol_20 | volatility_extended | crash | No module named 'analysis_v2' | P0 |
| circulating_market_cap | style_value | crash | No module named 'analysis_v2' | P0 |
| circulating_market_cap | style_value | crash | No module named 'analysis_v2' | P0 |
| circulating_market_cap | style_value | crash | No module named 'analysis_v2' | P0 |


---

## 6. 覆盖率分析

总注册因子: **593**
本次抽样: **36** 个，覆盖率 **6.1%**

| 类别 | 注册数 | 抽样数 | 覆盖率 |
|------|--------|--------|--------|
| analyst | 2 | 1 | 50% |
| barra | 6 | 1 | 17% |
| base | 2 | 1 | 50% |
| candlestick | 6 | 1 | 17% |
| custom | 5 | 1 | 20% |
| events | 2 | 1 | 50% |
| financials | 64 | 2 | 3% |
| intraday | 2 | 1 | 50% |
| intraday_autocorr | 6 | 1 | 17% |
| intraday_distribution | 4 | 1 | 25% |
| intraday_pattern | 4 | 1 | 25% |
| intraday_price_volume | 6 | 1 | 17% |
| intraday_volatility | 6 | 1 | 17% |
| macro | 1 | 1 | 100% |
| momentum | 24 | 2 | 8% |
| money_flow | 6 | 1 | 17% |
| news_sentiment_factor | 2 | 1 | 50% |
| northbound | 4 | 1 | 25% |
| price_position | 6 | 1 | 17% |
| qlib_alpha | 292 | 3 | 1% |
| return_derived | 7 | 1 | 14% |
| risk | 12 | 1 | 8% |
| sentiment | 16 | 1 | 6% |
| style_quality | 3 | 1 | 33% |
| style_value | 11 | 1 | 9% |
| technical | 57 | 2 | 4% |
| trend_efficiency | 3 | 1 | 33% |
| volatility_extended | 9 | 1 | 11% |
| volume | 23 | 2 | 9% |
| volume_extended | 2 | 1 | 50% |


---

*报告由 Cowork 因子随机抽样验证任务自动生成*

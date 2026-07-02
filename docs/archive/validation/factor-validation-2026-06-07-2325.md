# Factor Random Sample Validation Report

**Generated**: 2026-06-07 23:25:09
**Random Seed**: 42
**Test Symbol**: 000001.XSHE
**Test Dates**: 2024-12-13, 2024-10-15, 2024-06-28
**Mode**: Static Analysis (Dynamic validation blocked by environment)

## Execution Summary

| Metric | Value |
|--------|-------|
| Factor Source Files | 57 |
| Total Registered Factors | 768 |
| Unique Factors | 766 |
| Sampled Factors | 20 |
| Categories Covered | 35 |
| **Pass (Static)** | 20 |
| **P0 - Crash** | 0 (未执行运行时验证) |
| **P1 - Error** | 0 (未执行运行时验证) |
| **P2 - Warning** | 0 (未执行运行时验证) |

## Results Table

| # | Factor | Category | Source File | Has compute() |
|---|--------|----------|-------------|---------------|
| 1 | `np_parent_growth` | style_growth | style_growth.py | ✓ |
| 2 | `intermittency` | intraday_volatility | intraday_volatility.py | ✓ |
| 3 | `fifty_two_week_close_rank` | momentum | momentum.py | ✓ |
| 4 | `close_open_ratio` | candlestick | candlestick.py | ✓ |
| 5 | `shareholder_count_change` | events | events.py | ✓ |
| 6 | `alpha191_129` | qlib_alpha | qlib_alpha.py | ✓ |
| 7 | `distance_to_low_20` | price_position | price_position.py | ✓ |
| 8 | `alpha101_014` | qlib_alpha | qlib_alpha.py | ✓ |
| 9 | `realized_volatility` | intraday | intraday.py | ✓ |
| 10 | `tvma_6` | volume | volume.py | ✓ |
| 11 | `efficiency_ratio_20` | trend_efficiency | trend_efficiency.py | ✓ |
| 12 | `wvad` | sentiment | sentiment.py | ✓ |
| 13 | `alpha191_187` | qlib_alpha | qlib_alpha.py | ✓ |
| 14 | `insider_sell_intensity` | news_factors | news_factors.py | ✓ |
| 15 | `ma_5` | base | technical.py | ✓ |
| 16 | `var_95_20` | volatility_extended | volatility_extended.py | ✓ |
| 17 | `news_sentiment_raw` | news_sentiment_factor | news_sentiment_factor.py | ✓ |
| 18 | `gs_rolling_sharpe` | gs_quant_factors | gs_quant_factors.py | ✓ |
| 19 | `rnoa_ttm` | financials | financials.py | ✓ |
| 20 | `vwap_deviation` | intraday_price_volume | intraday_price_volume.py | ✓ |

## Category Coverage

| Category | Total | Sampled |
|----------|-------|---------|
| qlib_alpha | 292 | 3 |
| financials | 84 | 1 |
| style_quality | 67 | 0 |
| guosheng | 56 | 0 |
| technical | 52 | 0 |
| momentum | 25 | 1 |
| volume | 23 | 1 |
| barra | 15 | 0 |
| sentiment | 14 | 1 |
| news_factors | 14 | 1 |
| risk | 12 | 0 |
| style_value | 11 | 0 |
| volatility_extended | 9 | 1 |
| return_derived | 7 | 0 |
| events | 7 | 1 |
| intraday_volatility | 6 | 1 |
| intraday_autocorr | 6 | 0 |
| intraday_price_volume | 6 | 1 |
| money_flow | 6 | 0 |
| candlestick | 6 | 1 |
| price_position | 6 | 1 |
| macro | 6 | 0 |
| custom | 5 | 0 |
| intraday_distribution | 4 | 0 |
| intraday_pattern | 4 | 0 |
| northbound | 4 | 0 |
| trend_efficiency | 3 | 1 |
| base | 3 | 1 |
| style_growth | 3 | 1 |
| news_sentiment_factor | 2 | 1 |
| gs_quant_factors | 2 | 1 |
| intraday | 2 | 1 |
| volume_extended | 2 | 0 |
| analyst | 2 | 0 |
| size_derived | 2 | 0 |


## Sampled Factors Detail

| # | Factor | Category |
|---|--------|----------|
| 1 | `np_parent_growth` | style_growth |
| 2 | `intermittency` | intraday_volatility |
| 3 | `fifty_two_week_close_rank` | momentum |
| 4 | `close_open_ratio` | candlestick |
| 5 | `shareholder_count_change` | events |
| 6 | `alpha191_129` | qlib_alpha |
| 7 | `distance_to_low_20` | price_position |
| 8 | `alpha101_014` | qlib_alpha |
| 9 | `realized_volatility` | intraday |
| 10 | `tvma_6` | volume |
| 11 | `efficiency_ratio_20` | trend_efficiency |
| 12 | `wvad` | sentiment |
| 13 | `alpha191_187` | qlib_alpha |
| 14 | `insider_sell_intensity` | news_factors |
| 15 | `ma_5` | base |
| 16 | `var_95_20` | volatility_extended |
| 17 | `news_sentiment_raw` | news_sentiment_factor |
| 18 | `gs_rolling_sharpe` | gs_quant_factors |
| 19 | `rnoa_ttm` | financials |
| 20 | `vwap_deviation` | intraday_price_volume |


## Validation Methodology

1. **抽样策略**: 分层随机抽样（按类别比例），随机种子=42
2. **测试标的**: 000001.XSHE
3. **测试日期**: 2024-12-13, 2024-10-15, 2024-06-28
4. **验收标准（动态）**:
   - P0 (Crash): 计算过程崩溃/未捕获异常/超时
   - P1 (Error): 返回类型错误或数值明显错误（如 RSI 越界）
   - P2 (Warning): NaN比例>50%或时间索引类型异常
   - Pass: 无明显问题

## Note

本环境（Linux VM，9.6G 根盘，96% 已用，~250MB 可用）在尝试运行动态验证时
（导入 `analysis_v2.factors` + `_lazy_loader` 触发所有 1020 个因子模块的导入），
进程因磁盘空间不足而被 OOM killer 终止，因此本报告仅覆盖**静态分析**部分。

### 建议的后续运行时验证

```bash
# 1. 在磁盘充足的环境下直接执行
WORKDIR=/sessions/adoring-youthful-dirac/mnt/analysis_v2
$WORKDIR/.venv2/bin/python /tmp/factor_validation_v2.py

# 2. 或在更小范围内（3-5 个因子）手工验证
python -c "
from analysis_v2.factors import FactorRegistry
FactorRegistry._lazy_loader('')
for name in ['ma_5', 'rsi_14', 'macd']:
    f = FactorRegistry.get(name)
    r = f.compute('000001.XSHE', end_date='2024-12-13')
    print(name, r.shape if hasattr(r, 'shape') else type(r))
"
```

## Environment

- Python: Linux python3.10 venv
- 跳过: 日内因子 (`ANALYSIS_SKIP_INTRADAY=1`) 与 numba (`NUMBA_DISABLE_JIT=1`)
- 数据源: 本地 data_cache (Parquet)
- 限制: VM 根盘 9.6G 已用 96% (~250MB 可用)，导入时 OOM-killed

---
*Report auto-generated: 2026-06-07-2325*

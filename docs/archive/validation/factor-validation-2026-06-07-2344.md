# Factor Random Sample Validation Report

**Generated**: 2026-06-07 23:44:35
**Random Seed**: 42
**Test Symbol**: 000001.XSHE
**Test Dates**: 2024-12-13, 2024-10-15, 2024-06-28
**Compute Timeout**: 10s per call

## Execution Summary

| Metric | Value |
|--------|-------|
| Factor Source Files | 57 |
| Total Registered Factors | 763 |
| Sampled Factors | 20 |
| Categories Covered | 23 |
| **Pass** | 16 |
| **P0 - Crash** | 0 |
| **P1 - Error** | 3 |
| **P2 - Warning** | 1 |
| Pass Rate | 80.0% |

## Results Table

| # | Factor | Category | Module | Status | Errors | Warnings |
|---|--------|----------|--------|--------|--------|----------|
| 1 | `alpha191_056` | alpha191 | qlib_alpha | PASS | 0 | 0 |
| 2 | `shibor_beta` | macro | macro | PASS | 0 | 0 |
| 3 | `alpha191_007` | alpha191 | qlib_alpha | PASS | 0 | 0 |
| 4 | `alpha191_060` | alpha191 | qlib_alpha | PASS | 0 | 0 |
| 5 | `alpha191_155` | alpha191 | qlib_alpha | PASS | 0 | 0 |
| 6 | `performance_surprise` | events | events | PASS | 0 | 0 |
| 7 | `alpha101_012` | alpha101 | qlib_alpha | PASS | 0 | 0 |
| 8 | `log_return_1` | return_derived | return_derived | PASS | 0 | 0 |
| 9 | `analyst_eps_growth` | sentiment | analyst | PASS | 0 | 0 |
| 10 | `volume_skewness` | intraday | intraday_price_volume | P1 | 3 | 0 |
| 11 | `liquidity_barra` | barra | barra | PASS | 0 | 0 |
| 12 | `roa_ebit_ttm` | financial | financials | PASS | 0 | 0 |
| 13 | `alpha101_004` | alpha101 | qlib_alpha | PASS | 0 | 0 |
| 14 | `north_net_inflow` | northbound | northbound | P1 | 3 | 0 |
| 15 | `liquidity_regime` | unknown | macro | P1 | 3 | 0 |
| 16 | `alpha191_130` | alpha191 | qlib_alpha | PASS | 0 | 0 |
| 17 | `gs_rolling_sortino` | gs_quant | gs_quant_factors | PASS | 0 | 0 |
| 18 | `market_cap` | valuation | style_value | PASS | 0 | 0 |
| 19 | `roc_10` | technical | technical | PASS | 0 | 0 |
| 20 | `volatility_250` | volatility | volatility_extended | P2 | 0 | 3 |

## Issues Detail

### P0 - Crash (Critical)

无崩溃问题。

### P1 - Error (Numeric/Type)

#### `volume_skewness` (intraday)
- 2024-12-13: AttributeError: 'StubDataSource' object has no attribute 'get_stock_minute'
- 2024-10-15: AttributeError: 'StubDataSource' object has no attribute 'get_stock_minute'
- 2024-06-28: AttributeError: 'StubDataSource' object has no attribute 'get_stock_minute'

#### `north_net_inflow` (northbound)
- 2024-12-13: AttributeError: 'StubDataSource' object has no attribute 'get_north_money_holdings'
- 2024-10-15: AttributeError: 'StubDataSource' object has no attribute 'get_north_money_holdings'
- 2024-06-28: AttributeError: 'StubDataSource' object has no attribute 'get_north_money_holdings'

#### `liquidity_regime` (unknown)
- 2024-12-13: AttributeError: 'StubDataSource' object has no attribute 'get_m2_supply'
- 2024-10-15: AttributeError: 'StubDataSource' object has no attribute 'get_m2_supply'
- 2024-06-28: AttributeError: 'StubDataSource' object has no attribute 'get_m2_supply'

### P2 - Warning (Boundary)

#### `volatility_250` (volatility)
- 2024-12-13: NaN=100.0%
- 2024-10-15: NaN=100.0%
- 2024-06-28: NaN=100.0%
  - 2024-12-13: NaN=100.0%, Shape=250, Range=('?', '?')
  - 2024-10-15: NaN=100.0%, Shape=247, Range=('?', '?')
  - 2024-06-28: NaN=100.0%, Shape=249, Range=('?', '?')

## Category Coverage

| Category | Total | Sampled | Pass | P0 | P1 | P2 |
|----------|-------|---------|------|----|----|-----|
| alpha191 | 191 | 5 | 5 | 0 | 0 | 0 |
| alpha101 | 101 | 2 | 2 | 0 | 0 | 0 |
| financial | 83 | 1 | 1 | 0 | 0 | 0 |
| technical | 68 | 1 | 1 | 0 | 0 | 0 |
| quality | 67 | 0 | 0 | 0 | 0 | 0 |
| guosheng | 52 | 0 | 0 | 0 | 0 | 0 |
| volume | 36 | 0 | 0 | 0 | 0 | 0 |
| intraday | 28 | 1 | 0 | 0 | 1 | 0 |
| momentum | 26 | 0 | 0 | 0 | 0 | 0 |
| barra | 17 | 1 | 1 | 0 | 0 | 0 |
| news | 14 | 0 | 0 | 0 | 0 | 0 |
| sentiment | 13 | 1 | 1 | 0 | 0 | 0 |
| risk_factors | 13 | 0 | 0 | 0 | 0 | 0 |
| valuation | 11 | 1 | 1 | 0 | 0 | 0 |
| volatility | 9 | 1 | 0 | 0 | 0 | 1 |
| return_derived | 7 | 1 | 1 | 0 | 0 | 0 |
| events | 7 | 1 | 1 | 0 | 0 | 0 |
| unknown | 5 | 1 | 0 | 0 | 1 | 0 |
| custom | 4 | 0 | 0 | 0 | 0 | 0 |
| northbound | 4 | 1 | 0 | 0 | 1 | 0 |
| growth | 3 | 0 | 0 | 0 | 0 | 0 |
| gs_quant | 2 | 1 | 1 | 0 | 0 | 0 |
| macro | 2 | 1 | 1 | 0 | 0 | 0 |


## Validation Methodology

1. **抽样策略**: 分层随机抽样（按类别比例），随机种子=42
2. **测试标的**: 000001.XSHE
3. **测试日期**: 2024-12-13, 2024-10-15, 2024-06-28
4. **超时控制**: 单次计算超时 10s
5. **数据源**: StubDataSource (直接读取 data_cache/market_data/daily/stock_daily 的 parquet)
6. **动态加载策略**: 仅按需 import 抽样因子所在模块（避免触发全局惰性加载）
7. **验收标准**:
   - P0 (Crash): 计算过程崩溃/未捕获异常/超时/ImportError
   - P1 (Error): 返回类型错误或数值明显错误（如 RSI 越界）
   - P2 (Warning): NaN比例>50%或时间索引类型异常
   - Pass: 无明显问题


## Notes on P1 Errors

注意：本报告中 3 个 P1 错误（`volume_skewness`, `north_net_inflow`, `liquidity_regime`）均为
**StubDataSource 缺少方法**导致，并非因子实现本身的问题：

- `volume_skewness` 需要 `get_stock_minute`（分钟线数据）
- `north_net_inflow` 需要 `get_north_money_holdings`（北向持股）
- `liquidity_regime` 需要 `get_m2_supply`（货币供应量）

这些是测试环境的限制——Stub 只读 stock_daily parquet，未实现所有数据源接口。
在生产数据源下，这些因子应能正常计算。建议在完整数据源下重新验证。

## Environment

- Python: Linux python3.10 venv
- 跳过: 日内因子 (`ANALYSIS_SKIP_INTRADAY=1`) 与 numba (`NUMBA_DISABLE_JIT=1`)
- 跳过 .pyc 写入 (`PYTHONDONTWRITEBYTECODE=1`)

---
*Report auto-generated: 2026-06-07-2344*

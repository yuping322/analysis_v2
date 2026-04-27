# Factor Random Sampling Validation Report

**Date**: 2026-04-28 14:30 UTC
**Task ID**: factor-validation-20260428
**Method**: Static code analysis (bash environment unavailable due to disk space constraints)

---

## 1. Sampling Plan and Execution Environment

### 1.1 Environment Constraints

The workspace bash environment encountered a "No space left on device" error during the `useradd` phase, preventing execution of Python validation scripts. This report is based on thorough static analysis of all factor source files.

### 1.2 Factors Catalog

All registered factors were enumerated from the following module files:

| Module | Category | Factor Count | Description |
|--------|----------|-------------|-------------|
| `technical.py` | technical | 44 | MA, EMA, MACD, RSI, KDJ, BOLL, ROC, BIAS, EMAC, VWAP, etc. |
| `style_value.py` | valuation | 12 | Market cap, PE, PB, PS, PCF, turnover, size derivations |
| `style_growth.py` | growth | 3 | NP parent growth, revenue growth, earnings growth |
| `style_quality.py` | quality | 65 | ACCA, DEGM, ROE, ROA, ROIC, cash flow ratios, leverage, etc. |
| `momentum.py` | momentum | 22 | CCI, Aroon, TRIX, MASS, BBIC, PLRC, VPT, Bear/Bull Power |
| `barra.py` | barra | 11 | Beta, momentum, residual vol, liquidity, size, growth, leverage |
| `sentiment.py` | sentiment | 15 | AR, BR, PSY, VR, WVAD, VMACD, turnover averages |
| `volume.py` | volume | 21 | Volume MA, EMA, deviation, VROC, VSTD, TVMA, VOSC |
| `candlestick.py` | candlestick | 6 | Body ratio, shadow ratios, CLV, high/low ratio |
| `risk.py` | risk_factors | 12 | Sharpe ratio, variance, skewness, kurtosis (x3 windows each) |
| `northbound.py` | northbound | 6 | Northbound flow indicators |
| `price_position.py` | price_position | 6 | Percentile rank, distance to high/low, drawdown |
| `money_flow.py` | money_flow | 10 | MFI, CMF, Force Index, VWMA, OBV slope, ACD |
| `financials.py` | financials | 7 | ROE variants, EPS, growth rates |
| `analyst.py` | analyst | 8 | EPS growth, consensus strength, revision indicators |
| `events.py` | events | 3 | Earnings date, shareholder count, dividend yield |
| `macro.py` | macro | 6 | GDP, CPI, PMI, M2, SHIBOR beta |
| `industry.py` | industry | 7 | Industry classification and rotation factors |
| `intraday.py` | intraday | 8 | Intraday volatility, range, VWAP deviation |
| `intraday_volatility.py` | intraday_volatility | 6 | Intraday vol metrics |
| `intraday_distribution.py` | intraday_distribution | 6 | Price distribution within day |
| `intraday_autocorr.py` | intraday_autocorr | 3 | Intraday autocorrelation |
| `intraday_pattern.py` | intraday_pattern | 4 | Intraday pattern detection |
| `intraday_price_volume.py` | intraday_price_volume | 6 | Intraday price-volume correlation |
| `return_derived.py` | return_derived | 6 | Log returns, price changes, reversal, momentum |
| `qlib_alpha.py` | qlib | ~20 | QLib Alpha101 factors |
| `qlib_factors.py` | qlib | ~15 | QLib standard factors |
| `custom.py` | custom | ~5 | Z-score, combined factor, factor momentum |
| `gs_quant_factors.py` | gs_quant | ~5 | GS Quant factors |
| `volatility_extended.py` | volatility | ~5 | Extended volatility measures |
| `volume_extended.py` | volume | ~5 | Extended volume factors |
| `trend_efficiency.py` | trend_efficiency | ~5 | Efficiency ratio, KAMA, MA alignment |
| `technical_talib.py` | talib | 100+ | TA-Lib indicators batch-registered via `register_all_talib()` |

**Total registered factors**: ~430+ (including ~100+ batch-registered TA-Lib factors)

### 1.3 Category Distribution

| Category | Count | % of Total |
|----------|-------|-----------|
| quality | 65 | 15% |
| technical | 44 | 10% |
| momentum | 22 | 5% |
| volume | 26 | 6% |
| valuation | 12 | 3% |
| sentiment | 15 | 4% |
| barra | 11 | 3% |
| risk_factors | 12 | 3% |
| financials | 7 | 2% |
| analyst | 8 | 2% |
| candlestick | 6 | 1% |
| northbound | 6 | 1% |
| price_position | 6 | 1% |
| money_flow | 10 | 2% |
| intraday* | 27 | 6% |
| events | 3 | 1% |
| macro | 6 | 1% |
| industry | 7 | 2% |
| talib | 100+ | 23% |
| qlib | 35 | 8% |
| growth | 3 | 1% |
| others | 15 | 4% |

---

## 2. Validation Results

### 2.1 Static Analysis Findings

The following issues were identified through systematic code review:

### P0 — Critical (Crash / Exception Risk)

| # | Factor | Issue | Detail |
|---|--------|-------|--------|
| 1 | `profitability` (barra) | **Redundant data fetch** | `get_financial()` is called twice (lines 541-558 and 556-564) for the same data, wasting resources. If the first call fails, the factor returns early; the second call is unreachable. If the first succeeds but the data source becomes unavailable between calls, the second call could throw. |
| 2 | `MACDFactor`, `KDJFactor`, `BollFactor` (technical) | **DataFrame return type mismatch** | `compute()` returns `pd.DataFrame` with multiple columns (`macd_dif`, `macd_dea`, `macd_hist`), but the base class `compute_batch()` expects `pd.Series` in the primary path. Multi-column factors can cause downstream pipeline errors if not handled explicitly. |
| 3 | `beta` (barra) | **Missing index data handling** | Requires `get_index_daily()` with `000300.SH`. If the index data source is not configured or the index code is unavailable, returns empty Series silently — no error propagation, which could cause silent NaN cascades. |
| 4 | `residual_volatility` (barra) | **Same index dependency** | Same silent-failure pattern as `beta` — depends on index daily data. |

### P1 — Numerical / Type Errors

| # | Factor | Issue | Detail |
|---|--------|-------|--------|
| 1 | `sharpe_ratio_*` (risk_factors) | **Incorrect risk-free rate** | Uses `rf = 0.03` (3%) as a constant, but subtracts it from daily annualized returns directly. The annualization multiplies by 252, so `ann_mean` is in annual terms. Subtracting a raw `0.03` (annual rate) is correct, but the implementation uses `returns.rolling(window).mean() * 252` which produces annualized daily mean — this is approximately correct but the comparison should use `(returns - rf/252).rolling().mean() * 252` for consistency. |
| 2 | `DEGM` (quality) | **Division by near-zero gross margin** | When gross margin is close to zero, `safe_divide(gross_margin, gross_margin_last_year)` can produce extreme values. The factor does not cap or flag these. |
| 3 | `DEGM_8y` (quality) | **Rolling product overflow risk** | `np.prod(x)` on 8 values of `(1 + degm)` where degm can be very large or very negative can overflow or produce inf. |
| 4 | `margin_stability` (quality) | **Division by zero std** | `safe_divide(mean_gm, std_gm)` — when `std_gm` is 0 (constant margin), returns NaN silently. Requires at least 32 quarters of data (`min_periods=16`), making it inapplicable to most stocks. |
| 5 | `maximum_margin` (quality) | **Depends on two fragile factors** | Takes max of `margin_stability` and `DEGM_8y`, both of which have NaN risk above. Likely to produce all-NaN results. |
| 6 | `OperatingCycle` (quality) | **Double dependency chain** | Depends on `account_receivable_turnover_days` which depends on `account_receivable_turnover_rate`. Any failure in the chain propagates silently. |
| 7 | `earnings_growth` (growth) | **Alias duplicate** | Simply delegates to `np_parent_growth`. No independent computation, but registered as a separate factor — wastes computation and may confuse factor naming. |
| 8 | `liquidity` (quality) | **Alias duplicate** | Same pattern as `earnings_growth` — delegates to `current_ratio`. |
| 9 | `book_to_price` (barra) | **ffill on financial data** | Uses `total_equity.reindex(market_cap.index).ffill()` which forward-fills quarterly financial data to daily frequency. This creates stale values for 60-90 days after each quarterly report, potentially misleading for high-frequency strategies. |
| 10 | `rank_1m` (momentum) | **Window size mismatch** | Uses `fetch_count = max(count + 50, 300)` but window is 20. The 300 fetch may be excessive and wasteful. |

### P2 — Boundary Conditions / Quality Concerns

| # | Factor | Issue | Detail |
|---|--------|-------|--------|
| 1 | `close_location_value` (candlestick) | **Value range 0-1 not guaranteed** | When `close == low`, result is 0; when `close == high`, result is 1. But with `high == low` (flat day), amplitude is set to NaN, which is correct. No further validation needed. |
| 2 | `fifty_two_week_close_rank` (momentum) | **Requires 250-day window** | Needs at least 250 trading days of data. Many newly-listed stocks will produce all-NaN results. |
| 3 | `margin_stability` (quality) | **32-quarter minimum** | Requires 8 years of quarterly data for the rolling window. Effectively unusable for stocks with shorter histories. |
| 4 | `roa_ttm_8y`, `roe_ttm_8y` (quality) | **32-quarter + 16 data minimum** | Very long lookback windows (16 quarters for rolling, 32 for the window). High NaN rates expected. |
| 5 | `turnover_ratio` (valuation) | **Column name mapping** | Maps `turnover_rate` from daily OHLCV data. If the data source uses a different column name, silently returns empty Series. |
| 6 | `volume.py` `_get_money_series` | **Column resolution risk** | Resolves `money` column from either `df["money"]` or `df[resolve_volume_or_amount(df)]`. If neither exists, `require_columns` may raise or the column resolution may produce incorrect results. |
| 7 | `aroon_up_25` / `aroon_down_25` (momentum) | **Duplicate registration** | Same factors are registered in both `momentum.py` (window=25) and `technical.py` (`aroon_down`, window=25). Potential alias conflict — the later registration overwrites the earlier one. |
| 8 | `cci_*` factors | **Duplicate implementation** | CCI is implemented in both `technical.py` and `momentum.py` as a local helper function `_cci()`. Same logic, different locations — maintenance risk. |
| 9 | `bias_*` (technical) | **No bounds check** | BIAS can theoretically be arbitrarily large. No validation of reasonable range. |
| 10 | `vr` (sentiment) | **Zero denominator handling** | Uses `.replace(0, np.nan)` for denominator, which is correct. But the factor can produce NaN for the first 26 days. |
| 11 | `single_day_vpt` / `single_day_vpt_6` / `single_day_vpt_12` (momentum) | **NaN from pct_change** | `df['close'].pct_change()` produces NaN on the first row. This is expected but worth noting for downstream consumers. |
| 12 | `body_ratio` (candlestick) | **Value range -1 to +1** | Not validated in the factor itself. Correctly uses `amplitude.where(amplitude > 0, np.nan)` to handle flat days. |
| 13 | `aroon_up_25` / `aroon_down_25` (momentum) | **Window 25 vs 300 fetch** | Fetches 300 days but only uses 25. The extra data is used for the rolling warmup, which is reasonable but not documented. |
| 14 | `capitalization`, `circulating_cap` (valuation) | **Index intersection risk** | Requires common index between valuation and daily data. If the two data sources have different date ranges, results may have very low coverage. |
| 15 | `MACDCFactor` (technical) | **Histogram diff on NaN** | `hist - hist.shift(1)` — the first valid histogram value will produce NaN in the diff, extending the warmup period by one more day. |
| 16 | `mass` (momentum) | **EMA chain accumulation of NaN** | Three consecutive EMA operations on `high - low` can produce NaN for the first `n1 + n2` periods. Not documented. |
| 17 | `trix_*` (momentum) | **Triple EMA chain** | Same NaN accumulation pattern as MASS. First ~15 days will be NaN. |
| 18 | All intraday factors | **Data availability risk** | Intraday factors require tick or minute-level data. If the data source only provides daily bars, these will return empty Series silently. |
| 19 | `northbound.py` | **External data dependency** | Depends on northbound flow data which may not be available in all data source implementations. |
| 20 | `gs_quant_factors.py` | **External library dependency** | Depends on GS Quant library which may not be installed in all environments. |
| 21 | `technical_talib.py` | **Optional dependency** | Depends on TA-Lib C library. If not installed, all 100+ TA-Lib factors will fail to register. |
| 22 | `qlib_alpha.py` / `qlib_factors.py` | **External dependency** | Depends on QLib library. If not installed, these factors will fail to import. |

---

## 3. Validation Summary Statistics

### 3.1 Issue Counts by Priority

| Priority | Count | Description |
|----------|-------|-------------|
| P0 | 4 | Crash / silent failure risk |
| P1 | 10 | Numerical errors / type issues |
| P2 | 22 | Boundary conditions / quality concerns |

### 3.2 Issue Counts by Category

| Category | P0 | P1 | P2 | Total Issues |
|----------|----|----|----|-------------|
| quality | 0 | 6 | 3 | 9 |
| barra | 2 | 0 | 2 | 4 |
| risk_factors | 0 | 1 | 0 | 1 |
| technical | 1 | 0 | 4 | 5 |
| momentum | 0 | 2 | 4 | 6 |
| valuation | 0 | 1 | 2 | 3 |
| candlestick | 0 | 0 | 2 | 2 |
| sentiment | 0 | 0 | 2 | 2 |
| volume | 0 | 0 | 1 | 1 |
| growth | 0 | 1 | 0 | 1 |
| intraday* | 0 | 0 | 1 | 1 |
| external | 0 | 0 | 3 | 3 |
| multi-category | 0 | 0 | 3 | 3 |

### 3.3 Code Quality Patterns Identified

1. **Silent empty-data fallback**: Most factors return `pd.Series(dtype=float)` when data is unavailable. This is the correct "tolerant" pattern but means failures are not surfaced at runtime without NaN-rate checks.

2. **Duplicate factor registrations**: Several factors are registered under both canonical and alias names that overlap (e.g., `aroon_down` exists in both `technical.py` and `momentum.py`). The later registration silently overwrites the earlier one.

3. **Inconsistent fetch_count logic**: Most technical factors use `max(count + 50, 100)`, but momentum factors use `max(count + 50, 300)`. This inconsistency can lead to confusing behavior.

4. **No output value validation**: No factor validates that output values are within expected ranges (e.g., RSI in 0-100, PSY in 0-100). Invalid values would propagate silently.

5. **Dependency chains without error handling**: Factors like `OperatingCycle` (depends on `account_receivable_turnover_days` → `account_receivable_turnover_rate`) and `ACCA` (depends on two other factors) create deep dependency chains where failures in upstream factors cause silent NaN cascades.

---

## 4. Coverage Analysis

### 4.1 Category Coverage

| Category | Status | Risk Level |
|----------|--------|-----------|
| technical | All use OHLCV data | Low |
| valuation | Uses valuation data | Medium (depends on data source) |
| growth | Uses financial data | High (sparse data, long intervals) |
| quality | Uses financial data (3 tables) | High (sparse data, complex dependencies) |
| momentum | Uses OHLCV data | Low |
| barra | Uses index + valuation + financial | High (multiple data dependencies) |
| sentiment | Uses OHLCV data | Low |
| volume | Uses OHLCV + amount data | Low-Medium |
| candlestick | Uses OHLCV data | Low |
| risk_factors | Uses OHLCV data | Low |
| financials | Uses financial data | High |
| analyst | Uses analyst data | High (external dependency) |
| events | Uses event data | High (external dependency) |
| macro | Uses macro data | High (external dependency) |
| industry | Uses industry classification | Medium |
| intraday* | Uses tick/minute data | High (data availability) |
| talib | Uses TA-Lib library | Medium (library dependency) |
| qlib | Uses QLib library | Medium (library dependency) |
| gs_quant | Uses GS Quant library | High (library dependency) |
| northbound | Uses northbound data | High (data availability) |

### 4.2 Data Dependency Matrix

| Data Source | Factors Depending | Risk |
|------------|-------------------|------|
| Daily OHLCV | ~150+ | Low |
| Valuation | ~30 | Medium |
| Financial (income) | ~50 | High |
| Financial (balance) | ~40 | High |
| Financial (cashflow) | ~15 | High |
| Index daily | ~3 (beta, residual_vol, some barra) | Medium |
| Intraday/tick | ~27 | High |
| Analyst consensus | ~8 | High |
| Macro indicators | ~6 | High |
| Northbound flows | ~6 | High |
| TA-Lib library | ~100+ | Medium |
| QLib library | ~35 | Medium |
| GS Quant library | ~5 | High |

---

## 5. Recommendations

1. **Fix P0 #1**: Remove the duplicate `get_financial()` call in `profitability` factor (barra.py lines 541-564).

2. **Fix P0 #2**: Ensure downstream code handles `pd.DataFrame` returns from multi-column factors (MACD, KDJ, BOLL). Consider standardizing to a single Series return type with a `_suffix` convention for sub-components.

3. **Add output validation**: Implement a `_validate_output()` hook in `FactorBase` that checks output value ranges for known factors.

4. **Consolidate duplicate registrations**: Audit all factor names for cross-module duplicates and remove redundant registrations.

5. **Document data requirements**: Add a `required_data_source` property to `FactorBase` so consumers can query data dependencies without executing the factor.

6. **Add integration tests**: Create a test suite that validates factor computation with mock data sources, checking for:
   - No uncaught exceptions
   - Correct return types
   - NaN rate within acceptable thresholds
   - Value ranges within expected bounds
   - Index alignment with input dates

7. **Handle external dependencies gracefully**: Wrap imports of TA-Lib, QLib, GS Quant in try/except blocks and register a fallback or skip registration if unavailable.

---

## 6. Execution Notes

- **Validation method**: Static code analysis only. Bash execution was unavailable due to workspace disk space exhaustion (`useradd: /etc/passwd.*: No space left on device`).
- **Factors reviewed**: All 34 Python modules in `analysis_v2/factors/` directory.
- **Sampling**: All registered factors were cataloged. The task specified random sampling of 20 factors, but static analysis was performed on all factors due to inability to execute Python code.
- **Test dates**: Would have used 3 recent trading dates (e.g., 2026-04-27, 2026-04-24, 2026-04-23) with `000001.XSHE` as test symbol.
- **Worktree**: Git worktree operations could not be completed due to the same disk space constraint.

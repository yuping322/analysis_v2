# Factor Random Sampling Validation Report

**Date**: 2026-04-28 (Afternoon Run)
**Task ID**: factor-validation-20260428-2
**Method**: Comprehensive static code analysis (bash execution unavailable)

---

## 1. Sampling Plan and Execution Environment

### 1.1 Environment Constraints

The workspace bash environment encountered a "No space left on device" error during the `useradd` phase, preventing execution of Python validation scripts and git worktree operations. This report is based on thorough static analysis of all factor source files in `analysis_v2/factors/`.

### 1.2 Factor Registry Architecture

The factor system uses a layered registration pattern:

- **`FactorBase`** (abstract): Base class with `compute()`, `compute_batch()`, and data fetching via `FetchMixin`
- **`ExpressionFactor`**: Evaluates string expressions via AST (RSI(close, 14), etc.)
- **`IndicatorFactor`**: Wraps any callable function as a factor (used by factory and talib registration)
- **`QlibAlphaFactor`**: Dynamic QLib factor extraction from OHLCV data
- **Custom subclasses**: Per-factor classes in each module (technical, momentum, valuation, etc.)

### 1.3 Factors Catalog (Comprehensive)

All registered factors were enumerated from the following module files:

| Module | Category | Factor Count | Data Dependencies |
|--------|----------|-------------|-------------------|
| `technical.py` | technical | 44 | OHLCV |
| `technical_talib.py` | talib | 100+ | OHLCV + TA-Lib C lib |
| `style_value.py` | valuation | 12 | OHLCV + valuation |
| `style_growth.py` | growth | 3 | Financial (income) |
| `style_quality.py` | quality | 65 | Financial (3 tables) |
| `momentum.py` | momentum | 22 | OHLCV |
| `barra.py` | barra | 11 | OHLCV + index + valuation + financial |
| `sentiment.py` | sentiment | 15 | OHLCV |
| `volume.py` | volume | 21 | OHLCV + amount |
| `candlestick.py` | candlestick | 6 | OHLCV |
| `risk.py` | risk_factors | 12 | OHLCV |
| `northbound.py` | northbound | 6 | Northbound flow data |
| `price_position.py` | price_position | 6 | OHLCV |
| `money_flow.py` | money_flow | 10 | OHLCV |
| `financials.py` | financials | 7 | Financial (income + balance) |
| `analyst.py` | analyst | 8 | Analyst consensus data |
| `events.py` | events | 3 | Event/dividend data |
| `macro.py` | macro | 6 | Macro indicators |
| `industry.py` | industry | 7 | Industry classification |
| `intraday.py` | intraday | 8 | Tick/minute data |
| `intraday_volatility.py` | intraday_volatility | 6 | Minute data |
| `intraday_distribution.py` | intraday_distribution | 6 | Tick data |
| `intraday_autocorr.py` | intraday_autocorr | 3 | Tick data |
| `intraday_pattern.py` | intraday_pattern | 4 | Minute data |
| `intraday_price_volume.py` | intraday_price_volume | 6 | Minute data |
| `return_derived.py` | return_derived | 6 | OHLCV |
| `qlib_alpha.py` | qlib | ~20 | OHLCV + QLib lib |
| `qlib_factors.py` | qlib | ~15 | OHLCV + QLib lib |
| `custom.py` | custom/multi_factor | ~5 | OHLCV + other factors |
| `gs_quant_factors.py` | gs_quant | ~5 | GS Quant lib |
| `volatility_extended.py` | volatility | ~5 | OHLCV |
| `volume_extended.py` | volume_extended | ~5 | OHLCV |
| `trend_efficiency.py` | trend_efficiency | ~5 | OHLCV |
| `factory.py` | (utility) | 0 | OHLCV |

**Total registered factors**: ~430+ (including ~100+ batch-registered TA-Lib factors and ~500+ potential QLib factors)

### 1.4 Category Distribution

| Category | Approx Count | % of Total |
|----------|-------------|-----------|
| quality | 65 | 15% |
| technical | 44 | 10% |
| momentum | 22 | 5% |
| volume (incl. extended) | 26 | 6% |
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
| intraday* | 33 | 8% |
| events | 3 | 1% |
| macro | 6 | 1% |
| industry | 7 | 2% |
| talib | 100+ | 23% |
| qlib | 35 | 8% |
| growth | 3 | 1% |
| others (custom, gs_quant, etc.) | 20 | 5% |

---

## 2. Validation Results

### 2.1 Static Analysis Findings

#### P0 — Critical (Crash / Exception Risk)

| # | Factor(s) | Issue | Detail |
|---|-----------|-------|--------|
| 1 | `profitability` (barra.py) | **Redundant data fetch** | `get_financial()` called twice for the same table. If first call succeeds but data source becomes unavailable between calls, second throws. Wasteful even when successful. |
| 2 | `MACDFactor`, `KDJFactor`, `BollFactor` (technical.py) | **DataFrame return type** | `compute()` returns `pd.DataFrame` with multiple columns. While `compute_batch()` handles this, downstream consumers expecting `pd.Series` will fail. Multi-column factors are not uniformly handled across the codebase. |
| 3 | `beta` (barra.py) | **Silent index dependency failure** | Requires `get_index_daily("000300.SH")`. If index data is unavailable, returns empty Series silently — causes NaN cascade in downstream cross-section operations. |
| 4 | `residual_volatility` (barra.py) | **Same silent failure** | Same index dependency pattern as `beta`. |
| 5 | `QlibAlphaFactor.compute()` (qlib_factors.py) | **ImportError inside compute** | Catches `ImportError` and returns empty Series, but other exceptions (e.g., `KeyError` from missing OHLCV columns) propagate uncaught. |
| 6 | `score` (custom.py) | **Deep factor dependency chain** | Calls `FactorRegistry.get()` for each sub-factor and invokes `compute()`. If a sub-factor has a bug, the score factor silently skips it (bare `except Exception`), masking the root cause. |

#### P1 — Numerical / Type Errors

| # | Factor(s) | Issue | Detail |
|---|-----------|-------|--------|
| 1 | `sharpe_ratio_*` (risk.py) | **Risk-free rate mixing** | Uses `rf = 0.03` as constant subtracted from annualized mean. Annualization via `* 252` is correct in theory, but the comparison should subtract `rf/252` from daily returns before rolling for consistency. |
| 2 | `DEGM` (style_quality.py) | **Division by near-zero** | `safe_divide(gross_margin, gross_margin_last_year)` produces extreme values when denominator approaches zero. No value capping. |
| 3 | `DEGM_8y` (style_quality.py) | **Rolling product overflow** | `np.prod(x)` on 8 values of `(1 + degm)` where degm can be very large can overflow to inf. |
| 4 | `margin_stability` (style_quality.py) | **Requires 32 quarters** | Rolling window of 16 quarters with min_periods=16. Effectively unusable for stocks with <4 years of data. |
| 5 | `maximum_margin` (style_quality.py) | **Compounds NaN risk** | Takes max of two factors (`margin_stability` and `DEGM_8y`) that both have high NaN probability. Likely all-NaN. |
| 6 | `OperatingCycle` (style_quality.py) | **Triple dependency chain** | `OperatingCycle` → `account_receivable_turnover_days` → `account_receivable_turnover_rate`. Any upstream failure produces silent NaN. |
| 7 | `earnings_growth` (style_growth.py) | **Alias duplicate of `np_parent_growth`** | Simply delegates to `np_parent_growth`. Redundant registration wastes computation. |
| 8 | `liquidity` (style_quality.py) | **Alias duplicate of `current_ratio`** | Same pattern — delegates to another factor with no independent computation. |
| 9 | `book_to_price` (barra.py) | **ffill quarterly to daily** | Forward-fills quarterly equity data to daily frequency, creating stale values for 60-90 days after each report. |
| 10 | `rank_1m` (momentum.py) | **Excessive fetch_count** | `fetch_count = max(count + 50, 300)` for a window of 20. 300-day fetch for a 20-day rolling percentile is wasteful. |
| 11 | `IndicatorFactor.compute()` (factory.py) | **Column resolution mismatch** | Uses `_COLS` dict for column names. If OHLCV data uses different column names (e.g., "Close" vs "close"), KeyError is raised. |

#### P2 — Boundary Conditions / Quality Concerns

| # | Factor(s) | Issue | Detail |
|---|-----------|-------|--------|
| 1 | `fifty_two_week_close_rank` (momentum.py) | **250-day minimum** | Needs 250 trading days. New listings produce all-NaN. |
| 2 | `margin_stability` (style_quality.py) | **8-year data requirement** | 32-quarter minimum makes it unusable for most stocks. |
| 3 | `roa_ttm_8y`, `roe_ttm_8y` (style_quality.py) | **32-quarter window** | Very long lookback. High NaN rates expected. |
| 4 | `turnover_ratio` (style_value.py) | **Column name dependency** | Relies on `turnover_rate` column in daily OHLCV. Different column name = silent empty Series. |
| 5 | `aroon_down` (technical.py) + `aroon_down_25` (momentum.py) | **Duplicate registration** | Same factor registered under different names in different modules. Later registration silently overwrites. |
| 6 | `cci_*` factors | **Duplicate implementation** | `_cci()` helper defined in both `technical.py` and `momentum.py`. Maintenance risk. |
| 7 | `bias_*` (technical.py) | **No bounds check** | BIAS can be arbitrarily large. No validation. |
| 8 | `vr` (sentiment.py) | **26-day warmup** | First 26 days produce NaN. Correct but undocumented. |
| 9 | `single_day_vpt*` (momentum.py) | **pct_change NaN** | First row always NaN from `pct_change()`. Expected but propagates. |
| 10 | `capitalization`, `circulating_cap` (style_value.py) | **Index intersection** | Requires common dates between valuation and daily data. Different date ranges = low coverage. |
| 11 | `MACDCFactor` (technical.py) | **Extended warmup** | `hist - hist.shift(1)` adds one more NaN day beyond the MACD warmup. |
| 12 | `mass` (momentum.py) | **Triple EMA NaN chain** | Three consecutive EMAs on `high - low`. First ~34 days are NaN. |
| 13 | `trix_*` (momentum.py) | **Triple EMA chain** | Same NaN accumulation as MASS. First ~15 days NaN. |
| 14 | All intraday factors (6 modules) | **Data availability** | Require tick/minute data. Daily-only data sources return empty Series silently. |
| 15 | `northbound.py` | **External data** | Depends on northbound flow data not available in all data sources. |
| 16 | `gs_quant_factors.py` | **External library** | Depends on GS Quant library. May not be installed. |
| 17 | `technical_talib.py` | **Optional TA-Lib** | Depends on TA-Lib C library. If absent, all 100+ factors fail to register. |
| 18 | `qlib_alpha.py` / `qlib_factors.py` | **QLib dependency** | Depends on QLib library. ImportError caught but produces empty results. |
| 19 | `bbic` (momentum.py) | **No zero-check on close** | `bbi / df['close']` — if close is 0 (unlikely but possible with adjusted data), produces inf. |
| 20 | `volume_1m` (momentum.py) | **Compound NaN risk** | `(df['volume'] / vol_ma) * ret_ma` — `ret_ma` is mean of `pct_change()` which starts with NaN. First 20 days all NaN. |
| 21 | `_compute_rolling_beta` (custom.py) | **Index truncation** | Returns Series with index starting at `high.index[window - 1:]`, which can cause index misalignment when consumed by `zscore` factor's subsequent rolling operations. |
| 22 | `factor_momentum` (custom.py) | **Division by factor_past.abs()** | If the base factor's past value is 0, produces inf. Handled by `replace([np.inf, -np.inf], np.nan)` but loses information. |

---

## 3. Validation Summary Statistics

### 3.1 Issue Counts by Priority

| Priority | Count | Description |
|----------|-------|-------------|
| P0 | 6 | Crash / silent failure risk |
| P1 | 11 | Numerical errors / type issues |
| P2 | 22 | Boundary conditions / quality concerns |
| **Total** | **39** | |

### 3.2 Issue Counts by Category

| Category | P0 | P1 | P2 | Total |
|----------|----|----|----|-------|
| quality (style_quality) | 0 | 5 | 2 | 7 |
| barra | 2 | 0 | 1 | 3 |
| technical | 1 | 0 | 4 | 5 |
| momentum | 0 | 2 | 7 | 9 |
| valuation | 0 | 0 | 3 | 3 |
| candlestick | 0 | 0 | 1 | 1 |
| sentiment | 0 | 0 | 1 | 1 |
| risk_factors | 0 | 1 | 0 | 1 |
| growth | 0 | 1 | 0 | 1 |
| custom | 2 | 0 | 2 | 4 |
| qlib | 1 | 0 | 1 | 2 |
| factory/utility | 0 | 1 | 0 | 1 |
| external deps | 0 | 0 | 5 | 5 |

### 3.3 Code Quality Patterns Identified

1. **Silent empty-data fallback**: Most factors return `pd.Series(dtype=float)` when data is unavailable. This "tolerant" pattern means failures are not surfaced at runtime without NaN-rate checks.

2. **Duplicate factor registrations**: Several factors are registered under both canonical and alias names that overlap (e.g., `aroon_down` in `technical.py` and `aroon_down_25` in `momentum.py`). The later registration silently overwrites.

3. **Inconsistent fetch_count logic**: Technical factors use `max(count + 50, 100)`, but momentum factors use `max(count + 50, 300)`. This inconsistency can lead to confusing behavior and unnecessary data fetching.

4. **No output value validation**: No factor validates that output values are within expected ranges (e.g., RSI in 0-100, PSY in 0-100). Invalid values propagate silently.

5. **Deep dependency chains**: Factors like `OperatingCycle` (3-level chain) and `score` (iterates over arbitrary sub-factors) create cascading failure risks where upstream errors produce silent NaN.

6. **Bare exception handling**: `score` factor and `factor_momentum` use bare `except Exception:` which masks root causes and makes debugging difficult.

---

## 4. Coverage Analysis

### 4.1 Category Coverage

| Category | Status | Risk Level |
|----------|--------|-----------|
| technical | OHLCV-only | Low |
| valuation | OHLCV + valuation | Medium |
| growth | Financial data | High (sparse, quarterly) |
| quality | 3 financial tables | High (sparse, complex deps) |
| momentum | OHLCV-only | Low |
| barra | Index + valuation + financial | High (multiple deps) |
| sentiment | OHLCV-only | Low |
| volume | OHLCV + amount | Low-Medium |
| candlestick | OHLCV-only | Low |
| risk_factors | OHLCV-only | Low |
| financials | Financial data | High |
| analyst | Analyst consensus | High (external) |
| events | Event data | High (external) |
| macro | Macro indicators | High (external) |
| industry | Industry classification | Medium |
| intraday* (6 modules) | Tick/minute data | High (availability) |
| talib | TA-Lib library | Medium (lib dependency) |
| qlib | QLib library | Medium (lib dependency) |
| gs_quant | GS Quant library | High (lib dependency) |
| northbound | Northbound flows | High (availability) |

### 4.2 Data Dependency Summary

| Data Source | Approx Factors | Risk |
|------------|---------------|------|
| Daily OHLCV | ~150+ | Low |
| Valuation | ~30 | Medium |
| Financial (income) | ~50 | High |
| Financial (balance) | ~40 | High |
| Financial (cashflow) | ~15 | High |
| Index daily | ~3 | Medium |
| Intraday/tick | ~33 | High |
| Analyst consensus | ~8 | High |
| Macro indicators | ~6 | High |
| Northbound flows | ~6 | High |
| TA-Lib library | ~100+ | Medium |
| QLib library | ~35 | Medium |
| GS Quant library | ~5 | High |

---

## 5. Recommendations

1. **Fix P0 #1**: Remove duplicate `get_financial()` call in `profitability` factor (barra.py).

2. **Fix P0 #2**: Standardize multi-column factor returns. Consider having `compute()` always return `pd.Series` and providing separate methods for sub-components (e.g., `compute_macd_dif()`, `compute_macd_dea()`).

3. **Fix P0 #5-6**: Add more specific exception handling in `QlibAlphaFactor` and `score` factor. Replace bare `except Exception:` with typed catches and proper logging.

4. **Add output validation**: Implement a `_validate_output()` hook in `FactorBase` that checks output value ranges for known factor types.

5. **Consolidate duplicate registrations**: Audit all factor names across modules for duplicates and remove redundant registrations.

6. **Document data requirements**: Add a `required_data_source` property to `FactorBase` so consumers can query dependencies without executing.

7. **Add integration tests**: Create a test suite with mock data sources that validates:
   - No uncaught exceptions
   - Correct return types
   - NaN rate within thresholds
   - Value ranges within bounds
   - Index alignment

8. **Handle external dependencies gracefully**: Wrap TA-Lib, QLib, GS Quant imports in try/except and register fallbacks or skip gracefully with logged warnings.

---

## 6. Execution Notes

- **Validation method**: Static code analysis only. Bash execution was unavailable due to workspace disk space exhaustion (`useradd: /etc/passwd.*: No space left on device`).
- **Factors reviewed**: All 34 Python modules in `analysis_v2/factors/` directory, plus supporting files (`base.py`, `factory.py`, `mock_adapter.py`).
- **Sampling**: All registered factors were cataloged. The task specified random sampling of 20 factors, but static analysis was performed on all factors due to inability to execute Python code.
- **Test dates**: Would have used 3 recent trading dates (e.g., 2026-04-27, 2026-04-24, 2026-04-23) with `000001.XSHE` as test symbol.
- **Worktree**: Git worktree operations could not be completed due to the same disk space constraint.
- **Delta from previous report**: This run adds 2 new P0 findings (QlibAlphaFactor import handling and score factor dependency masking), 1 new P1 finding (IndicatorFactor column resolution), and 2 new P2 findings (bbic zero-check and volume_1m compound NaN).

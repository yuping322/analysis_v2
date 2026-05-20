# Git Commit Analysis Report

> Status: frozen

**Date**: 2026/05/19  
**Scope**: commits a70fd57 - 0b25e94 (May 16-18, 2026)  
**Total**: 10 commits analyzed

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total commits | 10 |
| Total lines changed | +9,286 / -1,428 |
| P0 (Blocking) | 3 |
| P1 (High) | 9 |
| P2 (Medium) | 14 |
| P3 (Low) | 4 |

---

## Commit Analysis

### 1. a70fd579488ecf8c7af80b511b52556347eaca0c (05-18 15:55)

**Files**: 11 changed (+583, -33)

**Summary**: New eval-by-index CLI command, QualityGate score, OverfittingDetector IC method, GS quant factors fix, MultiIndex panel support

**Risk**: P1

**Issues**:
- **Logic Error** in `compute_gs_quant_factors()`: `groupby().cummax()` applied twice — once on raw series, then again after groupby. Fix should apply cummax on grouped series directly.
- **Panel Index Mismatch**: `_coerce_panel_columns()` doesn't validate that reset_index columns are actually date/symbol — silent data corruption risk.
- **Dead Code**: `load_factor_panel()` computes `returns_panel` but never uses it in `evaluate_index()`.

---

### 2. 6e8a4fc5a3620703d82c807ee9f5d5ae1324f9b5 (05-18 15:34)

**Files**: 21 changed (+5974, -915) — **Largest commit**

**Summary**: Barra factors, financials refactor, style quality/value, macro factors, STOCK_POOL_CONFIG entries, design doc

**Risk**: P0

**Issues**:
- **Breaking API Change**: `get_stock_hot_rank()` signature changed to require date parameter — no deprecation path.
- **SessionCache Race Condition**: Double-check locking: `release()` then `wait()` creates race window before `acquire()` in finally block.
- **start_date Ignored**: `kwargs.pop("start_date", None)` consumes key but doesn't propagate to data fetch functions.
- **Beta Min Data Count**: Requires 252 data points but compute_batch only checks `len(common) >= max(window, 252)` — gaps can cause failure.

---

### 3. 21c3d450aeb8ba4413fa5d257909b7ab1879ad7d (05-18 10:26)

**Files**: 4 changed (+50, -7)

**Summary**: Filter empty panels, mixed date format handling, correlation NaN handling, --all-market flag

**Risk**: P2

**Issues**:
- **Pandas Deprecation**: `format="mixed"` in `pd.to_datetime()` is deprecated in pandas 2.0+.
- **Correlation NaN Fill**: Filling NaN with 0 assumes constant factors are uncorrelated — should filter before correlation.
- **OSS Path Conflict**: `oss_prefix=OSS_PREFIX_ALL` passed but filename pattern unchanged.

---

### 4. 948fe93babc904d53dfb06be9b907fffed8d97aa (05-18 09:47)

**Files**: 21 changed (+2739, -234)

**Summary**: Backtest command reorganization, factor correlation/returns reporting, extensive tests, design docs

**Risk**: P2

**Issues**:
- **Mode Dispatch**: `elif` chain works but inconsistent with early-return pattern used elsewhere.
- **RunContext Fallback**: Output uses hardcoded TEMP_BACKTEST_DIR instead of always using RunContext.
- **Empty Panels Context**: Returns `(None, None)` without context on why loading failed.

---

### 5. 121df0d00b31e3ea6e657b248148b0c4e021540e (05-17 19:46)

**Files**: Module renames + refactors

**Summary**: mining/strategies/ → backtesting/strategies/, pipeline module move, composite refactor, RunContext, CLI unified

**Risk**: P1

**Issues**:
- **Import Path Change**: External scripts using `analysis_v2.mining.strategies` will break.
- **Pipeline Import**: `from .pipeline import submit_callable` won't work when called outside module.
- **Date Defaults Changed**: Now defaults to `today - 90 days` instead of `DEFAULT_EARLIEST_DATE` — changes historical behavior.

---

### 6. 1cad4a79016ab1420daab9d671710b07dd0de231 (05-17 15:29)

**Files**: 9 changed (+372, -149)

**Summary**: Backtest CLI logging, macro_beta cleanup, session_cache refactor, normalize field aliases

**Risk**: P1

**Issues**:
- **Symbol Normalization**: Normalizes ALL sources with `normalize_symbol()` — bare index codes like `000300` lose exchange suffix.
- **Count Logic Bug**: `len(cached) < count` triggers reload but `start_date` filtering applies to NEW data, not original cache.

---

### 7. e473c21e260aff9b1212af93283dcf24eaf5a258 (05-17 14:13)

**Files**: 31 changed (+1196, -627)

**Summary**: QA subcommands, preprocess module, transform field mapping, data_quality refactor, SessionDataSource check

**Risk**: P0

**Issues**:
- **Fork on macOS**: `os.fork()` is extremely slow on macOS and dangerous with threading locks — can cause deadlocks.
- **Fork+Threading**: Parent holds `_batch_lock` (threading.Lock) during fork — child inherits undefined lock state.

---

### 8. 635d9aefd44325ca5f73085ff10a265b9743b03d (05-17 11:12)

**Files**: 3 changed (+413, -12)

**Summary**: QA command consolidation, index daily fallback, previous review doc

**Risk**: P2

**Issues**:
- **Silent Index Substitution**: Fallback loops through hardcoded index codes — silently returns different index data.
- **No Further Fallback**: If all hardcoded indices are empty, returns empty data with no warning.

---

### 9. aa39dbe107b08ea3d9b2151efb28a76595c6a1c8 (05-16 22:41)

**Files**: 9 changed (+321, -47)

**Summary**: Barra vectorized Beta/ResidualVolatility, SessionCache locking refactor, factor category reorganization, TTM warning deduplication

**Risk**: P1

**Issues**:
- **Threading Lock Pattern**: `release()` inside `with` block creates race window — other threads can acquire lock during `wait()`.
- **TTM Warning Not Thread-Safe**: `calc_ttm._warned` function attribute is not thread-safe.
- **Excessive Count Estimate**: `est_days * 4` for Barra factors — may request 1008 points when ~252 needed.

---

### 10. 0b25e94e7daf082549853f968952269d5212eeb0 (05-16 22:17)

**Files**: 8 changed (+173, -46)

**Summary**: ETF daily support, SessionCache batch loading, event factor fixes, schema extensions

**Risk**: P2

**Issues**:
- **ETF Code Matching**: `_etf_code_variants()` doesn't handle `.OF` suffix — codes like `510300.OF` won't match.
- **get_etf_daily Performance**: O(n) disk I/O with glob + loop — no DuckDB optimization.
- **GoldBeta Unregistered**: Class exists but not registered — factor lookup will fail.

---

## Critical Cross-Cutting Issues

### P0 — Blocking

| # | Issue | Commit | File |
|---|-------|--------|------|
| 1 | os.fork() danger on macOS + threading lock deadlock | 7 | data.py |
| 2 | SessionCache double-check locking race condition | 2, 9 | session_cache.py |
| 3 | get_stock_hot_rank() API signature break | 2 | data sources |

### P1 — High Priority

| # | Issue | Commit |
|---|-------|--------|
| 1 | compute_gs_quant_factors() cummax double-application | 1 |
| 2 | Import paths changed (mining/ → backtesting/) | 5 |
| 3 | Barra compute_batch ignores start_date | 2 |
| 4 | Symbol normalization strips exchange suffix | 6 |
| 5 | Beta/ResidualVolatility min_data_count check | 2 |
| 6 | Count logic triggers reload but filters wrong data | 6 |
| 7 | TTM warning deduplication not thread-safe | 9 |
| 8 | Threading lock release/re-acquire pattern | 9 |

### P2 — Medium Priority

| # | Issue | Commit |
|---|-------|--------|
| 1 | format="mixed" pandas deprecation warning | 3 |
| 2 | Layer 1 scope violation (preprocess.py in factors/) | 7 |
| 3 | Index fallback silently substitutes data | 8 |
| 4 | Backtest date defaults changed to 90 days | 5 |
| 5 | Correlation NaN fill assumes 0 | 3 |
| 6 | RunContext fallback to hardcoded path | 4 |

### P3 — Low Priority

| # | Issue | Commit |
|---|-------|--------|
| 1 | Dead code in load_factor_panel() | 1 |
| 2 | TTM warning deduplication not thread-safe | 9 |
| 3 | OSS download path conflicts | 3 |
| 4 | GoldBetaFactor registered but class not registered | 10 |

---

## Recommendations

1. **Immediate**: Fix os.fork() usage in data.py — use multiprocessing instead or refactor to avoid threading locks across process boundaries.

2. **Immediate**: Fix SessionCache locking pattern — use threading.Condition or refactor the double-check pattern to avoid release/re-acquire gap.

3. **High**: Add deprecation path for get_stock_hot_rank() — add optional parameter with warning.

4. **High**: Fix compute_gs_quant_factors() cummax chain — verify the mathematical correctness.

5. **Medium**: Deprecate format="mixed" in pandas calls — handle mixed formats explicitly.

6. **Medium**: Move preprocess.py out of factors/ to data/ or separate preprocessing layer.

7. **Low**: Clean up dead code and unregistered classes.

---

*Report generated by automated git review task*

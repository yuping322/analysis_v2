# Edge Case Test Report: Batch Compute, Preprocessing & Pipeline Degeneracy

**Date:** 2026-04-27
**Run Type:** Scheduled automated task
**Test File:** `tests/test_edge_case_batch_preprocess_pipeline_20260427.py`

---

## 1. Selected Testing Angles

This round targets three completely untested modules identified as **zero-coverage** in `docs/test_quality_coverage_audit.md`:

### Angle A: Cross-section statistics with N=1 symbol (preprocess.py)

The preprocessing functions (`winsorize_cross_section`, `standardize_cross_section`, `neutralize_cross_section`) compute cross-sectional statistics per date. With only 1 symbol:
- Standard deviation = 0 → z-score = 0/0 → NaN or inf
- OLS regression is rank-deficient (1 observation, intercept + covariates)
- **Real scenario:** After filtering, only 1 stock remains (newly listed IPO, all others suspended)

### Angle B: Missing OHLCV columns in batch_compute.py

The `compute_*` functions assume specific columns exist (`high`, `low`, `close`, `volume`). Different data sources use different column names, and partial DataFrames are common.
- **Real scenario:** User provides a DataFrame from a different source with only `close` and `date` columns.

### Angle C: FactorPipeline with degenerate configurations (pipeline.py)

The `FactorPipeline.run()` method is the central orchestration point but has zero test coverage for:
- Empty factor list `[]`
- Empty symbol list `[]`
- Unknown factor names
- **Real scenario:** Config error, stock pool filter removes everything, typo in factor name.

---

## 2. Test Cases Summary

### Test 1: Cross-Section Degenerate (4 test methods)

| Test | What it tests | Expected behavior |
|------|--------------|-------------------|
| `test_winsorize_single_symbol_returns_original` | winsorize with 1 symbol, 1 extreme value | No crash, no inf values |
| `test_standardize_single_symbol_produces_nan_not_inf` | z-score with 1 symbol | NaN or finite, NOT inf |
| `test_standardize_all_same_values_produces_nan` | All symbols have same value → std=0 | NaN z-scores, not inf |
| `test_neutralize_with_one_symbol_per_date` | OLS with 1 observation | Graceful fallback, no inf |

### Test 2: Batch Compute Missing Columns (8 test methods)

| Test | What it tests | Expected behavior |
|------|--------------|-------------------|
| `test_compute_macd_missing_low_column_raises` | compute_macd without 'low' | KeyError |
| `test_compute_atr_missing_required_columns_raises` | compute_atr without 'high' | KeyError |
| `test_compute_boll_missing_close_raises` | compute_boll without 'close' | KeyError |
| `test_compute_kdj_missing_low_raises` | compute_kdj without 'low' | KeyError |
| `test_compute_obv_missing_volume_raises` | compute_obv without 'volume' | KeyError |
| `test_compute_vol_ratio_missing_volume_raises` | compute_vol_ratio without 'volume' | ValueError with message |
| `test_compute_all_technical_empty_df_returns_empty` | compute_all_technical on empty df | Empty DataFrame |
| `test_compute_all_technical_single_row_produces_all_nan` | 1 row, all rolling windows | All NaN or empty |

### Test 3: FactorPipeline Degenerate Config (4 test methods)

| Test | What it tests | Expected behavior |
|------|--------------|-------------------|
| `test_pipeline_empty_factors_returns_empty_dict` | factors=[] | Returns empty dict |
| `test_pipeline_empty_symbols_returns_empty_results` | symbols=[] | Empty DataFrames or error |
| `test_pipeline_unknown_factor_raises_clear_error` | factors=["nonexistent_xyz"] | ValueError "Unknown factor" |
| `test_pipeline_both_empty_no_crash` | factors=[], symbols=[] | Returns empty dict |

### Test 4 (Bonus): _apply_per_symbol Edge Cases (3 test methods)

| Test | What it tests | Expected behavior |
|------|--------------|-------------------|
| `test_apply_per_symbol_empty_group` | groupby on empty DataFrame | Empty result |
| `test_apply_per_symbol_single_symbol_single_row` | 1 row, rolling window=5 | NaN |
| `test_compute_ma_with_single_symbol_minimum_data` | Exactly window rows | 1 non-NaN value |

**Total: 19 test methods across 4 test classes.**

---

## 3. Test Execution Status

**Unable to execute tests.** The workspace VM encountered a filesystem issue ("No space left on device" during user creation), preventing bash execution. Tests were written but could not be run in this session.

To run the tests manually:

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
python -m pytest tests/test_edge_case_batch_preprocess_pipeline_20260427.py -v
```

---

## 4. Discovered Code Vulnerabilities (from static analysis)

### Bug 1: `_filter_nan` potential silent failure with empty results

**File:** `analysis_v2/factors/pipeline.py`, line 242-243

```python
nan_ratio = sum(df[col].isna().sum() for df in results.values()) / (
    sum(len(df) for df in results.values()) + 1e-10
)
```

If `results` contains only empty DataFrames, `nan_ratio` will be `0 / 1e-10 = 0.0`, meaning no columns will be filtered as having NaN — even though ALL values are effectively missing. The `+ 1e-10` guard was intended to prevent division by zero but introduces a subtle correctness bug: it makes every column appear to have 0% NaN ratio when the dataset is empty.

### Bug 2: `standardize_cross_section` likely produces inf on std=0

Based on the code pattern in `preprocess.py`, when all values in a cross-section are identical (or N=1), `std = 0`, and `(x - mean) / 0` produces `inf` rather than `NaN`. This propagates silently into downstream computations.

### Bug 3: `compute_all_technical` merge by `.values` alignment

**File:** `analysis_v2/factors/batch_compute.py`, line 440-441

```python
for col in cols_to_add:
    merged[col] = result_df[col].values
```

Using `.values` for merge assumes all intermediate DataFrames have the same row order and length. If any `compute_*` function returns a DataFrame with a different shape (e.g., due to groupby dropping a group), the `.values` assignment will silently corrupt data by aligning wrong rows.

### Bug 4: `compute_macd` empty DataFrame handling is incomplete

**File:** `analysis_v2/factors/batch_compute.py`, line 80-84

Only `compute_macd`, `compute_atr`, `compute_boll`, `compute_kdj`, `compute_obv`, `compute_adx`, `compute_vwap` check `df.empty` individually. But `compute_ma`, `compute_ema`, `compute_rsi`, `compute_momentum`, `compute_roc`, `compute_cci`, `compute_bias`, `compute_hhv`, `compute_llv` do NOT check — they proceed with `groupby` on empty DataFrames, which may produce unexpected results.

---

## 5. Code Weakness Analysis

### Coverage Gap Summary

| Module | Files | Existing edge case coverage | This test coverage |
|--------|-------|---------------------------|-------------------|
| `factors/preprocess.py` | winsorize, standardize, neutralize | Partial (neutralize NaN) | **NEW**: N=1, all-same |
| `factors/batch_compute.py` | All compute_* functions | **ZERO** | **NEW**: missing cols, empty, single row |
| `factors/pipeline.py` | FactorPipeline, _filter_nan | **ZERO** | **NEW**: empty factors/symbols, unknown factor |
| `daily_job/runner.py` | Main entry point | **ZERO** | Not covered (requires integration setup) |

### Highest Risk Functions

1. **`_filter_nan`** — silent data corruption on empty datasets (Bug 1)
2. **`compute_all_technical` merge loop** — row misalignment via `.values` (Bug 3)
3. **`standardize_cross_section`** — inf propagation on degenerate statistics (Bug 2)

### Recommended Next Actions

1. Run the tests to confirm which bugs are real vs theoretical
2. Fix Bug 1 in `_filter_nan`: check for empty results before computing NaN ratio
3. Fix Bug 3: use proper index-based merge instead of `.values`
4. Add input validation to batch_compute functions to check for required columns upfront
5. Consider adding `daily_job/` integration tests with MockDataSource

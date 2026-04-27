# Edge Case Test Report: Expression AST Complexity, Batch Compute Merge Ordering, Return-Type Inconsistency

**Date:** 2026-04-28
**Task ID:** edge-case-20260428
**Test File:** `tests/test_edge_case_expression_batch_compute_20260428.py`

---

## Selected Testing Angles and Rationale

### Angle 1: Expression AST Complexity / Sandbox Bypass via pandas `.apply()`

The `ExpressionFactor._validate_ast()` method checks for forbidden AST node types (`Import`, `ImportFrom`, `Await`) and private attribute access, but does NOT limit tree depth, node count, or method call chains. Crucially, it does not reject `.apply(lambda)` calls, which allow arbitrary Python code execution through the pandas Series.apply() pathway.

**Prior coverage:** `test_expression_factor.py` tests basic expression functionality and simple import/private rejection. No test targets `.apply()` bypass, deep nesting performance, or lambda closure access.

### Angle 2: Batch Compute Merge Ordering Bug

`compute_all_technical` (batch_compute.py, line 441) merges results by assigning `merged[col] = result_df[col].values`. This strips all index information and assumes `.values` produces values in the same row order as `merged`. However, `_apply_per_symbol` does `pd.concat(parts).reindex(grouped.obj.index)`, which can introduce NaN values at different positions.

**Prior coverage:** `test_factors_batch_compute.py` tests batch compute correctness with normal data. No test targets the `.values` alignment issue.

### Angle 3: compute_batch Return-Type Inconsistency

`FactorBase.compute_batch` handles return values from `compute()`. Edge cases like `None`, scalars, numpy arrays with different lengths, and empty DataFrames follow different code paths that may produce misaligned results when `pd.concat` is called.

**Prior coverage:** `test_factors_base.py` tests basic batch compute with consistent return types. No test targets mixed return types.

---

## Identified Bugs

### Bug 1: ExpressionFactor `.apply()` Sandbox Bypass (Severity: HIGH)

**Location:** `analysis_v2/factors/base.py`, `ExpressionFactor._validate_ast()` and `_evaluate_expression()`

The AST validator does not reject `.apply(lambda)`, `.agg(lambda)`, or `.transform(lambda)` method calls. These accept arbitrary Python callables that execute in the full Python context, completely bypassing the intended sandbox. An expression like `close.apply(lambda x: __import__('os').system('...'))` would execute system commands.

### Bug 2: ExpressionFactor Lambda Closure Access (Severity: HIGH)

**Location:** `analysis_v2/factors/base.py`, `ExpressionFactor._safe_eval()`

The `_safe_eval()` method uses `eval(code, {"__builtins__": {}}, context)`. While `__builtins__` is empty, lambdas passed to `.apply()` execute in a separate Python context where they have access to the full `__builtins__` via their closure.

### Bug 3: compute_batch Index Misalignment (Severity: MEDIUM)

**Location:** `analysis_v2/factors/base.py`, `FactorBase.compute_batch()`, lines 197-215

When `compute()` returns different types for different symbols (Series with date index, numpy array with integer index, None), the `pd.concat` produces a DataFrame with a union of all indices, leading to NaN values at unexpected positions.

---

## Recommendations

1. **High Priority**: Fix the ExpressionFactor sandbox by blocking `.apply`, `.agg`, `.transform`, `.pipe` in `_validate_ast()` or switching to a proper restricted evaluation library.

2. **Medium Priority**: Add return-type normalization to `compute_batch()` — validate that all results have compatible indices, normalize scalar/array returns, log warnings for heterogeneous types.

3. **Low Priority**: Add validation to `compute_all_technical()` — verify all intermediate results have the same length, warn if `.values` assignment could misalign data.

---

## Note

The workspace bash environment had disk space issues (`No space left on device`), preventing test execution and git commit. The test file has been written to `tests/test_edge_case_expression_batch_compute_20260428.py` and can be run with:

```bash
python -m pytest tests/test_edge_case_expression_batch_compute_20260428.py -v
```

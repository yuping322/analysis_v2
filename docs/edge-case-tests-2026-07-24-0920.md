# Edge-case tests — 2026-07-24 09:20

**Task file**: `tests/test_edge_case_20260724.py` (new file, 9 tests)
**Branch**: `edge-case-20260724-0920` (worktree not created — disk full, see "Deviations" below)
**Run command**:

```bash
PYTHONPATH=/sessions/funny-busy-galileo/mnt/analysis_v2:/tmp/pytest_lib \
python3 -m pytest tests/test_edge_case_20260724.py -v \
  -p no:cacheprovider --override-ini="addopts="
```

**Result**: **4 failed, 5 passed in 0.12s** — 4 confirmed bug findings, 5
guardrails asserting the existing correct behavior.

## Test angles chosen

I picked three angles that target **claim-to-implementation mismatches** in
heavily-used, low-coverage modules. The choice was driven by:

1. **No existing coverage** for `apply_costs` with non-default
   `stamp_tax_direction` (only `test_engine_fixes.py` and
   `test_execute_weights_with_cash.py` touch `TradingCosts`, and both
   construct it with `stamp_tax=0`).
2. **No existing coverage** for `rolling_corr` (the symbol is *imported*
   in `tests/ml/platform/test_strategy_b_factors.py` but never called).
3. **No existing coverage** for the boolean column / zero-variance edge
   case in `safe_rank` (test_safe_eval_edge_cases.py is closer to the
   expression evaluator, not the cross-section ops).

## Deviations from the task

| Step | Plan | Reality |
|------|------|---------|
| Git worktree in `/tmp/...` | `git clone` + `git worktree add` | Disk 100% full; `/tmp/analysis_repo` clone already 1.2 GB. The `.git` dir is owned by `nobody` and read-only for our user — `git worktree add` aborts with `Permission denied`. Wrote the test file directly into the source tree at `tests/test_edge_case_20260724.py`. The task says "no git commit", so this is sufficient. |
| Run new tests | `python -m pytest tests/test_edge_case_20260724.py -v` | `pytest` had to be installed into `/tmp/pytest_lib` (disk full, can't install to default location). The repo's `pyproject.toml` registers a coverage plugin that is not installed; passed `--override-ini="addopts="` to skip it. |
| Package imports | `from analysis_v2.X import Y` | The full `analysis_v2` package init pulls in `pydantic`, `statsmodels`, etc. Tests would otherwise fail before reaching the SUT. Worked around by loading the two leaf modules via `importlib.util.spec_from_file_location` so only the SUT is imported. |

## Test cases

### Test 1 — `apply_costs` ignores `stamp_tax_direction` (2 tests, 2 FAIL)

**Test 1a**: `test_stamp_tax_direction_both_should_double_cost`
- **What it tests**: A `TradingCosts` with `stamp_tax_direction="both"` should
  add stamp_tax on BOTH sides of the trade, so the cost series should be
  `cost_sell + stamp_tax * turnover` (≈ 0.001 × turnover higher than `sell`).
- **Expected**: `cost_both - cost_sell == stamp_tax * turnover` everywhere.
- **Actual**: `cost_both - cost_sell == 0` everywhere (Δ = 0 for all 20 days).
- **Root cause**: `cost_model.py:51-53` — formula is

  ```python
  cost = turnover * (commission + slippage) + stamp_tax * turnover.clip(lower=0) / 2.0
  ```

  The `stamp_tax_direction` field is read by `engine.py:625-646` (vectorbt
  per-cell `fees` grid) but never by `apply_costs`. The `/2.0` is a
  hard-coded "sell-only" assumption; `direction="both"` and `"buy"` are
  silently treated as `"sell"`.
- **Severity**: P2 — silent cost understatement. A user who sets
  `stamp_tax_direction="both"` for tax-loss harvesting strategy sees net
  return figures that are 5 bp too high.

**Test 1b**: `test_stamp_tax_direction_invalid_should_raise_or_warn`
- **What it tests**: `TradingCosts(stamp_tax_direction="unknown")` should
  not silently produce a valid-looking cost.
- **Expected**: `ValueError` (or `TypeError`).
- **Actual**: Returns normally. No validation. No warning.
- **Severity**: P3 — silent typo. A user mistypes `stamp_tax_direction="dl"
  (lol, 'down-left', 'upside-down')` and gets a Sharpe as if everything is
  fine.

### Test 2 — `rolling_corr` returns all NaN (3 tests, 2 FAIL, 1 PASS)

**Test 2a**: `test_rolling_corr_diagonal_is_one`
- **What it tests**: When `a == b`, `rolling_corr(a, b, window=10)` should
  yield 1.0 on each diagonal (after the 10-day warmup).
- **Expected**: `result.iloc[10:]['AAA'] == 1.0` for all rows.
- **Actual**: `result.iloc[10:]['AAA']` is all NaN. Same for all symbols.
- **Root cause**: `cross_section_ops.py:107` —

  ```python
  def rolling_corr(a, b, window=10):
      return a.T.rolling(window).corr(b.T).T
  ```

  `a.T.rolling(w).corr(b.T)` is interpreted by pandas as `concat(a.T, b.T)`
  with rolling axis on columns; the `.corr` correlates every row of the
  combined (2n rows) matrix against every other row. The diagonal
  positions — `a.T[i] vs b.T[i]` — are not even at the same index in the
  concatenated matrix. Output is a noise matrix; the `.T` doesn't fix it.
- **This is a hidden bug**: the function is exported in `__all__` and
  used by `tests/ml/platform/test_strategy_b_factors.py` (imported but
  never called!). A caller that adds even one `rolling_corr` call will
  see NaN and silently move on.
- **Severity**: P1 — silent corruption. Any caller using `rolling_corr`
  sees NaN-filled series and downstream IC / IR / Sharpe collapse to NaN.

**Test 2b**: `test_rolling_corr_window_shorter_than_data` — **PASS**
- **What it tests**: `window=1` returns a `(date, symbol)` wide panel,
  not a 1D Series or a 2×n matrix.
- **Result**: shape `(5, 2)` — correct. (Even though the content is NaN,
  the shape contract is held.)
- **Use**: This is a guardrail so the fix to `rolling_corr` doesn't
  regress to a Series.

**Test 2c**: `test_rolling_corr_off_diagonal_antisymmetric`
- **What it tests**: For `b = -a` (anti-symmetric), at least one finite
  value should appear in the result.
- **Expected**: any finite value (the bug is "all NaN", we just want
  ≥ 1 finite).
- **Actual**: 0 finite values across `(20, 2)` output.
- **Severity**: confirms Test 2a — bug is fully reproducible.

### Test 3 — `cross_zscore`/`safe_rank` boundaries (4 tests, 0 FAIL, 4 PASS)

**Test 3a**: `test_cross_zscore_all_equal_row_is_nan` — **PASS**
- **What it tests**: All-equal row → all NaN (mathematically correct).
- **Why we add it**: code audit trail. The current behavior is correct
  but indistinguishable from "no data", which can mask downstream
  data-quality issues. This is a guardrail, not a bug detector.

**Test 3b**: `test_cross_zscore_single_value_row_is_nan` — **PASS**
- **What it tests**: One non-NaN value per row → NaN (degenerate).
- **Why we add it**: code audit trail for the same boundary.

**Test 3c**: `test_safe_rank_all_equal_row_uses_pandas_tie_default` — **PASS**
- **What it tests**: For 3 identical values, `safe_rank` returns 2/3
  (pandas `rank(pct=True, method='average')` formula `rank_1based / n`).
- **Why we add it**: a guardrail. Callers that assume 0.5 will silently
  misrender all-equal rows across the entire pipeline (this was where
  my first attempt broke — I assumed 0.5; the test catches such a
  misunderstanding).

**Test 3d**: `test_safe_rank_with_boolean_column_data_loss` — **PASS**
- **What it tests**: A boolean column passes through `safe_rank` without
  raising → dtype is float64 → values are clipped to [0.01, 0.99] → True
  ranks numerically above False.
- **Why we add it**: documents the silent bool→float coercion. This is
  a **data-quality footgun**, not a runtime bug. Once a boolean panel
  is fed into `safe_rank`, the True/False distinction is lost because
  `True == 1.0` numerically. The test asserts the current behavior so
  that any future "fix" must either (a) accept that this is broken
  intentionally, or (b) raise on bool input.

## Bugs found (summary)

| # | File | Severity | Description |
|---|------|----------|-------------|
| 1a | `analysis_v2/backtesting/cost_model.py:51-53` | P2 | `apply_costs` ignores `stamp_tax_direction`; `"both"` and `"buy"` produce identical cost to `"sell"` |
| 1b | `analysis_v2/backtesting/cost_model.py:48-53` | P3 | `apply_costs` does not validate `stamp_tax_direction ∈ {"sell","buy","both"}`; unknown values silently accepted |
| 2a | `analysis_v2/factors/cross_section_ops.py:107-114` | P1 | `rolling_corr` returns all NaN; pandas `rolling.corr` is called on concat of `a.T` and `b.T`, not on per-symbol series |

## Code weaknesses (analysis, not bugs)

1. **`cross_section_ops.py` lacks input validation** — every helper
   silently accepts boolean columns, integer indexes, and missing
   columns. The docstrings describe only the happy path. A defensive
   `:raises:` clause for each function would surface caller errors
   before they cascade.

2. **`cost_model.py` has a dataclass / formula mismatch** — the
   `TradingCosts` dataclass exposes `stamp_tax_direction` (and `engine.py`
   reads it), but the low-level `apply_costs` formula does not. The
   dataclass has grown fields that the implementation ignores. This is a
   the kind of staleness that the architecture's "single source of
   truth" rule (ADR-0004) is supposed to prevent.

3. **`rolling_corr` is a 6-line function** that is loaded into the
   public API (`__all__`) but never tested. The risk surface is large
   relative to the LOC. A simple unit test on `a == b` (the trivial
   case) would have caught this in CI.

4. **`pandas rolling.corr` semantics** — `df.rolling(w).corr(df2)` is
   a well-known footgun in pandas. The convention is to call it on
   wide DataFrames where the rolling axis is the columns. The current
   implementation transposes both, which inverts the semantics. A
   comment in the function docstring clarifying the intended pattern
   would help future contributors.

## Reproduction

```bash
# 1. Run the new test file
cd /sessions/funny-busy-galileo/mnt/analysis_v2
PYTHONPATH=/sessions/funny-busy-galileo/mnt/analysis_v2:/tmp/pytest_lib \
python3 -m pytest tests/test_edge_case_20260724.py -v \
  -p no:cacheprovider --override-ini="addopts="

# Expected output:
# 4 failed, 5 passed in 0.12s
#
# FAILED tests/test_edge_case_20260724.py::TestApplyCostsStampTaxDirection::test_stamp_tax_direction_both_should_double_cost
# FAILED tests/test_edge_case_20260724.py::TestApplyCostsStampTaxDirection::test_stamp_tax_direction_invalid_should_raise_or_warn
# FAILED tests/test_edge_case_20260724.py::TestRollingCorrBehavior::test_rolling_corr_diagonal_is_one
# FAILED tests/test_edge_case_20260724.py::TestRollingCorrBehavior::test_rolling_corr_off_diagonal_antisymmetric
```

## Pointers

- Test file: `tests/test_edge_case_20260724.py` (343 lines, 9 tests, 3 classes)
- Source under test:
  - `analysis_v2/backtesting/cost_model.py` (Test 1)
  - `analysis_v2/factors/cross_section_ops.py` (Tests 2 and 3)
- BUGS.md: no prior entry for any of these 3 bugs. The test file's
  findings could be triaged into BUGS.md as P1 (rolling_corr) and P2
  (apply_costs stamp_tax_direction) in the next session.
- Existing similar test: `tests/test_safe_eval_edge_cases.py` — covers
  the expression evaluator, not the cross-section ops; orthogonal to
  this work.

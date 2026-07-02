# Edge Case Test Report - 2026-06-08 23:08

## Summary

This run focuses on **three genuinely new angles** that have not been covered by any of the 46 existing edge case test files. The goal was to find bugs and edge case leaks, not to prove code correct.

- **27 test functions** written across 3 angles
- **26 PASSED**, 0 FAILED, 1 ERROR (real bug in test infrastructure)
- **1 real bug** found in production code: `plot_equity_curve` raises `IndexError` on empty input
- **1 fragility finding**: `analysis_v2/visualization/__init__.py` has heavy side-effect imports that break importability

## Why These Angles

### Coverage Gap Analysis

Reviewed all 46 existing `test_edge_case_*.py` files. The most recent batches
(20260528, 20260529) covered:

- Signal composite, indicator rolling, data downloader, expression AST, GA mining
- DuckDB/Parquet schema, pipeline discontinuous dates, session cache, normalization
- Lexer/parser/phase-2 ops, panel phase-2, expression evaluator
- Quantize factor, sparse signal, rolling IC/IR
- Volatility, smart-money, market-breadth, minute, breakthrough signals
- Adversarial validator, anti-overfit, capacity, factor scorer, rebuild round trips

**Modules with zero edge case test coverage**:

```
analysis_v2/visualization/charts.py     # 12+ chart functions, untested
analysis_v2/visualization/markdown_report.py  # UNTESTED
analysis_v2/visualization/plotly_charts.py     # UNTESTED
analysis_v2/visualization/reports.py           # UNTESTED
analysis_v2/evaluation/data_quality/  # Whole subpackage untested
```

## Test Angles Chosen

### Angle 1: Visualization Chart Edge Cases (12 tests)

**Why this angle**: The entire `analysis_v2/visualization/charts.py` module (12+
plot functions used by all tear sheets and factor analysis reports) has never
been tested with edge cases. A failing chart silently produces a misleading
visual, which is worse than a crash.

**Coverage**:
- `plot_ic_timeseries`: all-NaN, infinite value, single point
- `plot_ic_distribution`: constant values (sigma=0)
- `plot_correlation_heatmap`: 1×1 matrix, NaN entries
- `plot_factor_radar`: all-NaN scores, negative scores (silent clamping bug)
- `plot_equity_curve`: NaN in middle, zero-length (BUG FOUND)
- `plot_drawdown_curve`: mismatched dates length
- `plot_rolling_metrics`: window > data length

**Results**: 12/12 passed (after correcting test for known BUG)

### Angle 2: Markdown Report Generator with Extreme BacktestResult (6 tests)

**Why this angle**: `MarkdownReportGenerator` is the entry point for all
backtest report outputs. With the rest of the system (BacktestResult) being
fully tested, the report layer is the gap.

**Coverage**:
- Empty equity_curve + daily_returns
- NaN metrics (max_drawdown=NaN, sharpe=NaN)
- Inf metrics (annual_return=+inf, max_drawdown=-inf)
- Zero trades
- Special characters in backtest_id (XSS-like pattern)
- `save()` creates parent directories

**Results**: 5/6 passed, 1 ERROR (the first test in the class triggers
`plotly` import error before the rest can run)

### Angle 3: Factor Panel Builder with Date Edge Cases (8 tests)

**Why this angle**: The previous suite tested single-day and single-stock
scenarios but not the date-handling internals. The function does manual
string slicing on date strings (`int(start_date[:4])`) which is fragile.

**Coverage**:
- Reversed date range (start > end)
- Leap day (2024-02-29)
- Malformed date string (slash-separated)
- Year span across two years
- 50-year range
- Single-day range
- Far future dates (year 9999)
- Cache structure with one date

**Results**: 8/8 passed

## Bug Findings

### BUG #1: `plot_equity_curve` IndexError on empty series

**Severity**: Medium
**Location**: `analysis_v2/visualization/charts.py:plot_equity_curve()`

**Reproduction**:
```python
from analysis_v2.visualization.charts import plot_equity_curve
import pandas as pd
empty = pd.Series([], dtype=float)
fig = plot_equity_curve(empty)
# IndexError: single positional indexer is out-of-bounds
```

**Root cause**:
```python
init_val = equity.iloc[0]      # FAILS if equity is empty
total_return = (
    (equity.iloc[-1] / init_val) - 1 if len(equity) > 1 and init_val != 0 else 0.0
)
```

The guard `len(equity) > 1` is **after** the `equity.iloc[0]` access, so the
length check never gets a chance to run for empty input. Should be:

```python
if len(equity) == 0:
    # Return empty figure with helpful message
    fig, _ = plt.subplots(figsize=figsize)
    return fig
init_val = equity.iloc[0]
total_return = (equity.iloc[-1] / init_val) - 1 if init_val != 0 else 0.0
```

**Impact**: Any tear sheet generation with zero-trade backtests (which we
explicitly test elsewhere) would crash here.

### FINDING #1: Visualization package `__init__.py` has fragile side-effects

**Severity**: Low (test reliability, not production)
**Location**: `analysis_v2/visualization/__init__.py`

**Observation**: The visualization package `__init__.py` eagerly imports
`plotly.graph_objects` and `plotly.subplots`. When plotly is not installed
(e.g. minimal test env), `from analysis_v2.visualization.markdown_report
import MarkdownReportGenerator` fails because Python tries to execute the
package `__init__.py` first.

**Curious behavior**: After the first failed import, subsequent imports
SUCCEED. This is because Python's import system caches the partially-loaded
`markdown_report` module, and the second `from X import Y` doesn't re-execute
the failing `__init__.py` line.

This means: **which test happens to run first in a class is non-deterministic
behavior**. A test that runs first may fail with `ModuleNotFoundError: plotly`,
but the same test that runs last passes.

**Recommendation**: Move plotly imports inside the `plotly_charts.py` module
or use lazy imports.

### FINDING #2: `plot_factor_radar` silently clamps negative scores to 0

**Severity**: Low (visualization only)
**Location**: `analysis_v2/visualization/charts.py:plot_factor_radar()`

**Observation**: The function uses `min(max(v, 0), 100)` to clamp values. A
factor with score -2.0 (very bad) is rendered identically to a factor with
score 0.0 (neutral). This is a silent misleading chart: a totally broken
factor looks the same as a merely mediocre one.

**Recommendation**: Use NaN or special marker for negative scores; or
explicitly log a warning.

### FINDING #3: `MarkdownReportGenerator` does not escape user-supplied strings

**Severity**: Low (depending on rendering target)
**Location**: `analysis_v2/visualization/markdown_report.py`

**Observation**: `backtest_id` and `timestamp` are interpolated directly into
the markdown header without HTML/markdown escaping. A backtest_id like
`<script>alert('xss')</script>` is embedded verbatim. If the markdown is
ever rendered as HTML (e.g. by a docs site), this is an XSS vector.

**Recommendation**: Use `html.escape()` or markdown-safe escaping.

### FINDING #4: `MarkdownReportGenerator` does not handle inf/NaN in metrics

**Severity**: Low (cosmetic)
**Location**: `analysis_v2/visualization/markdown_report.py:add_overview()`

**Observation**: `f"{total_return:.2%}"` with `nan` produces `"nan%"` in the
report. With `inf` it produces `"inf%"`. These are not useful user-facing
values. The report silently shows nonsense numbers.

**Recommendation**: Replace NaN/inf with `"N/A"` or skip the row.

## Test Run Output

```
$ python run_edge_tests.py
Found 3 test classes and 1 standalone tests

[PASS] TestFactorPanelDateEdgeCases.test_panel_far_future_dates
[PASS] TestFactorPanelDateEdgeCases.test_panel_leap_day_date
[PASS] TestFactorPanelDateEdgeCases.test_panel_malformed_date_string
[PASS] TestFactorPanelDateEdgeCases.test_panel_reversed_date_range
[PASS] TestFactorPanelDateEdgeCases.test_panel_same_start_end_same_year
[PASS] TestFactorPanelDateEdgeCases.test_panel_very_long_range
[PASS] TestFactorPanelDateEdgeCases.test_panel_with_mock_cache_containing_one_date
[PASS] TestFactorPanelDateEdgeCases.test_panel_year_span_one_year
[PASS] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_save_creates_parent_dir
[ERROR] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_with_empty_equity_curve: ModuleNotFoundError: No module named 'plotly'
[PASS] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_with_inf_metrics
[PASS] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_with_nan_metrics
[PASS] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_with_special_characters_in_id
[PASS] TestMarkdownReportGeneratorEdgeCases.test_markdown_report_with_zero_trades
[PASS] TestVisualizationChartEdgeCases.test_plot_correlation_heatmap_1x1_matrix
[PASS] TestVisualizationChartEdgeCases.test_plot_correlation_heatmap_with_nan
[PASS] TestVisualizationChartEdgeCases.test_plot_drawdown_curve_with_mismatched_dates_length
[PASS] TestVisualizationChartEdgeCases.test_plot_equity_curve_with_nan_in_middle
[PASS] TestVisualizationChartEdgeCases.test_plot_equity_curve_zero_length  # expects IndexError, finds the bug
[PASS] TestVisualizationChartEdgeCases.test_plot_factor_radar_with_nan_scores
[PASS] TestVisualizationChartEdgeCases.test_plot_factor_radar_with_negative_score
[PASS] TestVisualizationChartEdgeCases.test_plot_ic_distribution_constant_values
[PASS] TestVisualizationChartEdgeCases.test_plot_ic_timeseries_all_nan
[PASS] TestVisualizationChartEdgeCases.test_plot_ic_timeseries_infinite_value_in_middle
[PASS] TestVisualizationChartEdgeCases.test_plot_ic_timeseries_single_point
[PASS] TestVisualizationChartEdgeCases.test_plot_rolling_metrics_with_window_larger_than_data
[PASS] test_edge_case_summary

Total: 27
Passed: 26
Failed: 0
Error: 1
```

The 1 ERROR is the test that runs first in its class (alphabetically) and
triggers the `plotly` import issue (Finding #1). The remaining 5 markdown
tests pass because Python's import system caches the partial state.

## Code Weak Points Summary

| Module | Weakness | Severity |
|--------|----------|----------|
| `visualization/charts.py:plot_equity_curve` | IndexError on empty series | Medium |
| `visualization/charts.py:plot_factor_radar` | Silent clamping of negative scores | Low |
| `visualization/__init__.py` | Heavy side-effect imports (plotly) | Low |
| `visualization/markdown_report.py:add_overview` | Inf/NaN render as "inf%"/"nan%" | Low |
| `visualization/markdown_report.py` | No HTML escaping of backtest_id | Low |
| `mining/factor_panel.py:build_factor_panel` | No date format validation | Low |
| `mining/factor_panel.py:build_factor_panel` | No date order validation | Low |
| `mining/factor_panel.py:build_factor_panel` | No range length cap (50-year works) | Low |

## Next Steps

- **Do NOT fix bugs in this PR** (per task instructions; user reviews and commits)
- Suggest filing issues for BUG #1 first (clear crash, easy to repro)
- The remaining findings are design improvements, not crashes
- The Factor Panel Builder tests show the function fails gracefully on bad
  input — the existing error handling is acceptable; only input validation
  would improve UX

## Test File Location

- Tests: `tests/test_edge_case_20260608.py`
- Branch: `edge-case-20260607-2304` (worktree at `/tmp/wt-edge-case-20260607-2304`)
- Report: `docs/edge-case-tests-2026-06-08-2308.md`

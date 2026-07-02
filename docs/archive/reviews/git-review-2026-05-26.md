---
name: git-review-2026-05-26
description: Daily git commit review: 10 commits, 1 P0 (_pipeline_core OOM risk), 2 P1 (duckdb injection, northholdings O(N)), 3 P2, 4 P3
type: project
---

# Git Commit Analysis Report

**Date:** 2026-05-26  
**Analysis period:** 2026-05-20 10:45 ~ 2026-05-20 16:49  
**Commit count:** 10 commits

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total commits | 10 |
| Net lines changed | +5,944 / -16,217 (massive cleanup) |
| Files changed | ~75 (including large refactorings) |
| Authors | Agent only |

### Commit Sequence (chronological)

1. `aedcf03` (10:45) — rd: factor_batch planner + factor_kit scaffolding
2. `7d388b0` (11:53) — rd: pipeline refactor (delete 75 scripts, new _pipeline_core)
3. `4208f64` (12:57) — rd: qlib_alpha vectorization (massive)
4. `e3991be` (13:06) — rd: cleanup financials/style_quality
5. `464e1b7` (13:49) — ee: Barra + style_quality vectorization
6. `bf79a83` (14:23) — ee: Panel + interface revival
7. `a516e5d` (15:12) — er: delete Panel/interface (oscillating design?)
8. `e1f2201` (15:27) — er: Barra + analyst cleanup
9. `d13910d` (15:51) — dr: DuckDB integration + data_cube + 5 new docs
10. `7c5473c` (16:49) — dr: qlib split into package + alpha101/191 vectorization

---

## Detailed Analysis

### P0 — Critical

**Commit:** `7d388b0`  
**Risk:** Memory exhaustion from 1819-line monolithic `_pipeline_core.py`

The new `_pipeline_core.py` (1819 lines) aggregates all pipeline phases into one file with no apparent modular boundaries. Key concerns:

1. **Large function `_load_ohlcv`** builds a DuckDB query with `read_parquet(..., union_by_name=true)` that reads ALL parquet files under `data_dir/**/data.parquet`. For a large cache, this can cause:
   - Excessive DuckDB memory usage
   - Long query times blocking the thread pool

2. **`_filter_valid_symbols`** duplicates the glob + DuckDB scan pattern — same O(N) hit but in a separate function.

3. **No chunking** in `_resolve_factors` when calling `FactorRegistry.list_factors()` — if registry grows large, this loops over every factor twice (categories filter + exclude filter).

**Recommendation:** Split `_pipeline_core.py` into per-phase modules. Add memory limits to DuckDB queries.

---

### P1 — High

**Commit:** `d13910d`  
**Risk:** SQL injection in `_load_ohlcv_duckdb`

```python
sql = f"""
    SELECT * FROM read_parquet(..., union_by_name=true)
    WHERE lower(symbol) IN ({sym_list})
      AND date >= '{start}' AND date <= '{end}'
"""
```

- `sym_list` is built from `repr(str(s).lower())` — each symbol wrapped in single quotes, which protects against injection.
- However, `date >= '{start}'` and `date <= '{end}'` interpolate raw strings directly. If `start`/`end` come from untrusted input, malformed dates (e.g., `'2026-01-01'; DROP TABLE--`) could be dangerous depending on DuckDB version.

**Commit:** `d13910d`  
**Risk:** O(N) per-symbol loop in `build_north_holdings_cube`

```python
for sym in symbols:
    df = data_source.get_north_money_holdings(sym, end_date=end_date)
```

With thousands of symbols, this makes N API calls sequentially. No batching, no caching across symbols. Each call adds latency. For a full-universe batch run, this could dominate the wall time.

---

### P2 — Medium

**Commit:** `7c5473c` / `4208f64`  
**Risk:** API contract change in qlib_alpha factor migration

The refactor changed from `FactorBase` → `Factor` (new class) and renamed many exported names. The `__all__` list in `momentum.py` shows:
- `Plrc6Factor` moved before `Plrc12Factor` (alphabetical sort? but `CR20Factor` stayed in place)
- `TRIX5Factor` / `TRIX10Factor` reordered

External code relying on import order or exact `__all__` membership could break silently. Tests updated (`test_factor_batch.py`) but no migration guide for downstream consumers.

**Commit:** `a516e5d` + `bf79a83`  
**Risk:** Oscillating design — Panel/interface added then deleted same day

`bf79a83` introduced `factors/interface.py` + `core/panel.py`. `a516e5d` deleted them both. This back-and-forth suggests the design isn't stabilized. Any code that depends on `PanelFactor` would now be broken.

**Commit:** `464e1b7`  
**Risk:** `style_quality.py` changed from 1306 lines down significantly

The diff shows large refactoring of Beneish-series factors and new `_quarterly_yoy_ratio_to_panel` helper. The `_float_jump_mask` usage (referenced but not shown in diff context) suggests the helper function exists in `financial_panel_utils.py` — worth verifying it handles edge cases (consecutive NaNs, single-quarter stocks).

---

### P3 — Low / Notes

| Commit | Issue |
|--------|-------|
| `aedcf03` | `factor_kit` scaffolding — minimal implementation, may need more complete API later |
| `e3991be` | Cleanup of `financials.py` and `style_quality.py` — looks safe, just deletion |
| `e1f2201` | Barra + analyst cleanup — small diff, low risk |
| `d13910d` | 5 new documentation files added (code_quality, interface_contracts, resource_management) — positive, should be reviewed |

---

## High-Risk Changes by Module

| Module | Risk Level | Primary Concern |
|--------|-----------|-----------------|
| `factor_batch/_pipeline_core.py` | P0 | Memory exhaustion, monolithic file |
| `factor_batch/_group_rolling.py` | P0 | Bug fix: `s_xy / (cnt * x_var)` → `s_xy / (w * x_var)` — this is correct, but a change nonetheless |
| `factor_batch/batch_engine.py` | P1 | TA-Lib integration refactor — needs runtime test |
| `factor_batch/data_cube.py` | P1 | O(N) symbol loops |
| `factors/qlib_alpha.py` | P1 | API surface changed (12k lines → shim) |
| `factors/northbound.py` | P1 | Data source path changed (akshare → sentiment cube) |
| `core/panel.py` | P2 | Deleted after 1 commit — design instability |
| `factors/interface.py` | P2 | Deleted after 1 commit — design instability |

---

## Recommended Actions

1. **Immediate:** Add DuckDB memory limits to `_load_ohlcv_duckdb`:
   ```python
   con.execute("PRAGMA memory_limit='1GB'")
   ```

2. **Immediate:** Parameterize date strings properly in `_load_ohlcv_duckdb` to avoid injection risk.

3. **This week:** Split `_pipeline_core.py` into `_phase1_load.py`, `_phase2_compute.py`, `_phase3_write.py`.

4. **This week:** Batch `build_north_holdings_cube` — either multi-symbol API or cache results between calls.

5. **Next sprint:** Stabilize the Panel/interface design. If `PanelFactor` was a dead end, document why and remove all references. Don't resurrect and delete again.

6. **Next sprint:** Add integration tests for TA-Lib factor group (`compute_talib_factors`) — the new `_talib_per_group` helper uses a dynamic dispatch pattern that could hide edge cases.

---

## Appendix: Commit Metadata

```
7c5473ca1a723311bbe40adad5cf1d752a90d0dc  dr  2026-05-20 16:49  qlib split
d13910dbf667e4870d99cf3af8bdd1eb03b19fce  dr  2026-05-20 15:51  DuckDB + data_cube
e1f22012e8a44134fdc5285c4144224a9ef37799  er  2026-05-20 15:27  Barra cleanup
a516e5dbd90d5691324da900a6c775d950a90f85  er  2026-05-20 15:12  Delete Panel/interface
bf79a839e403122effd6e4e7778e844e11ec5a62  ee  2026-05-20 14:23  Add Panel/interface
464e1b7bc801620632bb6ce339364bf4bcf17b2f  ee  2026-05-20 13:49  Barra vectorization
e3991be551081924e9812d07634ae29ca984c5e3  rd  2026-05-20 13:06  Cleanup
4208f6427d30f9c03b596a8961d35318d508fc7d  rd  2026-05-20 12:57  qlib vectorization
7d388be9fe75348f0bc19e9881cce58e33158fac  rd  2026-05-20 11:53  Pipeline refactor
aedcf032dacd95aeb03b8ea029a15a0a0cd46013  rd  2026-05-20 10:45  Planner scaffold
```
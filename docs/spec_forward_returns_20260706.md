# Spec: `compute_forward_returns()` pure function

**Status**: Draft spec, not yet implemented
**Author**: agent
**Date**: 2026-07-06
**Tracks**: replaces inline `close.pct_change().shift(-1)` in 209 scripts/

---

## 1. File Location

**Path**: `analysis_v2/factors/forward_returns.py` (new file)

### Why `factors/`, not `core/` or `evaluation/`?

| Candidate | Why not |
|---|---|
| `core/` | `core/` is for config / types / storage primitives. `factor_cache.py` lives there because it manages storage. Forward returns is a *compute* utility with no I/O — wrong layer. |
| `evaluation/` | `evaluation/` is dedicated to IC/IR/group-returns *evaluation metrics*. Forward returns are an *input* to evaluation, not an evaluation metric itself; putting it there creates a dep cycle (evaluation → factors, evaluation → forward_returns which other code imports from evaluation). |
| `factors/` | Already the home of derived-panel transforms (`qlib_alpha.py`, `return_derived.py`, `momentum.py`). A pure-panel transformation that produces future-return panels fits the same module — it's a derived-panel input, exactly what `return_derived` is. It also already re-exports through `factors/__init__.py` cleanly. |
| `indicators/` | `indicators/` is reserved for *technical indicators* on a single series (MA, RSI, MACD). Forward returns are panel-shaped (date × symbol). Wrong shape contract. |

`factors/` is the only Layer-1 module that already exposes pure-function panel transforms and that scripts/ already import heavily. The lowest-friction home.

---

## 2. Public API

```python
def compute_forward_returns(
    close_panel: pd.DataFrame,
    periods: list[int] | None = None,
) -> dict[int, pd.DataFrame]:
    """从 close 价面板计算多周期前瞻收益率。

    对每个周期 ``p``，第 ``t`` 行的值表示 *在 t 收盘后买入、持有 p 个交易日、
    于 t+p 收盘卖出* 的累计收益率::

        fwd_p[t] = close[t+p] / close[t] - 1.0

    语义与 ``close.shift(-p) / close - 1.0`` 完全一致，
    与 ``close.pct_change().shift(-1)`` 仅在 p=1 时等价（多周期时后者需手算累乘）。

    Args:
        close_panel: 日频收盘价面板。
            - 行索引：日期（ ``pd.DatetimeIndex``，可不强求 freq）。
            - 列：股票/标的符号。
            - 值：float。NaN 允许，会传播到结果，不填充。
            - 必须按行索引升序；如未排序，函数内会 ``sort_index(axis=0)``。
        periods: 周期列表，单位为交易日。可任意顺序，可含重复（dict key 会被
            后来者覆盖，与下游 ``dict[period] = panel`` 语义一致）。``None``
            时默认 ``[1, 5, 10, 20]``。

    Returns:
        ``dict[int, pd.DataFrame]`` — key 为周期 ``p``，value 为同形状（仅截短尾部 p 行）
        的前向收益面板，列与 ``close_panel`` 完全一致。
        - 末尾 p 行由于无前瞻数据，已被 ``iloc[:-p]`` 截去。
        - 对 ``p >= len(close_panel)`` 的情形，返回 *空 DataFrame*（保留列）。

    Raises:
        ValueError: ``close_panel`` 为空 DataFrame 或 periods 含 ≤ 0 的元素。
        TypeError: ``close_panel`` 非 ``pd.DataFrame``，或 ``periods`` 非 list/None。

    Examples:
        >>> from analysis_v2.factors import compute_forward_returns
        >>> import pandas as pd
        >>> close = pd.DataFrame(
        ...     {"A": [10.0, 11.0, 12.1, 13.31, 14.0, 15.0, 16.0]},
        ...     index=pd.date_range("2026-01-05", periods=7, freq="B"),
        ... )
        >>> out = compute_forward_returns(close, periods=[1, 5])
        >>> out[1].shape
        (6, 1)
        >>> out[5].shape
        (2, 1)
        >>> float(out[1].iloc[0, 0])
        0.1
    """
```

### Return contract (precise)

For period `p`:

```
result_p       = close_panel.shift(-p) / close_panel - 1.0
result_p       = result_p.iloc[:-p]            # drop last p rows (all-NaN)
```

- Columns: identical order and labels to `close_panel.columns`.
- Index: `close_panel.index[:-p]` preserved.
- `dtype`: `float64` (driven by the `1.0` subtraction; even for int input, output is float).

---

## 3. Implementation

```python
"""Pure forward-return panel transform. No I/O, no cache, no state."""
from __future__ import annotations

import pandas as pd

DEFAULT_PERIODS: tuple[int, ...] = (1, 5, 10, 20)


def compute_forward_returns(
    close_panel: pd.DataFrame,
    periods: list[int] | None = None,
) -> dict[int, pd.DataFrame]:
    if not isinstance(close_panel, pd.DataFrame):
        raise TypeError(
            f"close_panel must be a pd.DataFrame, got {type(close_panel).__name__}"
        )
    if close_panel.empty:
        raise ValueError("close_panel is empty")

    if periods is None:
        periods = list(DEFAULT_PERIODS)
    if not isinstance(periods, list):
        raise TypeError(
            f"periods must be a list[int] or None, got {type(periods).__name__}"
        )
    if any(not isinstance(p, int) or p <= 0 for p in periods):
        raise ValueError(f"all periods must be positive int, got {periods!r}")

    close = close_panel.sort_index(axis=0)
    out: dict[int, pd.DataFrame] = {}
    for p in periods:
        fwd = close.shift(-p) / close - 1.0
        out[p] = fwd.iloc[:-p] if len(fwd) > p else fwd.iloc[:0]
    return out
```

Notes (non-normative; for the implementer, not the docstring reader):
- `sort_index(axis=0)` is a defensive copy-and-sort; `shift` then operates on the sorted panel. Callers worried about a one-time `O(n log n)` sort should pre-sort.
- No `inplace=True`, no mutation of inputs.
- No `copy()` required: `shift` already returns a new DataFrame, and slicing `iloc[:-p]` returns a view-protected slice in pandas ≥ 1.0.
- We intentionally do **not** `dropna(how="all")` — `scripts/research/momentum_ic_comparison.py:160` does it because it wants to also drop leading-NaN rows of *older* price data; that's a caller concern, not this function's.

---

## 4. Edge Cases

| Situation | Behavior | Why |
|---|---|---|
| `close_panel.empty` (0 rows or 0 cols) | `ValueError("close_panel is empty")` | No sensible forward return; fail loudly. |
| Single row (1 row, N cols) | For any `p ≥ 1`, return `{p: DataFrame(0 rows, N cols)}`. | The one row has no future data; `len(fwd) > p` is False so `iloc[:0]` returns empty (cols preserved). |
| NaN in `close_panel` | Propagated: `NaN.shift(-p)` = NaN, `NaN / x - 1` = NaN. We do **not** fill. | Matches existing inline-style behavior seen in `compare_ml_vs_fusion.py:54`. |
| `p == 0` or `p < 0` | `ValueError` | Forward return over zero days is ill-defined; negative makes no sense. |
| `p` non-int (`float`, `str`) | `ValueError` (catched by `not isinstance(p, int)`) | Type integrity. `bool` is a subclass of `int` but `True == 1` produces a valid period-1 result; we accept this as Python convention. |
| `periods` unsorted (e.g. `[5, 1, 20]`) | Dict keys preserve insertion order (`periods` order). | `dict` retains insertion order in Python 3.7+. Callers iterating `out.values()` rely on this for stable downstream behavior. |
| Duplicate `periods` (e.g. `[1, 1]`) | Last-write-wins; dict has one key `1`. | Standard dict semantics. We do not deduplicate explicitly. |
| `p > len(close_panel)` | Empty DataFrame returned, columns preserved. | `fwd.iloc[:0]` truncated. Documented in §2. |
| Non-DatetimeIndex (e.g., int index) | Function still works; no freq inference. | The function never inspects the index type. Documented in §10. |
| Unsorted index | Function sorts defensively via `sort_index(axis=0)`. | Safety against misordered input. |
| Wide DataFrame, sparse columns | Per-column NaN propagation as above. No row dropping. | Predictable semantics. |

---

## 5. Module Re-export

In `analysis_v2/factors/__init__.py`, add two changes (insert near other急加载 re-exports at the file bottom):

**Add at line ~270 (after the `Preprocessor` import):**

```python
from .forward_returns import compute_forward_returns
```

**Extend `__all__` (line ~272):**

```diff
 __all__ = [
     "CachedFactorAPI",
     "CachedQueryBuilder",
     "FactorAPI",
     "FactorBase",
     "FactorPipeline",
     "FactorRegistry",
     "FactorResult",
     "IndicatorFactor",
     "PostProcessStep",
     "Preprocessor",
     "create_factor",
     "register_all_talib",
+    "compute_forward_returns",
 ]
```

This is an急加载 path (no `@FactorRegistry.register` side effects), matching the existing急加载 block convention (see `factors/__init__.py:249-270`). Lazy factor modules (e.g., `momentum`, `barra`) stay untouched.

### Import after re-export

```python
from analysis_v2.factors import compute_forward_returns
```

---

## 6. Test Plan

**File**: `tests/factors/test_forward_returns.py` (new)

Imports:
```python
import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors import compute_forward_returns
```

### Test cases

| # | Function | What it asserts | Sample fixture |
|---|---|---|---|
| 1 | `test_basic_one_period` | For `periods=[1]`, output is `dict` with single key `1`; `out[1]` shape is `(N-1, K)`, value at row 0 col A equals `close[1]/close[0]-1`. | `close = DataFrame({"A":[10,11,12]}, index=3 dates)` |
| 2 | `test_multiple_periods` | `periods=[1,5]` returns both keys; `out[1]` has 6 rows, `out[5]` has 2 rows. | `close = DataFrame({"A": range(1,8)}, 7 dates)` |
| 3 | `test_default_periods` | `periods=None` returns keys `{1,5,10,20}`. | close panel with ≥ 21 rows |
| 4 | `test_empty_input` | Empty DataFrame raises `ValueError`. | `pd.DataFrame()` |
| 5 | `test_single_row` | 1-row input returns `{p: 0-row DataFrame}` for all p; columns preserved. | `DataFrame({"A":[1.0]}, index=[one date])` |
| 6 | `test_nan_propagation` | If `close.iloc[1,0]=nan`, then `out[1].iloc[0,0]` is NaN (and not filled). | close with intentional NaN in middle |
| 7 | `test_invalid_period_raises` | `periods=[0]`, `periods=[-1]`, `periods=[1, 0]` all raise `ValueError`; `periods=[1.5]` raises `ValueError` (non-int). | small close panel + each invalid periods |
| 8 | `test_dict_keys_match_periods_order` | `periods=[5,1,20,10]` produces `list(out.keys()) == [5,1,20,10]`. | close panel, custom-order periods |
| 9 | `test_matches_inline_pct_shift` | `out[1]` equals a manual `close.pct_change().shift(-1).iloc[:-1]` (negligible fp diff). Regression lock against the dominant inline idiom from `scripts/`. | 50-row × 3-symbol random walk close panel |

### Detailed fixtures and assertions (summarized)

```python
@pytest.fixture
def simple_close() -> pd.DataFrame:
    return pd.DataFrame(
        {"A": [10.0, 11.0, 12.1, 13.31]},
        index=pd.date_range("2026-01-05", periods=4, freq="B"),
    )


def test_basic_one_period(simple_close):
    out = compute_forward_returns(simple_close, periods=[1])
    assert list(out.keys()) == [1]
    assert out[1].shape == (3, 1)
    assert out[1].iloc[0, 0] == pytest.approx(0.10)
    assert list(out[1].columns) == ["A"]


def test_matches_inline_pct_shift():
    rng = np.random.default_rng(42)
    close = pd.DataFrame(
        rng.uniform(10, 20, size=(50, 3)),
        columns=["A", "B", "C"],
        index=pd.date_range("2025-01-01", periods=50, freq="B"),
    )
    out = compute_forward_returns(close, periods=[1])
    expected = (close.pct_change().shift(-1)).iloc[:-1]
    pd.testing.assert_frame_equal(out[1], expected)
```

The remaining tests follow directly from the contract above.

### Coverage target
- 100% of `compute_forward_runs.py` lines.
- Run via `pytest tests/factors/test_forward_returns.py -v`.
- Not marked `@pytest.mark.slow` (pure function, in-memory only).

---

## 7. Migration Path

### Eligible scripts (sampled from grep, 27 confirmed ≤ 209 inferred)

Confirmed inline occurrences (see grep results, ordered by ease of migration):

| File | Line | Current call |
|---|---|---|
| `scripts/research/mega_comparison.py` | 41 | `fwd = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/agent02_ic_rolling.py` | 348 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/agent04_extreme_ic.py` | 311 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/agent07_neutralize.py` | 258 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/agent10_same_period.py` | 73 | `fwd_ret = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/f01_ic_weight.py` | 205 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/fusion_agents/f08_neutralize.py` | 240 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/momentum_half_life.py` | 284 | `returns = close_panel.pct_change().shift(-1)` |
| `scripts/research/compare_ml_vs_fusion.py` | 54 | `returns = close.pct_change().shift(-1)` |
| `scripts/research/strategy_fusion/fuse_07_correlation_decay.py` | 197 | `fwd_1d = close.pct_change().shift(-1)` |
| `scripts/research/industry_etf_vs_stock_pick.py` | 169 | `rets = px.pct_change().shift(-1)` |
| `scripts/eval_production_strategies.py` | 253 | `returns = close.pct_change().shift(-1)` |
| `scripts/run_production_eval.py` | 197 | `returns = close.pct_change().shift(-1)` |
| `scripts/eval_pure_pv_composite.py` | 115 | `returns = close_panel.pct_change().shift(-1)` |
| `scripts/eval_fscore.py` | 174 | `returns = close_panel.pct_change().shift(-1)` |
| `scripts/eval_cluster_factors.py` | 56 | `return panel.pct_change().shift(-1)` |
| `scripts/eval_goal_factors.py` | 378 | `returns = close.pct_change().shift(-1)` |
| `scripts/eval_goal_factors_v2.py` | 664 | `returns = close.pct_change().shift(-1)` |
| `scripts/regime_conditional_strategy.py` | 332 | `fwd_ret = close.pct_change().shift(-1)` |
| `scripts/best_regime_strategy.py` | 648 | `returns_panel = close.pct_change().shift(-1)` |
| `scripts/compare_c7_v3.py` | 221 | `ret = close.pct_change().shift(-1)` |
| `scripts/strategy_orthogonal_alpha.py` | 98 | `ret = close.pct_change().shift(-1).iloc[:-1]` |
| `scripts/tier_s_mine_v2.py` | 69 | `return close.pct_change().shift(-1).dropna(how="all")` |
| `scripts/tier_s_mine_real_factors.py` | 79 | `returns = close.pct_change().shift(-1).dropna(how="all")` |
| `scripts/research_strategy_evolution_v3.py` | 131 | `return cdf.pct_change().shift(-1)` |
| `scripts/research/momentum_ic_comparison.py` | 159 | `fwd = close.shift(-horizon) / close - 1.0` (multi-period, already custom — keep) |
| `scripts/backtest_robotics_signal.py` | 217 | `forward_returns(close_df, hold_days)` — already wraps; candidate to delegate internally |

**Aggressively top users** (return-derivation utilities that *already* wrap forward returns): `scripts/research/momentum_ic_comparison.py:154` and `scripts/backtest_robotics_signal.py:217` — these are themselves candidate drop-in replacements and should be marked for migration first.

### Before / after example

**Before** — `scripts/research/momentum_half_life.py:284`:
```python
def load_returns(close_panel: pd.DataFrame) -> pd.DataFrame:
    returns = close_panel.pct_change().shift(-1)
    return returns
```

**After**:
```python
from analysis_v2.factors import compute_forward_returns

def load_returns(close_panel: pd.DataFrame) -> pd.DataFrame:
    return compute_forward_returns(close_panel, periods=[1])[1]
```

### Before / after example with multi-period (cleaner win):

**Before** — `scripts/backtest_robotics_signal.py:217-225` (sketch):
```python
def forward_returns(close_df: pd.DataFrame, hold_days: list[int]) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for h in hold_days:
        out[h] = (close_df.shift(-h) / close_df - 1.0).iloc[:-h]
    return out
```

**After** (delete the wrapper):
```python
from analysis_v2.factors import compute_forward_returns
# ...
fr = compute_forward_returns(close_df, periods=hold_days)
```

### Migration policy (for the eventual PR, NOT this spec)

- Migration is **opt-in per script**. No batch rewrite in this PR.
- New scripts MUST use `compute_forward_returns()` (AGENTS.md §5c "禁止事项" should be amended in a follow-up).
- Existing scripts can keep their inline code; we will not break them.

---

## 8. CLI / API Integration

### Recommendation: **YES**, expose via `analysis_v2.api`.

### Rationale

`api.py` is the official "Agent's first stop". It already exposes:
- `load_factors()`
- `load_market_data()`
- `evaluate_factors(...)` 
- `quick_eval(...)`

All four are heavyweight. `compute_forward_returns()` is the first *pure* utility in `api.py` — but that's fine; agents wanting to compute returns from a `close` panel they already loaded via `load_market_data()` currently fall through to `close.pct_change().shift(-1)`. Exposing it removes that escape hatch.

### Re-export

In `analysis_v2/api.py`:

```python
from .factors import compute_forward_returns  # add to existing急加载 imports block
```

Add `compute_forward_returns` to `__all__`.

### `do()` routing

Optional. `do("forward_returns", close_panel=..., periods=[...])` is awkward because `close_panel` is not JSON-serializable. **Recommendation**: do NOT add a `do()` route. Direct `from analysis_v2.api import compute_forward_returns` is fine. The `do()` dispatcher is best reserved for stateful, name-routed tasks (factor_availability, factor_load). Pure transforms don't benefit from the routing layer.

### CLI

**None.** No CLI command. This is a Python utility, not a user-facing CLI surface. Adding `analysis-v2 factor forward-returns` would mean re-reading close from disk, which defeats the purpose (callers already have the close panel in memory).

---

## 9. Risks & Tradeoffs

### Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| User passes a non-day-frequency panel (e.g., monthly close). Function computes "p-period forward return" regardless of frequency — semantics may surprise. | Low | Documented: function does not inspect frequency, only position. Caller's responsibility. (Match §10.) |
| Multi-period forward returns produce spurious overlap in observed samples — but this is an *evaluation/hypothesis-test* concern, not a *computation* concern. | Low | Out of scope — `FactorEval.significance()` already handles overlap; this function just produces the panel. |
| Sort on each call: `sort_index(axis=0)` is `O(n log n)`. For 1M-row panel ~50–200ms. | Low | Documented as defensive sort; if caller pre-sorts, can be skipped later (spec'd as future optimization). Not in scope now. |
| `bool` accepted as `int` because `isinstance(True, int) == True`. | None | Acceptable Python convention. `True == 1` produces a valid 1-period return. Not worth rejecting. |
| Periods `=[1, 1]` produces a single-key dict. | None | Standard Python dict behavior; documented. |

### Tradeoffs

| Decision | Chosen | Alternative (rejected) |
|---|---|---|
| Default periods | `[1, 5, 10, 20]` | `[1, 5, 21]` (matches `daily_returns` window). We match `factor_cache` defaults which is what users expect. |
| Truncate tail | `iloc[:-p]` (drop last p rows) | `dropna(how="all")` — would also drop leading NaN rows; that's a caller's data-cleaning concern, not this function's job. Reject to keep semantics clean and predictable. |
| Validation strictness | Raise on empty / non-positive periods | Return empty dict silently — rejected; users will be confused by downstream `KeyError: 1` later. |
| Index handling | `sort_index(axis=0)` defensively | Trust caller's input. We sort defensively because `shift` semantics depend on row order, and silent wrong-number results are the worst kind of bug. |
| Path location | `factors/forward_returns.py` | `core/forward_returns.py` — wrong layer (core = storage). Rejected. |
| Caching | None (caller's responsibility) | LRU cache keyed by `id(close_panel)` — rejected, identity-key caching has surprising semantics (`close.iloc[5:]` would shadow the cached result). |

### No new dependencies

The function uses only `pandas` (already core). No scipy, no numpy directly.

### No backward-compatibility issues

New file, additive only. No existing symbol touched. Re-export into `factors/__init__.py` `__all__` adds a name, never renames or removes one.

### Pure function

- No module-level state.
- No I/O (no disk, no network, no logging side effects).
- Inputs not mutated.
- Deterministic for a given input.

---

## 10. Out of Scope (explicitly NOT doing)

- **No caching layer.** Every call recomputes. `FactorCache.daily_returns()` keeps an internal cache, but this function does not (no state, pure).
- **No automatic loading of close data.** Caller provides `close_panel`. We do not call `FactorCache.load_market_panel()` internally. That's `load_market_data()`'s job in `api.py`.
- **No column-name normalization.** We do not call `core.field_mapping.normalize_symbol()`. Columns are passed through as-is.
- **No frequency detection.** We do not inspect `pd.infer_freq()` or assume 'B' / 'D'. The function works on any sorted index, including ints. Documented as a non-feature.
- **No dropna on the output.** Leading NaN rows are kept; trailing NaN rows are *physical* (drop because the future is unknown), but mid-panel NaN from sparse columns is allowed and propagated.
- **No multi-index / multi-asset-class support.** Input is `date × symbol`, period. If a caller has a hierarchical column, they can flatten before calling.
- **No return-indexed / log-return variant.** Just `close[t+p] / close[t] - 1`. If someone wants log returns, they write `np.log(out[p] + 1.0)` themselves. Documented.
- **No benchmark-relative returns.** Pure forward returns only. Beta-adjusted, excess, residualized returns belong in `evaluation/`cf. `FactorEval.long_short()`).
- **No CLI subcommand.** See §8 for rationale.
- **No `do()` route.** See §8 for rationale.
- **No AGENTS.md update for §5c.** Defer to follow-up PR — this spec only covers the new function. (Marked for follow-up.)
- **No mass migration of the 209 scripts.** Migration is opt-in per script. This spec delivers the function; a separate ticket will track script conversion.

---

## Appendix A — Related Code References

- `analysis_v2/core/factor_cache.py:191-220` — `with_returns()` (instance-bound). The pattern this function extracts.
- `analysis_v2/core/factor_cache.py:222-268` — `daily_returns()` (instance-bound, with caching and quality filters). Different semantics (this is *backward* returns anyway).
- `scripts/research/momentum_ic_comparison.py:154-161` — `forward_returns_from_close()`. Already a custom wrapper; this function generalizes it.
- `scripts/backtest_robotics_signal.py:217+` — `forward_returns()`. Same pattern, parameterized by `hold_days`.
- `analysis_v2/factors/__init__.py:249-285` — Re-export急加载 block, where this function's re-export goes.
- 27 confirmed inline occurrences of `close.pct_change().shift(-1)` in `scripts/` (see §7 table).

## Appendix B — Sign-off checklist (for implementing PR)

- [ ] File `analysis_v2/factors/forward_returns.py` created.
- [ ] `factors/__init__.py` re-exports updated.
- [ ] `analysis_v2/api.py` re-exports `compute_forward_returns`.
- [ ] `tests/factors/test_forward_returns.py` created with 9 tests.
- [ ] `ruff check analysis_v2/factors/forward_returns.py tests/factors/test_forward_returns.py` clean.
- [ ] `mypy analysis_v2/factors/forward_returns.py` clean.
- [ ] `pytest tests/factors/test_forward_returns.py -v` all green.
- [ ] `pytest -v -m "not slow"` previously-green suite still green (no regressions from the `__init__.py` edit).
- [ ] Docstring examples manually verified in a REPL.
- [ ] Sample migration of ONE script (e.g. `scripts/research/momentum_half_life.py:284`) as smoke test.

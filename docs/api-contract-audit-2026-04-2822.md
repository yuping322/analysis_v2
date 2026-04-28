# API Contract Audit Report

**Date:** 2026-04-28
**Auditor:** Scheduled API Contract Audit Task
**Scope:** `data/` layer and `factors/` layer interface contracts
**Audit Directions Selected:** Data source contracts, Factor registration contracts, Return type consistency, Error type consistency

---

## Executive Summary

This audit examined the API contract layer of analysis_v2 through static analysis of approximately 15 key source files. The audit identified **11 issues** across 4 severity levels (P0-P3). Two P0 issues represent actual contract violations that will cause incorrect behavior at runtime. Several P1-P2 issues represent architectural inconsistencies that increase maintenance burden and risk future bugs.

| Severity | Count | Description |
|----------|-------|-------------|
| P0       | 2     | Contract violations that cause incorrect behavior |
| P1       | 3     | Signature/behavior mismatches that affect reliability |
| P2       | 3     | Duplicate definitions, hard-coded dependencies, format inconsistency |
| P3       | 3     | Inconsistent decoration, optional parameter mismatches |

---

## Findings

### P0: `get_ah_premium` Ignores `symbol`, `start_date`, and `end_date` Parameters

**File:** `data/akshare_adapter.py:1461-1502`

The `get_ah_premium` method accepts `symbol`, `start_date`, and `end_date` parameters per the AbstractDataSource contract, but the implementation calls `ak.ah_market()` which returns a static snapshot of all AH premium data without any filtering by symbol or date range.

```python
def get_ah_premium(self, symbol, start_date, end_date):
    df = ak.ah_market()  # Returns ALL data, ignores all parameters
    return df
```

**Impact:** Any caller passing a specific symbol or date range will receive all data, potentially leading to incorrect analysis, performance issues, and misleading results. The contract says "get AH premium for this stock" but the implementation returns "get all AH premium data".

**Recommendation:** Filter the returned DataFrame by `symbol` column and by date range before returning.

---

### P0: 35+ MockDataSource Extension Methods Return Empty Stubs

**File:** `data/mock_adapter.py:1856-1983`

The MockDataSource provides realistic mock data for core methods (行情, 估值, 财务) but returns empty DataFrame/List/Dict stubs for all extension category methods:

- 交易事件 (7 methods): `get_dragon_tiger_list`, `get_dragon_tiger_summary`, `get_limit_up_pool`, `get_limit_down_pool`, `get_limit_stats`, `get_limit_list`, `get_block_deal`, `get_block_deal_summary`
- 公司事件 (7 methods): `get_equity_pledge`, `get_restricted_release`, `get_goodwill_data`, `get_repurchase_data`, `get_performance_forecast`, `get_performance_express`, `get_institutional_research`
- 板块与概念 (6 methods): `get_concept_list`, `get_concept_constituents`, `get_stock_industry`, `get_name_history`, `get_st_stocks`
- 基金与可转债 (9 methods): `get_etf_list`, `get_etf_hist`, `get_fund_nav`, `get_convert_bond_list`, `get_convert_bond_hist`, `get_fund_portfolio`, `get_lof_list`
- 宏观扩展 (11 methods): `get_cpi_data`, `get_ppi_data`, `get_pmi_index`, `get_m2_supply`, `get_gdp`, `get_gold_price`, `get_crude_oil`, `get_shibor_rate`, `get_social_financing`, `get_foreign_trade`, `get_currency_exchange_rate`, `get_macro_series`
- 股东深度 (4 methods): `get_top_shareholders`, `get_top10_float_shareholders`, `get_institution_holdings`, `get_shareholder_changes`

**Impact:** Tests that rely on MockDataSource for these extension methods will receive empty data, making it impossible to test factor computations or analysis that depend on these data sources. The mock is only useful for a subset of the interface.

**Recommendation:** Implement realistic mock data generation for at least the most commonly-used extension methods, following the existing pattern in `data/mock_adapter.py` where mock data is generated deterministically from a seed.

---

### P1: `FetchMixin.fetch_valuation` Signature Mismatch

**File:** `factors/base.py:45-54`

`FetchMixin.fetch_valuation` calls `ds.get_valuation(symbol, end_date=end_date)`, passing only `end_date`. However, `AbstractDataSource.get_valuation` is defined with both `start_date` and `end_date` parameters:

```python
# AbstractDataSource contract:
def get_valuation(self, symbol, start_date=None, end_date=None): ...

# FetchMixin implementation (only passes end_date):
def fetch_valuation(self, symbol, end_date=None):
    return ds.get_valuation(symbol, end_date=end_date)  # start_date never passed
```

**Impact:** Factors using `fetch_valuation` cannot request a date range; they always get all data from the beginning. This limits the utility of the factor system and may cause performance issues for stocks with long valuation histories.

**Recommendation:** Add `start_date` parameter to `fetch_valuation` and pass it through to `ds.get_valuation`.

---

### P1: `get_analyst_forecast` Returns Single-Row DataFrame, Not Time Series

**File:** `data/akshare_adapter.py:1577-1608`

The abstract contract documents `get_analyst_forecast` as returning a time series DataFrame indexed by date. However, the AKShare implementation sets all rows to today's date:

```python
df["date"] = pd.Timestamp.today().normalize()  # All rows get today's date
df = self._set_datetime_index(df, "date")
```

**Impact:** The returned DataFrame has a non-unique DatetimeIndex (all rows have the same date), which will cause issues for any time-series analysis or merge operations. The docstring promises a time series but delivers a cross-sectional snapshot.

**Recommendation:** Use a meaningful date column from the source data (e.g., report date or forecast publication date) as the index, or document that this is a cross-sectional endpoint.

---

### P1: `get_index_components` Return Format Inconsistent

**Files:** `data/akshare_adapter.py:985-1015`, `data/mock_adapter.py:1078-1125`

The two implementations return stock codes in different formats:

- **MockDataSource** returns codes with `.XSHG/.XSHE` suffix: `"600001.XSHG"` (line 1123)
- **AKShareDataSource** normalizes codes via `_normalize_symbol`, which strips the suffix: `"600001"` (line 1010)

**Impact:** Code that calls `get_index_components` cannot reliably depend on the format of returned codes. If the default data source is switched from mock to AKShare (or vice versa), downstream code parsing stock codes may break.

**Recommendation:** Standardize the return format in `AbstractDataSource.get_index_components` docstring to specify either "6-digit codes" or "codes with exchange suffix", and ensure all implementations comply.

---

### P2: `EmptyDataError` Defined Twice with Different Base Classes

**Files:** `core/interfaces/_shared.py:50-52`, `core/interfaces/exceptions.py:193`

```python
# _shared.py (line 50):
class EmptyDataError(Exception):
    """返回数据为空错误"""
    pass

# exceptions.py (line 193):
class EmptyDataError(StockMinuteValidationError):
    pass
```

`_shared.EmptyDataError` inherits from `Exception` directly, while `exceptions.EmptyDataError` inherits from `StockMinuteValidationError`. Both are imported in `core/interfaces/__init__.py`.

**Impact:** Code catching `EmptyDataError` may catch different exception types depending on which import path is used. A `try/except EmptyDataError` using the `_shared` import will not catch exceptions raised using the `exceptions` definition.

**Recommendation:** Unify to a single definition. The `_shared` version is more appropriate as a general-purpose exception, while the `exceptions` version should be removed or aliased.

---

### P2: `check_numeric_columns` Has Hard-Coded Module Dependency

**File:** `core/interfaces/_quality.py:58`

```python
def check_numeric_columns(df, columns):
    from .market_data.get_stock_minute.validator import StockMinuteValidationError
```

The `_quality` module is supposed to provide reusable data quality checks, but `check_numeric_columns` has a hard-coded import of a specific submodule's exception class.

**Impact:** This creates a circular or unnecessary dependency from a general-purpose quality module to a specific data interface. It also makes `_quality.py` harder to test in isolation and prevents reuse in contexts where `get_stock_minute` is not available.

**Recommendation:** Import the exception from the shared `exceptions.py` module (e.g., `from .exceptions import InterfaceError`) or define a new `NumericTypeError` in `_shared.py`.

---

### P2: `get_index_components` in AbstractDataSource Takes `date` as Optional

**File:** `data/abstract_data_source.py` (AbstractDataSource definition)

The `date` parameter is `Optional[str] = None` in the abstract method, but the AKShare implementation requires `date` for the `ak.index_stock_cons(symbol=ak_symbol)` call. If `date` is None, the behavior is undefined.

**Impact:** Callers passing `date=None` may get unexpected results or errors depending on which implementation is active.

**Recommendation:** Clarify in the abstract method docstring whether `date=None` means "use latest" and ensure implementations handle the None case consistently.

---

### P3: `@cached_fetch` Decorator Inconsistently Applied

**File:** `data/fetcher.py`

Most functions in `fetcher.py` are decorated with `@cached_fetch`, but all extension data functions (lines 768-1041) are NOT decorated:

- Without `@cached_fetch`: `get_dragon_tiger_list`, `get_concept_list`, `get_etf_list`, `get_cpi_data`, `get_top_shareholders`, and ~50 others.
- With `@cached_fetch`: `get_stock_daily`, `get_valuation`, `get_index_daily`, `get_bond_yield`, and ~20 others.

**Impact:** Calls to extension data functions bypass the caching layer entirely. If the user switches to a data source with slow API responses, extension data calls will be consistently slow with no way to opt into caching.

**Recommendation:** Either apply `@cached_fetch` consistently to all fetcher functions, or document the rationale for which functions should and should not be cached.

---

### P3: `date` Parameter Optional in Abstract, Required in Some Implementations

Several abstract methods declare `date` as `Optional[str] = None` but implementations may require it:

- `get_stock_minute(date)` - abstract says optional, but minute data inherently requires a specific date
- `get_call_auction(date)` - same issue
- `get_market_spot(date)` - same issue

**Impact:** Callers may pass `date=None` expecting a default behavior that the implementation cannot provide, leading to errors or unexpected results.

**Recommendation:** Either make `date` required in the abstract contract, or ensure all implementations provide a sensible default (e.g., "today").

---

### P3: `_shared.RequiredColumnsError` Defined Twice

**Files:** `core/interfaces/_shared.py:45`, `core/interfaces/exceptions.py:181`

```python
# _shared.py (line 45):
class RequiredColumnsError(Exception):
    """必需列缺失错误"""
    pass

# exceptions.py (line 181):
class RequiredColumnsError(InterfaceError):
    """Missing required columns in result DataFrame."""
    pass
```

Similar to `EmptyDataError`, this exception is defined in two places with different base classes.

**Impact:** Same as `EmptyDataError` — exception catching behavior depends on import path.

**Recommendation:** Unify to a single definition.

---

## Contract Tests

Five test classes with 14 test cases have been written to verify key API contracts:

**File:** `tests/test_api_contracts.py`

| Test Class | Coverage |
|---|---|
| `TestAbstractDataSourceContracts` | Verifies MockDataSource implements all abstract methods with matching signatures; tests `get_ah_premium` symbol filtering |
| `TestFactorResultContracts` | Verifies `to_wide()`, `to_long()`, `to_panel()`, `summary()` return correct types with expected keys |
| `TestErrorTypeContracts` | Detects `EmptyDataError` duplication; verifies `_shared.EmptyDataError` base class; checks for hard-coded imports in `_quality.py` |
| `TestDataSourceContextContract` | Verifies singleton behavior, AbstractDataSource type, and required method presence |
| `TestFetcherContract` | Verifies core fetcher functions have `@cached_fetch` decorator |

---

## Appendix: Files Examined

| File | Lines | Purpose |
|------|-------|---------|
| `data/abstract_data_source.py` | ~650 | Abstract interface defining 67+ methods |
| `data/akshare_adapter.py` | ~2400 | Primary AKShare data source implementation |
| `data/mock_adapter.py` | ~2000 | Mock data source for testing |
| `data/fetcher.py` | ~1040 | Convenience wrapper functions |
| `data/__init__.py` | ~50 | Re-exports and auto-initialization |
| `factors/base.py` | ~200 | FactorBase, FetchMixin, FactorRegistry, ExpressionFactor |
| `factors/api/core.py` | ~150 | FactorAPI entry point |
| `factors/api/query.py` | ~100 | QueryBuilder chain interface |
| `factors/api/result.py` | ~80 | FactorResult multi-format container |
| `factors/api/cached.py` | ~60 | CachedFactorAPI / CachedQueryBuilder |
| `core/cache/manager.py` | ~50 | FactorCacheManager |
| `core/cache/store.py` | ~200 | FactorStore with parquet/DuckDB |
| `core/interfaces/_shared.py` | ~424 | Shared validation primitives, InterfaceBuilder |
| `core/interfaces/_quality.py` | ~99 | Data quality check functions |
| `core/interfaces/exceptions.py` | ~195 | Exception class hierarchy |
| `core/interfaces/__init__.py` | ~30 | Re-exports validators |
| `core/types.py` | ~50 | TypedDict definitions |

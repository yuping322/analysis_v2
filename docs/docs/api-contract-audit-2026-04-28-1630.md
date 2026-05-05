# API Contract Audit Report

**Date**: 2026-04-28 16:30
**Auditor**: Scheduled Task (automated)
**Scope**: data/ layer, factors/ layer, core/cache/ layer

## Audit Directions

This audit focused on three directions:

1. **Data Source Contract Compliance**: AbstractDataSource interface vs. implementation adapters
2. **Return Type Consistency**: Factor return type annotations vs. actual behavior
3. **Error Type Consistency**: Exception hierarchy and error message uniformity

---

## 1. Data Source Contract Issues

### Issue 1.1: AbstractDataSource Interface Explosion [P0]

**Location**: `data/abstract_data_source.py`

`AbstractDataSource` has grown to **60+ abstract methods** across 12 categories:
- Market data (4), Valuation (3), Financial (3), Index & Industry (5)
- Macro & Sentiment (5), Auxiliary (3), Trading Events (7)
- Corporate Events (7), Sectors & Concepts (5), Funds & Convertible Bonds (7)
- Macro Extensions (12), Shareholder Depth (4)

This violates the **Interface Segregation Principle** (ISP). Every implementation adapter must define all 60+ methods regardless of capability. The consequence is visible in `TushareDataSource`, which implements ~40 methods as no-op stubs (returning empty `DataFrame()`, `[]`, or `{}`), making the stub/real distinction invisible at the interface level.

**Recommendation**: Split `AbstractDataSource` into focused interfaces:
- `IOHLVCDataSource` (daily, batch, minute, auction)
- `IValuationDataSource` (stock, index, batch)
- `IFinancialDataSource` (financial, indicators, dividend)
- `IIndexIndustryDataSource` (index, industry)
- `IMacroDataSource` (bond, north money, money flow, macro)
- `IAuxiliaryDataSource` (calendar, stock info, margin)
- Optional interfaces for trading events, corporate events, sectors, funds, shareholder depth

Adapters implement only what they support; `AutoDataSource` composes them.

### Issue 1.2: AutoDataSource Hardcoded Empty Returns Bypass Routing [P1]

**Location**: `data/router.py`, lines 231, 359, 377, 380, 383, 410, 413, 428, 431

Nine methods in `AutoDataSource` bypass `_try_sources()` and return empty results directly:

| Method | Line | Return |
|--------|------|--------|
| `get_call_auction` | 231 | `pd.DataFrame()` |
| `get_name_history` | 359 | `pd.DataFrame()` |
| `get_convert_bond_hist` | 377 | `pd.DataFrame()` |
| `get_fund_portfolio` | 380 | `pd.DataFrame()` |
| `get_lof_list` | 383 | `pd.DataFrame()` |
| `get_social_financing` | 410 | `pd.DataFrame()` |
| `get_foreign_trade` | 413 | `pd.DataFrame()` |
| `get_institution_holdings` | 428 | `pd.DataFrame()` |
| `get_shareholder_changes` | 431 | `pd.DataFrame()` |

Some of these methods have real implementations in adapter layers (e.g., `AKShareDataSource.get_social_financing` has a full implementation at line 2285). The hardcoded returns mean `AutoDataSource` never tries these implementations even when they exist.

**Fix**: Replace `return pd.DataFrame()` with `return self._try_sources(...)` for all nine methods. Update `_METHOD_PRIORITY` to include sources that have real implementations.

### Issue 1.3: get_index_components Signature Mismatch [P2]

**Location**: `data/abstract_data_source.py:306` vs. `data/fetcher.py:368`

`AbstractDataSource.get_index_components` declares `date: str` as **required**:

```python
def get_index_components(self, index_symbol: str, date: str) -> List[str]:
```

But `fetcher.get_index_components` declares `date: Optional[str] = None`:

```python
def get_index_components(index_symbol: str, date: Optional[str] = None) -> List[str]:
```

When `date=None` is passed, the fetcher forwards `None` to the abstract method, which expects a non-None `str`. This is a silent contract violation that may cause `TypeError` or unexpected behavior in implementations that don't handle `None`.

**Fix**: Align the abstract interface to `date: Optional[str] = None` or add a `None` guard in the fetcher before calling the abstract method.

### Issue 1.4: TushareDataSource Mass Stub Implementation [P1]

**Location**: `data/tushare_adapter.py`, lines 336-378

`TushareDataSource` implements ~40 abstract methods as single-line stubs:
- All trading event methods: `return pd.DataFrame()`
- All corporate event methods: `return pd.DataFrame()`
- All sector/concept methods: `return pd.DataFrame()` or `return {}`
- All fund methods: `return pd.DataFrame()`
- All macro extension methods: `return pd.DataFrame()`
- All shareholder depth methods: `return pd.DataFrame()`

While technically satisfying the abstract interface, this provides a false impression of capability. Callers using `TushareDataSource` directly will silently get empty results.

**Recommendation**: Consider raising `NotImplementedError` instead of returning empty results, so the router can properly skip these methods and the limitation is explicit.

---

## 2. Return Type Consistency Issues

### Issue 2.1: FactorBase.compute Declares pd.Series but Supports DataFrame [P2]

**Location**: `factors/base.py:96-101`

```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
```

The return type annotation is `pd.Series`. However, `compute_batch` (line 152) explicitly handles `pd.DataFrame` returns from `compute`:

```python
if isinstance(result, pd.DataFrame) and not result.empty:
```

Multi-output factors (MACD, KDJ, BOLL, ADX) return DataFrames. The annotation is misleading and type checkers will flag legitimate multi-output factors as type errors.

**Fix**: Change the return type to `Union[pd.Series, pd.DataFrame]` and update the docstring.

### Issue 2.2: ExpressionFactor.compute DataFrame Coercion [P3]

**Location**: `factors/base.py:296-297`

```python
if isinstance(result, pd.DataFrame):
    result = result.iloc[:, 0]
```

`ExpressionFactor.compute` silently coerces DataFrame results to Series by taking only the first column. This is inconsistent with the general `FactorBase.compute_batch` behavior that properly handles multi-column DataFrames. If an expression produces multiple columns, data is silently lost.

**Recommendation**: Log a warning when DataFrame results are coerced to Series, or raise an error suggesting the user use a custom factor class instead.

---

## 3. Error Type Consistency Issues

### Issue 3.1: Duplicate Exception Class Definitions [P2]

**Location**: `core/interfaces/exceptions.py` vs. `core/interfaces/_shared.py`

Both modules define the same exception class names:

| Exception | exceptions.py | _shared.py |
|-----------|--------------|------------|
| `ReturnTypeError` | Line 187-189 | Line 40-42 |
| `RequiredColumnsError` | Line 181-183 | Line 45-47 |
| `EmptyDataError` | Line 193-194 | Line 50-52 |

`exceptions.py` imports these with comments like "alias of _shared" but actually redefines them as independent classes. This means `isinstance(e, exceptions.EmptyDataError)` will be `False` for exceptions raised from `_shared.EmptyDataError`.

**Fix**: Import and re-export from `_shared.py` instead of redefining:
```python
from ._shared import ReturnTypeError, RequiredColumnsError, EmptyDataError
```

### Issue 3.2: Inconsistent Exception Hierarchy for Data Source Errors [P3]

The project has three parallel error handling approaches:
1. `core/interfaces/exceptions.py` — Validation errors (17+ specific subclasses)
2. `core/interfaces/_shared.py` — Shared validation primitives (6 exception types)
3. `data/akshare_adapter.py` — `_classify_error()` function returning strings ("retryable", "api_error", "unknown")

These are not integrated. Adapter-level error classification (retryable/api_error) is invisible to the interface-level validation exceptions.

**Recommendation**: Define a base `DataSourceError` with `error_type: Literal["retryable", "api_error", "unknown"]` attribute that both the adapter classification and interface validation can reference.

---

## 4. Type Annotation Problems

### Issue 4.1: Missing Type Annotations on AutoDataSource [P3]

**Location**: `data/router.py`

All `AutoDataSource` method signatures use untyped parameters (no type hints):
```python
def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
```

vs. `AbstractDataSource`:
```python
def get_stock_daily(self, symbol: str, start_date: Optional[str] = None, ...) -> pd.DataFrame:
```

This means `mypy` cannot verify that `AutoDataSource` matches `AbstractDataSource` signatures at the parameter level.

**Recommendation**: Add full type annotations to `AutoDataSource` methods, or use `typing.override` (Python 3.12+) to let the type checker verify signature compatibility.

### Issue 4.2: FactorStore Uses Python 3.10+ Syntax Without Version Guard [P3]

**Location**: `core/cache/store.py`, lines 36, 39, 138-139

```python
def __init__(self, lock_path: str | Path, timeout: float = 30.0):
```

The `str | Path` union syntax requires Python 3.10+. The `pyproject.toml` declares `requires-python = ">=3.8"`. This is a compatibility issue for Python 3.8/3.9 users.

**Fix**: Either update `requires-python` to `">=3.10"` or use `from __future__ import annotations` (already present in store.py at line 8, so this is actually fine — the annotations are only used in type positions, not at runtime).

---

## Summary of Findings

| Priority | Count | Category |
|----------|-------|----------|
| P0 | 1 | Interface Segregation (AbstractDataSource explosion) |
| P1 | 2 | AutoDataSource routing bypass, Tushare mass stubs |
| P2 | 4 | Signature mismatch, return type inconsistency, duplicate exceptions |
| P3 | 3 | Type annotations, exception hierarchy, minor consistency |

## Repair Priority and Recommendations

### Immediate (P0)
1. **Plan Interface Refactoring**: Design a phased ISP-compliant split of `AbstractDataSource`. Start by identifying which categories have the most divergence between implementations.

### Short-term (P1)
2. **Fix AutoDataSource Hardcoded Returns**: Replace direct `return pd.DataFrame()` with `_try_sources()` calls for the 9 affected methods. This is a mechanical fix with no architectural risk.
3. **Address Tushare Stubs**: Change stub implementations to raise `NotImplementedError` so the router properly skips them. Update `_METHOD_PRIORITY` accordingly.

### Medium-term (P2)
4. **Fix get_index_components Signature**: Make `date` optional in `AbstractDataSource` or add a guard in the fetcher.
5. **Fix FactorBase.compute Return Type**: Update annotation to `Union[pd.Series, pd.DataFrame]`.
6. **Deduplicate Exception Classes**: Import from `_shared.py` instead of redefining in `exceptions.py`.
7. **Add Type Annotations to AutoDataSource**: Ensure parameter types match `AbstractDataSource`.

### Long-term (P3)
8. **Unify Error Handling**: Create a `DataSourceError` base class with error type classification.
9. **Add ExpressionFactor Warning**: Warn when DataFrame results are silently coerced to Series.

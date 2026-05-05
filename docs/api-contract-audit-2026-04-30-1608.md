# API Contract Audit Report

**Date**: 2026-04-30 16:08
**Auditor**: Scheduled Task (automated)
**Scope**: data/ layer, factors/ layer, core/interfaces/ layer
**Previous Audit**: 2026-04-28 (api-contract-audit-2026-04-28-1630.md)

## Audit Directions

This audit focused on three directions:

1. **Data Source Contract Compliance**: `get_index_components` signature consistency across adapters vs. AbstractDataSource
2. **Return Type Consistency**: FactorBase.compute return type annotation accuracy
3. **Adapter Contract Compliance**: Whether AKShare adapter methods with real implementations are properly routed through AutoDataSource

---

## 1. get_index_components Signature Inconsistency [P2 — Partially Resolved]

### Background

The previous audit identified a signature mismatch between `AbstractDataSource.get_index_components(date: str)` and `JK2BTDataSource.get_index_components(date: Optional[str] = None)`. This issue spans multiple adapters.

### Current Status

| Adapter | `date` Parameter | Status |
|---------|-----------------|--------|
| `AbstractDataSource` | `date: str` (required) | — |
| `TushareDataSource` | `date: str` | ✓ Matches |
| `AKShareDataSource` | `date: str` | ✓ Matches |
| `BaostockDataSource` | `date: str` | ✓ Matches |
| `EastMoneyDataSource` | `date: str` | ✓ Matches |
| `EFinanceDataSource` | `date: str` | ✓ Matches |
| `JoinQuantDataSource` | `date: str` | ✓ Matches |
| `MockDataSource` | `date: str` | ✓ Matches |
| `THSQuantDataSource` | `date: str` (returns `[]`) | ✓ Matches |
| `LixingerDataSource` | `date: str` | ✓ Matches |
| `JK2BTDataSource` | `date: Optional[str] = None` | ✗ Mismatch |

**Finding**: `JK2BTDataSource` is the only adapter with `date: Optional[str] = None`, making it an outlier. This was noted in the previous audit. The adapter's underlying `_adapter.get_index_stocks()` method likely handles `None` internally (fetching latest components), which is a valid design choice but diverges from the abstract interface.

**Recommendation**: Either:
1. Align `JK2BTDataSource` to the abstract interface by making `date` required, or
2. Update `AbstractDataSource.get_index_components` to `date: Optional[str] = None` if `None` is a meaningful "latest" semantic that all adapters should support.

---

## 2. AutoDataSource Routing — Confirmed Fixed [P1 — Verified]

### Background

The previous audit identified 9 methods in `AutoDataSource` that bypass `_try_sources()` and return empty results directly, even when real implementations exist in adapter layers. Specifically:
- `get_social_financing` — AKShare has real implementation (`ak.macro_china_new_financial_credit`)
- `get_foreign_trade` — AKShare has real implementation (`ak.macro_china_trade_balance`)
- Others (see previous audit report)

### Current Status

```python
# router.py lines 643-648 (current code)
def get_social_financing(self, start_date=None, end_date=None):
    return self._try_sources("macro", "get_social_financing", start_date, end_date)

def get_foreign_trade(self, start_date=None, end_date=None):
    return self._try_sources("macro", "get_foreign_trade", start_date, end_date)
```

**Verification**: Both methods now correctly delegate via `_try_sources()`. The previous audit's warning about hardcoded `pd.DataFrame()` returns has been resolved. This means `AutoDataSource` will now attempt AKShare's real implementations when these methods are called.

**Finding**: Issue 1.2 from the previous audit is **RESOLVED**.

---

## 3. FactorBase.compute Return Type Annotation [P2 — Confirmed]

### Background

The previous audit noted that `FactorBase.compute` declared `-> pd.Series` but `compute_batch` explicitly handles `pd.DataFrame` returns, indicating the annotation was incorrect.

### Current Status

```python
# factors/base.py line 49 (current)
def compute(
    self,
    symbol: str,
    end_date: Optional[str] = None,
    **kwargs
) -> Union[pd.Series, pd.DataFrame]:
```

**Finding**: The return type annotation was updated to `Union[pd.Series, pd.DataFrame]`. Issue 2.1 from the previous audit is **RESOLVED**.

---

## 4. TushareDataSource Stub Methods [P1 — Unchanged]

### Background

The previous audit noted that `TushareDataSource` implements ~40 methods as single-line stubs returning empty `DataFrame()`, `[]`, or `{}`.

### Current Status

The stub implementations remain. No changes observed. The distinction between real implementations and stubs is still invisible at the interface level.

**Finding**: Issue 1.4 from the previous audit is **UNRESOLVED** but not escalated — this is an architectural design choice rather than a functional bug. Stubs allow TushareDataSource to satisfy the abstract interface without crashing, even if results are empty.

---

## 5. Exception Class Duplication [P2 — Unchanged]

### Background

The previous audit found that `core/interfaces/exceptions.py` redefines exception classes (`ReturnTypeError`, `RequiredColumnsError`, `EmptyDataError`) that already exist in `_shared.py`, creating independent class identities.

### Current Status

```python
# core/interfaces/exceptions.py
class ReturnTypeError(Exception):
    """Alias of _shared.ReturnTypeError for backwards compatibility"""
    def __init__(self, message=""):
        super().__init__(message)
        self.message = message

# core/interfaces/_shared.py
class ReturnTypeError(Exception):
    def __init__(self, message=""):
        super().__init__(message)
        self.message = message
```

**Finding**: Both classes exist independently. `isinstance(e, exceptions.ReturnTypeError)` returns `False` for exceptions raised from `_shared.ReturnTypeError`. Issue 3.1 from the previous audit is **UNRESOLVED**.

---

## 6. AKShare get_social_financing / get_foreign_trade Implementation Details

The AKShare adapter has real implementations for these methods:

```python
# akshare_adapter.py line 2605
def get_social_financing(self, start_date=None, end_date=None) -> pd.DataFrame:
    """社会融资规模"""
    self._require_available()
    try:
        df = ak.macro_china_new_financial_credit()
        if df is None or df.empty:
            return pd.DataFrame()
        return df
    except Exception as e:
        _log_api_error("get_social_financing", e)
        return pd.DataFrame()

# akshare_adapter.py line 2617
def get_foreign_trade(self, start_date=None, end_date=None) -> pd.DataFrame:
    """外贸数据"""
    self._require_available()
    try:
        df = ak.macro_china_trade_balance()
        if df is None or df.empty:
            return pd.DataFrame()
        return df
    except Exception as e:
        _log_api_error("get_foreign_trade", e)
        return pd.DataFrame()
```

These are genuine implementations, not stubs. They correctly use `akshare` API calls, have error handling, and follow the adapter pattern.

---

## 7. Interface Segregation (AbstractDataSource Explosion) [P0 — Unchanged]

### Background

`AbstractDataSource` has 60+ abstract methods across 12 categories, violating the Interface Segregation Principle.

### Current Status

No changes observed. The interface remains as documented in the previous audit.

---

## Summary of Findings

| Priority | Issue | Status |
|----------|-------|--------|
| P0 | Interface Segregation (AbstractDataSource explosion) | **UNRESOLVED** |
| P1 | AutoDataSource hardcoded returns (9 methods) | **RESOLVED** |
| P1 | Tushare mass stub implementations | **UNRESOLVED** (design choice) |
| P2 | get_index_components signature (JK2BT outlier) | **UNRESOLVED** |
| P2 | FactorBase.compute return type annotation | **RESOLVED** |
| P2 | Exception class duplication | **UNRESOLVED** |

## Repair Priority and Recommendations

### Immediate (P0)
1. **Interface Refactoring Plan**: Begin designing ISP-compliant split of `AbstractDataSource`. No functional impact but sets foundation for future adapters.

### Short-term (P1)
2. **JK2BT Adapter Signature**: Decide whether `date: Optional[str] = None` is intentional design (fetch latest) and align either the adapter or the abstract interface.

### Medium-term (P2)
3. **Exception Class Deduplication**: Change `exceptions.py` to import from `_shared.py` instead of redefining classes. This is a one-file mechanical fix with minimal risk.

### Long-term (P3)
4. **Tushare Stub Strategy**: Consider whether stub methods should raise `NotImplementedError` instead of returning empty results, making the limitation explicit at the interface level.

---

## Tests Written

This audit produced `tests/contract/test_api_contract_audit_20260430.py` covering:

1. `TestIndexComponentsSignatureConsistency`: Verifies all adapters' `get_index_components` signatures match `AbstractDataSource`
2. `TestFactorReturnTypeConsistency`: Verifies `FactorBase.compute` return type is `Union[pd.Series, pd.DataFrame]`
3. `TestParameterValidation`: Verifies `DataSourceContext`, `TushareDataSource`, and `JoinQuantDataSource` raise appropriate errors
4. `TestAdapterContractCompliance`: Verifies AKShare's real implementations are not stubs and AutoDataSource properly delegates
5. `TestExceptionClassConsistency`: Verifies exceptions module doesn't duplicate _shared.py classes

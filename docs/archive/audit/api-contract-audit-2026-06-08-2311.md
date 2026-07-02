# API Contract & Type Safety Audit Report

**Date**: 2026-06-08 23:11
**Branch**: `api-contract-audit-20260607-2304`
**Base**: `pre-factor-vectorization` @ `7d82418`
**Auditor**: Scheduled task (claude-3p agent)

---

## 1. Audit Scope

Three audit directions selected at random:

| Direction | Status | Findings |
|-----------|--------|----------|
| **Data source contract** (`AbstractDataSource`) | ✅ Covered | 8 signature/return-type mismatches across 5 implementations |
| **Return type consistency** (factors + adapters) | ✅ Covered | `JoinQuantDataSource` missing return annotations on 2 methods |
| **Error type & error message consistency** | ✅ Covered | `data/` layer has 13 `RuntimeError` raises; only 3 uses of `DataSourceError` hierarchy |
| **API breaking changes** (recent commits) | ✅ Reviewed | Merge `238382e` switched `RuntimeError` → `DataSourceUnavailableError` (forward-compatible); `NotImplementedError` → `pd.DataFrame()` (semantic change) |

### Out-of-scope (not audited this round)

- Cache interface contract (`CacheManager` / `CacheStore`)
- FactorRegistry thread safety
- Parameter validation in public APIs

---

## 2. Inventory

### 2.1 Data Source Implementations Found

| Adapter | Module | Inherits AbstractDataSource | Has all 66 abstract methods? |
|---------|--------|------------------------------|------------------------------|
| `AKShareDataSource` | `data/akshare_adapter.py` | ✅ | ✅ |
| `BaoStockDataSource` | `data/baostock_adapter.py` | ✅ | ✅ (extra `max_quarters` on `get_financial`) |
| `BigQuantDataSource` | `data/bigquant_data_adapter.py` | ✅ | ✅ |
| `EastMoneyDataSource` | `data/eastmoney_adapter.py` | ✅ | ✅ |
| `EFinanceDataSource` | `data/efinance_adapter.py` | ✅ | ✅ |
| `Jk2btDataAdapter` | `data/jk2bt_data_adapter.py` | ✅ | ✅ |
| `JoinQuantDataSource` | `data/joinquant_adapter.py` | ✅ | ✅ (missing return annotations on 2 methods) |
| `JoinQuantCLIAdapter` | `data/joinquant_cli_adapter.py` | ✅ | ✅ (3 methods with mismatched params) |
| `LixingerDataSource` | `data/lixinger_adapter.py` | ✅ | ✅ (`get_st_stocks` returns `list` instead of `list[str]`) |
| `MockDataSource` | `data/mock_adapter.py` | ✅ | ✅ |
| `MootdxDataSource` | `data/mootdx_adapter.py` | ✅ | ✅ |
| `RiceQuantDataSource` | `data/ricequant_adapter.py` | ✅ | ✅ |
| `StorageDataSource` | `data/storage.py` | ✅ (dynamic stub generation) | ⚠️ 19 abstract methods dynamically stubbed at import time |
| `THSQuantDataSource` | `data/thsquant_adapter.py` | ✅ | ✅ (`get_trading_calendar` missing `count`) |
| `TickFlowDataSource` | `data/tickflow_adapter.py` | ✅ | ✅ |
| `TushareDataSource` | `data/tushare_adapter.py` | ✅ | ✅ |
| `AutoDataSource` | `data/router.py` | ✅ (dynamic method injection) | ⚠️ 66 methods dynamically generated |

### 2.2 Custom Exception Types Defined

```
AnalysisV2Error                            # Exception
├── DataSourceError
│   └── DataSourceUnavailableError
├── FactorError
└── CacheError
    └── LockTimeoutError

(separate root classes)
SchemaValidationError                       # Exception
FactorComputeError                          # Exception
ValidationError                             # Exception
```

---

## 3. Contract Violations Found

### 3.1 P1 — Return-Type Annotation Gaps (Silent Contract Drift)

**Risk**: Type checkers (`mypy`) cannot enforce correctness; static analysis tools that rely on annotations will misreport.

| ID | Adapter.Method | Issue | Priority |
|----|----------------|-------|----------|
| P1-001 | `JoinQuantDataSource.get_stock_daily` | Missing return annotation. Expected `pd.DataFrame \| dict[str, pd.DataFrame]`. | **P1** |
| P1-002 | `JoinQuantDataSource.get_valuation` | Missing return annotation. Expected `pd.DataFrame \| dict[str, pd.DataFrame]`. | **P1** |
| P1-003 | `LixingerDataSource.get_st_stocks` | Returns `list` instead of declared `list[str]`. Less specific type. | **P1** |

**Impact**:
- `get_stock_daily` and `get_valuation` are core public APIs used by factor pipelines; missing annotations break mypy inference for downstream callers.
- `list` vs `list[str]` widens the type — callers may receive non-string elements.

### 3.2 P2 — Parameter Signature Mismatches

| ID | Adapter.Method | Issue | Priority |
|----|----------------|-------|----------|
| P2-001 | `BaoStockDataSource.get_financial` | Added `max_quarters: int = 40` beyond abstract `(symbol, table, period)`. | P2 (extension) |
| P2-002 | `THSQuantDataSource.get_trading_calendar` | Missing `count: int \| None = None`. Abstract signature requires it. | **P2** |
| P2-003 | `JoinQuantCLIAdapter.get_index_valuation` | Added `count` parameter beyond abstract signature. | P2 (extension) |
| P2-004 | `JoinQuantCLIAdapter.get_finance_indicators` | Added `count` parameter beyond abstract signature. | P2 (extension) |
| P2-005 | `JoinQuantCLIAdapter.get_etf_hist` | **Missing** `count` parameter required by abstract. | **P2** |

**Impact**:
- P2-002 / P2-005 violate Liskov substitution — callers passing `count=` to the abstract API get `TypeError: unexpected keyword argument` at the implementation layer.
- P2-001 / P2-003 / P2-004 are backward-compatible extensions; consumers using positional arguments may break.

### 3.3 P3 — Exception Type Inconsistency in `data/` Layer

Counted across `analysis_v2/data/`:

| Exception Type | Count | Notes |
|----------------|-------|-------|
| `RuntimeError` | 13 | Token missing, dependency missing, "not implemented" |
| `ValueError` | 2 | `Unknown table` errors |
| `DataSourceUnavailableError` | 3 | Used in `abstract_data_source.py` (recent migration) |
| `DataSourceError` | 0 | Defined but unused in adapter code |

**Key findings**:

1. `TushareDataSource.__init__` raises `RuntimeError("TUSHARE_TOKEN 环境变量未设置")` — should be `DataSourceUnavailableError`.
2. `efinance_adapter.py`, `mootdx_adapter.py`, `bigquant_data_adapter.py`, `lixinger_adapter.py`, `ricequant_adapter.py`, `joinquant_adapter.py`, `thsquant_adapter.py`, `eastmoney_adapter.py`, `mock_adapter.py`, `joinquant_cli_adapter.py`, `baostock_adapter.py`, `akshare_adapter.py` all raise `RuntimeError` for missing dependencies or missing tokens.
3. `JoinQuantDataSource` raises `ValueError("Unknown table: ...")` for invalid `table` argument — should be a typed `DataSourceError` (or `ValueError` subclass within the AnalysisV2Error hierarchy).

**Recent fix (positive note)**: Commit `238382e` (merge of `factor-validation-20260529-110916`) replaced three `RuntimeError` raises in `DataSourceContext` with `DataSourceUnavailableError`. The `analysis_v2.data._error` module already exposes `RETRYABLE_EXCEPTIONS` and `API_EXCEPTIONS` for consistent retry classification.

### 3.4 P3 — `FactorBase.compute()` Return Type Narrowing

- Abstract: `-> pd.Series | pd.DataFrame`
- 746/754 factor implementations narrow to `-> pd.Series`
- 0 implementations narrow to `-> pd.DataFrame`
- 7 classes don't implement `compute()` (legitimate intermediate bases: `CrossSectionalFactor`, `MacroSensitivityBase`, `GrowthRegimeFactor`, `InflationRegimeFactor`, `LiquidityRegimeFactor`, `CyclePhaseFactor`, `MacroStressIndexFactor`).

**Assessment**: Not a violation — `pd.Series` is a *narrowing* of the abstract return type and is Liskov-compatible. The pipeline (`compute_batch`) handles `DataFrame` expansion for multi-output factors (MACD, KDJ, BOLL, ADX).

### 3.5 P3 — `StorageDataSource` and `AutoDataSource` Use `__abstractmethods__` Hack

Both classes reset `__abstractmethods__` after dynamically generating methods at import time:

- `AutoDataSource` (router.py:1280–1296): `_auto_generate_router_methods()` generates 66 dispatchers via `setattr` then clears the abstract set.
- `StorageDataSource` (storage.py:1228–1244): Auto-generates readers from `core.schemas.TABLES`, then stubs any remaining abstract methods with `lambda *a, **kw: pd.DataFrame()`.

**Assessment**: Working as designed, but couples type-safety to runtime initialization order. Tests that import these modules in isolation (without triggering init) will see them as abstract and fail to instantiate.

---

## 4. Recent API Changes (Breaking Change Review)

Between `7d82418` (current HEAD) and the previous `pre-factor-vectorization` merge base, the merge `238382e` introduced:

| Change | File | Breaking? |
|--------|------|-----------|
| `RuntimeError` → `DataSourceUnavailableError` (3 sites) | `data/abstract_data_source.py` | Forward-compatible (DataSourceUnavailableError is a subclass of DataSourceError → AnalysisV2Error → Exception, but old code that catches `RuntimeError` will no longer catch this) |
| `NotImplementedError("ESG rating not supported")` → `return pd.DataFrame()` | `data/abstract_data_source.py` | **Behavior change**: callers expecting `NotImplementedError` to detect missing functionality now receive an empty DataFrame. |
| `FactorRegistry.compute_batch.start_date` handling rewired | `factors/base.py` | Forward-compatible (more lenient parsing) |
| `ANALYSIS_FACTOR_WORKERS` env var introduced | `factors/base.py` | Forward-compatible |
| `FactorRegistry._aliases` conflict log level: `debug` → `warning` | `factors/base.py` | Forward-compatible (just log level) |
| `FactorRegistry.compute_batch` worker formula: `(cpu_count or 8) // 4` → `max(2, (cpu_count or 8) // 4)` | `factors/base.py` | Forward-compatible (min floor raised) |

**No P0 breaking changes** detected in the recent diff window.

---

## 5. Type Annotation Issues List

### Summary by file

| File | Lines | Issue |
|------|-------|-------|
| `data/joinquant_adapter.py` | 232 | `get_stock_daily` missing return annotation |
| `data/joinquant_adapter.py` | 341 | `get_valuation` missing return annotation |
| `data/lixinger_adapter.py` | 2627 | `get_st_stocks` returns `list` (should be `list[str]`) |
| `data/baostock_adapter.py` | 279 | `get_financial` has extra `max_quarters` parameter |
| `data/thsquant_adapter.py` | — | `get_trading_calendar` missing `count` parameter |
| `data/joinquant_cli_adapter.py` | — | `get_etf_hist` missing `count`; `get_index_valuation`/`get_finance_indicators` have extra `count` |

### Suggested fix priority

1. **P1 (now)**: Add missing return annotations to `JoinQuantDataSource.get_stock_daily` and `JoinQuantDataSource.get_valuation`.
2. **P1 (now)**: Tighten `LixingerDataSource.get_st_stocks` return type from `list` to `list[str]`.
3. **P2 (soon)**: Add `count` parameter to `THSQuantDataSource.get_trading_calendar` and `JoinQuantCLIAdapter.get_etf_hist`.
4. **P2 (soon)**: Standardize the extra `count` parameter across `JoinQuantCLIAdapter` (currently has 2 methods with extra `count`, 1 missing).
5. **P3 (cleanup)**: Replace the 13 `RuntimeError` raises in `data/` adapters with `DataSourceUnavailableError` (or `DataSourceError`) for consistency with `DataSourceContext`.

---

## 6. Compatibility & Risk Assessment

| Risk | Affected scope | Mitigation |
|------|----------------|------------|
| Type-checker blind spots | JoinQuant, Lixinger, BaoStock, THSQuant, JoinQuantCLI adapter callers | Add annotations (P1/P2 fix) |
| `count=` keyword arg failure on THSQuant `get_trading_calendar` and JoinQuantCLI `get_etf_hist` | Any caller relying on polymorphic dispatch | Add the missing parameter |
| RuntimeError mismatch in adapters | Downstream try/except blocks expecting `RuntimeError` (likely few) | Add `DataSourceUnavailableError` re-raises alongside existing `RuntimeError` for one release |
| StorageDataSource stub `lambda` swallowing errors | Anything calling stubbed methods gets empty `pd.DataFrame()` instead of `NotImplementedError` | Acceptable for read-only storage, but document. |

---

## 7. Test Coverage

New tests: `tests/contract/test_api_contract_audit_20260608.py` — 15 tests across 4 classes:

- `TestAbstractDataSourceCoverage` (2 tests, 1 parametrized over 66 abstract methods)
- `TestAdapterSignatureMismatches` (8 tests covering all P1/P2 signature issues)
- `TestExceptionTypeConsistency` (3 tests for `DataSourceUnavailableError` migration)
- `TestFactorRegistryContract` (1 test for `FactorBase.compute` return type)

**Note**: Tests are statically defined and verified for syntax only; the local environment lacks `pytest` and runtime dependencies, so the suite was not executed. The tests are framework-compatible with the existing `tests/contract/` layout.

---

## 8. Recommendations

### P1 — Fix now (this sprint)

1. Add return annotations to `JoinQuantDataSource.get_stock_daily` and `JoinQuantDataSource.get_valuation`.
2. Tighten `LixingerDataSource.get_st_stocks` to `-> list[str]`.
3. Add `count: int | None = None` to `THSQuantDataSource.get_trading_calendar`.
4. Add `count: int | None = None` to `JoinQuantCLIAdapter.get_etf_hist`.

### P2 — Fix soon (next sprint)

5. Audit and document extra params (`BaoStockDataSource.get_financial.max_quarters`, `JoinQuantCLIAdapter.{get_index_valuation,get_finance_indicators}.count`).
6. Migrate `RuntimeError` raises in adapter `__init__`/`is_available` to `DataSourceUnavailableError` (one PR per adapter; 12 files).

### P3 — Cleanup (backlog)

7. Document `StorageDataSource` / `AutoDataSource` dynamic abstract-stripping behavior in `docs/data-layer-refactor-plan.md`.
8. Add a `tests/contract/test_datasource_dynamic_init.py` ensuring `AutoDataSource()` and `StorageDataSource()` can be instantiated after their dynamic generation runs.

---

## 9. Appendix: Methodology

- Static AST analysis (no execution) of 17 implementations across `analysis_v2/data/`
- Cross-referenced 66 abstract methods against each adapter
- Counted exception raises by type in `analysis_v2/data/` and `analysis_v2/factors/`
- Reviewed the latest 3 commits touching `abstract_data_source.py` and `factors/base.py`
- Compared against `docs/api-contract-audit-2026-05-29-2308.md` for prior findings

---

*Report generated by automated audit task on 2026-06-08.*

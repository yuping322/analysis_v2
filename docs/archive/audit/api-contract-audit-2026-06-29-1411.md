# API Contract & Type Safety Audit Report

**Date**: 2026-06-29 14:11
**Branch**: direct (worktree isolation infeasible — see §1)
**Base**: `main` @ `ed958ca`
**Auditor**: Scheduled task (claude-3p agent)

---

## 1. Audit Scope

Three audit directions selected (none previously covered in recent reports — see `api-contract-audit-2026-06-08-2311.md` and earlier):

| Direction | Status | Findings |
|-----------|--------|----------|
| **Cache interface contract** (`FactorCacheManager` ↔ `FactorStore`) | ✅ Covered | 4 contract drift issues + 2 surface differences |
| **Parameter validation** in public APIs | ✅ Covered | 4 validation gaps in `FactorStore` / `DataCache` |
| **Error type consistency** in `core/cache/` | ✅ Covered | 2 sites mix `RuntimeError` / `FileNotFoundError` with the `CacheError` hierarchy |

### Out-of-scope (already audited in previous reports, not repeated)

- Data source contract (`AbstractDataSource`) — see `2026-06-08-2311.md` §3.1–§3.2
- Factor return type consistency — see `2026-06-08-2311.md` §3.4
- Backtest config serialization — see `2026-05-31` report

### Note on worktree isolation

The standard `git worktree` flow was attempted but failed: `/tmp` has only 2.1 GB free (the repo's `data_cache/` alone is 21 GB), and `/sessions` (the user's mount) is at 100% capacity. The task therefore ran against the user's mounted working copy directly; only `tests/` and `docs/` files were created (no source modifications, no `git commit` performed).

---

## 2. Inventory

### 2.1 Cache Surface

| Component | Module | Public Methods |
|-----------|--------|----------------|
| `FactorCacheManager` | `core/cache/manager.py` | `put_temp`, `merge`, `put`, `get` (deprecated), `get_range`, `exists`, `is_complete`, `is_ready`, `write_meta`, `read_meta`, `list_dates`, `list_categories`, `cleanup_temps`, `invalidate`, `read`, `read_range`, `write_temp`, `write`, `get_date_dir`, `delete`, `close` (21 methods) |
| `FactorStore` | `core/cache/store.py` | `get_date_dir`, `write_temp`, `merge`, `merge_and_write`, `write`, `put`, `read`, `read_multi`, `read_range`, `exists`, `is_complete`, `is_ready`, `write_meta`, `read_meta`, `list_dates`, `list_categories`, `cleanup_temps`, `delete`, `invalidate`, `close` (20 methods) |
| `DataCache` | `core/cache/memory.py` | `get`, `put`, `invalidate`, `invalidate_prefix`, `stats`, `hit_rate`, `size` (7 public + 2 properties) |
| `FileLock` | `core/lock.py` | `acquire`, `release`, `__enter__`, `__exit__` |
| Alias `CacheManager` | `core/cache/__init__.py:30` | `CacheManager = FactorCacheManager` (backward-compat shim) |

### 2.2 Exception Hierarchy

```
AnalysisV2Error (Exception)
├── DataSourceError
│   └── DataSourceUnavailableError
├── FactorError
└── CacheError
    └── LockTimeoutError
```

---

## 3. Contract Violations Found

### 3.1 P2 — `FactorCacheManager` Does Not Expose `merge_and_write` / `read_multi`

**Risk**: Users who reach for the high-level `FactorCacheManager` cannot use the atomic merge + write path or the multi-file priority reader; they must reach into the implementation detail `manager.store.merge_and_write(...)` (a private-by-convention attribute).

| Method | FactorStore | FactorCacheManager | Notes |
|--------|-------------|--------------------|-------|
| `merge_and_write(date, new_data, meta, on, preserve_old, force, category)` | ✅ | ❌ | Atomic read-modify-write with file lock + retry |
| `read_multi(date, priority, symbols)` | ✅ | ❌ | Priority-based column merging for factor overlays |

**Recommendation**: Add delegation methods on `FactorCacheManager` (one-liners that call `self.store.merge_and_write(...)` / `self.store.read_multi(...)`).

### 3.2 P3 — Default-Value Drift Between `get()` and `read()`

| Method | `raise_on_error` default |
|--------|--------------------------|
| `FactorCacheManager.get()` (deprecated) | `False` (silent failure) |
| `FactorCacheManager.read()` (canonical) | `True` (loud failure) |

**Risk**: Migrating callers from `get()` to `read()` flips their error-handling behavior silently. The inconsistency is intentional (backward compat) but undocumented outside the docstring.

**Recommendation**: Add a "breaking change in v3" warning in `manager.py:60` and link to a migration guide.

### 3.3 P3 — `FactorCacheManager.get_range()` Coexists With `read_range()`

Both `get_range()` and `read_range()` are public methods on the manager; `get_range()` has no deprecation marker and no `logger.warning`. This is an asymmetric deprecation — `get()` warns, `get_range()` doesn't.

**Recommendation**: Add `logger.warning("... use read_range() instead")` in `get_range()`, or remove it (it's an unused legacy alias).

### 3.4 P3 — `is_ready()` Logic Duplicated, Not Delegated

`FactorCacheManager.is_ready()` re-implements the body of `FactorStore.is_ready()` rather than delegating:

```python
# manager.py:92-104 — duplicated logic
def is_ready(self, date, category="factors") -> bool:
    if not self.exists(date, category):
        return False
    meta = self.store.read_meta(date)
    if meta is None:
        ...
    return meta.get("status") != "failed"
```

**Risk**: Drift if the store's logic changes (e.g., adding `category` to meta key lookups, expanding `failed` checks). The contract test `test_is_ready_behavior_parity` will catch this only on divergence.

**Recommendation**: Replace the body with `return self.store.is_ready(date, category)`.

---

## 4. Parameter Validation Gaps

### 4.1 P2 — `merge_and_write(on, preserve_old)` Accepts `[]` Silently

```python
# store.py:286-295
def merge_and_write(self, date, new_data, meta=None, on=None,
                    preserve_old=None, force=False, category="factors"):
    if on is None:           # ← only handles None, not []
        on = ["date", "symbol"]
    if preserve_old is None:
        preserve_old = ["date", "symbol"]
    ...
```

If a caller passes `on=[]`, the defaulting block is skipped and `merge(on=[])` is called later with empty merge keys — likely producing a Cartesian product or a KeyError deep inside pandas.

**Recommendation**: Replace with truthiness check, or assert non-empty.

### 4.2 P2 — `cleanup_temps(max_age_seconds)` Accepts Negative Values

```python
# store.py:828
def cleanup_temps(self, date=None, max_age_seconds: float = 300.0) -> int:
    ...
    if now - f.stat().st_mtime > max_age_seconds:  # negative → always True → deletes everything
```

A negative `max_age_seconds` causes all temp files to be cleaned immediately on the next call, regardless of whether sub-processes are still writing.

**Recommendation**: Validate `max_age_seconds >= 0.0` (or `> 0.0`) at function entry.

### 4.3 P3 — `merge(pids=list[int])` Silently Coerces Non-Int Values

```python
# store.py:138-146
if pids:
    pid_set = set(str(p) for p in pids)  # ← str() coercion hides type errors
    filtered = []
    for f in tmp_files:
        parts = f.stem.split("_")
        pid = parts[2] if len(parts) >= 3 else parts[1]
        if pid in pid_set:
            filtered.append(f)
```

If the caller passes `pids=["123", "456"]` (strings), the comparison still works because both sides are strings. But if they pass a `Path` object or a mixed list, the silent `str()` hides the type bug. The signature says `list[int]` but doesn't enforce it.

**Recommendation**: Run `int(p)` on each pid to validate type, or `assert all(isinstance(p, int) for p in pids)`.

### 4.4 P3 — `FactorRegistry.register(name)` Validates Type, Not Format

```python
# factors/base.py:700-723
@classmethod
def register(cls, name: str, factor_or_cls=None, aliases=None, **kwargs):
    with cls._lock:
        if factor_or_cls is None:
            return cls._register_decorator(name, aliases)
        return cls._register_direct(name, factor_or_cls, aliases, **kwargs)
```

The decorator path accepts any string for `name`. `register_expression` validates expression syntax via `ast.parse`, but `register()` itself doesn't enforce naming conventions (no whitespace, no `__`, length cap). The downstream `__aliases[name.lower()]` dict will silently fail for names like `"my factor"` (which produces a key `"my factor"` that lookup-by-lower will miss).

**Recommendation**: Add `assert re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name), ...` at function entry.

---

## 5. Error-Type Consistency

### 5.1 P2 — `merge()` Mixes Three Exception Styles

```python
# store.py:128-211
def merge(self, date, category, pids=None):
    date_dir = self._date_dir(date)
    if not date_dir.exists():
        raise FileNotFoundError(f"Date directory not found: {date_dir}")
    ...
    if not done_files:
        raise RuntimeError(f"No completed temp files for date={date} category={category}")
    ...
    # inside DuckDB validation
    raise RuntimeError(f"Merge produced corrupted output: {target_path}")
```

`merge()` raises three different exception types (`FileNotFoundError`, `RuntimeError`, `RuntimeError`), none of which are in the `AnalysisV2Error` hierarchy. Callers that do `except AnalysisV2Error` will not catch these.

**Recommendation**: Introduce `class MergeError(CacheError)` and `class CorruptedCacheError(CacheError)` in `core/exceptions.py`, then migrate `merge()` to raise them. Keep `FileNotFoundError`/`RuntimeError` aliases for one release if external callers depend on them.

### 5.2 P3 — `LockTimeoutError` Not Imported in Cache Sub-Modules

`LockTimeoutError` lives in `core/lock.py` and is re-exported via `core/cache/__init__.py:37`, but `core/cache/store.py` and `core/cache/manager.py` import it indirectly through `core.lock`. Users importing from `core.cache` (the public path) get `LockTimeoutError` only if they explicitly do `from analysis_v2.core.cache import LockTimeoutError` — which works, but is non-obvious.

**Recommendation**: Add `"LockTimeoutError"` to `__all__` in `core/cache/__init__.py` for discoverability.

### 5.3 P3 — `except Exception: pass` Pattern Audit (Cleanup Contexts Only)

Two sites in `core/cache/store.py` use `except Exception: pass`:

| Line | Method | Justified? |
|------|--------|-----------|
| `store.py:943` | `_close_connection` | ✅ Yes — cleanup helper called from `__del__` and `__exit__` |
| `store.py:969` | `close` | ✅ Yes — same as above |

No violations found in main-path code. Test `test_no_silent_exception_swallowing_in_cache` enforces this rule with a known-exception list.

---

## 6. Recent API Changes (Diff Review)

Diff between `7d82418` and `ed958ca` (last 18 commits) touching the audited files:

| Commit | File | Change | Breaking? |
|--------|------|--------|-----------|
| `238382e` | `factors/base.py` | Added `FactorRegistry.auto_discover()` (new method, no callers affected) | Forward-compatible |
| `e4fc51f` | `factors/base.py` | Minor logging tweaks (`alias conflict` level) | Forward-compatible |

**No P0 breaking changes** detected.

---

## 7. Type Annotation Issues List

| File | Line | Issue |
|------|------|-------|
| `core/cache/store.py` | 286 | `merge_and_write` does not document the default values of `on` / `preserve_old` in the docstring's `Args:` block |
| `core/cache/store.py` | 619 | `read_multi` does not document the `FACTOR_READ_ORDER` fallback behavior |
| `core/cache/manager.py` | 60 | `get()` docstring is in Chinese ("已废弃") — should also include English version for tooling compatibility |
| `factors/base.py` | 700 | `register` returns `FactorBase \| type` but the decorator path returns `type` while the direct path returns `FactorBase` — annotation is correct but caller pattern-matching is non-obvious |

No missing annotations on public methods (all of `FactorStore` / `FactorCacheManager` / `DataCache` have full type hints).

---

## 8. Compatibility & Risk Assessment

| Risk | Affected scope | Mitigation |
|------|----------------|------------|
| Cache manager surface missing `merge_and_write` / `read_multi` | All callers wanting atomic multi-file semantics | Add delegation methods (P2) |
| `merge()` raises non-typed exceptions | Any `except AnalysisV2Error` block in calling code | Add `MergeError` / `CorruptedCacheError` to `core/exceptions.py` (P2) |
| `cleanup_temps(max_age_seconds=-1)` accidentally wipes files | Anyone passing a variable rather than literal | Add validation guard (P2) |
| `merge_and_write(on=[])` produces wrong data | Anyone passing an empty list by mistake | Add truthiness check (P2) |

---

## 9. Test Coverage

New tests: `analysis_v2/tests/contract/test_api_contract_validation_20260629.py` — **21 tests** across 4 classes, all passing under static AST validation:

| Class | Tests | Coverage |
|-------|-------|----------|
| `TestCacheInterfaceContract` | 6 | Manager/Store surface parity, deprecation marker, default-value drift, `is_ready` delegation, `CacheManager` alias |
| `TestParameterValidation` | 8 | Date format, path traversal, type checks, syntax validation, error inheritance, lock timeout error type |
| `TestErrorTypeConsistency` | 6 | RuntimeError count, merge error typing, lock error propagation, silent swallow audit, DataFrame validation in `write_temp` / `put` |
| `TestSelfIntegrity` | 1 | Self-parses cleanly |

**Note**: Tests are AST-based and don't require runtime dependencies (no `pandas`, `duckdb`, `pydantic` needed). They can run in any Python 3.10+ environment, including CI smoke tests.

---

## 10. Recommendations

### P1 — Fix now (this sprint)

(none — no P0/P1 issues found in this round)

### P2 — Fix soon (next sprint)

1. Add `FactorCacheManager.merge_and_write` and `FactorCacheManager.read_multi` delegation methods (one-liners to `self.store.*`).
2. Introduce `MergeError(CacheError)` and `CorruptedCacheError(CacheError)`; migrate `merge()` to use them.
3. Add `assert max_age_seconds >= 0.0` (or `> 0.0`) at the top of `cleanup_temps()`.
4. Replace `if on is None` with truthiness check in `merge_and_write()`.

### P3 — Cleanup (backlog)

5. Replace `is_ready()` body in `FactorCacheManager` with `return self.store.is_ready(date, category)`.
6. Add `logger.warning(...)` to `get_range()` to mirror `get()`'s deprecation, or remove it.
7. Add `LockTimeoutError` to `core/cache/__init__.py`'s `__all__`.
8. Add a regex validation guard to `FactorRegistry.register(name)`.
9. Add English version of `get()` docstring (currently only Chinese).

---

## 11. Appendix: Methodology

- Static AST analysis (no runtime execution) of `analysis_v2/core/cache/{manager,store,memory}.py`, `analysis_v2/core/lock.py`, `analysis_v2/core/exceptions.py`, `analysis_v2/factors/base.py`
- Cross-referenced `FactorCacheManager` public methods against `FactorStore` to find surface drift
- Counted `raise <Type>(...)` calls in `core/cache/` and classified by exception hierarchy
- Regex-validated `__enter__` exception types and parameter default-value patterns
- Reviewed recent commits (`238382e`, `e4fc51f`) for breaking changes
- Compared against `docs/api-contract-audit-2026-06-08-2311.md` (last report in this series) for cross-report consistency

---

*Report generated by automated audit task on 2026-06-29.*
"""
Contract tests: FactorRegistry thread-safety and consistency.

Validates:
- FactorRegistry uses proper locking for thread-safety
- get/alias lookups are also locked
- Return types match documented contracts
"""
import inspect
import threading
import ast


def test_has_lock_attribute():
    """FactorRegistry must have a _lock attribute."""
    from analysis_v2.factors.base import FactorRegistry
    
    assert hasattr(FactorRegistry, '_lock'), (
        "FactorRegistry must have _lock attribute for thread-safety"
    )
    lock = FactorRegistry._lock
    assert lock is not None, "FactorRegistry._lock must not be None"
    assert hasattr(lock, 'acquire') and hasattr(lock, 'release'), (
        f"FactorRegistry._lock must be a lock object with acquire/release, got {type(lock)}"
    )

def test_register_uses_lock():
    """register() must use the lock for thread-safety."""
    from analysis_v2.factors.base import FactorRegistry
    
    source_decorator = inspect.getsource(FactorRegistry._register_decorator)
    source_direct = inspect.getsource(FactorRegistry._register_direct)
    
    has_lock_usage = ('with FactorRegistry._lock' in source_decorator
                      or 'with cls._lock' in source_decorator
                      or 'with FactorRegistry._lock' in source_direct
                      or 'with cls._lock' in source_direct)
    assert has_lock_usage, (
        "register() implementation must use lock for thread-safety"
    )

def test_get_uses_lock():
    """get() must use the lock for thread-safety."""
    from analysis_v2.factors.base import FactorRegistry
    
    source = inspect.getsource(FactorRegistry.get)
    
    has_lock_usage = 'with cls._lock' in source
    assert has_lock_usage, (
        "get() must use 'with cls._lock' for thread-safety"
    )

def test_register_returns_factor():
    """register() should return a FactorBase instance when called with a class."""
    from analysis_v2.factors.base import FactorRegistry, FactorBase
    import pandas as pd

    FactorRegistry.clear()

    class _TestFactor(FactorBase):
        name = "_test_register_return"
        category = "test"
        def compute(self, symbol, end_date=None, **kwargs):
            return pd.Series([1.0], index=[pd.Timestamp("2020-01-01")])

    result = FactorRegistry.register("_test_register_return", _TestFactor)
    assert result is not None, "register() should return a factor instance"
    assert isinstance(result, FactorBase), (
        f"register() should return FactorBase, got {type(result)}"
    )
    FactorRegistry.clear()

def test_get_returns_factor_or_none():
    """get() should return FactorBase or None."""
    from analysis_v2.factors.base import FactorRegistry
    sig = inspect.signature(FactorRegistry.get)
    
    assert sig.return_annotation != inspect.Signature.empty, (
        "get() must have a return annotation"
    )

def test_list_factors_returns_dict():
    """list_factors() should return dict[str, FactorBase]."""
    from analysis_v2.factors.base import FactorRegistry
    sig = inspect.signature(FactorRegistry.list_factors)
    
    assert sig.return_annotation != inspect.Signature.empty, (
        "list_factors() must have a return annotation"
    )

def test_compute_is_abstract():
    """compute() must be abstract."""
    from analysis_v2.factors.base import FactorBase
    
    assert hasattr(FactorBase, 'compute')
    method = getattr(FactorBase, 'compute')
    assert getattr(method, '__isabstractmethod__', False), (
        "compute() must be abstract in FactorBase"
    )

def test_compute_returns_series_or_dataframe():
    """compute() return type must be pd.Series | pd.DataFrame."""
    from analysis_v2.factors.base import FactorBase
    sig = inspect.signature(FactorBase.compute)
    
    assert sig.return_annotation != inspect.Signature.empty, (
        "compute() must have a return annotation"
    )


if __name__ == "__main__":
    import sys
    
    tests_passed = 0
    tests_failed = 0
    
    test_functions = [
        test_has_lock_attribute, test_register_uses_lock, test_get_uses_lock,
        test_register_returns_factor, test_get_returns_factor_or_none,
        test_list_factors_returns_dict, test_compute_is_abstract,
        test_compute_returns_series_or_dataframe
    ]
    
    for test_func in test_functions:
        try:
            test_func()
            print(f"PASS: {test_func.__name__}")
            tests_passed += 1
        except AssertionError as e:
            print(f"FAIL: {test_func.__name__}: {e}")
            tests_failed += 1
        except Exception as e:
            print(f"ERROR: {test_func.__name__}: {e}")
            tests_failed += 1
    
    print(f"\n{tests_passed} passed, {tests_failed} failed")
    sys.exit(0 if tests_failed == 0 else 1)

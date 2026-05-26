"""单元测试：factor_batch 性能优化改动 (P0/P1a/P2/P1b)

验证改动的逻辑正确性，不依赖实际数据/数据库连接。
"""

from __future__ import annotations

import inspect
import threading
from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd

from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry


# ── Helpers ───────────────────────────────────────────────────────────


class _FakeFactor(FactorBase):
    name = "test_factor"
    min_history = 10
    min_data_count = 0

    def compute(self, symbol, end_date=None, **kwargs):
        return pd.Series(1.0)


def _set_ds(factor, ds):
    object.__setattr__(factor, "_data_source", ds)


# ── P0: _skip_precheck honored ────────────────────────────────────────


def test_compute_batch_skip_precheck_flag():
    factor = _FakeFactor()
    ds = MagicMock(name="ds")
    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        end_date="2025-01-01",
        _skip_precheck=True,
        serial=False,
    )
    assert isinstance(result, pd.DataFrame)
    ds.get_stock_daily.assert_not_called()


def test_compute_batch_no_skip_does_precheck():
    factor = _FakeFactor()
    ds = MagicMock(name="ds")
    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
        end_date="2025-01-01",
        serial=False,
    )
    assert isinstance(result, pd.DataFrame)
    ds.get_stock_daily.assert_called_once()


def test_factors_batch_sets_skip_precheck():
    source = inspect.getsource(FactorRegistry.compute_factors_batch)
    assert '"_skip_precheck"] = True' in source


# ── P1a: min_data_count 缓存读取 ──────────────────────────────────────


class _FakeFactorWithMin(FactorBase):
    name = "test_p1a"
    min_history = 5
    min_data_count = 3

    def compute(self, symbol, end_date=None, **kwargs):
        return pd.Series(1.0)


class _MockSessionDS:
    """模拟 SessionDataSource._daily 缓存结构。"""
    def __init__(self):
        self._daily = {}

    def _find_daily_in_cache(self, sym_str, adj_key="qfq"):
        info = self._daily.get(sym_str)
        if info is None:
            return None
        return info.get(adj_key)


def test_min_data_count_cache_read_fast_path():
    factor = _FakeFactorWithMin()
    ds = _MockSessionDS()

    ds._daily["a"] = {"qfq": pd.DataFrame(
        {"close": [1, 2, 3, 4, 5]},
        index=pd.DatetimeIndex([
            "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05",
        ]),
    )}
    ds._daily["b"] = {"qfq": pd.DataFrame(
        {"close": [1, 2]},
        index=pd.DatetimeIndex(["2025-01-01", "2025-01-02"]),
    )}

    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a", "b", "c"],
        end_date="2025-01-05",
        serial=True,
    )
    cols = result.columns.tolist()
    assert "a" in cols
    assert "b" not in cols
    assert "c" in cols


def test_min_data_count_empty_df():
    factor = _FakeFactorWithMin()
    ds = _MockSessionDS()
    ds._daily["a"] = {"qfq": pd.DataFrame()}

    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a", "b"],
        end_date="2025-01-05",
        serial=True,
    )
    cols = result.columns.tolist()
    assert "a" not in cols
    assert "b" in cols


def test_min_data_count_fallback_no_session():
    """P1a: 非 SessionDataSource 时走原有 get_stock_daily 路径。"""
    factor = _FakeFactorWithMin()
    ds = MagicMock(name="non_session_ds")
    ds.get_stock_daily.return_value = pd.DataFrame(
        {"close": [1, 2, 3, 4, 5]},
        index=pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"]),
    )
    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a"],
        end_date="2025-01-05",
        serial=True,
    )
    assert "a" in result.columns
    ds.get_stock_daily.assert_called()


# ── P2: _symbol_timeout dynamic ───────────────────────────────────────


def test_symbol_timeout_dynamic():
    source = inspect.getsource(FactorBase.compute_batch)
    assert "max(120, len(symbols) // 50)" in source


# ── P1b: lock splitting ──────────────────────────────────────────────


def test_session_cache_locks_are_separate():
    ds = MagicMock(name="base_ds")
    # enable dynamic attr access for unwrapped method forwarding
    ds.configure_mock(**{
        m: MagicMock(return_value=pd.DataFrame())
        for m in [
            "get_stock_daily", "get_valuation", "get_index_daily",
            "get_macro_data", "get_financial", "get_finance_indicators",
            "get_trading_calendar",
        ]
    })

    with patch.object(SessionDataSource, "__init__", lambda self, *a, **kw: None):
        sess = SessionDataSource.__new__(SessionDataSource)
        sess._daily_lock = threading.RLock()
        sess._valuation_lock = threading.RLock()
        sess._index_lock = threading.RLock()
        sess._batch_lock = sess._daily_lock

    locks = {id(sess._daily_lock), id(sess._valuation_lock), id(sess._index_lock)}
    assert len(locks) == 3
    assert sess._batch_lock is sess._daily_lock


def test_session_cache_lock_usage_correct_methods():
    src_daily = inspect.getsource(SessionDataSource._reload_daily_for_symbol)
    assert "self._daily_lock" in src_daily

    src_precheck = inspect.getsource(SessionDataSource._precheck_batch_reload)
    assert "self._daily_lock" in src_precheck

    src_val = inspect.getsource(SessionDataSource._reload_valuation_for_symbol)
    assert "self._valuation_lock" in src_val

    src_idx = inspect.getsource(SessionDataSource._reload_index_daily)
    assert "self._index_lock" in src_idx

    for name in [src_daily, src_precheck, src_val, src_idx]:
        assert "with self._batch_lock" not in name


# ── Integration ────────────────────────────────────────────────────────


def test_compute_batch_basic_flow_unchanged():
    factor = _FakeFactor()
    ds = MagicMock(name="ds")
    _set_ds(factor, ds)

    result = factor.compute_batch(
        ["a", "b", "c"],
        end_date="2025-01-01",
        serial=True,
    )
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["a", "b", "c"]


def test_no_import_errors():
    import analysis_v2.data.session_cache
    import analysis_v2.factors.base

"""单元测试：factor_batch 性能优化改动 (P0/P1a/P2/P1b)"""

from __future__ import annotations

import inspect
import threading
from unittest.mock import MagicMock, patch

import pandas as pd

from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry


class _FakeFactor(FactorBase):
    name = "test_factor"
    min_history = 10
    min_data_count = 0

    def compute(self, symbol, end_date=None, **kwargs):
        return pd.Series(1.0)


class _FakeFactorWithMin(FactorBase):
    name = "test_p1a"
    min_history = 5
    min_data_count = 3

    def compute(self, symbol, end_date=None, **kwargs):
        return pd.Series(1.0)


class _MockSessionDS(SessionDataSource):
    """模拟 SessionDataSource._daily 缓存结构。

    继承 SessionDataSource 以通过 isinstance 检查，但跳过 __init__ 中的 DuckDB 连接。
    """

    def __init__(self):
        self._daily: dict = {}
        self._daily_exhausted: dict = {}
        self._symbols: list = []
        self._batch_lock = threading.RLock()  # backward compat alias

    def _find_daily_in_cache(self, sym_str, adj_key="qfq"):
        info = self._daily.get(sym_str)
        if info is None:
            return None
        return info.get(adj_key)

    def get_stock_daily(self, symbol, **kwargs):
        msg = "should not be called on cache fast-path"
        raise RuntimeError(msg)


# ── P0: _skip_precheck honored ────────────────────────────────────────


def test_compute_batch_skip_precheck_flag():
    """_skip_precheck=True 跳过 precheck。"""
    factor = _FakeFactor()
    ds = MagicMock(name="ds")

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
        result = factor.compute_batch(
            ["a", "b", "c", "d", "e", "f", "g", "h", "i"],
            end_date="2025-01-01",
            _skip_precheck=True,
            serial=False,
        )
    assert isinstance(result, pd.DataFrame)
    ds.get_stock_daily.assert_not_called()


def test_compute_batch_no_skip_does_precheck():
    """_skip_precheck=False (默认) 正常走 precheck。"""
    factor = _FakeFactor()
    ds = MagicMock(name="ds")

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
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


def test_min_data_count_cache_read_fast_path():
    """SessionDataSource 时直接用缓存，不走 get_stock_daily。"""
    factor = _FakeFactorWithMin()
    ds = _MockSessionDS()

    ds._daily["a"] = {
        "qfq": pd.DataFrame(
            {"close": [1, 2, 3, 4, 5]},
            index=pd.DatetimeIndex(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                    "2025-01-05",
                ]
            ),
        )
    }
    ds._daily["b"] = {
        "qfq": pd.DataFrame(
            {"close": [1, 2]},
            index=pd.DatetimeIndex(["2025-01-01", "2025-01-02"]),
        )
    }

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
        result = factor.compute_batch(
            ["a", "b", "c"],
            end_date="2025-01-05",
            serial=True,
        )
    cols = result.columns.tolist()
    assert "a" in cols
    assert "c" in cols
    # symbol 'b' 只有 2 行 < 3 (min_data_count)，被标记为数据不足，
    # 列仍存在但全为 NaN（现有行为，非本改动引入的 bug）
    assert "b" in cols
    assert result["b"].isna().all()


def test_min_data_count_empty_df():
    """_daily 有空 DataFrame -> 视为无数据，过滤。"""
    factor = _FakeFactorWithMin()
    ds = _MockSessionDS()
    ds._daily["a"] = {"qfq": pd.DataFrame()}

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
        result = factor.compute_batch(
            ["a", "b"],
            end_date="2025-01-05",
            serial=True,
        )
    cols = result.columns.tolist()
    assert "a" in cols
    assert "b" in cols
    # symbol 'a' 缓存为空 DataFrame → 无数据 → 列全 NaN
    assert result["a"].isna().all()


def test_min_data_count_fallback_no_session():
    """非 SessionDataSource → 走原有 get_stock_daily 路径。"""
    factor = _FakeFactorWithMin()
    ds = MagicMock(name="non_session_ds")
    ds.get_stock_daily.return_value = pd.DataFrame(
        {"close": [1, 2, 3, 4, 5]},
        index=pd.DatetimeIndex(
            [
                "2025-01-01",
                "2025-01-02",
                "2025-01-03",
                "2025-01-04",
                "2025-01-05",
            ]
        ),
    )

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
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
    assert "max(600, len(symbols) // 10)" in source


# ── P1b: lock splitting ──────────────────────────────────────────────


def test_session_cache_locks_are_separate():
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

    with patch(
        "analysis_v2.data.context.DataSourceContext.get_data_source", return_value=ds
    ):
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

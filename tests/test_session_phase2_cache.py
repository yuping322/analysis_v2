"""Session count 语义与 Phase2 缓存单元测试。"""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_batch.phase2_cache import (
    Phase2Cache,
    build_returns_df,
    get_active_cache,
    get_cached_returns,
    phase2_cache_scope,
)


def _make_daily(n: int = 300) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"close": range(n, n * 2), "open": 1.0, "high": 1.0, "low": 1.0, "volume": 1.0},
        index=idx,
    )


def test_session_count_tail_not_bypass_storage() -> None:
    """缓存 300 行、count=500 时应 tail(300) 且不调用底层 Storage。"""
    base = MagicMock()
    cached = _make_daily(300)
    session = SessionDataSource.__new__(SessionDataSource)
    session._ds = base
    session._daily = {"000001.sz": {"qfq": cached}}

    out = session.get_stock_daily("000001.SZ", count=500, adjust="qfq")
    assert len(out) == 300
    base.get_stock_daily.assert_not_called()


def test_get_cached_returns_rebuilds_empty() -> None:
    """空 returns_df 应触发重建而非直接返回毒化缓存。"""
    ds = MagicMock()
    daily = _make_daily(50)
    ds.get_stock_daily.return_value = {"000001.sz": daily}

    cache = Phase2Cache(["000001.sz"], "2025-01-15")
    cache.returns_df = pd.DataFrame()
    token = None
    from analysis_v2.factor_batch import phase2_cache as pc

    token = pc._cache_var.set(cache)
    try:
        with patch.object(pc, "build_returns_df", wraps=build_returns_df) as mocked:
            result = get_cached_returns(["000001.sz"], "2025-01-15", ds)
            mocked.assert_called_once()
        assert result is not None
        assert not result.empty
        assert result.shape[1] == 1
    finally:
        pc._cache_var.reset(token)


def test_contextvars_propagate_to_thread() -> None:
    """子线程应能读到父线程设置的 Phase2 cache。"""
    seen: list[Phase2Cache | None] = []
    cache = Phase2Cache(["000001.sz"], "2025-01-15")
    token = None
    from analysis_v2.factor_batch import phase2_cache as pc

    token = pc._cache_var.set(cache)

    def _worker() -> None:
        seen.append(get_active_cache())

    try:
        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as ex:
            ex.submit(ctx.run, _worker).result()
    finally:
        pc._cache_var.reset(token)

    assert seen[0] is cache


def test_phase2_scope_lowercase_symbols() -> None:
    ds = MagicMock()
    daily = _make_daily(30)
    ds.get_stock_daily.return_value = {"002001.sz": daily}

    with phase2_cache_scope(["002001.SZ"], "2025-06-01", ds):
        active = get_active_cache()
        assert active is not None
        assert active.symbols == ["002001.sz"]
        assert active.returns_df is not None
        assert not active.returns_df.empty
        assert "002001.sz" in active.returns_df.columns

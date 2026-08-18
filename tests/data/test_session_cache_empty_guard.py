"""同一个查询连续调两次必须返回同样的数据。

实测最小复现（修复前）：

    第 1 次 get_stock_daily('000001.SZ', 2025 全年) -> 261 行
    第 2 次 完全相同的调用                          -> 0 行

机制：`_reload_daily_for_symbol` 会按 `_preload_daily` 的 seed 逻辑先写一条
空 qfq；DuckDB 那一路没查到时，第 1 次靠函数末尾的
`self._ds.get_stock_daily(...)`（底层 View 读 parquet）出的数——**但那条空
qfq 留在了缓存里**。第 2 次命中它，原来的 `return cached` 把底层兜底整个
跳过，于是 0 行，且此后永远是 0。

负缓存该防的是"查不到就反复重载"的 DuckDB 风暴，不该顺带堵死已经证明走得通
的底层读取。见 docs/reference/data_sync_runbook.md §10。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.session_cache import SessionDataSource


class _BaseDS:
    """底层数据源：永远能出数（模拟 View 读 parquet）。"""

    def __init__(self) -> None:
        self.calls = 0

    def get_stock_daily(
        self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"
    ):
        self.calls += 1
        idx = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
        return pd.DataFrame(
            {"close": [10.0, 10.5, 11.0], "symbol": str(symbol)}, index=idx
        )

    def __getattr__(self, name):
        def _empty(*a, **k):
            return pd.DataFrame()

        return _empty


@pytest.fixture
def ds():
    s = SessionDataSource(
        base_ds=_BaseDS(), symbols=["000001.SZ"], end_date="2025-12-31"
    )
    yield s
    s.clear()


def _rows(ds_, **kw):
    df = ds_.get_stock_daily(
        "000001.SZ", start_date="2025-01-01", end_date="2025-12-31", **kw
    )
    return 0 if df is None else len(df)


def test_repeated_calls_return_same_rows(ds):
    """连续三次同样的查询，行数必须一致且非零。"""
    got = [_rows(ds) for _ in range(3)]
    assert got[0] > 0, "第一次就取不到数，夹具有问题"
    assert len(set(got)) == 1, (
        f"同一个查询连续三次返回了不同结果 {got}——空表负缓存又把底层兜底堵死了"
    )


def test_empty_cache_entry_does_not_block_base_ds(ds):
    """人为往缓存里塞一条空表，底层兜底仍然要能出数。"""
    _rows(ds)  # 先跑一次，建立缓存状态
    object.__getattribute__(ds, "_daily")["000001.sz"] = {"qfq": pd.DataFrame()}

    assert _rows(ds) > 0, (
        "缓存里有空表就返回空——负缓存不该阻断 self._ds.get_stock_daily() 兜底"
    )


def test_empty_guard_still_prevents_reload_storm(ds):
    """负缓存的本职（不反复重载）要保住：多次调用不该线性放大底层调用次数。

    空表守卫仍然跳过 `_reload_daily_for_symbol`，只是不再 return。
    """
    object.__getattribute__(ds, "_daily")["000001.sz"] = {"qfq": pd.DataFrame()}
    base = object.__getattribute__(ds, "_ds")

    before = base.calls
    for _ in range(5):
        _rows(ds)
    after = base.calls

    # 每次调用最多打一次底层；关键是不能因为重载而成倍放大
    assert after - before <= 5, f"5 次调用打了 {after - before} 次底层，疑似重载风暴"

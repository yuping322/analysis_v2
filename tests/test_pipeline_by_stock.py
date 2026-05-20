"""Phase 2B by_stock 路径（单进程内冒烟，避免多进程测试负担）"""

from __future__ import annotations

from concurrent.futures import Future
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factor_batch.pipeline import _compute_one_stock_phase2b_worker
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE


def test_phase2b_worker_writes_ma5_parquet(tmp_path, monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=40)
    close = np.linspace(10.0, 20.0, len(dates))

    def _fake_get_stock_daily(_self, symbol, end_date=None, count=300, adjust="qfq"):
        _ = symbol, end_date, count, adjust
        return pd.DataFrame({"close": close}, index=dates)

    monkeypatch.setattr(StorageDataSource, "get_stock_daily", _fake_get_stock_daily)

    start_s = dates[10].strftime("%Y-%m-%d")
    end_s = dates[35].strftime("%Y-%m-%d")
    sym, ok, err = _compute_one_stock_phase2b_worker(
        "000001.SZ",
        ("ma_5",),
        start_s,
        end_s,
        str(tmp_path),
        "/fake/dir",
        "qfq",
    )
    assert ok is True
    assert err is None
    out = tmp_path / "000001_SZ.parquet"
    assert out.is_file()
    df = pd.read_parquet(out)
    assert "ma_5" in df.columns
    assert (df["symbol"] == "000001.SZ").all()


class _InlineProcessPool:
    """在同一进程内执行 worker，便于 monkeypatch StorageDataSource。"""

    def __init__(self, *args, **kwargs):
        _ = args, kwargs

    def __enter__(self):
        return self

    def __exit__(self, *args):
        _ = args
        return False

    def submit(self, fn, *args, **kwargs):
        fut: Future = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except API_EXCEPTIONS as e:
            fut.set_exception(e)
        return fut


def test_phase2b_merge_writes_daily_parquet(tmp_path, monkeypatch):
    from analysis_v2.factor_batch.pipeline import _phase2B_by_stock
    from analysis_v2.factor_batch.types import BatchConfig, BatchResult

    dates = pd.bdate_range("2024-01-02", periods=40)
    close = np.linspace(10.0, 20.0, len(dates))

    def _fake_get_stock_daily(_self, symbol, end_date=None, count=300, adjust="qfq"):
        _ = symbol, end_date, count, adjust
        return pd.DataFrame({"close": close}, index=dates)

    monkeypatch.setattr(StorageDataSource, "get_stock_daily", _fake_get_stock_daily)

    d0 = dates[10].strftime("%Y-%m-%d")
    d1 = dates[20].strftime("%Y-%m-%d")
    date_strs = [
        d.strftime("%Y-%m-%d") for d in dates[10:21]
    ]

    cfg = BatchConfig(
        symbols=["000001.SZ"],
        start_date=d0,
        end_date=d1,
        factors=["ma_5"],
        output_dir=str(tmp_path / "out"),
        data_dir="/fake",
        force=True,
        stock_workers=1,
    )
    result = BatchResult()
    processed: set[str] = set()
    file_groups = {"factors": ["ma_5"]}

    with patch(
        "analysis_v2.factor_batch.pipeline.ProcessPoolExecutor",
        _InlineProcessPool,
    ):
        _phase2B_by_stock(cfg, file_groups, date_strs, result, str(tmp_path / "out"), processed)

    y = d1[:4]
    p = tmp_path / "out" / y / d1 / "factors.parquet"
    assert p.is_file(), list((tmp_path / "out").rglob("*.parquet"))
    df = pd.read_parquet(p)
    assert "ma_5" in df.columns

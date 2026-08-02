from __future__ import annotations

import pandas as pd

from analysis_v2.signals.base import SignalBase
from analysis_v2.signals.batch import (
    BatchSignalScanner,
    MemoizingDataSource,
    TushareBatchDataSource,
)


class _CountingSource:
    def __init__(self) -> None:
        self.daily_calls = 0

    def get_stock_daily(self, symbol: str, **kwargs: object) -> pd.DataFrame:
        self.daily_calls += 1
        return pd.DataFrame({"close": [1.0]}, index=pd.to_datetime(["2026-01-02"]))


def test_memoizing_data_source_deduplicates_calls() -> None:
    base = _CountingSource()
    source = MemoizingDataSource(base)

    first = source.get_stock_daily("000001.SZ", count=20)
    second = source.get_stock_daily("000001.SZ", count=20)

    assert base.daily_calls == 1
    assert first is second
    assert source.cache_stats == {"hits": 1, "misses": 1, "entries": 1}


class _BatchTestSignal(SignalBase):
    name = "_batch_test_signal"
    signal_type = "cross"

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-03"],
                "direction": ["buy", "sell"],
                "strength": [0.8, 0.4],
            }
        )


def test_batch_scanner_filters_recent_results() -> None:
    scanner = BatchSignalScanner([_BatchTestSignal.name], data_source=_CountingSource())
    scans = scanner.scan(["000001.SZ"], end_date="2026-01-03", recent_days=1)

    assert list(scans) == ["000001.SZ"]
    assert [r.direction for r in scans["000001.SZ"].results] == ["sell"]
    assert not scans["000001.SZ"].failures


class _FakePro:
    def trade_cal(self, **_: object) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "cal_date": ["20260105", "20260102", "20260101"],
                "is_open": [1, 1, 1],
            }
        )

    def daily(self, *, trade_date: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "600519.SH"],
                "trade_date": [trade_date, trade_date],
                "open": [10.0, 100.0],
                "high": [11.0, 101.0],
                "low": [9.0, 99.0],
                "close": [10.5, 100.5],
                "pre_close": [10.0, 100.0],
                "change": [0.5, 0.5],
                "pct_chg": [5.0, 0.5],
                "vol": [10.0, 20.0],
                "amount": [30.0, 40.0],
            }
        )

    def index_daily(self, *, ts_code: str, **_: object) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts_code": [ts_code],
                "trade_date": ["20260105"],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "vol": [1.0],
                "amount": [2.0],
            }
        )


class _FakeTushareSource:
    def __init__(self) -> None:
        self._pro = _FakePro()


def test_tushare_batch_source_reuses_market_rows() -> None:
    source = TushareBatchDataSource(
        _FakeTushareSource(),
        ["000001.SZ", "600519.SH"],
        end_date="2026-01-05",
        history_bars=3,
    )

    daily = source.get_stock_daily("000001.SZ", count=2)
    index = source.get_index_daily("000300.SH")

    assert daily.shape[0] == 2
    assert daily.index.max() == pd.Timestamp("2026-01-05")
    assert daily.loc[daily.index[0], "volume"] == 1000.0
    assert index.shape[0] == 1
    assert source.batch_stats["loaded_dates"] == 3
    assert source.batch_stats["loaded_symbols"] == 2

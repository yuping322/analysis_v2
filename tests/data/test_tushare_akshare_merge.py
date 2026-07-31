"""Tushare + AKShare canonical merge contract tests.

These tests use offline fakes. They verify the boundary between provider output
and the single canonical DataFrame consumed by the rest of the system.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data.router import AutoDataSource
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.core.schemas import TABLES


class _FakeSource:
    def __init__(self, daily=None, valuation=None):
        self.daily = daily
        self.valuation = valuation
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def get_stock_daily(self, *args, **kwargs):
        self.calls.append("get_stock_daily")
        return self.daily

    def get_valuation(self, *args, **kwargs):
        self.calls.append("get_valuation")
        return self.valuation


def _daily_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.set_index(pd.to_datetime(frame.pop("date")))


def _valuation_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.set_index(pd.to_datetime(frame.pop("date")))


def _router(tushare: _FakeSource, akshare: _FakeSource) -> AutoDataSource:
    router = AutoDataSource()
    router._sources["tushare"] = tushare
    router._sources["akshare"] = akshare
    return router


def test_stock_daily_merge_returns_union_and_coalesces_cells():
    tushare = _FakeSource(
        daily={
            "000001.SZ": _daily_frame(
                [
                    {
                        "date": "2026-01-02",
                        "open": 10.0,
                        "close": 11.0,
                        "volume": 100.0,
                        "amount": 1000.0,
                    }
                ]
            ),
            "000002.SZ": _daily_frame(
                [
                    {
                        "date": "2026-01-02",
                        "open": None,
                        "close": 21.0,
                        "volume": 200.0,
                        "amount": 2000.0,
                    }
                ]
            ),
        }
    )
    akshare = _FakeSource(
        daily={
            "000001.SZ": _daily_frame(
                [
                    {
                        "date": "2026-01-02",
                        "open": 99.0,
                        "turnover_rate": 0.20,
                    }
                ]
            ),
            "000002.SZ": _daily_frame(
                [
                    {
                        "date": "2026-01-02",
                        "open": 20.0,
                        "turnover_rate": 0.30,
                    }
                ]
            ),
            "000003.SZ": _daily_frame(
                [
                    {
                        "date": "2026-01-02",
                        "open": 30.0,
                        "turnover_rate": 0.40,
                    }
                ]
            ),
        }
    )

    result = _router(tushare, akshare).get_stock_daily(
        ["000001.SZ", "000002.SZ", "000003.SZ"],
        start_date="2026-01-02",
        end_date="2026-01-02",
        adjust="qfq",
        merge="field",
    )

    assert set(result["symbol"]) == {"000001.SZ", "000002.SZ", "000003.SZ"}
    assert result["adjust"].eq("qfq").all()
    by_symbol = result.set_index("symbol")
    assert by_symbol.loc["000001.SZ", "open"] == 10.0
    assert by_symbol.loc["000002.SZ", "open"] == 20.0
    assert by_symbol.loc["000002.SZ", "close"] == 21.0
    assert by_symbol.loc["000003.SZ", "turnover_rate"] == 0.40
    assert "ts_code" not in result.columns
    # _source is the row-level primary source for backward compatibility;
    # participation of both providers is asserted through their calls above.
    assert set(by_symbol["_source"]) == {"tushare"}
    assert tushare.calls == ["get_stock_daily"]
    assert akshare.calls == ["get_stock_daily"]


def test_valuation_merge_maps_provider_fields_to_one_schema():
    tushare = _FakeSource(
        valuation={
            "000001.SZ": _valuation_frame(
                [
                    {
                        "date": "2026-01-02",
                        "pe_ratio_static": 12.0,
                        "pe_ratio": 11.0,
                        "ps_ratio_static": 2.0,
                        "ps_ratio": 1.8,
                        "turnover_rate": 0.15,
                    }
                ]
            )
        }
    )
    akshare = _FakeSource(
        valuation={
            "000001.SZ": _valuation_frame(
                [
                    {
                        "date": "2026-01-02",
                        "pb_ratio": 1.5,
                        "market_cap": 1_000_000.0,
                    }
                ]
            )
        }
    )

    result = _router(tushare, akshare).get_valuation(
        "000001.SZ",
        start_date="2026-01-02",
        end_date="2026-01-02",
        merge="field",
    )

    assert len(result) == 1
    assert {"symbol", "date", "pe_ratio", "ps_ratio", "pb_ratio", "market_cap", "turnover_ratio"}.issubset(result.columns)
    row = result.iloc[0]
    assert row["symbol"] == "000001.SZ"
    assert row["pe_ratio"] == 11.0
    assert row["ps_ratio"] == 1.8
    assert row["pb_ratio"] == 1.5
    assert row["turnover_ratio"] == 0.15
    assert "pe_ratio_static" not in result.columns
    assert "ps_ratio_static" not in result.columns


def test_merge_mode_does_not_call_unfunded_sources():
    tushare = _FakeSource(daily={"000001.SZ": _daily_frame([{"date": "2026-01-02", "close": 1.0}])})
    akshare = _FakeSource(daily={"000001.SZ": _daily_frame([{"date": "2026-01-02", "open": 1.0}])})
    eastmoney = _FakeSource(daily={"000001.SZ": _daily_frame([{"date": "2026-01-02", "close": 99.0}])})
    router = _router(tushare, akshare)
    router._sources["eastmoney"] = eastmoney

    router.get_stock_daily("000001.SZ", end_date="2026-01-02", merge="field")

    assert eastmoney.calls == []


def test_merge_mode_without_available_sources_returns_empty_frame(monkeypatch):
    router = AutoDataSource()
    monkeypatch.setattr(router, "_get_sources_for_method", lambda *_: [])

    result = router.get_stock_daily(
        "999999.SZ",
        end_date="2026-01-02",
        merge="field",
    )

    assert result.empty


def test_sparse_refresh_preserves_existing_canonical_fields(tmp_path):
    manager = StoreManager(str(tmp_path), table_registry=TABLES)
    old = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": [pd.Timestamp("2026-01-02")],
            "adjust": ["qfq"],
            "open": [10.0],
            "close": [11.0],
            "_source": ["tushare"],
        }
    )
    new = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": [pd.Timestamp("2026-01-02")],
            "adjust": ["qfq"],
            "open": [None],
            "turnover_rate": [0.25],
            "_source": ["akshare"],
        }
    )

    manager.upsert_write("stock_daily", old, partition_value="2026-01-02")
    manager.upsert_write("stock_daily", new, partition_value="2026-01-02")
    result = manager.read("stock_daily", where={"date": pd.Timestamp("2026-01-02")})

    assert len(result) == 1
    row = result.iloc[0]
    assert row["open"] == 10.0
    assert row["close"] == 11.0
    assert row["turnover_rate"] == 0.25

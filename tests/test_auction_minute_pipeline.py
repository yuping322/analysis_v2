from __future__ import annotations

import pandas as pd
import pytest

from scripts.auction_minute_data import pipeline
from scripts.auction_minute_data.pipeline import (
    collect_snapshot,
    fetch_eastmoney_fast,
    normalize_snapshot,
    probe_minute_history,
    summarize_probe,
)
from scripts.auction_minute_data.execution_replay import build_replay, summarize_replay


def test_normalize_snapshot_keeps_pit_metadata_and_numeric_fields() -> None:
    raw = pd.DataFrame({"代码": ["000001.SZ", "000001.SZ"], "最新价": [10, "10.1"], "成交量": [100, 120]})
    result = normalize_snapshot(raw, trade_date="2026-07-24", captured_at="now", source="test")
    assert len(result) == 1
    assert result.iloc[0]["symbol"] == "000001.SZ"
    assert result.iloc[0]["price"] == 10.1
    assert result.iloc[0]["lineage"] == "forward_capture"


def test_normalize_snapshot_returns_empty_for_missing_symbol() -> None:
    result = normalize_snapshot(pd.DataFrame({"最新价": [10]}), trade_date="2026-07-24", captured_at="now", source="test")
    assert result.empty


def test_normalize_snapshot_maps_tushare_market_spot_columns() -> None:
    raw = pd.DataFrame({"ts_code": ["000001.SZ"], "open": [10], "close": [10.2], "vol": [12]})
    result = normalize_snapshot(raw, trade_date="2026-07-24", captured_at="now", source="test")
    assert result.iloc[0]["symbol"] == "000001.SZ"
    assert result.iloc[0]["price"] == 10.2
    assert result.iloc[0]["volume"] == 12
    assert pd.isna(result.iloc[0]["is_limit_up"])


def test_normalize_snapshot_derives_limit_flags_when_limit_prices_exist() -> None:
    raw = pd.DataFrame({"代码": ["000001.SZ", "600000.SH"], "最新价": [11, 9],
                        "涨停价": [11, 10], "跌停价": [9, 9]})
    result = normalize_snapshot(raw, trade_date="2026-07-24", captured_at="now", source="test")
    assert result["is_limit_up"].tolist() == [True, False]
    assert result["is_limit_down"].tolist() == [False, True]


def test_summarize_probe_calculates_coverage_by_source_and_kind() -> None:
    result = {"sources": {"demo": {
        "available": True,
        "auction": {"a": {"status": "no_data"}, "b": {"status": "ok"}},
        "minute_5min": {"a": {"status": "ok"}},
    }}}
    summary = summarize_probe(result)
    assert summary["demo"]["auction"] == {"ok": 1, "total": 2, "coverage": 0.5}
    assert summary["demo"]["minute_5min"]["coverage"] == 1.0


def test_collect_snapshot_retries_empty_result_without_writing(monkeypatch) -> None:
    calls = 0

    def fetch(*, date: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return pd.DataFrame()

    result = collect_snapshot("2026-07-24", capture_label="auction_0925",
                              fetch=fetch, max_attempts=2, retry_delay_seconds=0)
    assert result["status"] == "no_data"
    assert calls == 2


def test_collect_snapshot_writes_labelled_partition_and_coverage(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(pipeline, "AUCTION_DIR", tmp_path)
    raw = pd.DataFrame({"代码": ["000001.SZ"], "最新价": [10], "今开": [10]})
    def fetch(*, date: str) -> pd.DataFrame:
        return raw

    result = collect_snapshot("2026-07-24", capture_label="open_0930",
                              fetch=fetch, max_attempts=1)
    path = tmp_path / "trade_date=2026-07-24" / "open_0930.parquet"
    assert result["status"] == "ok"
    assert result["path"] == str(path)
    assert path.exists()
    saved = pd.read_parquet(path)
    assert saved.iloc[0]["capture_label"] == "open_0930"


def test_probe_minute_history_reports_actual_date_range() -> None:
    class Provider:
        def get_stock_minute(self, symbol: str, date: str, freq: str) -> pd.DataFrame:
            return pd.DataFrame({"close": [1, 2]}, index=pd.to_datetime(["2026-07-23 09:35", "2026-07-23 09:40"]))

    result = probe_minute_history(Provider(), requested_dates=("2024-01-02",), symbols=("000001.SZ",))
    observation = result["observations"]["000001.SZ"][0]
    assert observation["status"] == "ok"
    assert observation["actual_min"].startswith("2026-07-23")
    assert observation["requested_date_rows"] == 0


def test_build_replay_compares_auction_with_daily_open_proxy() -> None:
    auction = pd.DataFrame({"symbol": ["000001.SZ"], "trade_date": ["2026-07-23"], "price": [10.0]})
    daily = pd.DataFrame({
        "symbol": ["000001.SZ", "000001.SZ"],
        "trade_date": ["2026-07-23", "2026-07-24"],
        "open": [10.5, 11.0], "close": [10.8, 11.5],
    })
    result = build_replay(auction, daily)
    assert result.iloc[0]["actual_return"] == pytest.approx(0.15)
    assert result.iloc[0]["proxy_return"] == pytest.approx(11.5 / 10.5 - 1)
    assert summarize_replay(result)["rows"] == 1


def test_fetch_eastmoney_fast_maps_market_symbols(monkeypatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"data": {"total": 2, "diff": [
                {"f2": 10, "f3": 1, "f4": 0.1, "f5": 2, "f6": 3,
                 "f12": "600000", "f13": 1, "f14": "浦发", "f17": 9.9, "f18": 9.8},
                {"f2": 5, "f3": 1, "f4": 0.1, "f5": 2, "f6": 3,
                 "f12": "920001", "f13": 0, "f14": "北交", "f17": 4.9, "f18": 4.8},
            ]}}

    def fake_get(*_args: object, **_kwargs: object) -> Response:
        return Response()

    monkeypatch.setattr(pipeline.requests, "get", fake_get)
    result = fetch_eastmoney_fast(date="2026-07-24", timeout=1)
    assert result["symbol"].tolist() == ["600000.SH", "920001.BJ"]
    assert result["price"].tolist() == [10, 5]

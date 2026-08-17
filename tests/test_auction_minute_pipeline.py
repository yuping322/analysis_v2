from __future__ import annotations

import pandas as pd
import pytest

from scripts.auction_minute_data import pipeline
from scripts.auction_minute_data.pipeline import (
    collect_snapshot,
    daily_check,
    fetch_eastmoney_fast,
    fetch_tencent_batch,
    normalize_snapshot,
    preflight,
    probe_minute_history,
    summarize_probe,
)
from scripts.auction_minute_data.execution_replay import build_replay, summarize_replay


def test_normalize_snapshot_keeps_pit_metadata_and_numeric_fields() -> None:
    raw = pd.DataFrame(
        {
            "代码": ["000001.SZ", "000001.SZ"],
            "最新价": [10, "10.1"],
            "成交量": [100, 120],
        }
    )
    result = normalize_snapshot(
        raw, trade_date="2026-07-24", captured_at="now", source="test"
    )
    assert len(result) == 1
    assert result.iloc[0]["symbol"] == "000001.SZ"
    assert result.iloc[0]["price"] == 10.1
    assert result.iloc[0]["lineage"] == "forward_capture"


def test_normalize_snapshot_returns_empty_for_missing_symbol() -> None:
    result = normalize_snapshot(
        pd.DataFrame({"最新价": [10]}),
        trade_date="2026-07-24",
        captured_at="now",
        source="test",
    )
    assert result.empty


def test_normalize_snapshot_maps_tushare_market_spot_columns() -> None:
    raw = pd.DataFrame(
        {"ts_code": ["000001.SZ"], "open": [10], "close": [10.2], "vol": [12]}
    )
    result = normalize_snapshot(
        raw, trade_date="2026-07-24", captured_at="now", source="test"
    )
    assert result.iloc[0]["symbol"] == "000001.SZ"
    assert result.iloc[0]["price"] == 10.2
    assert result.iloc[0]["volume"] == 12
    assert pd.isna(result.iloc[0]["is_limit_up"])


def test_normalize_snapshot_derives_limit_flags_when_limit_prices_exist() -> None:
    raw = pd.DataFrame(
        {
            "代码": ["000001.SZ", "600000.SH"],
            "最新价": [11, 9],
            "涨停价": [11, 10],
            "跌停价": [9, 9],
        }
    )
    result = normalize_snapshot(
        raw, trade_date="2026-07-24", captured_at="now", source="test"
    )
    assert result["is_limit_up"].tolist() == [True, False]
    assert result["is_limit_down"].tolist() == [False, True]


def test_summarize_probe_calculates_coverage_by_source_and_kind() -> None:
    result = {
        "sources": {
            "demo": {
                "available": True,
                "auction": {"a": {"status": "no_data"}, "b": {"status": "ok"}},
                "minute_5min": {"a": {"status": "ok"}},
            }
        }
    }
    summary = summarize_probe(result)
    assert summary["demo"]["auction"] == {"ok": 1, "total": 2, "coverage": 0.5}
    assert summary["demo"]["minute_5min"]["coverage"] == 1.0


def test_collect_snapshot_retries_empty_result_without_writing(monkeypatch) -> None:
    calls = 0

    def fetch(*, date: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        return pd.DataFrame()

    result = collect_snapshot(
        "2026-07-24",
        capture_label="auction_0925",
        fetch=fetch,
        max_attempts=2,
        retry_delay_seconds=0,
    )
    assert result["status"] == "no_data"
    assert calls == 2


def test_collect_snapshot_writes_labelled_partition_and_coverage(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(pipeline, "AUCTION_DIR", tmp_path)
    raw = pd.DataFrame({"代码": ["000001.SZ"], "最新价": [10], "今开": [10]})

    def fetch(*, date: str) -> pd.DataFrame:
        return raw

    result = collect_snapshot(
        "2026-07-24", capture_label="open_0930", fetch=fetch, max_attempts=1
    )
    path = tmp_path / "trade_date=2026-07-24" / "open_0930.parquet"
    assert result["status"] == "ok"
    assert result["path"] == str(path)
    assert path.exists()
    saved = pd.read_parquet(path)
    assert saved.iloc[0]["capture_label"] == "open_0930"


def test_probe_minute_history_reports_actual_date_range() -> None:
    class Provider:
        def get_stock_minute(self, symbol: str, date: str, freq: str) -> pd.DataFrame:
            return pd.DataFrame(
                {"close": [1, 2]},
                index=pd.to_datetime(["2026-07-23 09:35", "2026-07-23 09:40"]),
            )

    result = probe_minute_history(
        Provider(), requested_dates=("2024-01-02",), symbols=("000001.SZ",)
    )
    observation = result["observations"]["000001.SZ"][0]
    assert observation["status"] == "ok"
    assert observation["actual_min"].startswith("2026-07-23")
    assert observation["requested_date_rows"] == 0


def test_build_replay_compares_auction_with_daily_open_proxy() -> None:
    auction = pd.DataFrame(
        {"symbol": ["000001.SZ"], "trade_date": ["2026-07-23"], "price": [10.0]}
    )
    daily = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "trade_date": ["2026-07-23", "2026-07-24"],
            "open": [10.5, 11.0],
            "close": [10.8, 11.5],
        }
    )
    result = build_replay(auction, daily)
    assert result.iloc[0]["actual_return"] == pytest.approx(0.15)
    assert result.iloc[0]["proxy_return"] == pytest.approx(11.5 / 10.5 - 1)
    assert summarize_replay(result)["rows"] == 1


def test_preflight_reports_writable_and_symbol_count(monkeypatch) -> None:
    class _Response:
        content = (
            b'v_sh600000="1~2~3~4~5";v_sz000001="1~2~3~4~5";v_bj920001="1~2~3~4~5";'
        )

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(pipeline.requests, "get", lambda *_a, **_k: _Response())
    monkeypatch.setattr(
        pipeline, "_quote_symbols", lambda: ["sh600000", "sz000001", "bj920001"]
    )
    result = preflight()
    assert result["all_symbols"]["quote_symbols"] == 3
    assert result["auction_snapshot_dir"]["writable"] is True
    assert result["tencent"]["ok"] is True
    assert result["ready"] is True


def test_preflight_flags_unwritable_target(monkeypatch, tmp_path) -> None:
    class _Response:
        content = b'v_sh600000="1~2~3~4~5";'

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(pipeline.requests, "get", lambda *_a, **_k: _Response())
    monkeypatch.setattr(pipeline, "_quote_symbols", lambda: ["sh600000"])
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    monkeypatch.setattr(pipeline, "AUCTION_DIR", locked)
    try:
        result = preflight()
    finally:
        locked.chmod(0o755)
    assert result["auction_snapshot_dir"]["writable"] is False
    assert result["ready"] is False


def test_preflight_flags_tencent_failure(monkeypatch) -> None:
    def _explode(*_a: object, **_k: object) -> None:
        msg = "blocked"
        raise pipeline.requests.exceptions.ConnectionError(msg)

    monkeypatch.setattr(pipeline.requests, "get", _explode)
    monkeypatch.setattr(pipeline, "_quote_symbols", lambda: ["sh600000"])
    result = preflight()
    assert result["tencent"]["ok"] is False
    assert "tencent_error" in result
    assert result["ready"] is False


def test_daily_check_classifies_full_partial_missing(tmp_path) -> None:
    root = tmp_path / "auction_snapshot"
    for d in ("2026-07-20", "2026-07-21", "2026-07-22"):
        p = root / f"trade_date={d}"
        p.mkdir(parents=True)
        (p / "auction_0925.parquet").write_text("x")
        (p / "open_0930.parquet").write_text("x")
    # partial: only auction_0925
    (root / "trade_date=2026-07-23").mkdir(parents=True)
    (root / "trade_date=2026-07-23" / "auction_0925.parquet").write_text("x")
    # partial: only open_0930
    (root / "trade_date=2026-07-24").mkdir(parents=True)
    (root / "trade_date=2026-07-24" / "open_0930.parquet").write_text("x")
    result = daily_check(start="2026-07-20", end="2026-07-27", root=root)
    assert result["captured_full"] == ["2026-07-20", "2026-07-21", "2026-07-22"]
    assert len(result["captured_partial"]) == 2
    assert {p["date"] for p in result["captured_partial"]} == {
        "2026-07-23",
        "2026-07-24",
    }
    # freq="B" 跳过周六周日：expected = 20, 21, 22, 23, 24, 27 = 6 天（25=周六, 26=周日）
    assert result["range"]["expected_trading_days"] == 6
    assert result["captured_full_ratio"] < 0.95
    assert result["status"] == "below_threshold"


def test_daily_check_returns_no_data_for_missing_root(tmp_path) -> None:
    root = tmp_path / "absent"  # never created
    result = daily_check(root=root)
    assert result["status"] == "no_data"
    assert result["captured_full"] == []
    assert result["missing"] == []
    assert result["captured_partial"] == []


def test_daily_check_writes_full_artefact_set(monkeypatch, tmp_path) -> None:
    """daily-check --output 落盘 result.json / report.md / manifest.json。"""
    import json
    import sys

    from scripts.auction_minute_data import pipeline as pl
    from scripts.auction_minute_data.pipeline import main as pipeline_main

    root = tmp_path / "auction_snapshot"
    (root / "trade_date=2026-07-21").mkdir(parents=True)
    (root / "trade_date=2026-07-21" / "auction_0925.parquet").write_text("x")
    (root / "trade_date=2026-07-21" / "open_0930.parquet").write_text("x")
    monkeypatch.setattr(pl, "AUCTION_DIR", root)
    output = tmp_path / "check_run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pipeline",
            "daily-check",
            "--start",
            "2026-07-20",
            "--end",
            "2026-07-31",
            "--expected-coverage",
            "0.0",  # 让 main() 走 exit_code 0
            "--output",
            str(output),
        ],
    )
    exit_code = pipeline_main()
    assert exit_code == 0
    for name in ("result.json", "report.md", "manifest.json"):
        assert (output / name).exists(), f"missing {name}"
    result = json.loads((output / "result.json").read_text())
    assert "2026-07-21" in result["captured_full"]
    report = (output / "report.md").read_text()
    assert "竞价采集覆盖率日报" in report
    assert "2026-07-21" in report


def test_build_replay_writes_full_artefact_set(monkeypatch, tmp_path) -> None:
    """D3 端到端：synthetic auction + 2 日 daily panel 触发 result.json/report.md/manifest.json/replay.parquet 落盘，覆盖 ok 分支。"""
    import json
    import sys

    from scripts.auction_minute_data import execution_replay
    from scripts.auction_minute_data.execution_replay import main as replay_main

    auction_dir = tmp_path / "auction_snapshot"
    (auction_dir / "trade_date=2026-07-21").mkdir(parents=True)
    auction = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "600000.SH"],
            "trade_date": ["2026-07-21", "2026-07-21"],
            "price": [10.0, 9.05],
            "open_price": [9.95, 9.0],
            "limit_up": [11.0, 9.96],
            "limit_down": [9.0, 8.15],
            "captured_at": ["2026-07-21T09:25:30+08:00"] * 2,
            "capture_label": ["auction_0925"] * 2,
            "source": ["tencent"] * 2,
            "lineage": ["forward_capture"] * 2,
        }
    )
    auction.to_parquet(
        auction_dir / "trade_date=2026-07-21" / "auction_0925.parquet", index=False
    )
    # mock load_daily_from_cache：返回 2 日 daily panel，让 build_replay 拿到 next_close
    daily = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ", "600000.SH", "600000.SH"],
            "trade_date": pd.to_datetime(
                [
                    "2026-07-21",
                    "2026-07-22",
                    "2026-07-21",
                    "2026-07-22",
                ]
            ).normalize(),
            "open": [10.0, 10.5, 9.05, 9.0],
            "close": [10.4, 10.9, 9.10, 9.20],
        }
    )
    monkeypatch.setattr(execution_replay, "load_daily_from_cache", lambda _: daily)

    output = tmp_path / "replay_run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "execution_replay",
            "--auction-file",
            str(auction_dir / "trade_date=2026-07-21" / "auction_0925.parquet"),
            "--output",
            str(output),
        ],
    )
    exit_code = replay_main()
    assert exit_code == 0
    for name in ("result.json", "report.md", "manifest.json", "replay.parquet"):
        assert (output / name).exists(), f"missing {name}"
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "ok", f"expected ok, got {result}"
    assert result["rows"] == 2
    assert result["symbols"] == 2
    assert result["dates"] == 1
    replay = pd.read_parquet(output / "replay.parquet")
    assert "actual_return" in replay.columns
    assert "proxy_return" in replay.columns
    # 000001.SZ: actual=10.9/10.0-1=0.09, proxy=10.9/10.0-1=0.09 -> error=0
    # 600000.SH: actual=9.20/9.05-1≈0.0166, proxy=9.20/9.05-1≈0.0166 -> error=0
    # 同一行内 actual == proxy 因 daily mock 没让 auction_price 偏离 open
    assert (replay["return_error"].abs() < 1e-6).all()
    assert (~replay["auction_at_limit_up"]).all()  # 10.0 != 11.0, 9.05 != 9.96


def test_fetch_eastmoney_fast_maps_market_symbols(monkeypatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "data": {
                    "total": 2,
                    "diff": [
                        {
                            "f2": 10,
                            "f3": 1,
                            "f4": 0.1,
                            "f5": 2,
                            "f6": 3,
                            "f12": "600000",
                            "f13": 1,
                            "f14": "浦发",
                            "f17": 9.9,
                            "f18": 9.8,
                        },
                        {
                            "f2": 5,
                            "f3": 1,
                            "f4": 0.1,
                            "f5": 2,
                            "f6": 3,
                            "f12": "920001",
                            "f13": 0,
                            "f14": "北交",
                            "f17": 4.9,
                            "f18": 4.8,
                        },
                    ],
                }
            }

    def fake_get(*_args: object, **_kwargs: object) -> Response:
        return Response()

    monkeypatch.setattr(pipeline.requests, "get", fake_get)
    result = fetch_eastmoney_fast(date="2026-07-24", timeout=1)
    assert result["symbol"].tolist() == ["600000.SH", "920001.BJ"]
    assert result["price"].tolist() == [10, 5]


def test_fetch_tencent_batch_parses_execution_fields(monkeypatch) -> None:
    fields = [""] * 88
    for index, value in {
        1: "浦发银行",
        2: "600000",
        3: "9.09",
        4: "9.05",
        5: "9.08",
        30: "20260724100535",
        31: "0.04",
        32: "0.44",
        33: "9.12",
        34: "9.04",
        36: "141096",
        47: "9.96",
        48: "8.15",
        57: "12806.0377",
    }.items():
        fields[index] = value

    class Response:
        content = f'v_sh600000="{"~".join(fields)}";'.encode("gbk")

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(pipeline, "_quote_symbols", lambda: ["sh600000"])

    def fake_get(*_args: object, **_kwargs: object) -> Response:
        return Response()

    monkeypatch.setattr(pipeline.requests, "get", fake_get)
    result = fetch_tencent_batch(date="2026-07-24", batch_size=1, workers=1)
    assert result.iloc[0]["symbol"] == "600000.SH"
    assert result.iloc[0]["open_price"] == "9.08"
    assert result.iloc[0]["volume"] == 14_109_600
    assert result.iloc[0]["amount"] == pytest.approx(128_060_377)
    assert result.iloc[0]["limit_up"] == "9.96"

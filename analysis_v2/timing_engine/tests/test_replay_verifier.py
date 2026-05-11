"""Tests for ReplayVerifier."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.core.types import BarEvent, TickEvent
from analysis_v2.timing_engine.engine import ScanResult
from analysis_v2.timing_engine.orchestrator import SignalResult
from analysis_v2.timing_engine.replay_verifier import ComparisonReport, ReplayVerifier


@pytest.fixture
def mock_ticks_df():
    rows = []
    base = datetime(2026, 4, 28, 14, 55)
    for i in range(10):
        rows.append(
            {
                "time": (base.hour * 10000 + (base.minute + i) * 100),
                "price": 11.42 + i * 0.005,
                "vol": 1000 + i * 100,
                "amount": (11.42 + i * 0.005) * (1000 + i * 100),
                "buyorsell": i % 3,
            }
        )
    return pd.DataFrame(rows)


class TestComparisonReport:
    def test_creates_with_defaults(self):
        report = ComparisonReport(
            symbol="000001",
            date="20260428",
            baseline_count=10,
            replay_count=8,
            matched=7,
            mismatched=1,
            missing_in_baseline=1,
            missing_in_replay=1,
        )
        assert report.symbol == "000001"
        assert report.details == []


@patch("analysis_v2.timing_engine.replay_verifier.ReplayVerifier._create_data_source")
class TestReplayVerifierInit:
    def test_constructor_creates_components(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        assert v.symbol == "000001"
        assert v.replay_date == "20260428"
        assert v.max_ticks == 100
        assert v._bar_builder is not None
        assert v._accumulating_ds is not None
        assert v._baseline is None
        assert v._incremental_results == []


# ── Helper ─────────────────────────────────────────────


def _make_scan_result(
    symbol="000001",
    timestamp="2026-04-28 00:00",
    minute_signals=None,
    daily_signals=None,
):
    return ScanResult(
        symbol=symbol,
        timestamp=timestamp,
        minute_signals=minute_signals or [],
        daily_signals=daily_signals or [],
    )


def _make_signal(name="test", direction="buy", strength=0.8):
    return SignalResult(
        symbol="000001",
        signal_name=name,
        signal_type="test",
        direction=direction,
        strength=strength,
        date=datetime(2026, 4, 28),
    )


@patch("analysis_v2.timing_engine.replay_verifier.ReplayVerifier._create_data_source")
class TestReplayVerifierBaseline:
    def test_run_baseline_empty_if_no_signals(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        with patch(
            "analysis_v2.timing_engine.replay_verifier.TimingEngine.scan"
        ) as mock_scan:
            mock_scan.return_value = _make_scan_result()
            v.run_baseline()
            assert len(v._baseline.minute_signals) == 0
            assert len(v._baseline.daily_signals) == 0

    def test_run_baseline_stores_results(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        sr = _make_scan_result(
            minute_signals=[_make_signal(name="test_minute")],
            daily_signals=[_make_signal(name="test_daily")],
        )
        with patch(
            "analysis_v2.timing_engine.replay_verifier.TimingEngine.scan"
        ) as mock_scan:
            mock_scan.return_value = sr
            v.run_baseline()
            assert len(v._baseline.minute_signals) == 1
            assert v._baseline.minute_signals[0].signal_name == "test_minute"
            assert len(v._baseline.daily_signals) == 1


@patch("analysis_v2.timing_engine.replay_verifier.ReplayVerifier._create_data_source")
class TestReplayVerifierTickProcessing:
    @patch(
        "analysis_v2.timing_engine.replay_verifier.ReplayVerifier._create_tick_client"
    )
    def test_fetch_ticks_empty_if_unavailable(self, mock_tick, mock_cds):
        mock_ds = MagicMock()
        mock_cds.return_value = mock_ds
        mock_tick_client = MagicMock()
        mock_tick_client._get_client.return_value.transactions.return_value = None
        mock_tick.return_value = mock_tick_client
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        result = v._fetch_ticks()
        assert result is None

    def test_row_to_tick_creates_tick_event(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428")
        row = pd.Series(
            {
                "time": 145500,
                "price": 11.45,
                "vol": 2000,
                "amount": 22900.0,
                "buyorsell": 1,
            }
        )
        tick = v._row_to_tick(row)
        assert isinstance(tick, TickEvent)
        assert tick.price == 11.45
        assert tick.volume == 2000
        assert tick.direction == "buy"
        assert tick.symbol == "000001"

    def test_on_bar_appends_and_tracks(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428")
        bar = BarEvent(
            symbol="000001",
            freq="5min",
            open=11.41,
            high=11.45,
            low=11.40,
            close=11.43,
            volume=1000,
            amount=11430.0,
            timestamp=datetime(2026, 4, 28, 14, 55),
        )
        with patch.object(v._engine, "scan") as mock_scan:
            mock_scan.return_value = _make_scan_result()
            with patch.object(v._accumulating_ds, "append_minute_bar") as mock_append:
                v._on_bar(bar)
                mock_append.assert_called_once_with(bar)
                assert len(v._bar_timeline) == 1
                # scan() called for 5min bars
                mock_scan.assert_called_once()

    def test_on_bar_5min_triggers_engine_scan(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428")
        bar_5min = BarEvent(
            symbol="000001",
            freq="5min",
            open=11.41,
            high=11.45,
            low=11.40,
            close=11.43,
            volume=1000,
            amount=11430.0,
            timestamp=datetime(2026, 4, 28, 14, 55),
        )
        with patch.object(v._engine, "scan") as mock_scan:
            mock_scan.return_value = _make_scan_result()
            v._on_bar(bar_5min)
            mock_scan.assert_called_once()
            assert len(v._incremental_results) == 1

    def test_on_bar_1min_tracks_for_daily(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428")
        bar_1min = BarEvent(
            symbol="000001",
            freq="1min",
            open=11.46,
            high=11.46,
            low=11.46,
            close=11.46,
            volume=1000,
            amount=11460.0,
            timestamp=datetime(2026, 4, 28, 15, 0),
        )
        with patch.object(v._engine, "scan"):
            v._on_bar(bar_1min)
        assert v._daily_bar is bar_1min


@patch("analysis_v2.timing_engine.replay_verifier.ReplayVerifier._create_data_source")
class TestReplayVerifierCompare:
    def test_compare_returns_report(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        sr = _make_signal(name="test", direction="buy", strength=0.8)
        v._baseline = _make_scan_result(minute_signals=[sr])
        v._incremental_results = [_make_scan_result(minute_signals=[sr])]
        v._replay_daily = _make_scan_result()
        report = v.compare()
        assert isinstance(report, ComparisonReport)
        assert report.baseline_count == 1
        assert report.replay_count == 1
        assert report.matched == 1

    def test_compare_mismatch_detected(self, mock_cds):
        mock_cds.return_value = MagicMock()
        v = ReplayVerifier("000001", "20260428", max_ticks=100)
        sr_bl = _make_signal(name="test", direction="buy", strength=0.8)
        sr_rp = _make_signal(name="test", direction="buy", strength=0.5)
        v._baseline = _make_scan_result(minute_signals=[sr_bl])
        v._incremental_results = [_make_scan_result(minute_signals=[sr_rp])]
        v._replay_daily = _make_scan_result()
        report = v.compare()
        assert report.matched == 0
        assert report.mismatched == 1

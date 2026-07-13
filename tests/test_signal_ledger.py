"""Tests for analysis_v2.attribution.signal_ledger."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from analysis_v2.attribution.signal_ledger import SignalLedger, _compute_outcome


@pytest.fixture
def tmp_db_path() -> str:
    return str(Path(tempfile.mkdtemp()) / "test_ledger.duckdb")


@pytest.fixture
def bars() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "open": [10.0 + i * 0.1 for i in range(60)],
            "close": [10.0 + i * 0.1 for i in range(60)],
        }
    )


@pytest.fixture
def bench() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    return pd.DataFrame({"date": dates, "close": [100.0 + i * 0.05 for i in range(60)]})


class TestRecordDedup:
    def test_record_is_idempotent(self, tmp_db_path):
        with SignalLedger(tmp_db_path) as ledger:
            ledger.record(
                ts="2024-01-15 10:00:00",
                symbol="000001.SZ",
                signal_name="test_sig",
                direction="buy",
                strength=0.8,
            )
            ledger.record(
                ts="2024-01-15 10:00:00",
                symbol="000001.SZ",
                signal_name="test_sig",
                direction="buy",
                strength=0.8,
            )
            n = ledger._conn.execute("SELECT count(*) FROM triggers").fetchone()[0]
            assert n == 1

    def test_different_signal_name_not_deduped(self, tmp_db_path):
        with SignalLedger(tmp_db_path) as ledger:
            ledger.record(
                ts="2024-01-15 10:00:00",
                symbol="000001.SZ",
                signal_name="sig_a",
                direction="buy",
                strength=0.8,
            )
            ledger.record(
                ts="2024-01-15 10:00:00",
                symbol="000001.SZ",
                signal_name="sig_b",
                direction="buy",
                strength=0.8,
            )
            n = ledger._conn.execute("SELECT count(*) FROM triggers").fetchone()[0]
            assert n == 2

    def test_llm_fallback_flag_persisted(self, tmp_db_path):
        with SignalLedger(tmp_db_path) as ledger:
            ledger.record(
                ts="2024-01-15 10:00:00",
                symbol="000001.SZ",
                signal_name="llm_announcement_alert",
                direction="buy",
                strength=0.8,
                is_llm=True,
                llm_fallback=True,
                metadata={"is_fallback": True},
            )
            row = ledger._conn.execute(
                "SELECT is_llm, llm_fallback FROM triggers"
            ).fetchone()
            assert row == (True, True)


class TestComputeOutcome:
    def test_entry_is_next_day_open(self, bars, bench):
        trigger_ts = pd.Timestamp("2024-01-05 15:00:00")
        out = _compute_outcome(trigger_ts, bars, bench, horizon=5)
        assert out is not None
        entry_date, *_rest = out
        assert entry_date == "2024-01-06"

    def test_forward_return_matches_manual_calc(self, bars, bench):
        trigger_ts = pd.Timestamp("2024-01-05 15:00:00")
        out = _compute_outcome(trigger_ts, bars, bench, horizon=5)
        _entry_date, fwd_ret, _bench_ret, _excess, _max_dd = out
        # entry = 2024-01-06 (index 5, open=10.5); fwd = index 5+5=10 (close=11.0)
        entry_price = bars.loc[5, "open"]
        fwd_price = bars.loc[10, "close"]
        expected_ret = fwd_price / entry_price - 1
        assert fwd_ret == pytest.approx(expected_ret)

    def test_max_drawdown_nonpositive(self, bars, bench):
        trigger_ts = pd.Timestamp("2024-01-05 15:00:00")
        out = _compute_outcome(trigger_ts, bars, bench, horizon=10)
        *_, max_dd = out
        # Monotonically increasing price series -> no drawdown below entry.
        assert max_dd <= 1e-9

    def test_insufficient_forward_data_returns_none(self, bars, bench):
        trigger_ts = pd.Timestamp("2024-01-05")
        out = _compute_outcome(trigger_ts, bars, bench, horizon=200)
        assert out is None

    def test_no_bars_returns_none(self, bench):
        out = _compute_outcome(
            pd.Timestamp("2024-01-05"), pd.DataFrame(), bench, horizon=5
        )
        assert out is None

    def test_trigger_after_all_bars_returns_none(self, bars, bench):
        out = _compute_outcome(pd.Timestamp("2024-06-01"), bars, bench, horizon=5)
        assert out is None


class TestBackfillNoSimulatedData:
    def test_missing_price_data_is_skipped_not_faked(self, tmp_db_path, monkeypatch):
        """行情缺失时 backfill 必须跳过并计入 skipped，绝不写入任何模拟/随机 outcome。"""
        with SignalLedger(tmp_db_path) as ledger:
            old_ts = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            ledger.record(
                ts=old_ts,
                symbol="999999.SZ",
                signal_name="test_sig",
                direction="buy",
                strength=0.5,
            )

            class _EmptyDataSource:
                def get_stock_daily(self, *args, **kwargs):
                    return pd.DataFrame()

                def get_index_daily(self, *args, **kwargs):
                    return pd.DataFrame()

            result = ledger.backfill(data_source=_EmptyDataSource(), horizons=[1])
            assert result["filled"] == 0
            assert result["skipped"] == 1

            n_outcomes = ledger._conn.execute(
                "SELECT count(*) FROM outcomes"
            ).fetchone()[0]
            assert n_outcomes == 0

    def test_backfill_fills_with_real_bars(self, tmp_db_path, bars, bench):
        with SignalLedger(tmp_db_path) as ledger:
            old_ts = "2024-01-05 15:00:00"
            ledger.record(
                ts=old_ts,
                symbol="000001.SZ",
                signal_name="test_sig",
                direction="buy",
                strength=0.5,
            )

            class _FakeDataSource:
                def get_stock_daily(self, *args, **kwargs):
                    return bars.copy()

                def get_index_daily(self, *args, **kwargs):
                    return bench.copy()

            result = ledger.backfill(data_source=_FakeDataSource(), horizons=[5])
            assert result["filled"] == 1
            assert result["skipped"] == 0

            row = ledger._conn.execute(
                "SELECT horizon_days, forward_return FROM outcomes"
            ).fetchone()
            assert row[0] == 5
            assert row[1] is not None


class TestReport:
    def test_report_aggregates_by_signal_name(self, tmp_db_path, bars, bench):
        with SignalLedger(tmp_db_path) as ledger:
            ledger.record(
                ts="2024-01-05 15:00:00",
                symbol="000001.SZ",
                signal_name="sig_a",
                direction="buy",
                strength=0.8,
                is_llm=True,
                llm_fallback=False,
            )
            ledger.record(
                ts="2024-01-05 15:01:00",
                symbol="000002.SZ",
                signal_name="sig_a",
                direction="buy",
                strength=0.6,
                is_llm=True,
                llm_fallback=True,
            )

            class _FakeDataSource:
                def get_stock_daily(self, *args, **kwargs):
                    return bars.copy()

                def get_index_daily(self, *args, **kwargs):
                    return bench.copy()

            ledger.backfill(data_source=_FakeDataSource(), horizons=[5, 20])
            # window must span from the fixture's fixed 2024 trigger dates to "now"
            report = ledger.report(window_days=99999)

        assert not report.empty
        row = report[report["signal_name"] == "sig_a"].iloc[0]
        assert row["n_triggers"] == 2
        assert row["fallback_ratio"] == pytest.approx(0.5)

    def test_report_empty_ledger(self, tmp_db_path):
        with SignalLedger(tmp_db_path) as ledger:
            report = ledger.report(window_days=30)
        assert report.empty


class TestPendingSummary:
    def test_pending_summary_counts_unfilled(self, tmp_db_path):
        with SignalLedger(tmp_db_path) as ledger:
            old_ts = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            ledger.record(
                ts=old_ts,
                symbol="000001.SZ",
                signal_name="test_sig",
                direction="buy",
                strength=0.5,
            )
            summary = ledger.pending_summary(horizons=[1, 5, 20])
        assert set(summary["horizon_days"]) == {1, 5, 20}
        assert (summary["n_pending"] == 1).all()

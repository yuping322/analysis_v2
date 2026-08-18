"""Tests for position analysis."""

from analysis_v2.backtesting.position import (
    compute_concentration_series,
    compute_position_count,
    compute_top_n_concentration,
)
from analysis_v2.backtesting.trade_analyzer import TradeAnalysisResult
from analysis_v2.backtesting.types import HoldingEntry, HoldingSnapshot


def test_position_analysis_result():
    r = TradeAnalysisResult()
    assert r.total_trades == 0
    assert r.win_rate == 0.0


def test_compute_top_n_concentration():
    snapshots = [
        HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=0.5, shares=500),
                HoldingEntry(code="B", weight=0.3, shares=300),
                HoldingEntry(code="C", weight=0.2, shares=200),
            ],
        ),
    ]
    result = compute_top_n_concentration(snapshots, n=2)
    assert abs(result.iloc[0] - 0.8) < 0.01


def test_compute_concentration_series():
    snapshots = [
        HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=0.5, shares=500),
                HoldingEntry(code="B", weight=0.5, shares=500),
            ],
        ),
        HoldingSnapshot(
            date="2024-01-02",
            holdings=[
                HoldingEntry(code="A", weight=0.6, shares=600),
                HoldingEntry(code="B", weight=0.4, shares=400),
            ],
        ),
    ]
    hhi, _eff_n = compute_concentration_series(snapshots)
    assert len(hhi) == 2


def test_compute_position_count():
    snapshots = [
        HoldingSnapshot(
            date="2024-01-01",
            holdings=[
                HoldingEntry(code="A", weight=0.5, shares=500),
                HoldingEntry(code="B", weight=0.5, shares=500),
            ],
        ),
        HoldingSnapshot(
            date="2024-01-02",
            holdings=[
                HoldingEntry(code="A", weight=1.0, shares=1000),
            ],
        ),
    ]
    result = compute_position_count(snapshots)
    assert len(result) == 2

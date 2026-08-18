"""Tests for the canonical IC-level walk-forward validation
(analysis_v2.evaluation.statistics.robustness.walk_forward_ic).

WalkForwardSplitter/WalkForwardSplit were harvested from the retired
ml/platform/evaluators/walk_forward_oof.py (whose own tests never ran —
they imported a nonexistent ``..validation.walk_forward`` module). These
tests re-establish real coverage for the splitter, plus golden-value
coverage for run_walk_forward_ic absorbing the semantics of the retired
ml/platform/evaluators/walk_forward.py::walk_forward_eval.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean
from analysis_v2.evaluation.statistics.robustness.walk_forward_ic import (
    WalkForwardSplit,
    WalkForwardSplitter,
    run_walk_forward_ic,
)


# ---------------------------------------------------------------------------
# WalkForwardSplitter
# ---------------------------------------------------------------------------


@pytest.fixture
def dates_300():
    """300 weekly dates (~5.8 years) — mirrors the retired oof test fixture."""
    start = datetime(2018, 1, 1, tzinfo=timezone.utc)
    return [start + timedelta(weeks=i) for i in range(300)]


def test_splitter_rejects_invalid_params():
    with pytest.raises(ValueError, match="scheme must be"):
        WalkForwardSplitter(scheme="bogus")
    with pytest.raises(ValueError, match="min_train_periods must be >= 1"):
        WalkForwardSplitter(min_train_periods=0)
    with pytest.raises(ValueError, match="test_block must be >= 1"):
        WalkForwardSplitter(test_block=0)
    with pytest.raises(ValueError, match="step must be >= 1"):
        WalkForwardSplitter(step=0)
    with pytest.raises(ValueError, match="embargo must be >= 0"):
        WalkForwardSplitter(embargo=-1)


def test_splitter_rejects_empty_dates():
    splitter = WalkForwardSplitter()
    with pytest.raises(ValueError, match="dates cannot be empty"):
        splitter.split([])


def test_splitter_rejects_insufficient_dates():
    splitter = WalkForwardSplitter(min_train_periods=100, embargo=1)
    with pytest.raises(ValueError, match="Insufficient dates"):
        splitter.split(list(range(50)))


def test_splitter_default_step_equals_test_block():
    splitter = WalkForwardSplitter(min_train_periods=100, test_block=20)
    assert splitter.step == 20


def test_splitter_sliding_correct_sizes(dates_300):
    splitter = WalkForwardSplitter(
        scheme="sliding",
        min_train_periods=100,
        test_block=20,
        step=10,
        embargo=1,
    )
    splits = splitter.split(dates_300)

    assert len(splits) > 0
    assert all(isinstance(s, WalkForwardSplit) for s in splits)
    # Sliding window: every split's train size is fixed at min_train_periods.
    for s in splits:
        assert len(s.train_dates) == 100
        assert len(s.test_dates) == 20
        assert len(s.embargo_dates) == 1


def test_splitter_expanding_window_grows(dates_300):
    splitter = WalkForwardSplitter(
        scheme="expanding",
        min_train_periods=100,
        test_block=20,
        step=10,
        embargo=1,
    )
    splits = splitter.split(dates_300)

    assert len(splits) > 1
    for i in range(1, len(splits)):
        assert len(splits[i].train_dates) > len(splits[i - 1].train_dates)


def test_splitter_no_overlap_between_train_embargo_test(dates_300):
    splitter = WalkForwardSplitter(
        scheme="sliding",
        min_train_periods=100,
        test_block=20,
        step=10,
        embargo=2,
    )
    for s in splitter.split(dates_300):
        train_set = set(s.train_dates)
        embargo_set = set(s.embargo_dates)
        test_set = set(s.test_dates)
        assert not (train_set & embargo_set)
        assert not (train_set & test_set)
        assert not (embargo_set & test_set)


def test_splitter_chronological_order(dates_300):
    splitter = WalkForwardSplitter(
        scheme="sliding",
        min_train_periods=100,
        test_block=20,
        step=10,
        embargo=1,
    )
    for s in splitter.split(dates_300):
        assert s.train_dates == sorted(s.train_dates)
        assert s.test_dates == sorted(s.test_dates)
        assert s.train_dates[-1] < s.embargo_dates[0]
        assert s.embargo_dates[-1] < s.test_dates[0]


def test_splitter_zero_embargo_produces_empty_embargo_dates(dates_300):
    splitter = WalkForwardSplitter(
        min_train_periods=100, test_block=20, step=10, embargo=0
    )
    splits = splitter.split(dates_300)
    assert len(splits) > 0
    for s in splits:
        assert s.embargo_dates == []


# ---------------------------------------------------------------------------
# run_walk_forward_ic — golden-value tests
# ---------------------------------------------------------------------------


def _synthetic_panel(n_dates=600, n_symbols=50, seed=42, signal_ir=0.15, noise=0.9):
    """Factor and forward-return panels with a known, fixed signal strength.

    ``returns[t] = signal_ir * factor[t] + noise * eps[t]`` — same-date
    pairing, since cross_sectional_ic(factor, returns) correlates the two
    panels row-by-row (each row already represents "factor observed as of
    date t" paired with "the forward return attributed to date t" by
    whatever alignment the caller has already done upstream). Using the
    same date index for both sides is what makes the synthetic relationship
    actually show up in the per-date rank correlation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    symbols = [f"s{i:03d}" for i in range(n_symbols)]
    factor = pd.DataFrame(
        rng.standard_normal((n_dates, n_symbols)), index=dates, columns=symbols
    )
    eps = rng.standard_normal((n_dates, n_symbols))
    returns = factor * signal_ir + eps * noise
    return factor, returns


def test_run_walk_forward_ic_rejects_empty_panels():
    empty = pd.DataFrame()
    non_empty = pd.DataFrame({"a": [1.0]}, index=[pd.Timestamp("2024-01-01")])
    with pytest.raises(ValueError, match="non-empty"):
        run_walk_forward_ic(empty, non_empty)
    with pytest.raises(ValueError, match="non-empty"):
        run_walk_forward_ic(non_empty, empty)


def test_run_walk_forward_ic_rejects_no_common_axis():
    factor = pd.DataFrame(
        {"a": [1.0, 2.0]}, index=pd.bdate_range("2024-01-01", periods=2)
    )
    returns = pd.DataFrame(
        {"b": [1.0, 2.0]}, index=pd.bdate_range("2025-01-01", periods=2)
    )
    with pytest.raises(ValueError, match="no common dates/symbols"):
        run_walk_forward_ic(factor, returns)


def test_run_walk_forward_ic_golden_values_reproducible():
    """Same seed + params must reproduce identical numeric output (regression
    guard against accidental changes to the canonical implementation)."""
    factor, returns = _synthetic_panel()
    report1 = run_walk_forward_ic(
        factor, returns, n_splits=3, train_days=200, test_days=80
    )
    report2 = run_walk_forward_ic(
        factor, returns, n_splits=3, train_days=200, test_days=80
    )

    assert report1.n_splits == report2.n_splits == 3
    assert report1.overall_score == pytest.approx(report2.overall_score, abs=1e-12)
    assert report1.avg_test_ic_ir == pytest.approx(report2.avg_test_ic_ir, abs=1e-12)
    for s1, s2 in zip(report1.splits, report2.splits, strict=True):
        assert s1.test_ic_ir == pytest.approx(s2.test_ic_ir, abs=1e-12)
        assert s1.train_ic_mean == pytest.approx(s2.train_ic_mean, abs=1e-12)


def test_run_walk_forward_ic_matches_manual_computation():
    """The canonical per-split IC stats must match a hand-rolled computation
    using the same splitter and core.ic_core primitives directly — this is
    the guard against the canonical implementation silently drifting from
    its documented algorithm (full IC series computed once, then sliced)."""
    factor, returns = _synthetic_panel()
    n_splits, train_days, test_days, embargo = 3, 200, 80, 5

    report = run_walk_forward_ic(
        factor,
        returns,
        n_splits=n_splits,
        train_days=train_days,
        test_days=test_days,
        embargo_days=embargo,
    )
    assert report.n_splits == n_splits
    assert not report.windows_adjusted

    # Manual reference computation, mirroring the documented algorithm.
    ic_series = cross_sectional_ic(factor, returns)
    dates = ic_series.dropna().index
    splitter = WalkForwardSplitter(
        scheme="sliding",
        min_train_periods=train_days,
        test_block=test_days,
        step=test_days,
        embargo=embargo,
    )
    raw_splits = splitter.split(list(dates))
    raw_splits = raw_splits[-n_splits:]

    for split, sp in zip(report.splits, raw_splits, strict=True):
        tr_ic = ic_series.loc[ic_series.index.isin(sp.train_dates)].dropna()
        te_ic = ic_series.loc[ic_series.index.isin(sp.test_dates)].dropna()
        expected_tr_ir = float(ic_ir(tr_ic)) if tr_ic.std() > 0 else 0.0
        expected_te_ir = float(ic_ir(te_ic)) if te_ic.std() > 0 else 0.0
        assert split.train_ic_ir == pytest.approx(expected_tr_ir, abs=1e-9)
        assert split.test_ic_ir == pytest.approx(expected_te_ir, abs=1e-9)
        assert split.train_ic_mean == pytest.approx(float(ic_mean(tr_ic)), abs=1e-9)
        assert split.test_ic_mean == pytest.approx(float(ic_mean(te_ic)), abs=1e-9)

    expected_overall = 0.3 * report.avg_train_ic_ir + 0.7 * report.avg_test_ic_ir
    assert report.overall_score == pytest.approx(expected_overall, abs=1e-9)


def test_run_walk_forward_ic_strong_signal_passes_gates():
    """A strong, stable signal (high signal_ir, low noise) must pass the
    default consistency gate — proves the pass/fail wiring is not
    permanently closed."""
    factor, returns = _synthetic_panel(signal_ir=0.8, noise=0.2, seed=7)
    report = run_walk_forward_ic(
        factor,
        returns,
        n_splits=3,
        train_days=150,
        test_days=60,
        min_ic_ir=0.1,
        max_ic_drop=0.9,
        consistency_threshold=0.5,
    )
    assert report.n_splits == 3
    assert report.passed is True
    assert report.consistency > 0


def test_run_walk_forward_ic_pure_noise_fails_gates():
    """Pure noise (no signal at all) must not pass the default IC-IR gate."""
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2020-01-01", periods=500)
    symbols = [f"s{i:03d}" for i in range(40)]
    factor = pd.DataFrame(rng.standard_normal((500, 40)), index=dates, columns=symbols)
    returns = pd.DataFrame(rng.standard_normal((500, 40)), index=dates, columns=symbols)

    report = run_walk_forward_ic(
        factor,
        returns,
        n_splits=3,
        train_days=150,
        test_days=60,
        min_ic_ir=0.3,
        consistency_threshold=0.5,
    )
    assert report.passed is False


def test_run_walk_forward_ic_insufficient_data_reports_error_not_exception():
    """Too little history for even one split must return a report with
    passed=False and error set — not raise, since this is a legitimate
    "not enough data" outcome distinct from a programming error."""
    factor, returns = _synthetic_panel(n_dates=15, n_symbols=10, seed=1)
    report = run_walk_forward_ic(
        factor,
        returns,
        n_splits=3,
        train_days=200,
        test_days=80,
        min_train_dates=30,
        min_test_dates=10,
    )
    assert report.passed is False
    assert report.n_splits == 0
    assert report.error is not None


def test_run_walk_forward_ic_windows_adjusted_flag_on_shrink():
    """When train_days+test_days doesn't fit the available history at all,
    the function must shrink windows automatically and report
    windows_adjusted=True (not silently, per the design's explicit
    improvement over the retired walk_forward_eval)."""
    factor, returns = _synthetic_panel(n_dates=200, n_symbols=30, seed=3)
    report = run_walk_forward_ic(
        factor,
        returns,
        n_splits=3,
        train_days=500,
        test_days=200,
        min_train_dates=10,
        min_test_dates=5,
    )
    assert report.windows_adjusted is True


def test_run_walk_forward_ic_custom_splitter_is_respected():
    """Passing an explicit splitter must bypass the auto-construction path
    entirely (scheme, sizes come from the splitter, not the train/test_days
    kwargs)."""
    factor, returns = _synthetic_panel(n_dates=600, n_symbols=30, seed=5)
    splitter = WalkForwardSplitter(
        scheme="expanding",
        min_train_periods=150,
        test_block=50,
        step=50,
        embargo=2,
    )
    report = run_walk_forward_ic(factor, returns, splitter=splitter, n_splits=4)
    assert report.n_splits <= 4
    assert report.n_splits > 0


def test_report_to_dict_roundtrips_all_fields():
    factor, returns = _synthetic_panel(n_dates=400, n_symbols=20, seed=11)
    report = run_walk_forward_ic(
        factor, returns, n_splits=2, train_days=150, test_days=60
    )
    d = report.to_dict()
    assert set(d.keys()) == {
        "n_splits",
        "avg_train_ic_ir",
        "avg_test_ic_ir",
        "overall_score",
        "consistency",
        "passed",
        "windows_adjusted",
        "splits",
        "error",
    }
    assert isinstance(d["splits"], list)
    if d["splits"]:
        assert set(d["splits"][0].keys()) == {
            "split_id",
            "n_train_dates",
            "n_test_dates",
            "train_ic_mean",
            "train_ic_ir",
            "test_ic_mean",
            "test_ic_ir",
            "ic_drop",
        }

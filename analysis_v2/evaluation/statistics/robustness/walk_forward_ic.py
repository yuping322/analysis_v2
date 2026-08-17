"""IC-level walk-forward validation — the canonical splitter + report for
factor screening/certification (as opposed to backtest-level walk-forward
in ``backtesting/walk_forward.py``, or ML training's nested-OOF walk-forward
in ``ml/pipelines/walk_forward.py`` / ``ml/rolling_walk_forward.py``).

``WalkForwardSplitter``/``WalkForwardSplit`` were harvested from the retired
``ml/platform/evaluators/walk_forward_oof.py`` (2026-07-17 mining/alpha_lab
retirement — see docs/design/foundation_consolidation_plan_20260717.md).
``run_walk_forward_ic`` is the new canonical entry point, absorbing the
semantics of the retired ``ml/platform/evaluators/walk_forward.py::walk_forward_eval``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Splitter (harvested from walk_forward_oof.WalkForwardSplitter)
# ---------------------------------------------------------------------------


@dataclass
class WalkForwardSplit:
    """A single walk-forward split containing train/test/embargo date ranges."""

    train_dates: list
    test_dates: list
    embargo_dates: list = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"WalkForwardSplit(train={len(self.train_dates)} dates, "
            f"test={len(self.test_dates)} dates, embargo={len(self.embargo_dates)} dates)"
        )


class WalkForwardSplitter:
    """Generate walk-forward splits with embargo.

    Parameters
    ----------
    scheme : {"expanding", "sliding"}, default="sliding"
        - "expanding": train window grows over time (from index 0).
        - "sliding": train window has a fixed size (``min_train_periods``),
          sliding forward by ``step`` each split.
    min_train_periods : int, default=252
        Minimum/fixed number of periods required for training.
    test_block : int, default=126
        Number of periods in each test block.
    step : int | None, default=None
        Number of periods to advance between consecutive splits.
        ``None`` defaults to ``test_block`` (non-overlapping test windows).
    embargo : int, default=0
        Number of periods to exclude between train end and test start.
    """

    def __init__(
        self,
        *,
        scheme: Literal["expanding", "sliding"] = "sliding",
        min_train_periods: int = 252,
        test_block: int = 126,
        step: int | None = None,
        embargo: int = 0,
    ):
        if scheme not in ("expanding", "sliding"):
            raise ValueError(f"scheme must be 'expanding' or 'sliding', got {scheme}")
        if min_train_periods < 1:
            raise ValueError(f"min_train_periods must be >= 1, got {min_train_periods}")
        if test_block < 1:
            raise ValueError(f"test_block must be >= 1, got {test_block}")
        if step is not None and step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if embargo < 0:
            raise ValueError(f"embargo must be >= 0, got {embargo}")

        self.scheme = scheme
        self.min_train_periods = min_train_periods
        self.test_block = test_block
        self.step = step if step is not None else test_block
        self.embargo = embargo

    def split(self, dates: Sequence) -> list[WalkForwardSplit]:
        """Generate walk-forward splits from a sorted list of dates.

        Raises
        ------
        ValueError
            If ``dates`` is empty or too short for ``min_train_periods``.
        """
        if len(dates) == 0:
            raise ValueError("dates cannot be empty")

        dates_sorted = sorted(set(dates))
        n_dates = len(dates_sorted)

        if n_dates < self.min_train_periods + self.embargo + 1:
            raise ValueError(
                f"Insufficient dates: need at least "
                f"{self.min_train_periods + self.embargo + 1} "
                f"(min_train={self.min_train_periods} + embargo={self.embargo} + 1), "
                f"got {n_dates}"
            )

        splits: list[WalkForwardSplit] = []
        train_end_idx = self.min_train_periods - 1

        while True:
            embargo_start_idx = train_end_idx + 1
            embargo_end_idx = train_end_idx + self.embargo
            test_start_idx = embargo_end_idx + 1
            test_end_idx = test_start_idx + self.test_block - 1

            if test_end_idx >= n_dates:
                break

            if self.scheme == "expanding":
                train_dates = dates_sorted[: train_end_idx + 1]
            else:
                train_start_idx = max(0, train_end_idx - self.min_train_periods + 1)
                train_dates = dates_sorted[train_start_idx : train_end_idx + 1]

            embargo_dates = (
                dates_sorted[embargo_start_idx : embargo_end_idx + 1]
                if self.embargo > 0
                else []
            )
            test_dates = dates_sorted[test_start_idx : test_end_idx + 1]

            splits.append(
                WalkForwardSplit(
                    train_dates=train_dates,
                    embargo_dates=embargo_dates,
                    test_dates=test_dates,
                )
            )

            train_end_idx += self.step

        logger.info(
            "WalkForwardSplitter.split: generated %d splits from %d dates (scheme=%s)",
            len(splits),
            n_dates,
            self.scheme,
        )
        return splits


# ---------------------------------------------------------------------------
# IC-level report (absorbs walk_forward_eval semantics)
# ---------------------------------------------------------------------------


@dataclass
class ICSplitResult:
    split_id: int
    n_train_dates: int
    n_test_dates: int
    train_ic_mean: float
    train_ic_ir: float
    test_ic_mean: float
    test_ic_ir: float
    ic_drop: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WalkForwardICReport:
    n_splits: int
    avg_train_ic_ir: float
    avg_test_ic_ir: float
    overall_score: float
    consistency: float
    passed: bool
    windows_adjusted: bool = False
    splits: list[ICSplitResult] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["splits"] = [s.to_dict() for s in self.splits]
        return d


def run_walk_forward_ic(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    splitter: WalkForwardSplitter | None = None,
    n_splits: int = 3,
    train_days: int = 252,
    test_days: int = 126,
    embargo_days: int = 0,
    min_ic_ir: float = 0.3,
    max_ic_drop: float = 0.5,
    consistency_threshold: float = 0.5,
    min_train_dates: int = 30,
    min_test_dates: int = 10,
) -> WalkForwardICReport:
    """IC-level walk-forward validation — canonical entry point.

    Computes the daily cross-sectional IC series once on the full common
    (date, symbol) intersection of ``factor``/``returns``, then evaluates it
    over each :class:`WalkForwardSplit`'s train/test date ranges.

    Args:
        factor: date x symbol wide factor panel.
        returns: date x symbol wide forward-return panel (same shape).
        splitter: pre-built ``WalkForwardSplitter``. If ``None``, one is
            constructed from ``n_splits``/``train_days``/``test_days``/
            ``embargo_days`` via a fixed ``step`` sized to fit exactly
            ``n_splits`` splits into the available date range.
        min_ic_ir / max_ic_drop / consistency_threshold: pass/fail gates.
        min_train_dates / min_test_dates: a split with fewer valid IC
            observations than these thresholds is skipped (not counted
            towards ``n_splits``), and ``windows_adjusted`` is set.

    Returns:
        WalkForwardICReport. On invalid input (empty panels, no common
        dates/symbols), raises ``ValueError``. On insufficient valid splits
        after construction, returns a report with ``passed=False`` and
        ``error`` set (not an exception — this is a legitimate "not enough
        data" outcome, not a programming error).
    """
    if factor.empty or returns.empty:
        raise ValueError("factor and returns panels must be non-empty")

    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    if len(common_dates) == 0 or len(common_symbols) == 0:
        raise ValueError("factor and returns panels share no common dates/symbols")

    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    ic_series = cross_sectional_ic(f, r)
    dates = ic_series.dropna().index
    n_total = len(dates)

    windows_adjusted = False
    if splitter is None:
        window = train_days + test_days + embargo_days
        if window < min_train_dates + min_test_dates or n_total < window + 1:
            # Not enough history for the requested window sizes — scale down
            # to fit the available data while preserving n_splits.
            windows_adjusted = True
            train_days = max(min_train_dates, n_total // (n_splits + 1) - embargo_days)
            test_days = max(min_test_dates, n_total // (n_splits + 1) - train_days)
        splitter = WalkForwardSplitter(
            scheme="sliding",
            min_train_periods=train_days,
            test_block=test_days,
            step=test_days,
            embargo=embargo_days,
        )

    try:
        raw_splits = splitter.split(list(dates))
    except ValueError as e:
        return WalkForwardICReport(
            n_splits=0,
            avg_train_ic_ir=0.0,
            avg_test_ic_ir=0.0,
            overall_score=0.0,
            consistency=0.0,
            passed=False,
            windows_adjusted=windows_adjusted,
            error=str(e),
        )

    # Keep only the most recent n_splits (sliding window over the tail).
    raw_splits = raw_splits[-n_splits:] if len(raw_splits) > n_splits else raw_splits

    split_results: list[ICSplitResult] = []
    for i, sp in enumerate(raw_splits):
        tr_ic = ic_series.loc[ic_series.index.isin(sp.train_dates)].dropna()
        te_ic = ic_series.loc[ic_series.index.isin(sp.test_dates)].dropna()
        if len(tr_ic) < min_train_dates or len(te_ic) < min_test_dates:
            windows_adjusted = True
            continue

        tr_ir = float(ic_ir(tr_ic)) if tr_ic.std() > 0 else 0.0
        te_ir = float(ic_ir(te_ic)) if te_ic.std() > 0 else 0.0
        drop = (tr_ir - te_ir) / max(abs(tr_ir), 0.01)

        split_results.append(
            ICSplitResult(
                split_id=i,
                n_train_dates=len(tr_ic),
                n_test_dates=len(te_ic),
                train_ic_mean=float(ic_mean(tr_ic)),
                train_ic_ir=tr_ir,
                test_ic_mean=float(ic_mean(te_ic)),
                test_ic_ir=te_ir,
                ic_drop=drop,
            )
        )

    if not split_results:
        return WalkForwardICReport(
            n_splits=0,
            avg_train_ic_ir=0.0,
            avg_test_ic_ir=0.0,
            overall_score=0.0,
            consistency=0.0,
            passed=False,
            windows_adjusted=windows_adjusted,
            error="no valid splits",
        )

    avg_train_ir = float(np.mean([s.train_ic_ir for s in split_results]))
    avg_test_ir = float(np.mean([s.test_ic_ir for s in split_results]))
    overall_score = 0.3 * avg_train_ir + 0.7 * avg_test_ir

    n_passed = sum(
        1
        for s in split_results
        if abs(s.test_ic_ir) >= min_ic_ir and s.ic_drop <= max_ic_drop
    )
    consistency = n_passed / len(split_results)

    return WalkForwardICReport(
        n_splits=len(split_results),
        avg_train_ic_ir=avg_train_ir,
        avg_test_ic_ir=avg_test_ir,
        overall_score=overall_score,
        consistency=consistency,
        passed=consistency >= consistency_threshold,
        windows_adjusted=windows_adjusted,
        splits=split_results,
    )

"""The single chronological Purged Walk-Forward splitter."""

from __future__ import annotations

import pandas as pd

from analysis_v2.ml.contracts import FoldBoundary, SplitSpec
from analysis_v2.ml.exceptions import MLDataLeakageError, MLFoldConstructionError


class PurgedWalkForward:
    """Expanding/rolling date splitter that purges overlapping label windows."""

    def __init__(self, spec: SplitSpec):
        self.spec = spec

    def split(
        self,
        frame: pd.DataFrame,
    ) -> list[tuple[FoldBoundary, pd.Index, pd.Index]]:
        required = {"feature_date", "label_end"}
        missing = required - set(frame.columns)
        if missing:
            raise MLFoldConstructionError(f"missing split columns: {sorted(missing)}")
        dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame["feature_date"].unique())))
        min_required_dates = (
            self.spec.min_train_days + self.spec.embargo_days + self.spec.test_days
        )
        if len(dates) < min_required_dates:
            raise MLFoldConstructionError(
                f"need at least {min_required_dates} dates, got {len(dates)}"
            )

        folds: list[tuple[FoldBoundary, pd.Index, pd.Index]] = []
        fold_id = 0
        train_end_pos = self.spec.min_train_days
        while train_end_pos < len(dates):
            test_start_pos = train_end_pos + self.spec.embargo_days
            test_end_pos = min(test_start_pos + self.spec.test_days, len(dates))
            if test_start_pos >= test_end_pos:
                break
            train_start_pos = 0
            if self.spec.mode == "rolling" and self.spec.max_train_days:
                train_start_pos = max(0, train_end_pos - self.spec.max_train_days)
            train_start = dates[train_start_pos]
            train_end = dates[train_end_pos - 1]
            test_start = dates[test_start_pos]
            test_end = dates[test_end_pos - 1]

            feature_dates = pd.to_datetime(frame["feature_date"])
            label_end = pd.to_datetime(frame["label_end"])
            train_mask = (feature_dates >= train_start) & (feature_dates <= train_end)
            test_mask = (feature_dates >= test_start) & (feature_dates <= test_end)
            before = int(train_mask.sum())
            train_mask &= label_end < test_start
            if self.spec.purge_days:
                train_mask &= label_end < (
                    test_start - pd.Timedelta(days=self.spec.purge_days)
                )
            train_idx = frame.index[train_mask]
            test_idx = frame.index[test_mask]
            if len(train_idx) == 0 or len(test_idx) == 0:
                train_end_pos += self.spec.step_days
                continue

            overlap = label_end.loc[train_idx] >= test_start
            if bool(overlap.any()):
                msg = "purged fold still contains overlapping labels"
                raise MLDataLeakageError(
                    msg
                )

            folds.append(
                (
                    FoldBoundary(
                        fold_id=fold_id,
                        train_start=train_start.date(),
                        train_end=train_end.date(),
                        test_start=test_start.date(),
                        test_end=test_end.date(),
                        purged_rows=before - len(train_idx),
                        train_rows=len(train_idx),
                        test_rows=len(test_idx),
                    ),
                    train_idx,
                    test_idx,
                )
            )
            fold_id += 1
            train_end_pos += self.spec.step_days

        if len(folds) < self.spec.min_folds:
            raise MLFoldConstructionError(
                f"constructed {len(folds)} folds, need {self.spec.min_folds}"
            )
        return folds

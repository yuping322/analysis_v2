"""Walk-Forward 训练器 — 支持扩展窗口和滑动窗口策略。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    strategy: Literal["expanding", "sliding"] = "expanding"
    n_splits: int = 5
    train_size: float = 0.7
    step_size: float = 0.1
    min_train_dates: int = 60


@dataclass
class FoldResult:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    model: Any
    ic_series: pd.Series
    preds: pd.Series | None = None
    metrics: dict[str, float] = field(default_factory=dict)


class WalkForwardTrainer:
    def __init__(self, config: WalkForwardConfig):
        self.config = config

    def run(
        self,
        df: pd.DataFrame,
        model_factory: Callable[[], Any],
        features: list[str],
        label: str,
        date_col: str = "trade_date",
    ) -> list[FoldResult]:
        if df.empty:
            msg = "df cannot be empty"
            raise ValueError(msg)
        if not features:
            msg = "features cannot be empty"
            raise ValueError(msg)
        if label not in df.columns:
            raise ValueError(f"label column '{label}' not found in df")
        if date_col not in df.columns:
            raise ValueError(f"date column '{date_col}' not found in df")

        dates = sorted(df[date_col].unique())
        if len(dates) < self.config.min_train_dates:
            raise ValueError(
                f"insufficient dates: {len(dates)} < {self.config.min_train_dates}"
            )

        splits = self._make_splits(dates)
        results: list[FoldResult] = []

        for fold_id, (train_dates, test_dates) in enumerate(splits):
            train_df = df[df[date_col].isin(train_dates)]
            test_df = df[df[date_col].isin(test_dates)]

            train_valid = train_df[[*features, label]].dropna()
            test_valid = test_df[[*features, label, date_col]].dropna()

            if len(train_valid) < 50 or len(test_valid) < 5:
                logger.warning(
                    "Fold %d: insufficient valid samples (train=%d, test=%d), skipping",
                    fold_id,
                    len(train_valid),
                    len(test_valid),
                )
                continue

            X_train = train_valid[features].values
            y_train = train_valid[label].values
            X_test = test_valid[features].values

            model = model_factory()
            try:
                model.fit(X_train, y_train)
            except Exception as e:
                logger.warning("Fold %d: model fit failed: %s", fold_id, e)
                continue

            y_pred = model.predict(X_test)

            test_pred = test_valid.copy()
            test_pred["y_pred"] = y_pred

            ic_series = self._cross_sectional_ic(test_pred, label, date_col)

            fold_result = FoldResult(
                fold_id=fold_id,
                train_start=str(train_dates[0]),
                train_end=str(train_dates[-1]),
                test_start=str(test_dates[0]),
                test_end=str(test_dates[-1]),
                model=model,
                ic_series=ic_series,
                preds=pd.Series(y_pred, index=test_valid.index),
                metrics=self._compute_metrics(ic_series),
            )
            results.append(fold_result)

            logger.info(
                "Fold %d: IC=%.4f (mean), train=%d dates, test=%d dates",
                fold_id,
                fold_result.metrics.get("ic_mean", 0.0),
                len(train_dates),
                len(test_dates),
            )

        return results

    def _make_splits(self, dates: list) -> list[tuple[list, list]]:
        cfg = self.config
        n = len(dates)
        splits: list[tuple[list, list]] = []
        step = max(1, int(n * cfg.step_size))
        train_end = int(n * cfg.train_size)

        for i in range(cfg.n_splits):
            t_start = train_end + i * step
            t_end = min(t_start + step, n)
            if t_start >= n:
                break

            if cfg.strategy == "expanding":
                train = dates[:t_start]
            else:
                train_start = max(0, t_start - int(n * cfg.train_size))
                train = dates[train_start:t_start]

            test = dates[t_start:t_end]
            if len(train) >= cfg.min_train_dates and len(test) >= 10:
                splits.append((train, test))

        return splits

    @staticmethod
    def _cross_sectional_ic(
        df: pd.DataFrame,
        label: str,
        date_col: str,
    ) -> pd.Series:
        ic_values: list[float] = []
        ic_dates: list = []
        for date, grp in df.groupby(date_col, sort=True):
            grp_valid = grp[["y_pred", label]].dropna()
            if len(grp_valid) < 5:
                continue
            corr, _ = spearmanr(grp_valid["y_pred"], grp_valid[label])
            if not np.isnan(corr):
                ic_values.append(float(corr))
                ic_dates.append(date)
        if not ic_dates:
            return pd.Series(dtype=float)
        return pd.Series(ic_values, index=pd.Index(ic_dates, name=date_col))

    @staticmethod
    def _compute_metrics(ic_series: pd.Series) -> dict[str, float]:
        valid = ic_series.dropna()
        if len(valid) == 0:
            return {"ic_mean": 0.0, "ic_std": 0.0, "ic_ir": 0.0, "n_dates": 0}
        ic_mean = float(valid.mean())
        ic_std = float(valid.std())
        ic_ir = ic_mean / ic_std if ic_std > 1e-15 else 0.0
        return {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ic_ir": ic_ir,
            "n_dates": len(valid),
        }

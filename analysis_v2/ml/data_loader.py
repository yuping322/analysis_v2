"""MLDataLoader — unified data loader for ML pipelines.

Replaces 47+ manual parquet/CSV partition traversal loops found across scripts/.
All data access goes through FactorCache (the canonical data layer).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.contracts import LabelSpec
from analysis_v2.ml.labels import build_forward_labels

logger = logging.getLogger(__name__)


class MLDataLoader:
    """Unified data loader for ML pipelines.

    Usage:
        loader = MLDataLoader()
        X = loader.load_features_and_labels(
            ["pb_ratio", "pe_ratio", "ma5"],
            "2020-01-01", "2024-12-31",
            label_horizon=5,
        )
        train_val_test = loader.load_ml_dataset(
            ["pb_ratio", "pe_ratio", "ma5"],
            "2020-01-01", "2024-12-31",
            train_end="2022-12-31",
        )
    """

    def __init__(self, cache: FactorCache | None = None):
        self._cache = cache or FactorCache()

    def load_factor_panel(
        self,
        factor_names: list[str],
        start: str,
        end: str,
        symbols: list[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Load multiple factor panels via FactorCache.

        Returns {name: DataFrame(date × symbol)}.
        """
        panels = self._cache.get_many(factor_names, start, end, return_format="dict")
        if symbols:
            common = list(set(symbols) & set(next(iter(panels.values()), pd.DataFrame()).columns))  # fmt: skip
            if common:
                panels = {k: v[common] if not v.empty else v for k, v in panels.items()}
        return panels

    def load_returns(
        self,
        start: str,
        end: str,
        horizon: int = 5,
        symbols: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load forward returns panel (date × symbol).

        Returns forward return over *horizon* trading days.
        horizon=1 → daily return; horizon=5 → weekly return.
        """
        if horizon < 1:
            msg = "horizon must be >= 1"
            raise ValueError(msg)
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        load_end = end_dt + pd.Timedelta(days=max(10, horizon * 3))
        close_panels = self._cache.load_market_panel(
            start,
            load_end.strftime("%Y-%m-%d"),
            columns=["close"],
            min_symbols=0,
        )
        close = close_panels.get("close", pd.DataFrame())
        if close.empty:
            logger.warning("Close panel empty; cannot build forward returns")
            return pd.DataFrame()
        close = close.sort_index()
        returns, _, _ = build_forward_labels(
            close,
            LabelSpec(
                horizon=horizon,
                execution_delay=0,
                transform="raw",
                clip_quantiles=None,
            ),
        )
        returns = returns.loc[(returns.index >= start_dt) & (returns.index <= end_dt)]

        if symbols:
            common = list(set(symbols) & set(returns.columns))
            returns = returns[common] if common else pd.DataFrame()
        return returns

    def _process_labels(
        self,
        labels: pd.DataFrame,
        label_method: str,
    ) -> pd.DataFrame:
        if label_method not in {"raw", "rank", "zscore", "extreme"}:
            msg = f"Unknown label_method: {label_method!r} (choose raw/rank/zscore/extreme)"
            raise ValueError(msg)
        if labels.empty:
            return labels
        if label_method == "raw":
            return labels
        if label_method == "rank":
            return labels.rank(axis=1, pct=True)
        if label_method == "zscore":
            return labels.sub(labels.mean(axis=1), axis=0).div(labels.std(axis=1).replace(0, np.nan), axis=0)  # fmt: skip
        if label_method == "extreme":
            clipped = labels.clip(lower=labels.quantile(0.01, axis=1), upper=labels.quantile(0.99, axis=1), axis=0)  # fmt: skip
            return (clipped - clipped.mean(axis=1)) / clipped.std(axis=1).replace(0, np.nan)  # fmt: skip

    def load_features_and_labels(
        self,
        factor_names: list[str],
        start: str,
        end: str,
        label_horizon: int = 5,
        label_method: str = "rank",
        symbols: list[str] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """Combined: features (factor panels) + labels (forward returns).

        Returns:
            (features_dict, labels_panel)
            features_dict = {name: DataFrame(date × symbol)}
            labels_panel = DataFrame(date × symbol), processed by label_method.
        """
        end_dt = pd.to_datetime(end)
        load_end = end_dt + pd.Timedelta(days=max(10, label_horizon * 3))
        features = self.load_factor_panel(
            factor_names,
            start,
            load_end.strftime("%Y-%m-%d"),
            symbols=symbols,
        )
        labels_raw = self.load_returns(
            start, end, horizon=label_horizon, symbols=symbols
        )
        for name in features:
            features[name] = features[name].loc[features[name].index <= end_dt]

        if features and not labels_raw.empty:
            date_sets = [set(f.index) for f in features.values()]
            date_sets.append(set(labels_raw.index))
            common_dates = sorted(set.intersection(*date_sets))
            if common_dates:
                labels_raw = labels_raw.loc[common_dates]
                for name in features:
                    features[name] = features[name].loc[common_dates]

        labels = self._process_labels(labels_raw, label_method)
        return features, labels

    def load_ml_dataset(
        self,
        factor_names: list[str],
        start: str,
        end: str,
        train_end: str,
        val_end: str | None = None,
        label_horizon: int = 5,
        symbols: list[str] | None = None,
    ) -> dict[str, Any]:
        """Split features + labels into train/val/test sets.

        Returns {train_X, train_y, val_X, val_y, test_X, test_y,
                 factor_names, dates} where X is a DataFrame with
        MultiIndex (date, symbol) and columns = factor names, and
        y is a Series with the same MultiIndex.
        """
        features, labels = self.load_features_and_labels(
            factor_names,
            start,
            end,
            label_horizon,
            symbols=symbols,
        )
        if not features:
            return {
                "train_X": None,
                "train_y": None,
                "val_X": None,
                "val_y": None,
                "test_X": None,
                "test_y": None,
                "factor_names": factor_names,
                "dates": {},
            }

        first_name = next(iter(features))
        common_symbols = features[first_name].columns
        common_dates = features[first_name].index
        labels = labels.reindex(index=common_dates, columns=common_symbols)

        stacked_X_list = []
        for name in factor_names:
            if name in features:
                stacked = features[name].stack().to_frame(name)
                stacked_X_list.append(stacked)
        if not stacked_X_list:
            return {
                "train_X": None,
                "train_y": None,
                "val_X": None,
                "val_y": None,
                "test_X": None,
                "test_y": None,
                "factor_names": factor_names,
                "dates": {},
            }

        X = pd.concat(stacked_X_list, axis=1)
        X.index.names = ["date", "symbol"]

        y = labels.stack().to_frame("label")
        y.index.names = ["date", "symbol"]
        y = y.reindex(X.index)

        y_series = y["label"]

        train_end_dt = pd.to_datetime(train_end)
        val_end_dt = pd.to_datetime(val_end) if val_end else None
        dates = X.index.get_level_values("date")
        train_mask = np.asarray(dates <= train_end_dt)
        if val_end_dt:
            val_mask = np.asarray((dates > train_end_dt) & (dates <= val_end_dt))
            test_mask = np.asarray(dates > val_end_dt)
        else:
            val_mask = np.zeros(len(X), dtype=bool)
            test_mask = np.asarray(dates > train_end_dt)

        y_series = y["label"] if "label" in y.columns else y.iloc[:, 0]

        return {
            "train_X": X[train_mask],
            "train_y": y_series[train_mask] if not y.empty else pd.Series(dtype=float),
            "val_X": X[val_mask] if val_mask.any() else None,
            "val_y": y_series[val_mask] if val_mask.any() and not y.empty else None,
            "test_X": X[test_mask] if test_mask.any() else None,
            "test_y": y_series[test_mask] if test_mask.any() and not y.empty else None,
            "factor_names": factor_names,
            "dates": {
                "start": start,
                "train_end": train_end,
                "val_end": val_end or train_end,
                "test_end": end,
            },
        }

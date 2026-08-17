"""Build canonical ML long tables from FactorCache."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.contracts import DatasetSpec
from analysis_v2.ml.exceptions import MLDataUnavailableError
from analysis_v2.ml.labels import build_forward_labels


class MLDatasetBuilder:
    """FactorCache-backed dataset builder with explicit label date metadata."""

    def __init__(self, cache: FactorCache | None = None):
        self.cache = cache or FactorCache()

    def build(self, spec: DatasetSpec) -> pd.DataFrame:
        # Load a calendar buffer so the last signal dates can obtain their
        # entry/exit prices.  The label implementation itself uses observed
        # trading dates, so the buffer only needs to be conservative.
        buffer_days = max(10, (spec.label.execution_delay + spec.label.horizon) * 3)
        load_end = spec.end + timedelta(days=buffer_days)
        features = self.cache.get_many(
            spec.factors,
            str(spec.start),
            load_end.strftime("%Y-%m-%d"),
            ffill_days=spec.forward_fill_days,
            return_format="dict",
        )
        missing = [
            name
            for name in spec.factors
            if name not in features or features[name].empty
        ]
        if missing:
            raise MLDataUnavailableError(f"missing factors: {missing}")
        market = self.cache.load_market_panel(
            str(spec.start),
            load_end.strftime("%Y-%m-%d"),
            columns=[spec.label.price_field],
            min_symbols=0,
        )
        close = market.get(spec.label.price_field, pd.DataFrame())
        if close.empty:
            raise MLDataUnavailableError(
                f"missing price field: {spec.label.price_field}"
            )

        common_dates = pd.DatetimeIndex(close.index)
        for panel in features.values():
            common_dates = common_dates.intersection(pd.DatetimeIndex(panel.index))
        common_dates = common_dates[common_dates <= pd.Timestamp(spec.end)]
        if common_dates.empty:
            msg = "no common feature/price dates"
            raise MLDataUnavailableError(msg)

        symbols = close.columns
        for panel in features.values():
            symbols = symbols.intersection(panel.columns)
        if len(symbols) < spec.min_cross_section_size:
            raise MLDataUnavailableError(
                f"only {len(symbols)} common symbols, "
                f"need {spec.min_cross_section_size}"
            )
        close = close.reindex(index=sorted(set(close.index)), columns=symbols)
        raw_label_spec = spec.label.model_copy(
            update={"transform": "raw", "clip_quantiles": None},
        )
        raw_labels, entry_dates, label_end = build_forward_labels(
            close.loc[close.index <= load_end],
            raw_label_spec,
        )
        labels, _, _ = build_forward_labels(
            close.loc[close.index <= load_end], spec.label
        )

        frames: list[pd.DataFrame] = []
        for date in common_dates:
            if date not in labels.index:
                continue
            frame = pd.DataFrame(index=symbols)
            for name in spec.factors:
                frame[name] = (
                    features[name].reindex(index=[date], columns=symbols).iloc[0]
                )
            frame["label"] = labels.reindex(index=[date], columns=symbols).iloc[0]
            frame["raw_label"] = raw_labels.reindex(index=[date], columns=symbols).iloc[
                0
            ]
            frame["entry_date"] = entry_dates.reindex(
                index=[date], columns=symbols
            ).iloc[0]
            frame["label_end"] = label_end.reindex(index=[date], columns=symbols).iloc[
                0
            ]
            frame["feature_date"] = date
            frame["symbol"] = frame.index.astype(str)
            frames.append(frame.reset_index(drop=True))

        if not frames:
            msg = "no rows with valid forward labels"
            raise MLDataUnavailableError(msg)
        result = pd.concat(frames, ignore_index=True)
        result = result[result["label"].notna() & result["raw_label"].notna()].copy()
        result["feature_date"] = pd.to_datetime(result["feature_date"])
        result["entry_date"] = pd.to_datetime(result["entry_date"])
        result["label_end"] = pd.to_datetime(result["label_end"])
        result = self._apply_coverage_filter(result, spec)
        if result.empty:
            msg = "all rows removed by coverage filter"
            raise MLDataUnavailableError(msg)
        return result.sort_values(["feature_date", "symbol"]).reset_index(drop=True)

    @staticmethod
    def _apply_coverage_filter(frame: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
        features = frame[spec.factors].replace([np.inf, -np.inf], np.nan)
        coverage = features.notna().mean(axis=1)
        return frame.loc[coverage >= spec.min_feature_coverage].copy()

"""Causal cross-sectional preprocessing for ML factors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis_v2.ml.contracts import FeatureSchema
from analysis_v2.ml.exceptions import MLFeatureSchemaError


@dataclass
class CausalPreprocessor:
    """Stateless-per-date transforms plus medians frozen on the train fold.

    Cross-sectional rank/winsorization only uses observations on the current
    date, which are available at scoring time.  Global medians are fitted once
    on the train fold and are only a fallback for a completely missing date.
    """

    feature_names: list[str]
    transform_mode: str = "rank"
    winsor_quantiles: tuple[float, float] = (0.01, 0.99)
    global_medians: dict[str, float] | None = None
    fitted_rows: int = 0

    def fit(self, frame: pd.DataFrame) -> CausalPreprocessor:
        self._validate_columns(frame)
        values = frame[self.feature_names].replace([np.inf, -np.inf], np.nan)
        medians = {name: float(values[name].median()) for name in self.feature_names}
        self.fitted_rows = len(frame)
        if any(not np.isfinite(value) for value in medians.values()):
            msg = "a feature has no finite training median"
            raise MLFeatureSchemaError(msg)
        if self.transform_mode == "rank":
            self.global_medians = dict.fromkeys(self.feature_names, 0.5)
        elif self.transform_mode == "zscore":
            self.global_medians = dict.fromkeys(self.feature_names, 0.0)
        elif self.transform_mode == "raw":
            self.global_medians = medians
        else:
            raise MLFeatureSchemaError(
                f"unknown preprocessing transform: {self.transform_mode}"
            )
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._validate_columns(frame)
        if self.global_medians is None:
            msg = "preprocessor must be fitted before transform"
            raise MLFeatureSchemaError(msg)
        result = frame.copy()
        values = result[self.feature_names].replace([np.inf, -np.inf], np.nan)
        out = pd.DataFrame(index=values.index, columns=self.feature_names, dtype=float)

        if "feature_date" in result.columns:
            groups = values.groupby(result["feature_date"], sort=False)
            for _, group in groups:
                idx = group.index
                out.loc[idx] = self._transform_cross_section(group)
        else:
            out = self._transform_cross_section(values)

        for name in self.feature_names:
            out[name] = out[name].fillna(self.global_medians[name])
        result[self.feature_names] = out.astype(float)
        return result

    def schema(self) -> FeatureSchema:
        if self.global_medians is None:
            msg = "preprocessor has not been fitted"
            raise MLFeatureSchemaError(msg)
        return FeatureSchema(
            features=list(self.feature_names),
            transform=self.transform_mode,
            fitted_rows=self.fitted_rows,
            global_medians=dict(self.global_medians),
        )

    def _transform_cross_section(self, values: pd.DataFrame) -> pd.DataFrame:
        values = values.copy()
        low, high = self.winsor_quantiles
        for name in self.feature_names:
            series = values[name]
            if series.notna().any():
                values[name] = series.clip(series.quantile(low), series.quantile(high))
        if self.transform_mode == "rank":
            return values.rank(pct=True, method="average")
        if self.transform_mode == "zscore":
            means = values.mean()
            stds = values.std().replace(0, np.nan)
            return values.sub(means).div(stds)
        if self.transform_mode == "raw":
            return values
        raise MLFeatureSchemaError(
            f"unknown preprocessing transform: {self.transform_mode}"
        )

    def _validate_columns(self, frame: pd.DataFrame) -> None:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise MLFeatureSchemaError(f"missing feature columns: {missing}")

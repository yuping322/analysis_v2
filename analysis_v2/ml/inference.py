"""Strict schema-checked inference for registered ML factors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from typing import Any

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.ml.exceptions import MLFeatureSchemaError
from analysis_v2.ml.model_registry import ModelRegistry


@dataclass
class ModelBundle:
    model: Any
    preprocessor: Any
    schema: Any


class MLInference:
    def __init__(
        self,
        registry: ModelRegistry | None = None,
        cache: FactorCache | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.cache = cache or FactorCache()

    def predict(
        self,
        name: str,
        version: str = "champion",
        start: str = "1900-01-01",
        end: str = "2100-01-01",
        as_of: str | None = None,
    ) -> pd.DataFrame:
        bundle, _entry = self.registry.load_bundle(name, version)
        schema = getattr(bundle, "schema", None)
        preprocessor = getattr(bundle, "preprocessor", None)
        model = getattr(bundle, "model", None)
        if schema is None or preprocessor is None or model is None:
            msg = "bundle must contain model, preprocessor, and schema"
            raise MLFeatureSchemaError(
                msg
            )
        if as_of is not None:
            end = min(str(end), as_of)
        panels = self.cache.get_many(
            list(schema.features),
            start,
            end,
            ffill_days=0,
            return_format="dict",
        )
        missing = [
            name for name in schema.features if name not in panels or panels[name].empty
        ]
        if missing:
            raise MLFeatureSchemaError(f"missing inference factors: {missing}")
        dates = reduce(
            lambda left, right: left.intersection(right),
            [pd.DatetimeIndex(p.index) for p in panels.values()],
        )
        symbols = reduce(
            lambda left, right: left.intersection(right),
            [p.columns for p in panels.values()],
        )
        rows = []
        for dt in dates:
            row = pd.DataFrame(
                {name: panels[name].loc[dt, symbols] for name in schema.features}
            )
            row["feature_date"] = dt
            row["symbol"] = symbols.astype(str).to_numpy()
            rows.append(row.reset_index(drop=True))
        if not rows:
            return pd.DataFrame(index=dates, columns=symbols, dtype=float)
        frame = pd.concat(rows, ignore_index=True)
        transformed = preprocessor.transform(frame)
        scores = model.predict(transformed[schema.features].to_numpy())
        frame["score"] = scores
        return frame.pivot(
            index="feature_date", columns="symbol", values="score"
        ).sort_index()

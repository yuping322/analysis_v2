"""Multi-dimension regime classification: z-score, quantile, GMM methods.

Implements:
- CompositeRegimeSignal: weighted z-score from premium, limit_up, etc.
- GMMRegimeClassifier: sklearn GaussianMixture-based regime classification
- QuantileRegimeClassifier: quantile-based regime bucketing
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from .base import SignalBase

logger = logging.getLogger(__name__)

# ── 2-state regime labels ──────────────────────────────────────
REGIME_LABELS_2STATE: list[str] = ["LOW", "HIGH"]
"""Two-state regime labels used as canonical classifier output."""

REGIME_LABELS_3STATE: list[str] = ["LOW", "MID", "HIGH"]
REGIME_LABELS_5STATE: list[str] = [
    "EXTREME_LOW",
    "LOW",
    "MID",
    "HIGH",
    "EXTREME_HIGH",
]

# ── RegimeCompositeConfig ─────────────────────────────────────


@dataclass
class RegimeCompositeConfig:
    """Configuration for composite regime scoring.

    weights: dict[str, float] — dimension weights, default premium_z=0.35, n_up_z=0.25,
                                 spread_z=0.15, prem_accel=0.25
    lookback: int = 20  — rolling z-score window
    smooth_window: int = 5  — rolling smoothing window for final score
    """

    weights: dict[str, float] = field(
        default_factory=lambda: {
            "premium_z": 0.35,
            "n_up_z": 0.25,
            "spread_z": 0.15,
            "prem_accel": 0.25,
        }
    )
    lookback: int = 20
    smooth_window: int = 5


# ── CompositeRegimeSignal ──────────────────────────────────────


class CompositeRegimeSignal(SignalBase):
    """Multi-dimension weighted regime scoring (market-level SignalBase).

    Combines premium rate, limit_up count, spread, and acceleration
    into a single composite regime score. Because regime is a **market-level**
    signal, the ``symbol`` argument to ``detect`` is ignored — the data
    dimension series are sourced from the per-dimension callables registered
    at construction time (or supplied directly via ``compute``).

    Example (direct compute, like the existing tests):
        signal = CompositeRegimeSignal()
        score = signal.compute(premium_rate=prem, limit_up_count=n_up)

    Example (SignalDetector-driven, via dimension_sources):
        signal = CompositeRegimeSignal(
            dimension_sources={
                "premium_rate": lambda end_date: prem,
                "limit_up_count": lambda end_date: n_up,
            },
            data_source=ds,
        )
        out = signal.detect(symbol="000001.SZ", end_date=None)  # regime score
    """

    name = "composite_regime"
    signal_type = "regime"
    description = "Multi-dimension weighted regime scoring"
    timeframe = "daily"

    def __init__(
        self,
        config: RegimeCompositeConfig | None = None,
        data_source: object | None = None,
        dimension_sources: dict[str, Callable[[str | None], pd.Series]] | None = None,
    ):
        SignalBase.__init__(self, data_source=data_source)
        self.config = config or RegimeCompositeConfig()
        self.dimension_sources = dimension_sources or {}

    def compute(
        self,
        premium_rate: pd.Series,
        limit_up_count: pd.Series,
        spread: pd.Series | None = None,
        **dimensions: pd.Series,
    ) -> pd.Series:
        """Compute composite regime score.

        Normalizes each dimension to z-score, then weighted average.
        Higher score = more speculative / extreme market conditions.

        Parameters
        ----------
        premium_rate : pd.Series
            Daily premium rate (T+1 return of limit-up stocks).
        limit_up_count : pd.Series
            Daily number of limit-up stocks.
        spread : pd.Series, optional
            Q5-Q1 spread of premium or returns.
        **dimensions :
            Additional named series (must match keys in config.weights).

        Returns
        -------
        pd.Series
            Composite regime score indexed by date.
        """
        cfg = self.config
        dims: dict[str, pd.Series] = {
            "premium_z": premium_rate,
            "n_up_z": limit_up_count,
        }
        if spread is not None:
            dims["spread_z"] = spread
        dims.update(dimensions)

        valid = {
            k: v
            for k, v in dims.items()
            if k in cfg.weights and v is not None and len(v.dropna()) > 5
        }

        zscores: dict[str, pd.Series] = {}
        for name, series in valid.items():
            roll_mean = series.rolling(cfg.lookback).mean()
            roll_std = series.rolling(cfg.lookback).std(ddof=0)
            z = (series - roll_mean) / roll_std.replace(0, np.nan)
            zscores[name] = z

        composite = pd.Series(0.0, index=premium_rate.index)
        total_w = 0.0
        for name, z in zscores.items():
            w = cfg.weights.get(name, 0.0)
            composite = composite.add(z.fillna(0) * w, fill_value=0)
            total_w += w

        if total_w <= 0:
            # No configured weights matched any provided dimension; return NaN
            # so downstream top-K selection drops these dates instead of
            # treating the placeholder 0.0 as a valid score.
            logger.warning(
                "CompositeRegimeSignal: no valid weights (total_w=0); returning NaN"
            )
            return pd.Series(np.nan, index=premium_rate.index)

        composite = composite / total_w
        if cfg.smooth_window > 1:
            composite = composite.rolling(cfg.smooth_window, min_periods=1).mean()

        return composite

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """SignalBase-compatible wrapper around :meth:`compute`.

        ``symbol`` is ignored (regime is market-level). Pulls dimension
        series from ``self.dimension_sources`` (set at construction time);
        raises ``RuntimeError`` if no source is registered for a required
        dimension (``premium_rate``, ``limit_up_count``).

        Returns a ``DataFrame(date, type, direction, strength, metadata)``
        where ``type="regime_score"``, ``direction="neutral"`` (regime is
        not a buy/sell signal), and ``strength`` is the composite score.
        """
        if not self.dimension_sources:
            msg = (
                "CompositeRegimeSignal.detect requires dimension_sources; "
                "call compute(premium_rate=..., limit_up_count=..., ...) directly "
                "or wire dimension_sources at construction."
            )
            raise RuntimeError(
                msg
            )
        for required in ("premium_rate", "limit_up_count"):
            if required not in self.dimension_sources:
                raise RuntimeError(
                    f"CompositeRegimeSignal.detect missing dimension_source: {required}"
                )
        premium = self.dimension_sources["premium_rate"](end_date)
        n_up = self.dimension_sources["limit_up_count"](end_date)
        spread_fn = self.dimension_sources.get("spread")
        spread = spread_fn(end_date) if spread_fn is not None else None
        extra = {
            name: fn(end_date)
            for name, fn in self.dimension_sources.items()
            if name not in ("premium_rate", "limit_up_count", "spread")
        }
        score = self.compute(
            premium_rate=premium, limit_up_count=n_up, spread=spread, **extra
        )
        return pd.DataFrame(
            {
                "date": score.index,
                "type": "regime_score",
                "direction": "neutral",
                "strength": score.values,
                "metadata": [{"score": float(v)} for v in score.values],
            }
        )


# ── GMMRegimeClassifier ────────────────────────────────────────


class GMMRegimeClassifier:
    """Gaussian Mixture Model regime classification.

    Data-driven regime detection using sklearn GaussianMixture.

    Example:
        clf = GMMRegimeClassifier(n_states=5)
        clf.fit(premium_rate, limit_up_count)
        labels = clf.predict(premium_rate, limit_up_count)
    """

    def __init__(self, n_states: int = 5, random_state: int = 42):
        self.n_states = n_states
        self.random_state = random_state
        self._model: GaussianMixture | None = None
        self._labels: list[str] | None = None

    def fit(self, *features: pd.Series) -> GMMRegimeClassifier:
        """Fit GMM on feature matrix (dates × n_features)."""
        X = self._build_matrix(features)
        if len(X) < self.n_states * 5:
            logger.warning(
                "GMM fit: %d samples for %d states (need >= %d)",
                len(X),
                self.n_states,
                self.n_states * 5,
            )
        self._model = GaussianMixture(
            n_components=self.n_states,
            random_state=self.random_state,
        )
        self._model.fit(X)
        # Order components by mean (component 0 = lowest)
        centroids = self._model.means_.mean(axis=1)
        order = np.argsort(centroids)
        self._label_map = {old: f"REGIME_{i}" for i, old in enumerate(order)}
        self._labels = [f"REGIME_{i}" for i in range(self.n_states)]
        return self

    def predict(self, *features: pd.Series) -> np.ndarray:
        """Return regime label for each date."""
        if self._model is None:
            msg = "call fit() before predict()"
            raise RuntimeError(msg)
        X = self._build_matrix(features)
        raw = self._model.predict(X)
        return np.array([self._label_map.get(i, f"REGIME_{i}") for i in raw])

    def predict_proba(self, *features: pd.Series) -> np.ndarray:
        """Return probability matrix (dates × n_states)."""
        if self._model is None:
            msg = "call fit() before predict_proba()"
            raise RuntimeError(msg)
        X = self._build_matrix(features)
        return self._model.predict_proba(X)

    def _build_matrix(self, features: tuple[pd.Series, ...]) -> np.ndarray:
        if not features:
            msg = "at least one feature required"
            raise ValueError(msg)
        aligned = pd.concat(features, axis=1).dropna()
        return aligned.values.astype(np.float64)

    @property
    def model(self) -> GaussianMixture | None:
        return self._model


# ── QuantileRegimeClassifier ───────────────────────────────────


class QuantileRegimeClassifier:
    """Quantile-based regime classification.

    Uses rolling quantiles of premium rate (or any series) to define
    regime buckets.  Labels are in REGIME_LABELS_5STATE.

    Example:
        clf = QuantileRegimeClassifier(n_quantiles=5, lookback=20)
        labels = clf.classify(premium_rate)
    """

    _LABELS = REGIME_LABELS_5STATE

    def __init__(self, n_quantiles: int = 5, lookback: int = 20):
        self.n_quantiles = min(n_quantiles, len(self._LABELS))
        self.lookback = lookback
        self._labels = self._LABELS[: self.n_quantiles]

    def classify(self, series: pd.Series) -> pd.Series:
        """Return regime labels for each date.

        Uses expanding-window quantiles for the first `lookback` periods,
        then rolling window thereafter.

        Returns
        -------
        pd.Series
            Labels from REGIME_LABELS_5STATE (e.g. 'EXTREME_LOW', ...).
        """
        result = pd.Series(index=series.index, dtype=str)
        result[:] = self._labels[len(self._labels) // 2]

        for i in range(1, len(series)):
            if i < self.lookback:
                window = series.iloc[: i + 1]
            else:
                window = series.iloc[i - self.lookback + 1 : i + 1]

            val = series.iloc[i]
            if pd.isna(val) or len(window.dropna()) < max(3, self.n_quantiles):
                continue

            q = window.rank(pct=True).iloc[-1]
            bin_idx = min(int(q * self.n_quantiles), self.n_quantiles - 1)
            result.iloc[i] = self._labels[bin_idx]

        return result


# ── Convience: map 5-state to 3-state / 2-state ────────────────


_REGIME_MAP_5TO2: dict[str, str] = {
    "EXTREME_LOW": "LOW",
    "LOW": "LOW",
    "MID": "MID",
    "HIGH": "HIGH",
    "EXTREME_HIGH": "HIGH",
}

_REGIME_MAP_5TO3: dict[str, str] = {
    "EXTREME_LOW": "LOW",
    "LOW": "LOW",
    "MID": "MID",
    "HIGH": "HIGH",
    "EXTREME_HIGH": "HIGH",
}


def reduce_regime_labels(
    labels: pd.Series,
    target: Literal[2, 3] = 2,
) -> pd.Series:
    """Map 5-state regime labels to 2-state or 3-state.

    Parameters
    ----------
    labels : pd.Series
        Regime labels from QuantileRegimeClassifier or GMMRegimeClassifier.
    target : {2, 3}
        Target number of states.

    Returns
    -------
    pd.Series
        Mapped labels.
    """
    if target == 2:
        return labels.map(_REGIME_MAP_5TO2).fillna("MID")
    if target == 3:
        return labels.map(_REGIME_MAP_5TO3).fillna("MID")
    msg = f"unsupported target n_states: {target}"  # type: ignore[unreachable]
    raise ValueError(msg)
